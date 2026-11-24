"""Milestones 2-4: evaluate dynamics, closed-loop policies, and imagination vs execution.

    python scripts/evaluate.py                    # all test splits, ~2-3 min on CPU

Policies compared on the same start states:
  bc     deterministic behaviour cloning (actions only)
  joint  deterministic two-head joint model (actions + imagined future)
  flow   flow-matching WAM in joint mode (one sampled (actions, future) pair)

A. Dynamics on dataset windows (demonstrator's actions): learned dynamics MLP,
   flow model in dynamics mode, perfect training-world model, persistence.
B. Closed-loop task success: plan H actions, execute the first E, replan.
C. Imagination vs execution (joint, flow): at every replanning point the PAIRED
   (actions, imagined future) is stored first; then the whole chunk is executed
   from a copy of the saved state (held after a mid-chunk success). Two
   pre-execution references for the SAME proposed actions are stored as well:
   the dynamics MLP and the flow model's dynamics mode (mean and spread of K
   samples; spread over a FIXED action chunk is outcome uncertainty for that chunk).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

from wam.data import Normalizer, load_split, load_windows  # noqa: E402
from wam.env import EnvConfig, PushEnv, SimState  # noqa: E402
from wam.flow import FlowAgent, load_flow  # noqa: E402
from wam.models import load_agent  # noqa: E402
from wam.rollout import replay_actions  # noqa: E402
from wam.stats import bootstrap_mean, position_error, windowed_error_curve  # noqa: E402

SPLITS = ["test_id", "test_heavy07", "test_heavy", "test_goal_region"]
POLICIES = ["bc", "joint", "flow"]
POL_COLOR = {"bc": "#6b7b8a", "joint": "#c0502a", "flow": "#8656cf"}
K_SAMPLES = 4


def r(x, nd=5):
    return np.round(np.asarray(x, float), nd).tolist()


def curve(err, ep):
    m, lo, hi = windowed_error_curve(err, ep)
    return {"mean": r(m), "lo": r(lo), "hi": r(hi)}


def phase_curves(e, ep, sel_map):
    return {k: curve(e[s], ep[s]) for k, s in sel_map.items() if s.any()}


# ---- A. dynamics on dataset windows ------------------------------------------

def eval_dynamics(det, fa, data_dir, split):
    w = load_windows(data_dir, split)
    H = w["actions"].shape[1]
    preds = {
        "learned": det.dyn_predict(w["obs"], w["actions"]),
        "flow_dynamics": fa.dynamics(w["obs"], w["goal"], w["actions"], seed=1)[0],
        "perfect_train_world": np.stack([replay_actions(np.r_[o, g], a, 1.0)[1:]
                                         for o, g, a in zip(w["obs"], w["goal"], w["actions"])]),
        "persistence": np.repeat(w["obs"][:, None], H, 1),
    }
    sel = {"all": np.ones(len(w["obs"]), bool), "approach": w["phase0"] == "approach", "push": w["phase0"] == "push"}
    out = {"n_windows": len(w["obs"]), "n_episodes": int(len(np.unique(w["episode"])))}
    for name, p in preds.items():
        out[name] = phase_curves(position_error(p[..., 2:], w["future"][..., 2:]), w["episode"], sel)
    return out


# ---- B + C. closed loop with paired imagination records ---------------------

def closed_loop(det, fa, policy, init_rows, gain, H=10, E=5, max_steps=120):
    env = PushEnv(EnvConfig(push_gain=gain, max_steps=max_steps))
    eps, chunks = [], []
    for ei, row in enumerate(init_rows):
        env.set_state(SimState(row[:2].copy(), row[2:4].copy(), row[4:6].copy()))
        s = env.get_state()
        traj, done, success = [np.r_[s.agent, s.object]], False, False
        while not done:
            obs, goal = np.r_[s.agent, s.object], s.goal
            seed = 100_000 * ei + s.t  # reproducible noise per (episode, step)
            if policy == "joint":
                acts, imagined = (x[0] for x in det.joint_propose(obs, goal))
            elif policy == "flow":
                acts, imagined = (x[0] for x in fa.propose(obs, goal, seed=seed))
            else:
                acts, imagined = det.bc_actions(obs, goal)[0], None
            # stored BEFORE anything is executed; clipped = what the env will actually apply
            acts = np.clip(acts, -env.cfg.max_step, env.cfg.max_step)
            rec = {"episode": ei, "t": s.t, "obs": obs, "goal": goal, "actions": acts, "imagined": imagined}
            if policy != "bc":
                rec["dyn"] = det.dyn_predict(obs, acts[None])[0]
                fs = fa.dynamics(obs, goal, acts[None], seed=seed + 1, n_samples=K_SAMPLES)[:, 0]
                rec["fdyn"] = fs.mean(0)
                rec["fdyn_spread"] = position_error(fs[..., 2:], fs.mean(0)[None, :, 2:]).mean(0)  # (H,)
                actual, rinfo = replay_actions(np.r_[obs, goal], acts, gain, hold_after_success=True, return_info=True)
                rec["actual"] = actual[1:]
                rec["success_step"] = -1 if rinfo["success_step"] is None else rinfo["success_step"]
                chunks.append(rec)
            for a in acts[:E]:
                s, info = env.step(a)
                traj.append(np.r_[s.agent, s.object])
                if info.terminated or info.truncated:
                    done, success = True, info.success
                    break
        eps.append({"success": success, "steps": s.t, "traj": np.array(traj)})
    return eps, chunks


def summarize_closed_loop(eps):
    succ = np.array([e["success"] for e in eps], float)
    m, lo, hi = bootstrap_mean(succ)
    steps = np.array([e["steps"] for e in eps])
    return {"n_episodes": len(eps), "success": float(m), "success_lo": float(lo), "success_hi": float(hi),
            "median_steps_success": float(np.median(steps[succ == 1])) if succ.any() else None}


def summarize_imagination(chunks):
    st = {k: np.stack([c[k] for c in chunks]) for k in ("episode", "obs", "imagined", "actual", "dyn", "fdyn", "fdyn_spread")}
    ep, ac, obs = st["episode"], st["actual"], st["obs"]
    moved = position_error(ac[:, -1, 2:], obs[:, 2:]) > 1e-6
    errs = {
        "imagined_vs_actual": position_error(st["imagined"][..., 2:], ac[..., 2:]),
        "dyn_vs_actual": position_error(st["dyn"][..., 2:], ac[..., 2:]),
        "fdyn_vs_actual": position_error(st["fdyn"][..., 2:], ac[..., 2:]),
        "imagined_vs_dyn": position_error(st["imagined"][..., 2:], st["dyn"][..., 2:]),
        "imagined_vs_fdyn": position_error(st["imagined"][..., 2:], st["fdyn"][..., 2:]),
        "fdyn_spread": st["fdyn_spread"],
        "persistence": position_error(np.repeat(obs[:, None, 2:], ac.shape[1], 1), ac[..., 2:]),
    }
    sel = {"all": np.ones(len(ep), bool), "contact": moved, "no_contact": ~moved}
    out = {"n_chunks": len(chunks), "n_episodes": int(len(np.unique(ep))), "frac_contact_chunks": float(moved.mean())}
    out.update({k: phase_curves(e, ep, sel) for k, e in errs.items()})
    return out


# ---- plots ---------------------------------------------------------------------

def band(ax, c, color, label, ls="-", lw=2):
    k = np.arange(1, len(c["mean"]) + 1)
    ax.plot(k, c["mean"], ls, color=color, lw=lw, label=label)
    ax.fill_between(k, c["lo"], c["hi"], color=color, alpha=0.15, lw=0)


def plot_dynamics(res, splits, path):
    fig, axes = plt.subplots(1, len(splits), figsize=(4 * len(splits), 3.4), sharey=True, squeeze=False)
    for ax, sp in zip(axes[0], splits):
        d = res[sp]["dynamics"]
        band(ax, d["persistence"]["all"], "#999999", "persistence", "--")
        band(ax, d["perfect_train_world"]["all"], "#222222", "perfect train-world", lw=3)
        band(ax, d["learned"]["all"], "#2f6fdb", "dynamics MLP")
        band(ax, d["flow_dynamics"]["all"], "#8656cf", "flow model, dynamics mode (1 sample)")
        ax.set_title(f"{sp} (gain {res[sp]['push_gain']})")
        ax.set_xlabel("steps ahead")
    axes[0, 0].set_ylabel("object position error (arena units)")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("A. Dynamics on demonstration actions: object error by horizon (95% CI, episode bootstrap)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_imagination(res, splits, path):
    pols = ["joint", "flow"]
    fig, axes = plt.subplots(len(pols), len(splits), figsize=(4 * len(splits), 3.2 * len(pols)), sharey=True, squeeze=False)
    for i, pol in enumerate(pols):
        for ax, sp in zip(axes[i], splits):
            im = res[sp]["imagination"][pol]
            band(ax, im["persistence"]["all"], "#999999", "persistence", "--")
            band(ax, im["dyn_vs_actual"]["all"], "#2f6fdb", "dynamics MLP, same actions")
            band(ax, im["fdyn_vs_actual"]["all"], "#2c8a57", "flow dynamics mode, same actions")
            band(ax, im["imagined_vs_actual"]["all"], POL_COLOR[pol], f"{pol}: own imagination", lw=2.5)
            ax.set_title(f"{pol} on {sp}: {im['n_chunks']} chunks", fontsize=10)
            if i == len(pols) - 1:
                ax.set_xlabel("steps ahead")
        axes[i, 0].set_ylabel("object error (arena units)")
        axes[i, 0].legend(fontsize=7)
    fig.suptitle("C. Imagined future vs. what the proposed actions actually did")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_success(res, splits, path):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(len(splits))
    wbar = 0.8 / len(POLICIES)
    for j, pol in enumerate(POLICIES):
        s = [res[sp]["closed_loop"][pol] for sp in splits]
        m = np.array([v["success"] for v in s])
        err = np.array([[v["success"] - v["success_lo"] for v in s], [v["success_hi"] - v["success"] for v in s]])
        ax.bar(x + (j - (len(POLICIES) - 1) / 2) * wbar, m, wbar, yerr=err, color=POL_COLOR[pol], label=pol, capsize=3)
    ax.set_xticks(x, splits)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("closed-loop success")
    ax.legend(ncol=3, fontsize=8)
    ax.set_title("B. Closed-loop success, 100 episodes per split (95% CI)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_examples(chunks, path, cfg=EnvConfig()):
    """Median and worst contact chunk for each (policy, split) in test_id / test_heavy."""
    picks = []
    for pol in ("joint", "flow"):
        for sp in ("test_id", "test_heavy"):
            ch = [c for c in chunks[pol][sp] if position_error(c["actual"][-1, 2:], c["obs"][2:]) > 0.05]
            errs = np.array([position_error(c["imagined"][-1, 2:], c["actual"][-1, 2:]) for c in ch])
            o = np.argsort(errs)
            picks += [(pol, sp, ch[o[len(o) // 2]], "median"), (pol, sp, ch[o[-1]], "worst")]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.6))
    for ax, (pol, sp, c, tag) in zip(axes.ravel(), picks):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.add_patch(Circle(c["goal"], cfg.goal_radius, color="#3aa55d", alpha=0.2))
        ax.add_patch(Circle(c["obs"][2:], cfg.object_radius, color="#e07b39", alpha=0.35))
        ax.add_patch(Circle(c["obs"][:2], cfg.agent_radius, color="#2f6fdb", alpha=0.35))
        im, ac, fd = (np.vstack([c["obs"], c[k]]) for k in ("imagined", "actual", "fdyn"))
        ax.plot(ac[:, 2], ac[:, 3], "-o", ms=3, color="#e07b39", label="object: actual")
        ax.plot(im[:, 2], im[:, 3], "--o", ms=3, mfc="none", color="#8656cf", label="object: imagined (paired)")
        ax.plot(fd[:, 2], fd[:, 3], ":", lw=1.5, color="#2c8a57", label="object: flow dynamics, same actions")
        ax.plot(ac[:, 0], ac[:, 1], "-", color="#2f6fdb", lw=1, label="agent: actual")
        e = position_error(c["imagined"][-1, 2:], c["actual"][-1, 2:])
        ax.set_title(f"{pol} · {sp} · {tag} contact chunk\nimagination error at k=10: {e:.3f}", fontsize=9)
    axes[0, 0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/push_v1")
    ap.add_argument("--ckpt", default="checkpoints/v1")
    ap.add_argument("--out", default="outputs/eval_v1")
    ap.add_argument("--execute", type=int, default=5, help="actions executed per chunk before replanning")
    ap.add_argument("--splits", default=",".join(SPLITS))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = args.splits.split(",")
    manifest = json.loads((Path(args.data) / "manifest.json").read_text())
    det = load_agent(Path(args.ckpt), Path(args.data))
    fa = FlowAgent(load_flow(Path(args.ckpt) / "flow.pt"),
                   Normalizer.from_json((Path(args.data) / "normalizer.json").read_text()))

    res, chunks = {}, {"joint": {}, "flow": {}}
    timing = {}
    for sp in splits:
        gain = manifest["splits"][sp]["push_gain"]
        init_rows = load_split(Path(args.data) / f"{sp}.npz")["ep_init"]
        res[sp] = {"push_gain": gain, "dynamics": eval_dynamics(det, fa, args.data, sp),
                   "closed_loop": {}, "imagination": {}}
        for pol in POLICIES:
            t0 = time.time()
            eps, ch = closed_loop(det, fa, pol, init_rows, gain, E=args.execute)
            timing[f"{sp}/{pol}"] = round(time.time() - t0, 1)
            res[sp]["closed_loop"][pol] = summarize_closed_loop(eps)
            if pol != "bc":
                res[sp]["imagination"][pol] = summarize_imagination(ch)
                chunks[pol][sp] = ch
                np.savez_compressed(out / f"chunks_{pol}_{sp}.npz", **{k: np.stack([c[k] for c in ch]) for k in ch[0]})
        cl, im = res[sp]["closed_loop"], res[sp]["imagination"]
        print(f"{sp:17s} gain {gain}: success " + " ".join(f"{p} {cl[p]['success']:.2f}" for p in POLICIES)
              + " | k=10 imagination err: " + " ".join(f"{p} {im[p]['imagined_vs_actual']['all']['mean'][-1]:.3f}" for p in ("joint", "flow")))

    (out / "metrics.json").write_text(json.dumps({"args": vars(args), "timing_seconds": timing, "results": res}, indent=1))
    old = list(out.glob("chunks_test_*.npz"))  # files from the pre-flow version of this script
    for f in old:
        f.unlink()
    plot_dynamics(res, splits, out / "A_dynamics.png")
    plot_success(res, splits, out / "B_success.png")
    plot_imagination(res, splits, out / "C_imagination.png")
    if {"test_id", "test_heavy"} <= set(splits):
        plot_examples(chunks, out / "C_examples.png")
    print(f"wrote {out}/  (closed-loop seconds: {timing})")


if __name__ == "__main__":
    main()
