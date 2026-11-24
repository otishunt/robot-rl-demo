"""Milestones 2-4: evaluate dynamics, closed-loop policies, and imagination vs execution.

    python scripts/evaluate.py                    # all test splits, ~1-2 min on CPU

Three separate evaluations (kept separate on purpose):

A. Dynamics on dataset windows (open loop, demonstrator's actions):
   learned dynamics vs. perfect training-world model vs. persistence.
B. Closed-loop task success: plan a chunk of H actions, execute the first
   E of them, observe, replan. BC and joint model, same start states.
C. Imagination vs execution for the joint model: at every replanning point
   the PAIRED (actions, imagined future) is stored first; then the whole
   H-step chunk is executed from a copy of the saved simulator state and the
   actual future is recorded. The dynamics model's prediction for the same
   proposed actions is stored too (a pre-execution signal for Milestone 5).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from wam.data import load_split, load_windows  # noqa: E402
from wam.env import EnvConfig, PushEnv, SimState  # noqa: E402
from wam.models import load_agent  # noqa: E402
from wam.rollout import replay_actions  # noqa: E402
from wam.stats import bootstrap_mean, position_error, windowed_error_curve  # noqa: E402

SPLITS = ["test_id", "test_heavy07", "test_heavy", "test_goal_region"]
COLORS = {"test_id": "#4a5a68", "test_heavy07": "#d29a2a", "test_heavy": "#c0502a", "test_goal_region": "#2c8a57"}


def r(x, nd=5):
    return np.round(np.asarray(x, float), nd).tolist()


def curve(err, ep):
    m, lo, hi = windowed_error_curve(err, ep)
    return {"mean": r(m), "lo": r(lo), "hi": r(hi)}


# ---- A. dynamics on dataset windows ------------------------------------------

def eval_dynamics(agent, data_dir, split, gain):
    w = load_windows(data_dir, split)
    pred = agent.dyn_predict(w["obs"], w["actions"])
    perfect = np.stack([replay_actions(np.r_[o, g], a, 1.0)[1:] for o, g, a in zip(w["obs"], w["goal"], w["actions"])])
    actual = w["future"]
    out = {"n_windows": len(actual), "n_episodes": int(len(np.unique(w["episode"])))}
    for name, p in (("learned", pred), ("perfect_train_world", perfect), ("persistence", np.repeat(w["obs"][:, None], 10, 1))):
        e = position_error(p[..., 2:], actual[..., 2:])
        out[name] = {ph: curve(e[sel], w["episode"][sel]) for ph, sel in
                     (("all", np.ones(len(e), bool)), ("approach", w["phase0"] == "approach"), ("push", w["phase0"] == "push"))}
    return out


# ---- B + C. closed loop with paired imagination records ---------------------

def closed_loop(agent, policy: str, init_rows, gain, H=10, E=5, max_steps=120):
    env = PushEnv(EnvConfig(push_gain=gain, max_steps=max_steps))
    eps, chunks = [], []
    for ei, row in enumerate(init_rows):
        env.set_state(SimState(row[:2].copy(), row[2:4].copy(), row[4:6].copy()))
        s = env.get_state()
        traj, done, success = [np.r_[s.agent, s.object]], False, False
        while not done:
            obs, goal = np.r_[s.agent, s.object], s.goal
            if policy == "joint":
                acts, imagined = agent.joint_propose(obs, goal)
                acts, imagined = acts[0], imagined[0]  # stored BEFORE anything is executed
            else:
                acts, imagined = agent.bc_actions(obs, goal)[0], None
            acts = np.clip(acts, -env.cfg.max_step, env.cfg.max_step)  # what the env will actually apply
            # full chunk from a copy of the saved state; if the goal is reached mid-chunk the
            # episode is over, so later actions are not executed and the state is held
            actual, rinfo = replay_actions(np.r_[obs, goal], acts, gain, hold_after_success=True, return_info=True)
            actual = actual[1:]
            dyn = agent.dyn_predict(obs, acts[None])[0]
            chunks.append({"episode": ei, "t": s.t, "obs": obs, "goal": goal, "actions": acts,
                           "imagined": imagined, "actual": actual, "dyn": dyn,
                           "success_step": -1 if rinfo["success_step"] is None else rinfo["success_step"]})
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
    ep = np.array([c["episode"] for c in chunks])
    im = np.stack([c["imagined"] for c in chunks])
    ac = np.stack([c["actual"] for c in chunks])
    dy = np.stack([c["dyn"] for c in chunks])
    obs = np.stack([c["obs"] for c in chunks])
    obj_moves = position_error(ac[:, -1, 2:], obs[:, 2:]) > 1e-6  # object actually touched during chunk
    e_im = position_error(im[..., 2:], ac[..., 2:])
    e_dyn = position_error(dy[..., 2:], ac[..., 2:])
    e_cons = position_error(im[..., 2:], dy[..., 2:])  # pre-execution: two models disagree
    e_pers = position_error(np.repeat(obs[:, None, 2:], ac.shape[1], 1), ac[..., 2:])
    out = {"n_chunks": len(chunks), "n_episodes": int(len(np.unique(ep))), "frac_contact_chunks": float(obj_moves.mean())}
    for name, e in (("imagined_vs_actual", e_im), ("dyn_vs_actual", e_dyn),
                    ("imagined_vs_dyn", e_cons), ("persistence", e_pers)):
        out[name] = {"all": curve(e, ep), "contact": curve(e[obj_moves], ep[obj_moves]),
                     "no_contact": curve(e[~obj_moves], ep[~obj_moves])}
    return out


# ---- plots ---------------------------------------------------------------------

def band(ax, c, color, label, ls="-", lw=2):
    k = np.arange(1, len(c["mean"]) + 1)
    ax.plot(k, c["mean"], ls, color=color, lw=lw, label=label)
    ax.fill_between(k, c["lo"], c["hi"], color=color, alpha=0.15, lw=0)


def plot_dynamics(res, path):
    fig, axes = plt.subplots(1, len(SPLITS), figsize=(4 * len(SPLITS), 3.4), sharey=True)
    for ax, sp in zip(axes, SPLITS):
        d = res[sp]["dynamics"]
        band(ax, d["persistence"]["all"], "#999999", "persistence", "--")
        band(ax, d["perfect_train_world"]["all"], "#222222", "perfect train-world", lw=3)
        band(ax, d["learned"]["all"], "#2f6fdb", "learned dynamics")
        ax.set_title(f"{sp} (gain {res[sp]['push_gain']})")
        ax.set_xlabel("steps ahead")
    axes[0].set_ylabel("object position error (arena units)")
    axes[0].legend(fontsize=8)
    fig.suptitle("A. Dynamics on demonstration actions: object error by horizon (95% CI, episode bootstrap)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_imagination(res, path):
    fig, axes = plt.subplots(1, len(SPLITS), figsize=(4 * len(SPLITS), 3.4), sharey=True)
    for ax, sp in zip(axes, SPLITS):
        im = res[sp]["imagination"]
        band(ax, im["persistence"]["all"], "#999999", "persistence", "--")
        band(ax, im["dyn_vs_actual"]["all"], "#2f6fdb", "dynamics model, same actions")
        band(ax, im["imagined_vs_actual"]["all"], "#c0502a", "joint model's own imagination", lw=2.5)
        ax.set_title(f"{sp}: {im['n_chunks']} chunks")
        ax.set_xlabel("steps ahead")
    axes[0].set_ylabel("object position error (arena units)")
    axes[0].legend(fontsize=8)
    fig.suptitle("C. Joint model: imagined future vs. what its proposed actions actually did")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_success(res, path):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(len(SPLITS))
    for j, (pol, col) in enumerate((("bc", "#6b7b8a"), ("joint", "#c0502a"))):
        s = [res[sp]["closed_loop"][pol] for sp in SPLITS]
        m = np.array([v["success"] for v in s])
        err = np.array([[v["success"] - v["success_lo"] for v in s], [v["success_hi"] - v["success"] for v in s]])
        ax.bar(x + (j - 0.5) * 0.36, m, 0.36, yerr=err, color=col, label=pol, capsize=3)
    ax.set_xticks(x, SPLITS)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("closed-loop success")
    ax.legend()
    ax.set_title("B. Closed-loop success, 100 episodes per split (95% CI)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_examples(chunks_by_split, eps_by_split, inits, path, cfg=EnvConfig()):
    """For test_id and test_heavy: one chunk drawn as imagined vs actual object path."""
    from matplotlib.patches import Circle
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    picks = []
    for sp in ("test_id", "test_heavy"):
        ch = chunks_by_split[sp]
        contact = [c for c in ch if position_error(c["actual"][-1, 2:], c["obs"][2:]) > 0.05]
        errs = [position_error(c["imagined"][-1, 2:], c["actual"][-1, 2:]) for c in contact]
        order = np.argsort(errs)
        picks += [(sp, contact[order[len(order) // 2]], "median-error contact chunk"),
                  (sp, contact[order[-1]], "worst contact chunk")]
    for ax, (sp, c, tag) in zip(axes, picks):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.add_patch(Circle(c["goal"], cfg.goal_radius, color="#3aa55d", alpha=0.2))
        ax.add_patch(Circle(c["obs"][2:], cfg.object_radius, color="#e07b39", alpha=0.35))
        ax.add_patch(Circle(c["obs"][:2], cfg.agent_radius, color="#2f6fdb", alpha=0.35))
        im, ac = np.vstack([c["obs"], c["imagined"]]), np.vstack([c["obs"], c["actual"]])
        ax.plot(ac[:, 2], ac[:, 3], "-o", ms=3, color="#e07b39", label="object: actual")
        ax.plot(im[:, 2], im[:, 3], "--o", ms=3, mfc="none", color="#8656cf", label="object: imagined")
        ax.plot(ac[:, 0], ac[:, 1], "-", color="#2f6fdb", lw=1, label="agent: actual")
        e = position_error(c["imagined"][-1, 2:], c["actual"][-1, 2:])
        ax.set_title(f"{sp}\n{tag}: error at k=10 = {e:.3f}", fontsize=9)
    axes[0].legend(fontsize=7, loc="lower left")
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
    manifest = json.loads((Path(args.data) / "manifest.json").read_text())
    agent = load_agent(Path(args.ckpt), Path(args.data))

    res, chunks_by_split, eps_by_split, inits = {}, {}, {}, {}
    for sp in args.splits.split(","):
        gain = manifest["splits"][sp]["push_gain"]
        init_rows = load_split(Path(args.data) / f"{sp}.npz")["ep_init"]
        res[sp] = {"push_gain": gain, "dynamics": eval_dynamics(agent, args.data, sp, gain), "closed_loop": {}}
        for pol in ("bc", "joint"):
            eps, chunks = closed_loop(agent, pol, init_rows, gain, E=args.execute)
            res[sp]["closed_loop"][pol] = summarize_closed_loop(eps)
            if pol == "joint":
                res[sp]["imagination"] = summarize_imagination(chunks)
                chunks_by_split[sp], eps_by_split[sp] = chunks, eps
                np.savez_compressed(out / f"chunks_{sp}.npz", **{k: np.stack([c[k] for c in chunks])
                                    for k in ("episode", "t", "obs", "goal", "actions", "imagined", "actual", "dyn", "success_step")})
        inits[sp] = init_rows
        cl, im, dy = res[sp]["closed_loop"], res[sp]["imagination"], res[sp]["dynamics"]
        print(f"{sp:17s} gain {gain}: success BC {cl['bc']['success']:.2f} "
              f"[{cl['bc']['success_lo']:.2f},{cl['bc']['success_hi']:.2f}]  joint {cl['joint']['success']:.2f} "
              f"[{cl['joint']['success_lo']:.2f},{cl['joint']['success_hi']:.2f}] | k=10 obj err: "
              f"dyn(demo acts) {dy['learned']['all']['mean'][-1]:.3f}, perfect {dy['perfect_train_world']['all']['mean'][-1]:.3f}; "
              f"joint imagined-vs-actual {im['imagined_vs_actual']['all']['mean'][-1]:.3f}")

    (out / "metrics.json").write_text(json.dumps({"args": vars(args), "results": res}, indent=1))
    plot_dynamics(res, out / "A_dynamics.png")
    plot_success(res, out / "B_success.png")
    plot_imagination(res, out / "C_imagination.png")
    if "test_id" in chunks_by_split and "test_heavy" in chunks_by_split:
        plot_examples(chunks_by_split, eps_by_split, inits, out / "C_examples.png")
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
