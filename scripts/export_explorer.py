"""Export data for the interactive dataset explorer (viz/explorer.html).

Everything is computed with the Python simulator; the page only draws it.

    python scripts/export_explorer.py            # -> viz/explorer_data.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wam.data import HELD_OUT_GOAL_BOX, load_split, make_windows  # noqa: E402
from wam.env import EnvConfig, PushEnv, SimState  # noqa: E402

SPLITS = ["train", "val", "test_id", "test_heavy", "test_heavy07", "test_goal_region"]
CURVE_SPLITS = ["test_id", "test_heavy", "test_heavy07", "test_goal_region"]


def r(x, nd=4):
    return np.round(np.asarray(x, float), nd).tolist()


def replay(init: np.ndarray, actions: np.ndarray, push_gain: float) -> np.ndarray:
    """Open-loop: execute `actions` from `init` (agent, object, goal) -> (T+1, 4) positions."""
    env = PushEnv(EnvConfig(push_gain=push_gain))
    env.set_state(SimState(init[:2].copy(), init[2:4].copy(), init[4:6].copy()))
    out = [init[:4].copy()]
    for a in actions:
        s, _ = env.step(a)
        out.append(np.concatenate([s.agent, s.object]))
    return np.array(out)


def episode_bootstrap(per_ep: np.ndarray, n_boot: int, rng) -> tuple[float, float, float]:
    """Mean over episodes with a percentile bootstrap CI that resamples episodes."""
    if len(per_ep) == 0:
        return (float("nan"),) * 3
    idx = rng.integers(0, len(per_ep), (n_boot, len(per_ep)))
    boots = per_ep[idx].mean(1)
    return float(per_ep.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/push_v1")
    ap.add_argument("--out", default="viz/explorer_data.json")
    ap.add_argument("--per-split", type=int, default=12, help="episodes per split in the player")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    data = Path(args.data)
    manifest = json.loads((data / "manifest.json").read_text())
    H = manifest["horizon"]
    rng = np.random.default_rng(0)
    out = {"horizon": H, "env": manifest["env_config_base"], "held_out_goal_box": HELD_OUT_GOAL_BOX,
           "noise_std": manifest["policy_noise_std"], "splits": {}, "episodes": [], "curves": {}}

    for name in SPLITS:
        d = load_split(data / f"{name}.npz")
        gain = manifest["splits"][name]["push_gain"]
        other = 0.5 if gain == 1.0 else 1.0
        sp = manifest["splits"][name]
        # per-episode contact fraction
        cfrac = [float(d["contact"][o:o + T].mean()) for o, T in zip(d["ep_offset"], d["ep_length"])]
        out["splits"][name] = {
            "push_gain": gain, "shift": sp["shift"], "shift_observable": sp["shift_observable"],
            "n_episodes": len(d["ep_seed"]), "n_windows": sp["n_windows"],
            "init": r(d["ep_init"], 3), "length": d["ep_length"].tolist(), "contact_frac": r(cfrac, 3),
        }
        for i in range(min(args.per_split, len(d["ep_seed"]))):
            o, T = d["ep_offset"][i], d["ep_length"][i]
            init = d["ep_init"][i]
            pos = np.vstack([d["obs"][o:o + T], d["next_obs"][o + T - 1:o + T]])
            acts = d["action"][o:o + T]
            cf = replay(init, acts, other)
            assert np.allclose(replay(init, acts, gain), pos), "recorded episode must replay exactly"
            out["episodes"].append({
                "split": name, "index": i, "seed": int(d["ep_seed"][i]), "push_gain": gain,
                "cf_push_gain": other, "goal": r(init[4:6]), "success": bool(d["ep_success"][i]),
                "pos": r(pos), "actions": r(acts), "phase": d["phase"][o:o + T].tolist(),
                "contact": d["contact"][o:o + T].astype(int).tolist(), "cf_pos": r(cf),
            })

    # Error-by-horizon curves: how wrong is a *perfect train-world model*
    # (exact push_gain=1 replay of the same actions) vs. "nothing moves"?
    for name in CURVE_SPLITS:
        d = load_split(data / f"{name}.npz")
        w = make_windows(d, H)
        light = np.empty_like(w["future"])
        for j in range(len(w["obs"])):
            init = np.concatenate([w["obs"][j], w["goal"][j]])
            light[j] = replay(init, w["actions"][j], 1.0)[1:]
        err_model = np.linalg.norm(light[..., 2:] - w["future"][..., 2:], axis=-1)  # (N, H)
        err_persist = np.linalg.norm(w["obs"][:, None, 2:] - w["future"][..., 2:], axis=-1)
        curves = {}
        for phase in ("all", "approach", "push"):
            sel = np.ones(len(w["obs"]), bool) if phase == "all" else (w["phase0"] == phase)
            eps = np.unique(w["episode"][sel])
            res = {"n_windows": int(sel.sum()), "n_episodes": int(len(eps))}
            for key, err in (("train_world_model", err_model), ("persistence", err_persist)):
                per_ep = np.array([[err[sel & (w["episode"] == e), k].mean() for k in range(H)] for e in eps])
                stats = [episode_bootstrap(per_ep[:, k], args.n_boot, rng) for k in range(H)]
                res[key] = {"mean": r([s[0] for s in stats], 5), "lo": r([s[1] for s in stats], 5),
                            "hi": r([s[2] for s in stats], 5)}
            curves[phase] = res
        out["curves"][name] = curves
        print(f"{name:18s} k=10 object error, all phases: train-world model "
              f"{curves['all']['train_world_model']['mean'][-1]:.4f}, persistence "
              f"{curves['all']['persistence']['mean'][-1]:.4f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {args.out} ({Path(args.out).stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
