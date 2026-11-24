"""Milestone 1: collect demonstrations, split by episode/scenario, cut windows.

    python scripts/make_dataset.py                       # full default (~1000 episodes)
    python scripts/make_dataset.py --scale 0.1 --out data/smoke   # quick smoke run
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from wam.data import (DEFAULT_SPLITS, HELD_OUT_GOAL_BOX, Normalizer, assign_seeds,  # noqa: E402
                      collect_split, make_windows, save_split)
from wam.env import EnvConfig  # noqa: E402


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/push_v1")
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--noise", type=float, default=0.01, help="scripted-policy action noise std")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply episode counts")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = [dataclasses.replace(s, n_episodes=max(5, int(s.n_episodes * args.scale)))
              for s in DEFAULT_SPLITS]
    seeds = assign_seeds(splits)

    manifest = {
        "dataset": "push_v1", "git_commit": git_commit(), "horizon": args.horizon,
        "policy": "ScriptedPusher", "policy_noise_std": args.noise,
        "env_config_base": EnvConfig().to_dict(),
        "action_units": "arena units per step, each component clipped to +/- max_step",
        "window_end_handling": "hold padding: zero actions, repeated final state, mask=0",
        "normalization": "z-score fit on train windows only; futures as deltas from obs",
        "held_out_goal_box": HELD_OUT_GOAL_BOX,
        "splits": {},
    }
    windows = {}
    print(f"{'split':18s} {'eps':>4s} {'succ':>6s} {'steps':>6s} {'windows':>7s} {'contact%':>8s} {'NaN':>4s}")
    for sp in splits:
        d = collect_split(sp, seeds[sp.name], args.noise)
        save_split(d, out / f"{sp.name}.npz")
        w = make_windows(d, args.horizon)
        windows[sp.name] = w
        n_nan = int(sum(np.isnan(v).sum() for v in w.values() if v.dtype.kind == "f"))
        manifest["splits"][sp.name] = {
            **dataclasses.asdict(sp),
            "seeds": seeds[sp.name],
            "n_steps": int(len(d["t"])),
            "n_windows": int(len(w["obs"])),
            "success_rate": float(d["ep_success"].mean()),
            "contact_frac": float(d["contact"].mean()),
            "n_nan": n_nan,
            "shapes": {k: list(v.shape) for k, v in w.items()},
        }
        m = manifest["splits"][sp.name]
        print(f"{sp.name:18s} {len(seeds[sp.name]):4d} {m['success_rate']:6.1%} {m['n_steps']:6d} "
              f"{m['n_windows']:7d} {m['contact_frac']:8.1%} {n_nan:4d}")

    norm = Normalizer().fit(windows["train"])
    (out / "normalizer.json").write_text(norm.to_json())
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("window shapes:", manifest["splits"]["train"]["shapes"])

    # figure: where goals/objects start in each split (shows the spatial shift)
    fig, axes = plt.subplots(1, len(splits), figsize=(3.2 * len(splits), 3.9))
    for ax, sp in zip(axes, splits):
        d = np.load(out / f"{sp.name}.npz")
        ax.scatter(*d["ep_init"][:, 2:4].T, s=6, c="#e07b39", label="object start")
        ax.scatter(*d["ep_goal"].T, s=6, c="#3aa55d", label="goal")
        (x0, x1), (y0, y1) = HELD_OUT_GOAL_BOX
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ls="--", ec="gray"))
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xticks=[], yticks=[],
               title=f"{sp.name}\npush_gain={sp.push_gain}")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "splits.png", dpi=110)
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
