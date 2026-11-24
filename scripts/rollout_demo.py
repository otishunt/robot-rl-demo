"""Milestone 0: run the scripted pusher, save plots/GIFs, report success rate.

    python scripts/rollout_demo.py --episodes 200 --noise 0.0
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wam.env import EnvConfig, PushEnv  # noqa: E402
from wam.render import animate_episode, plot_episode  # noqa: E402
from wam.rollout import run_episode  # noqa: E402
from wam.scripted import ScriptedPusher  # noqa: E402


def versions() -> dict:
    import matplotlib

    v = {"python": platform.python_version(), "platform": platform.platform(),
         "numpy": np.__version__, "matplotlib": matplotlib.__version__}
    try:
        import torch

        v["torch"] = torch.__version__
        v["mps_available"] = torch.backends.mps.is_available()
        v["cuda_available"] = torch.cuda.is_available()
    except ImportError:
        v["torch"] = None
    return v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--push-gain", type=float, default=1.0)
    ap.add_argument("--out", default="outputs/m0")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = EnvConfig(push_gain=args.push_gain)
    env = PushEnv(cfg)
    policy = ScriptedPusher(cfg, noise_std=args.noise)

    eps = [run_episode(env, policy, seed=s) for s in range(args.episodes)]
    succ = np.array([e["success"] for e in eps])
    lengths = np.array([e["length"] for e in eps])
    summary = {
        "config": cfg.to_dict(), "noise_std": args.noise, "episodes": args.episodes,
        "success_rate": float(succ.mean()),
        "mean_length_success": float(lengths[succ].mean()) if succ.any() else None,
        "failed_seeds": [int(e["seed"]) for e in eps if not e["success"]],
        "versions": versions(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    first_ok = next((e for e in eps if e["success"]), None)
    first_fail = next((e for e in eps if not e["success"]), None)
    for tag, ep in (("success", first_ok), ("failure", first_fail)):
        if ep is not None:
            plot_episode(ep, cfg, str(out / f"{tag}_seed{ep['seed']}.png"))
            animate_episode(ep, cfg, str(out / f"{tag}_seed{ep['seed']}.gif"))

    print(f"success {succ.sum()}/{len(succ)} ({succ.mean():.1%}); "
          f"mean steps on success {summary['mean_length_success']}")
    print(f"failed seeds (first 20): {summary['failed_seeds'][:20]}")
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
