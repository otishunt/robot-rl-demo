"""Train the behaviour-cloning policy, the dynamics model and the joint WAM.

    python scripts/train_models.py                    # all three, ~1-2 min on CPU
    python scripts/train_models.py --epochs 3 --out checkpoints/smoke   # smoke run
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wam.data import Normalizer, load_windows  # noqa: E402
from wam.models import TrainConfig, save, to_tensors, train, write_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/push_v1")
    ap.add_argument("--out", default="checkpoints/v1")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lam", type=float, default=1.0, help="joint model: weight on state loss")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", default="bc,dyn,joint")
    args = ap.parse_args()

    torch.set_num_threads(max(1, torch.get_num_threads()))
    norm = Normalizer.from_json((Path(args.data) / "normalizer.json").read_text())
    tr = to_tensors(load_windows(args.data, "train"), norm)
    va = to_tensors(load_windows(args.data, "val"), norm)
    print(f"train windows {len(tr['obs'])}, val windows {len(va['obs'])}")

    summary = {}
    for kind in args.models.split(","):
        cfg = TrainConfig(kind=kind, epochs=args.epochs, lam=args.lam, seed=args.seed)
        t0 = time.time()
        model, hist = train(cfg, tr, va)
        secs = time.time() - t0
        best = min(hist, key=lambda h: h["val"]["loss"])
        save(model, cfg, Path(args.out) / f"{kind}.pt", {"best_epoch": best["epoch"], "train_seconds": secs})
        summary[kind] = {"best_epoch": best["epoch"], "val": best["val"], "train_seconds": round(secs, 1),
                         "params": sum(p.numel() for p in model.parameters())}
        write_json(hist, Path(args.out) / f"{kind}_history.json")
        print(f"{kind}: best val {best['val']} at epoch {best['epoch']} ({secs:.0f}s)")
    write_json({"args": vars(args), "models": summary}, Path(args.out) / "train_summary.json")


if __name__ == "__main__":
    main()
