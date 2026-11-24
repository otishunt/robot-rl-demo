"""Train the flow-matching world-action model (UWM-style, separate noise clocks).

    python scripts/train_flow.py                     # ~a few minutes on CPU
    python scripts/train_flow.py --epochs 5 --out checkpoints/smoke
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wam.data import Normalizer, load_windows  # noqa: E402
from wam.flow import FlowConfig, save_flow, train_flow  # noqa: E402
from wam.models import to_tensors, write_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/push_v1")
    ap.add_argument("--out", default="checkpoints/v1")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    norm = Normalizer.from_json((Path(args.data) / "normalizer.json").read_text())
    tr = to_tensors(load_windows(args.data, "train"), norm)
    va = to_tensors(load_windows(args.data, "val"), norm)
    cfg = FlowConfig(epochs=args.epochs, seed=args.seed)
    t0 = time.time()
    model, hist = train_flow(cfg, tr, va)
    secs = time.time() - t0
    best = min(hist, key=lambda h: h["val"]["loss"])
    params = sum(p.numel() for p in model.parameters())
    save_flow(model, Path(args.out) / "flow.pt", {"best_epoch": best["epoch"], "train_seconds": secs})
    write_json(hist, Path(args.out) / "flow_history.json")
    print(f"flow: best val {best['val']} at epoch {best['epoch']}; {params:,} params; {secs:.0f}s")


if __name__ == "__main__":
    main()
