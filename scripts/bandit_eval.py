"""Milestone 7 pilot: best-policy identification as a bandit problem, paired vs unpaired.

    python scripts/bandit_eval.py              # builds the reward table once (~minutes), then simulates
    python scripts/bandit_eval.py --reps 200

Ground truth: every policy of the Milestone 6 population run from the same N fresh start states
(new seeds, goals outside the held-out box), at push_gain 1.0 ("id") and 0.5 ("heavy").
Cached in outputs/bandits/table.npz. Pulls are then simulated by sampling from that table.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from policy_space import build_population  # noqa: E402

from wam.bandits import successive_elimination, uniform_needed  # noqa: E402
from wam.data import goal_in_held_out_region  # noqa: E402
from wam.env import EnvConfig, PushEnv  # noqa: E402
from wam.policy_space import closed_loop  # noqa: E402

SEED_BASE = 50_000_000  # disjoint from the dataset's seed ranges
GAINS = {"id": 1.0, "heavy": 0.5}
MAX_STEPS = 120


def fresh_starts(n: int) -> np.ndarray:
    env, rows, seed = PushEnv(EnvConfig()), [], SEED_BASE
    while len(rows) < n:
        s = env.reset(seed)
        seed += 1
        if not goal_in_held_out_region(s.goal):
            rows.append(np.r_[s.agent, s.object, s.goal])
    return np.array(rows)


def build_table(args, out: Path):
    pols, meta = build_population(Path(args.data), Path(args.ckpt), Path(args.pop), log=lambda *_: None)
    rows = fresh_starts(args.n_states)
    steps = {k: np.zeros((len(pols), len(rows)), int) for k in GAINS}
    for i, (p, m) in enumerate(zip(pols, meta)):
        t0 = time.time()
        for k, g in GAINS.items():
            steps[k][i] = closed_loop(p, rows, g, seed=11)["steps"]
        print(f"  {m['name']:<22} id {steps['id'][i].mean():6.1f}  heavy {steps['heavy'][i].mean():6.1f}"
              f"  ({time.time() - t0:.1f}s)")
    np.savez_compressed(out / "table.npz", rows=rows, **{f"steps_{k}": v for k, v in steps.items()})
    (out / "population.json").write_text(json.dumps(meta, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/push_v1")
    ap.add_argument("--ckpt", default="checkpoints/v1")
    ap.add_argument("--pop", default="checkpoints/population")
    ap.add_argument("--out", default="outputs/bandits")
    ap.add_argument("--n-states", type=int, default=1000)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--delta", type=float, default=0.05)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "table.npz").exists():
        print("building reward table ...")
        build_table(args, out)
    z = np.load(out / "table.npz")
    meta = json.loads((out / "population.json").read_text())
    names = np.array([m["name"] for m in meta])
    fam = np.array([m["family"] for m in meta])

    results = []
    for split in GAINS:
        R = 1.0 - z[f"steps_{split}"] / MAX_STEPS
        mu = R.mean(1)
        arm_sets = {"all 54": np.ones(len(names), bool),
                    "learned only (no scripted)": fam != "scripted",
                    "learned, competent": (fam != "scripted") & (mu > mu[fam != "scripted"].max() - 0.05)}
        for set_name, sel in arm_sets.items():
            Rs, ns, ms = R[sel], names[sel], mu[sel]
            order = np.argsort(-ms)
            for eps_steps in (2.0, 1.0, 0.5):
                eps = eps_steps / MAX_STEPS
                for paired in (False, True):
                    rng = np.random.default_rng(0)
                    runs = [successive_elimination(Rs, paired, eps, args.delta, rng) for _ in range(args.reps)]
                    pulls = np.array([r["pulls"] for r in runs])
                    ok = np.array([ms.max() - ms[r["arm"]] <= eps for r in runs])
                    unif = uniform_needed(Rs, eps, args.delta, paired, rng=np.random.default_rng(1))
                    rec = {"split": split, "arms": set_name, "K": int(sel.sum()), "eps_steps": eps_steps,
                           "design": "paired" if paired else "unpaired",
                           "median_pulls": int(np.median(pulls)), "p90_pulls": int(np.percentile(pulls, 90)),
                           "eps_correct": float(ok.mean()), "uniform_pulls": unif,
                           "capped": int(sum(r.get("hit_cap", False) for r in runs)),
                           "top3": [f"{ns[j]} {MAX_STEPS * (1 - ms[j]):.2f}" for j in order[:3]]}
                    results.append(rec)
                    print(f"{split:<6} {set_name:<27} K={rec['K']:2d} eps={eps_steps:3.1f} steps  "
                          f"{rec['design']:<8} median {rec['median_pulls']:7d}  p90 {rec['p90_pulls']:7d}  "
                          f"uniform {unif:7d}  eps-correct {rec['eps_correct']:.0%}"
                          + (f"  CAPPED {rec['capped']}" if rec["capped"] else ""))
            print(f"   top 3 ({split}, {set_name}): {rec['top3']}")
    (out / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
