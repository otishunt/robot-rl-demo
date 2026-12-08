"""Milestone 6 pilot: build a policy population, measure it, embed it, test predictions.

    python scripts/policy_space.py                  # train population + evaluate (~few min CPU)
    python scripts/policy_space.py --analyze-only   # reuse outputs/policy_space/population.npz

Outputs in outputs/policy_space/: population.npz (scores, fingerprints, metadata),
results.json (prediction table), pca.png, distance_vs_gap.png.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from wam.data import Normalizer, load_split, load_windows  # noqa: E402
from wam.flow import FlowAgent, load_flow  # noqa: E402
from wam.models import TrainConfig, load, to_tensors, train  # noqa: E402
from wam.policy_space import (FlowPolicy, ModelPolicy, ScriptedPolicy, closed_loop, fingerprint,  # noqa: E402
                              knn_predict, pca, sample_probe, spearman)

SPLITS = {"test_id": 1.0, "test_heavy07": 0.7, "test_heavy": 0.5, "test_goal_region": 1.0}
FRACS = (0.03, 0.1, 0.3, 1.0)
EPOCHS = (2, 8, 30)
SEEDS = (0, 1)


def subset_episodes(w: dict, frac: float, seed: int) -> dict:
    eps = np.unique(w["episode"])
    keep = np.random.default_rng(seed).choice(eps, max(1, int(round(frac * len(eps)))), replace=False)
    m = np.isin(w["episode"], keep)
    return {k: v[m] for k, v in w.items()}


def init_rows(data_dir: Path, split: str) -> np.ndarray:
    return load_split(data_dir / f"{split}.npz")["ep_init"]


def build_population(data_dir: Path, ckpt_dir: Path, pop_dir: Path, log=print):
    norm = Normalizer.from_json((data_dir / "normalizer.json").read_text())
    w_tr, w_va = load_windows(data_dir, "train"), load_windows(data_dir, "val")
    va = to_tensors(w_va, norm)
    pols, meta = [], []
    for kind, frac, ep, seed in itertools.product(("bc", "joint"), FRACS, EPOCHS, SEEDS):
        name = f"{kind}_f{frac}_e{ep}_s{seed}"
        path = pop_dir / f"{name}.pt"
        cfg = TrainConfig(kind=kind, epochs=ep, seed=seed)
        if path.exists():
            ck = torch.load(path, weights_only=False)
            model, _ = load(path)
            val = ck["extra"]["val_action_loss"]
        else:
            tr = to_tensors(subset_episodes(w_tr, frac, seed), norm)
            model, hist = train(cfg, tr, va, log=lambda *_: None)
            val = min(h["val"]["action"] for h in hist)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "config": cfg.__dict__,
                        "extra": {"val_action_loss": val}}, path)
        pols.append(ModelPolicy(model, norm, kind))
        meta.append({"name": name, "family": kind, "config": f"{kind}_f{frac}_e{ep}", "frac": frac,
                     "epochs": ep, "seed": seed, "val_action_loss": val})
        log(f"  {name}: val action loss {val:.4f}")
    for nz in (0.0, 0.01, 0.02):
        pols.append(ScriptedPolicy(nz))
        meta.append({"name": f"scripted_n{nz}", "family": "scripted", "config": f"scripted_n{nz}",
                     "noise": nz, "val_action_loss": None})
    for kind in ("bc", "joint"):
        pols.append(ModelPolicy(load(ckpt_dir / f"{kind}.pt")[0], norm, kind))
        meta.append({"name": f"{kind}_v1", "family": kind, "config": f"{kind}_v1", "val_action_loss": None})
    pols.append(FlowPolicy(FlowAgent(load_flow(ckpt_dir / "flow.pt"), norm)))
    meta.append({"name": "flow_v1", "family": "flow", "config": "flow_v1", "val_action_loss": None})
    return pols, meta


def measure(pols, meta, data_dir: Path, log=print) -> dict:
    rows = {s: init_rows(data_dir, s) for s in SPLITS}
    probes = {"id": sample_probe(load_windows(data_dir, "test_id"), 256, seed=0),
              "heavy": sample_probe(load_windows(data_dir, "test_heavy"), 256, seed=1)}
    out = {f"steps_{s}": [] for s in SPLITS} | {f"succ_{s}": [] for s in SPLITS} | {"fp_id": [], "fp_heavy": []}
    for p, m in zip(pols, meta):
        t0 = time.time()
        for s, gain in SPLITS.items():
            r = closed_loop(p, rows[s], gain, seed=7)
            out[f"steps_{s}"].append(r["steps"])
            out[f"succ_{s}"].append(r["success"])
        out["fp_id"].append(fingerprint(p, probes["id"]))
        out["fp_heavy"].append(fingerprint(p, probes["heavy"]))
        log(f"  {m['name']:<22} " + "  ".join(f"{s}: {np.mean(out[f'steps_{s}'][-1]):5.1f} steps "
                                              f"{np.mean(out[f'succ_{s}'][-1]):.0%}" for s in SPLITS)
            + f"  ({time.time() - t0:.1f}s)")
    return {k: np.array(v) for k, v in out.items()}


# ---- analysis ----------------------------------------------------------------------

def dist(X):
    return np.sqrt(((X[:, None] - X[None]) ** 2).mean(-1))  # RMS action gap, in units of max_step


def analyze(z: dict, meta: list[dict], out_dir: Path) -> dict:
    cfg = np.array([m["config"] for m in meta])
    fam = np.array([m["family"] for m in meta])
    names = [m["name"] for m in meta]
    scripted_i = names.index("scripted_n0.0")
    D = {"id": dist(z["fp_id"]), "heavy": dist(z["fp_heavy"])}
    val = np.array([np.nan if m["val_action_loss"] is None else m["val_action_loss"] for m in meta])
    res = {}
    for s in SPLITS:
        y = z[f"steps_{s}"].mean(1)
        preds = {k: np.full(len(y), np.nan) for k in
                 ("population mean", "val loss (1-NN in log loss)", "distance to scripted (1-NN)",
                  "kNN, ID fingerprint", "kNN, heavy fingerprint")}
        for i in range(len(y)):
            tr = cfg != cfg[i]  # leave the whole configuration out (all its seeds)
            preds["population mean"][i] = y[tr].mean()
            if not np.isnan(val[i]):
                ok = tr & ~np.isnan(val)
                Dv = np.abs(np.log(val)[:, None] - np.log(val)[None])
                preds["val loss (1-NN in log loss)"][i] = knn_predict(np.nan_to_num(Dv, nan=1e9), y, ok, i, k=1)
            ds = D["id"][scripted_i]
            Dd = np.abs(ds[:, None] - ds[None])
            preds["distance to scripted (1-NN)"][i] = knn_predict(Dd, y, tr, i, k=1)
            preds["kNN, ID fingerprint"][i] = knn_predict(D["id"], y, tr, i)
            preds["kNN, heavy fingerprint"][i] = knn_predict(D["heavy"], y, tr, i)
        res[s] = {"score_range": [float(y.min()), float(y.max())], "score_sd": float(y.std())}
        learned = fam != "scripted"  # val loss exists only for grid policies; compare all on the same set
        on = ~np.isnan(preds["val loss (1-NN in log loss)"])
        for k, p in preds.items():
            res[s][k] = {"rmse_grid": float(np.sqrt(np.mean((p[on] - y[on]) ** 2))),
                         "spearman_grid": spearman(p[on], y[on]),
                         "rmse_all": None if np.isnan(p).any() else float(np.sqrt(np.mean((p - y) ** 2)))}
        res[s]["n_grid"], res[s]["n_learned"] = int(on.sum()), int(learned.sum())
    plot(z, meta, D, out_dir)
    return res


FAM_MARK = {"bc": "o", "joint": "s", "scripted": "*", "flow": "D"}


def plot(z, meta, D, out_dir: Path):
    fam = np.array([m["family"] for m in meta])
    P, ev = pca(z["fp_id"])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    for ax, s in zip(axs, ("test_id", "test_heavy")):
        y = z[f"steps_{s}"].mean(1)
        for f, mk in FAM_MARK.items():
            m = fam == f
            sc = ax.scatter(P[m, 0], P[m, 1], c=y[m], marker=mk, s=110 if f == "scripted" else 45,
                            cmap="viridis_r", vmin=y.min(), vmax=y.max(), edgecolor="k", lw=0.4, label=f)
        fig.colorbar(sc, ax=ax, label=f"mean steps to goal, {s} (lower = better)")
        ax.set(title=f"ID-probe fingerprints, coloured by {s} score",
               xlabel=f"PC1 ({ev[0]:.0%} of variance)", ylabel=f"PC2 ({ev[1]:.0%})")
        ax.legend(loc="best", fontsize=8)
    fig.savefig(out_dir / "pca.png", dpi=130)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True, sharey=False)
    iu = np.triu_indices(len(fam), 1)
    for ax, s in zip(axs, ("test_id", "test_heavy")):
        y = z[f"steps_{s}"].mean(1)
        gap = np.abs(y[:, None] - y[None])[iu]
        for key, col in (("id", "#2a6fb0"), ("heavy", "#c0502a")):
            ax.scatter(D[key][iu], gap, s=6, alpha=0.35, color=col, label=f"{key}-probe distance")
        ax.set(title=f"pairs of policies: fingerprint distance vs |score gap|, {s}",
               xlabel="RMS first-action gap (units of max_step)", ylabel="|difference in mean steps|")
        ax.legend(fontsize=8)
    fig.savefig(out_dir / "distance_vs_gap.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/push_v1")
    ap.add_argument("--ckpt", default="checkpoints/v1")
    ap.add_argument("--pop", default="checkpoints/population")
    ap.add_argument("--out", default="outputs/policy_space")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    data_dir, out_dir = Path(args.data), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.analyze_only:
        z = dict(np.load(out_dir / "population.npz"))
        meta = json.loads((out_dir / "population.json").read_text())
    else:
        print("training / loading population ...")
        pols, meta = build_population(data_dir, Path(args.ckpt), Path(args.pop))
        print("closed loop + fingerprints ...")
        z = measure(pols, meta, data_dir)
        np.savez_compressed(out_dir / "population.npz", **z)
        (out_dir / "population.json").write_text(json.dumps(meta, indent=2))
    res = analyze(z, meta, out_dir)
    (out_dir / "results.json").write_text(json.dumps(res, indent=2))
    for s, r in res.items():
        print(f"\n{s}: scores {r['score_range'][0]:.1f}-{r['score_range'][1]:.1f} steps, sd {r['score_sd']:.1f}"
              f"  (grid policies n={r['n_grid']})")
        for k, v in r.items():
            if isinstance(v, dict):
                print(f"  {k:<32} RMSE {v['rmse_grid']:6.2f}   Spearman {v['spearman_grid']:+.2f}")


if __name__ == "__main__":
    main()
