"""Deterministic baselines and the toy joint world-action model (PyTorch, CPU).

Three models, all small MLPs on normalized inputs:

  BCPolicy   (obs, goal)          -> action chunk               "what to do"
  Dynamics   (obs, action chunk)  -> future deltas              "what will happen if I do this"
  JointWAM   (obs, goal)          -> action chunk + future      "what to do AND what will happen"
             shared trunk, two heads, loss = action_loss + lam * state_loss

Futures are predicted as displacements from the current observation
(future - obs), normalized with train-only statistics, and converted back to
absolute arena positions for every metric. A shared trunk does NOT force the
two heads of JointWAM to be consistent with each other: the imagined future is
only trained to match the *demonstrated* future, not the future of the
actions the model itself proposes.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import Normalizer


def mlp(d_in: int, d_out: int, width: int = 256, depth: int = 3) -> nn.Sequential:
    layers, d = [], d_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.SiLU()]
        d = width
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


class BCPolicy(nn.Module):
    def __init__(self, H: int, width=256, depth=3):
        super().__init__()
        self.H = H
        self.net = mlp(6, 2 * H, width, depth)

    def forward(self, obs, goal):
        return self.net(torch.cat([obs, goal], -1)).view(-1, self.H, 2)


class Dynamics(nn.Module):
    def __init__(self, H: int, width=256, depth=3):
        super().__init__()
        self.H = H
        self.net = mlp(4 + 2 * H, 4 * H, width, depth)

    def forward(self, obs, actions):
        return self.net(torch.cat([obs, actions.flatten(1)], -1)).view(-1, self.H, 4)


class JointWAM(nn.Module):
    def __init__(self, H: int, width=256, depth=3):
        super().__init__()
        self.H = H
        self.trunk = mlp(6, width, width, depth - 1)
        self.act_head = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * H))
        self.state_head = nn.Sequential(nn.SiLU(), nn.Linear(width, 4 * H))

    def forward(self, obs, goal):
        z = self.trunk(torch.cat([obs, goal], -1))
        return self.act_head(z).view(-1, self.H, 2), self.state_head(z).view(-1, self.H, 4)


# ---- data -> tensors ---------------------------------------------------------

def to_tensors(w: dict, norm: Normalizer) -> dict:
    f = lambda x: torch.as_tensor(x, dtype=torch.float32)  # noqa: E731
    return {
        "obs": f(norm.norm("obs", w["obs"])),
        "goal": f(norm.norm("goal", w["goal"])),
        "act": f(norm.norm("actions", w["actions"])),
        "delta": f(norm.norm("delta", Normalizer.deltas(w))),
        "mask": f(w["mask"]),
    }


def masked_mse(pred, target, mask):
    """Mean squared error over real (mask=1) steps only. pred/target (B,H,D), mask (B,H)."""
    se = ((pred - target) ** 2).mean(-1)
    return (se * mask).sum() / mask.sum().clamp(min=1)


def losses(kind: str, model, b: dict, lam: float = 1.0) -> dict:
    if kind == "bc":
        la = masked_mse(model(b["obs"], b["goal"]), b["act"], b["mask"])
        return {"loss": la, "action": la}
    if kind == "dyn":
        ls = ((model(b["obs"], b["act"]) - b["delta"]) ** 2).mean()
        return {"loss": ls, "state": ls}
    if kind == "joint":
        pa, ps = model(b["obs"], b["goal"])
        la = masked_mse(pa, b["act"], b["mask"])
        ls = ((ps - b["delta"]) ** 2).mean()
        return {"loss": la + lam * ls, "action": la, "state": ls}
    raise ValueError(kind)


@dataclass
class TrainConfig:
    kind: str
    H: int = 10
    width: int = 256
    depth: int = 3
    lr: float = 1e-3
    epochs: int = 40
    batch: int = 256
    lam: float = 1.0  # joint only: weight on state loss
    seed: int = 0


def build(cfg: TrainConfig) -> nn.Module:
    return {"bc": BCPolicy, "dyn": Dynamics, "joint": JointWAM}[cfg.kind](cfg.H, cfg.width, cfg.depth)


def train(cfg: TrainConfig, tr: dict, va: dict, log=print) -> tuple[nn.Module, list[dict]]:
    """Adam + cosine decay; keeps the weights with the best validation loss."""
    torch.manual_seed(cfg.seed)
    model = build(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs)
    n = len(tr["obs"])
    gen = torch.Generator().manual_seed(cfg.seed)
    best, best_state, hist = float("inf"), None, []
    for ep in range(cfg.epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, cfg.batch):
            idx = perm[i:i + cfg.batch]
            loss = losses(cfg.kind, model, {k: v[idx] for k, v in tr.items()}, cfg.lam)["loss"]
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = {k: float(v) for k, v in losses(cfg.kind, model, va, cfg.lam).items()}
            tl = {k: float(v) for k, v in losses(cfg.kind, model, tr, cfg.lam).items()}
        hist.append({"epoch": ep, "train": tl, "val": vl})
        if vl["loss"] < best:
            best, best_state = vl["loss"], copy.deepcopy(model.state_dict())
        if ep % 10 == 0 or ep == cfg.epochs - 1:
            log(f"  [{cfg.kind}] epoch {ep:3d} train {tl['loss']:.4f} val {vl['loss']:.4f}")
    model.load_state_dict(best_state)
    model.eval()
    return model, hist


def save(model: nn.Module, cfg: TrainConfig, path: Path, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": asdict(cfg), "extra": extra or {}}, path)


def load(path: Path) -> tuple[nn.Module, TrainConfig]:
    ck = torch.load(path, weights_only=False)
    cfg = TrainConfig(**ck["config"])
    model = build(cfg)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, cfg


# ---- physical-units interface used by evaluation -------------------------------

class Agent:
    """Wraps trained models + normalizer; all inputs/outputs in arena units."""

    def __init__(self, norm: Normalizer, bc=None, dyn=None, joint=None):
        self.norm, self.bc, self.dyn, self.joint = norm, bc, dyn, joint

    def _t(self, key, x):
        return torch.as_tensor(self.norm.norm(key, np.atleast_2d(x)), dtype=torch.float32)

    @torch.no_grad()
    def bc_actions(self, obs, goal) -> np.ndarray:
        a = self.bc(self._t("obs", obs), self._t("goal", goal)).numpy()
        return self.norm.denorm("actions", a)

    @torch.no_grad()
    def joint_propose(self, obs, goal) -> tuple[np.ndarray, np.ndarray]:
        """Returns a PAIRED (actions (B,H,2), imagined future (B,H,4)) from one forward pass."""
        a, d = self.joint(self._t("obs", obs), self._t("goal", goal))
        acts = self.norm.denorm("actions", a.numpy())
        fut = self.norm.denorm("delta", d.numpy()) + np.atleast_2d(obs)[:, None, :]
        return acts, fut

    @torch.no_grad()
    def dyn_predict(self, obs, actions) -> np.ndarray:
        """Future (B,H,4) predicted by the dynamics model for GIVEN actions (B,H,2)."""
        an = torch.as_tensor(self.norm.norm("actions", np.asarray(actions).reshape(-1, *np.shape(actions)[-2:])),
                             dtype=torch.float32)
        d = self.dyn(self._t("obs", obs), an).numpy()
        return self.norm.denorm("delta", d) + np.atleast_2d(obs)[:, None, :]


def load_agent(ckpt_dir: Path, data_dir: Path) -> Agent:
    norm = Normalizer.from_json((Path(data_dir) / "normalizer.json").read_text())
    parts = {k: load(Path(ckpt_dir) / f"{k}.pt")[0] for k in ("bc", "dyn", "joint")
             if (Path(ckpt_dir) / f"{k}.pt").exists()}
    return Agent(norm, **parts)


def write_json(obj, path: Path) -> None:
    Path(path).write_text(json.dumps(obj, indent=2))
