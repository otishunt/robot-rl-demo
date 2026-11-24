"""Flow-matching world-action model with separate noise clocks (UWM-style toy).

Packed sample (normalized): y = [actions (H*2) | future deltas (H*4)].
Linear path from noise y0 ~ N(0, I) to data y1:   y_t = (1 - t) * y0 + t * y1
Target velocity:                                    v = y1 - y0
Flow time t is a *generation* coordinate (0 = pure noise, 1 = clean data); it has
nothing to do with the physical action horizon (steps 1..H inside the chunk).

Following Unified World Models (Zhu et al., RSS 2025), actions and future get
their OWN flow times t_a and t_s. Training draws them independently, sometimes
pinned to 1 (that part is given as a clean condition) or 0 (that part is pure
noise, i.e. ignored). At sampling time the choice of clocks selects the mode:

  joint      t_a, t_s : 0 -> 1 together      generate (actions, future) as a pair
  dynamics   t_a = 1 (given), t_s : 0 -> 1    future for a FIXED action chunk
  inverse    t_s = 1 (given), t_a : 0 -> 1    actions that produce a given future
  policy     t_a : 0 -> 1, t_s = 0           actions with the future marginalized

Integration: explicit Euler, `n_steps` uniform steps. The loss on a part whose
clock is pinned to 1 is dropped (it is an input, not a prediction).
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import Normalizer
from .models import mlp


@dataclass
class FlowConfig:
    H: int = 10
    width: int = 512
    depth: int = 4
    lr: float = 1e-3
    epochs: int = 150
    batch: int = 512
    p_clean: float = 0.15  # prob. a part's clock is pinned to 1 (given)
    p_noise: float = 0.10  # prob. a part's clock is pinned to 0 (ignored)
    n_steps: int = 20  # Euler steps at sampling time
    seed: int = 0


def time_features(t: torch.Tensor, n_freq: int = 4) -> torch.Tensor:
    k = torch.arange(1, n_freq + 1, dtype=t.dtype)
    ang = 2 * math.pi * t[:, None] * k
    return torch.cat([t[:, None], torch.sin(ang), torch.cos(ang)], -1)


class FlowWAM(nn.Module):
    def __init__(self, cfg: FlowConfig):
        super().__init__()
        self.cfg = cfg
        self.da, self.ds = 2 * cfg.H, 4 * cfg.H
        self.net = mlp(self.da + self.ds + 2 * 9 + 6, self.da + self.ds, cfg.width, cfg.depth)

    def forward(self, y_t, t_a, t_s, obs, goal):
        return self.net(torch.cat([y_t, time_features(t_a), time_features(t_s), obs, goal], -1))


def _draw_clock(n, cfg, gen):
    t = torch.rand(n, generator=gen)
    u = torch.rand(n, generator=gen)
    t = torch.where(u < cfg.p_clean, torch.ones_like(t), t)
    t = torch.where((u >= cfg.p_clean) & (u < cfg.p_clean + cfg.p_noise), torch.zeros_like(t), t)
    return t


def flow_loss(model: FlowWAM, b: dict, gen: torch.Generator) -> dict:
    cfg = model.cfg
    n = len(b["obs"])
    y1 = torch.cat([b["act"].flatten(1), b["delta"].flatten(1)], -1)
    y0 = torch.randn(y1.shape, generator=gen)
    t_a, t_s = _draw_clock(n, cfg, gen), _draw_clock(n, cfg, gen)
    da = model.da
    t_full = torch.cat([t_a[:, None].expand(n, da), t_s[:, None].expand(n, model.ds)], -1)
    y_t = (1 - t_full) * y0 + t_full * y1
    v = model(y_t, t_a, t_s, b["obs"], b["goal"])
    se = (v - (y1 - y0)) ** 2
    # actions: ignore padded steps and parts given as clean conditions
    w_a = b["mask"].repeat_interleave(2, 1) * (t_a < 1).float()[:, None]
    w_s = (t_s < 1).float()[:, None].expand(n, model.ds)
    la = (se[:, :da] * w_a).sum() / w_a.sum().clamp(min=1)
    ls = (se[:, da:] * w_s).sum() / w_s.sum().clamp(min=1)
    return {"loss": la + ls, "action": la, "state": ls}


def train_flow(cfg: FlowConfig, tr: dict, va: dict, log=print):
    torch.manual_seed(cfg.seed)
    model = FlowWAM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs)
    gen = torch.Generator().manual_seed(cfg.seed)
    n = len(tr["obs"])
    best, best_state, hist = float("inf"), None, []
    for ep in range(cfg.epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, cfg.batch):
            idx = perm[i:i + cfg.batch]
            loss = flow_loss(model, {k: v[idx] for k, v in tr.items()}, gen)["loss"]
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():  # fixed noise for a comparable validation loss
            vl = {k: float(v) for k, v in flow_loss(model, va, torch.Generator().manual_seed(123)).items()}
        hist.append({"epoch": ep, "val": vl})
        if vl["loss"] < best:
            best, best_state = vl["loss"], copy.deepcopy(model.state_dict())
        if ep % 25 == 0 or ep == cfg.epochs - 1:
            log(f"  [flow] epoch {ep:3d} val {vl['loss']:.4f} (action {vl['action']:.4f}, state {vl['state']:.4f})")
    model.load_state_dict(best_state)
    model.eval()
    return model, hist


def save_flow(model: FlowWAM, path: Path, extra=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": asdict(model.cfg), "extra": extra or {}}, path)


def load_flow(path: Path) -> FlowWAM:
    ck = torch.load(path, weights_only=False)
    model = FlowWAM(FlowConfig(**ck["config"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model


# ---- sampling ----------------------------------------------------------------------

@torch.no_grad()
def sample(model: FlowWAM, obs_n, goal_n, mode: str = "joint", given_act=None, given_delta=None,
           seed: int = 0, n_steps: int | None = None) -> torch.Tensor:
    """Euler integration t: 0 -> 1 of the parts being generated. Returns packed y (B, da+ds)."""
    n_steps = n_steps or model.cfg.n_steps
    B, da, ds = len(obs_n), model.da, model.ds
    gen = torch.Generator().manual_seed(seed)
    y = torch.randn(B, da + ds, generator=gen)
    gen_a = mode in ("joint", "inverse", "policy")
    gen_s = mode in ("joint", "dynamics")
    if mode == "dynamics":
        y[:, :da] = given_act.flatten(1)
    if mode == "inverse":
        y[:, da:] = given_delta.flatten(1)
    one, zero = torch.ones(B), torch.zeros(B)
    for i in range(n_steps):
        t = i / n_steps
        t_a = torch.full((B,), t) if gen_a else one
        t_s = torch.full((B,), t) if gen_s else (one if mode == "inverse" else zero)
        v = model(y, t_a, t_s, obs_n, goal_n)
        if gen_a:
            y[:, :da] += v[:, :da] / n_steps
        if gen_s:
            y[:, da:] += v[:, da:] / n_steps
    return y


class FlowAgent:
    """Physical-units interface (arena units in and out)."""

    def __init__(self, model: FlowWAM, norm: Normalizer):
        self.m, self.norm, self.H = model, norm, model.cfg.H

    def _t(self, key, x):
        return torch.as_tensor(self.norm.norm(key, np.atleast_2d(x)), dtype=torch.float32)

    def _unpack(self, y, obs):
        da = self.m.da
        acts = self.norm.denorm("actions", y[:, :da].view(-1, self.H, 2).numpy())
        fut = self.norm.denorm("delta", y[:, da:].view(-1, self.H, 4).numpy()) + np.atleast_2d(obs)[:, None, :]
        return acts, fut

    def propose(self, obs, goal, seed=0, n_steps=None):
        """Joint mode: a PAIRED (actions (B,H,2), imagined future (B,H,4)) from ONE sample."""
        y = sample(self.m, self._t("obs", obs), self._t("goal", goal), "joint", seed=seed, n_steps=n_steps)
        return self._unpack(y, obs)

    def dynamics(self, obs, goal, actions, seed=0, n_samples=1, n_steps=None):
        """Dynamics mode: future for the GIVEN actions. Returns (n_samples, B, H, 4)."""
        obs2, goal2 = np.atleast_2d(obs), np.atleast_2d(goal)
        B = len(obs2)
        a = np.asarray(actions).reshape(B, self.H, 2)
        # all samples in one batch: inputs tiled K times, each row gets its own noise
        rep = lambda x: np.tile(x, (n_samples,) + (1,) * (x.ndim - 1))  # noqa: E731
        y = sample(self.m, self._t("obs", rep(obs2)), self._t("goal", rep(goal2)), "dynamics",
                   given_act=torch.as_tensor(self.norm.norm("actions", rep(a)), dtype=torch.float32),
                   seed=seed, n_steps=n_steps)
        fut = self._unpack(y, rep(obs2))[1]
        return fut.reshape(n_samples, B, self.H, 4)

    def inverse(self, obs, goal, future, seed=0, n_steps=None):
        """Inverse-dynamics mode: actions that produce the given future (B,H,4)."""
        obs2 = np.atleast_2d(obs)
        d = self.norm.norm("delta", np.asarray(future) - obs2[:, None, :])
        y = sample(self.m, self._t("obs", obs2), self._t("goal", goal), "inverse",
                   given_delta=torch.as_tensor(d, dtype=torch.float32), seed=seed, n_steps=n_steps)
        return self._unpack(y, obs2)[0]

    def policy(self, obs, goal, seed=0, n_steps=None):
        y = sample(self.m, self._t("obs", obs), self._t("goal", goal), "policy", seed=seed, n_steps=n_steps)
        return self._unpack(y, obs)[0]
