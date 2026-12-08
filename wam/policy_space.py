"""Policy space: run many policies from the same start states and embed each as a point.

Every policy is wrapped in one interface, `chunk(obs, goal, idx) -> actions (n, k, 2)`
in arena units, where `idx` says which episodes the rows belong to (so stateful
policies such as the scripted pusher keep a separate phase per episode).

Fingerprint of a policy: its mean FIRST action on a fixed set of probe states,
flattened and divided by max_step -> a vector in R^(2 * n_probe). Mean, not a sample:
a stochastic policy is summarised by its first moment, which is a choice with a
known blind spot (two policies with the same mean action but different noise look
identical).
"""

from __future__ import annotations

import numpy as np
import torch

from .env import EnvConfig, PushEnv, SimState
from .scripted import ScriptedPusher

MAX_STEP = EnvConfig().max_step


# ---- adapters ----------------------------------------------------------------

class ModelPolicy:
    """BC (`kind='bc'`) or joint model (`kind='joint'`): deterministic action chunk."""

    def __init__(self, model, norm, kind: str):
        self.model, self.norm, self.kind = model, norm, kind

    def begin(self, n: int, seed: int = 0) -> None:
        pass

    @torch.no_grad()
    def chunk(self, obs, goal, idx=None):
        o = torch.as_tensor(self.norm.norm("obs", obs), dtype=torch.float32)
        g = torch.as_tensor(self.norm.norm("goal", goal), dtype=torch.float32)
        out = self.model(o, g)
        a = out[0] if self.kind == "joint" else out
        return self.norm.denorm("actions", a.numpy())

    def mean_first_action(self, obs, goal, phase=None):
        return self.chunk(obs, goal)[:, 0]


class FlowPolicy:
    """Flow WAM in joint mode; actions of one sampled (actions, future) pair."""

    def __init__(self, flow_agent):
        self.fa = flow_agent
        self.calls = 0
        self.seed = 0

    def begin(self, n: int, seed: int = 0) -> None:
        self.calls, self.seed = 0, seed

    def chunk(self, obs, goal, idx=None):
        self.calls += 1
        return self.fa.propose(obs, goal, seed=1_000_003 * self.seed + self.calls)[0]

    def mean_first_action(self, obs, goal, phase=None, k: int = 8):
        return np.mean([self.fa.propose(obs, goal, seed=900 + i)[0][:, 0] for i in range(k)], 0)


class ScriptedPolicy:
    """Scripted pusher; one instance per episode (it carries a phase). Chunk length 1."""

    def __init__(self, noise_std: float = 0.0):
        self.noise_std = noise_std
        self.cfg = EnvConfig()
        self.pushers: list[ScriptedPusher] = []

    def begin(self, n: int, seed: int = 0) -> None:
        self.pushers = [ScriptedPusher(self.cfg, self.noise_std, seed=10_000 * seed + i) for i in range(n)]

    def chunk(self, obs, goal, idx):
        return np.stack([self.pushers[i].act(SimState(o[:2].copy(), o[2:].copy(), g.copy()))
                         for o, g, i in zip(obs, goal, idx)])[:, None]

    def mean_first_action(self, obs, goal, phase):
        p = ScriptedPusher(self.cfg, 0.0)  # mean action = noise-free action (noise is zero-mean,
        out = []                           # ignoring clipping at the box bound)
        for o, g, ph in zip(obs, goal, phase):
            p.phase = str(ph)
            out.append(p.act(SimState(o[:2].copy(), o[2:].copy(), g.copy())))
        return np.array(out)


# ---- closed loop, all episodes in parallel ----------------------------------------

def closed_loop(policy, init_rows: np.ndarray, gain: float, E: int = 5, max_steps: int = 120,
                seed: int = 0) -> dict:
    """Plan, execute the first E actions of the chunk (or all of a shorter chunk), replan.
    init_rows: (n, 6) = [agent_xy, object_xy, goal_xy]. Returns per-episode success and steps."""
    n = len(init_rows)
    envs = []
    for row in init_rows:
        env = PushEnv(EnvConfig(push_gain=gain, max_steps=max_steps))
        env.set_state(SimState(row[:2].copy(), row[2:4].copy(), row[4:6].copy()))
        envs.append(env)
    policy.begin(n, seed)
    done, success, steps = np.zeros(n, bool), np.zeros(n, bool), np.full(n, max_steps)
    while not done.all():
        idx = np.flatnonzero(~done)
        st = [envs[i].get_state() for i in idx]
        obs = np.array([np.r_[s.agent, s.object] for s in st])
        goal = np.array([s.goal for s in st])
        acts = np.clip(policy.chunk(obs, goal, idx), -MAX_STEP, MAX_STEP)
        for j, i in enumerate(idx):
            for a in acts[j][:E]:
                s, info = envs[i].step(a)
                if info.terminated or info.truncated:
                    done[i], success[i], steps[i] = True, info.success, s.t
                    break
    return {"success": success, "steps": steps}


# ---- embedding helpers -------------------------------------------------------------

def fingerprint(policy, probe: dict) -> np.ndarray:
    a = policy.mean_first_action(probe["obs"], probe["goal"], probe["phase"])
    return (np.clip(a, -MAX_STEP, MAX_STEP) / MAX_STEP).ravel()


def sample_probe(w: dict, n: int, seed: int) -> dict:
    """n probe states from dataset windows: at most one per episode-step, spread over episodes."""
    rng = np.random.default_rng(seed)
    i = rng.choice(len(w["obs"]), n, replace=False)
    return {"obs": w["obs"][i], "goal": w["goal"][i], "phase": w["phase0"][i]}


def pca(X: np.ndarray, k: int = 2):
    Xc = X - X.mean(0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    return U[:, :k] * S[:k], S ** 2 / (S ** 2).sum()


def rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank)."""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x), dtype=float)
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(x, y) -> float:
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def knn_predict(D: np.ndarray, y: np.ndarray, train: np.ndarray, test: int, k: int = 3) -> float:
    """Mean of y over the k training points closest to `test` under distance matrix D."""
    cand = np.flatnonzero(train)
    nn = cand[np.argsort(D[test, cand])[:k]]
    return float(y[nn].mean())
