"""Dataset collection, episode-level splits, sliding windows and normalization.

Storage: one .npz per split holding *per-step* arrays concatenated over episodes,
plus per-episode arrays. Windows are cut **after** splitting, inside each episode,
so no window can straddle episodes or splits.

Windows (horizon H), for each episode and each start step t0 = 0 .. T-1:
  obs      (4,)     [agent_xy, object_xy] at t0
  goal     (2,)
  actions  (H, 2)   commanded actions a[t0 .. t0+H-1]
  future   (H, 4)   [agent_xy, object_xy] at t0+1 .. t0+H   (absolute positions)
  mask     (H,)     1 = real recorded step, 0 = padding after the episode ended

Episode-end handling ("hold padding"): an episode stops when the object reaches
the goal (or at truncation). Windows that run past the end are padded with
zero actions, and the padded future is the state repeated. Because contact is
quasi-static, a zero action really does leave the state unchanged, so padded
futures are the *true* simulator outcome of the padded actions (a test checks
this). The mask still marks them so losses can ignore fabricated actions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .env import EnvConfig, PushEnv
from .rollout import run_episode
from .scripted import ScriptedPusher

# ---- scenario families / shifts ------------------------------------------

HELD_OUT_GOAL_BOX = ((0.6, 1.0), (0.6, 1.0))  # goals with x > 0.6 and y > 0.6


def goal_in_held_out_region(goal) -> bool:
    (x0, x1), (y0, y1) = HELD_OUT_GOAL_BOX
    return bool(x0 < goal[0] <= x1 and y0 < goal[1] <= y1)


@dataclass(frozen=True)
class SplitSpec:
    name: str
    n_episodes: int
    push_gain: float
    goal_region: str  # "in" (ID region) or "held_out"
    shift: str
    shift_observable: bool | None  # None = no shift


DEFAULT_SPLITS = (
    SplitSpec("train", 600, 1.0, "in", "none", None),
    SplitSpec("val", 100, 1.0, "in", "none", None),
    SplitSpec("test_id", 100, 1.0, "in", "none", None),
    SplitSpec("test_heavy", 100, 0.5, "in", "push_gain 1.0 -> 0.5 (heavier object)", False),
    SplitSpec("test_heavy07", 100, 0.7, "in", "push_gain 1.0 -> 0.7 (somewhat heavier object)", False),
    SplitSpec("test_goal_region", 100, 1.0, "held_out", "goals in held-out box x>0.6, y>0.6", True),
)

ID_SEED_BASE = 0  # train / val / test_id / test_goal_region draw from here
HEAVY_SEED_BASE = 10_000_000  # disjoint seed range for the heavy split


def assign_seeds(splits=DEFAULT_SPLITS, shuffle_seed: int = 0) -> dict[str, list[int]]:
    """Choose initial-condition seeds per split. Every seed is used at most once."""
    probe = PushEnv(EnvConfig())
    n_in = sum(s.n_episodes for s in splits if s.goal_region == "in" and s.push_gain == 1.0)
    n_out = sum(s.n_episodes for s in splits if s.goal_region == "held_out")
    in_seeds, out_seeds = [], []
    s = ID_SEED_BASE
    while len(in_seeds) < n_in or len(out_seeds) < n_out:
        held = goal_in_held_out_region(probe.reset(s).goal)
        if held and len(out_seeds) < n_out:
            out_seeds.append(s)
        elif not held and len(in_seeds) < n_in:
            in_seeds.append(s)
        s += 1
    in_seeds = list(np.random.default_rng(shuffle_seed).permutation(in_seeds))
    heavy_seeds, s = [], HEAVY_SEED_BASE
    n_heavy = sum(x.n_episodes for x in splits if x.push_gain != 1.0)
    while len(heavy_seeds) < n_heavy:
        if not goal_in_held_out_region(probe.reset(s).goal):
            heavy_seeds.append(s)
        s += 1

    out, i_in, i_out, i_h = {}, 0, 0, 0
    for sp in splits:
        if sp.goal_region == "held_out":
            out[sp.name] = out_seeds[i_out:i_out + sp.n_episodes]
            i_out += sp.n_episodes
        elif sp.push_gain != 1.0:
            out[sp.name] = heavy_seeds[i_h:i_h + sp.n_episodes]
            i_h += sp.n_episodes
        else:
            out[sp.name] = in_seeds[i_in:i_in + sp.n_episodes]
            i_in += sp.n_episodes
    return {k: [int(x) for x in v] for k, v in out.items()}


# ---- collection ------------------------------------------------------------

def collect_split(spec: SplitSpec, seeds: list[int], noise_std: float) -> dict:
    cfg = EnvConfig(push_gain=spec.push_gain)
    env = PushEnv(cfg)
    policy = ScriptedPusher(cfg, noise_std=noise_std)
    eps = [run_episode(env, policy, seed=s) for s in seeds]

    cols = {k: [] for k in ("episode", "t", "obs", "action", "executed", "next_obs",
                            "contact", "clipped", "phase", "success", "terminated", "truncated")}
    for i, e in enumerate(eps):
        T = e["length"]
        obs = np.concatenate([e["agent"], e["object"]], axis=1)  # (T+1, 4)
        cols["episode"].append(np.full(T, i))
        cols["t"].append(np.arange(T))
        cols["obs"].append(obs[:-1])
        cols["next_obs"].append(obs[1:])
        cols["action"].append(e["actions"])
        cols["executed"].append(e["executed"])
        cols["contact"].append(e["contact"])
        cols["clipped"].append(e["clipped"])
        cols["phase"].append(e["phase"])
        last = np.zeros(T, bool)
        last[-1] = True
        cols["success"].append(last & e["success"])
        cols["terminated"].append(last & e["success"])
        cols["truncated"].append(last & (not e["success"]))
    steps = {k: np.concatenate(v) for k, v in cols.items()}
    return {
        **steps,
        "ep_seed": np.array(seeds),
        "ep_goal": np.array([e["goal"] for e in eps]),
        "ep_init": np.array([np.concatenate([e["agent"][0], e["object"][0], e["goal"]]) for e in eps]),
        "ep_length": np.array([e["length"] for e in eps]),
        "ep_success": np.array([e["success"] for e in eps]),
        "ep_offset": np.concatenate([[0], np.cumsum([e["length"] for e in eps])[:-1]]),
    }


def save_split(d: dict, path: Path) -> None:
    np.savez_compressed(path, **d)


def load_split(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ---- windows ---------------------------------------------------------------

def make_windows(d: dict, H: int) -> dict:
    """Cut hold-padded windows of horizon H from every episode of one split."""
    out = {k: [] for k in ("obs", "goal", "actions", "future", "mask", "episode", "t0", "phase0", "contact")}
    for i, (off, T) in enumerate(zip(d["ep_offset"], d["ep_length"])):
        obs = d["obs"][off:off + T]
        nxt = d["next_obs"][off:off + T]
        act = d["action"][off:off + T]
        con = d["contact"][off:off + T]
        # padded per-step arrays: actions zero, futures hold final state
        act_p = np.concatenate([act, np.zeros((H, 2))])
        nxt_p = np.concatenate([nxt, np.repeat(nxt[-1:], H, axis=0)])
        con_p = np.concatenate([con, np.zeros(H, bool)])
        m_p = np.concatenate([np.ones(T), np.zeros(H)])
        for t0 in range(T):
            out["obs"].append(obs[t0])
            out["goal"].append(d["ep_goal"][i])
            out["actions"].append(act_p[t0:t0 + H])
            out["future"].append(nxt_p[t0:t0 + H])
            out["mask"].append(m_p[t0:t0 + H])
            out["contact"].append(con_p[t0:t0 + H])
            out["episode"].append(i)
            out["t0"].append(t0)
            out["phase0"].append(d["phase"][off + t0])
    return {k: np.array(v) for k, v in out.items()}


# ---- normalization ---------------------------------------------------------

class Normalizer:
    """Per-feature z-scoring fit on TRAIN windows only.

    Futures are normalized as displacements from the current obs
    (future - obs), since raw positions are dominated by where the episode is,
    not by what happens next. Masked (padded) steps are excluded from action stats.
    """

    KEYS = ("obs", "goal", "actions", "delta")

    def __init__(self, stats: dict | None = None):
        self.stats = stats or {}

    @staticmethod
    def deltas(w: dict) -> np.ndarray:
        return w["future"] - w["obs"][:, None, :]

    def fit(self, w: dict) -> "Normalizer":
        m = w["mask"].astype(bool)
        feats = {"obs": w["obs"], "goal": w["goal"], "actions": w["actions"][m],
                 "delta": self.deltas(w).reshape(-1, 4)}
        self.stats = {k: {"mean": v.mean(0).tolist(), "std": np.maximum(v.std(0), 1e-6).tolist()}
                      for k, v in feats.items()}
        return self

    def norm(self, key: str, x: np.ndarray) -> np.ndarray:
        s = self.stats[key]
        return (x - np.array(s["mean"])) / np.array(s["std"])

    def denorm(self, key: str, x: np.ndarray) -> np.ndarray:
        s = self.stats[key]
        return x * np.array(s["std"]) + np.array(s["mean"])

    def to_json(self) -> str:
        return json.dumps(self.stats, indent=2)

    @staticmethod
    def from_json(text: str) -> "Normalizer":
        return Normalizer(json.loads(text))


# ---- convenience loader ----------------------------------------------------

def load_windows(data_dir: str | Path, split: str, H: int | None = None) -> dict:
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text())
    H = H or manifest["horizon"]
    return make_windows(load_split(data_dir / f"{split}.npz"), H)
