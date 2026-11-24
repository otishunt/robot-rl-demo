"""2D push-to-goal toy environment (pure NumPy, deterministic).

DYNAMICS_VERSION documents the exact transition rule below. Bump it whenever
the rule changes so saved datasets can be matched to the dynamics that made them.

World
-----
* Square arena [0, 1] x [0, 1] (arbitrary "arena units").
* Agent: disk of radius ``agent_radius``. Object: disk of radius ``object_radius``.
* Goal: a target disk of radius ``goal_radius`` centred at ``goal``.

State (fully observed, no velocities)
-------------------------------------
``agent`` (2,), ``object`` (2,), ``goal`` (2,), plus the integer step counter.
The contact rule is *quasi-static*: nothing keeps moving once the agent stops,
so positions are a complete state. There is no hidden RNG inside ``step``;
randomness is only used in ``reset`` (initial positions) and is fully captured
by the saved ``SimState``.

Action
------
A 2D displacement command for the agent, in arena units per step. Each
component is clipped to ``[-max_step, max_step]`` (box clipping). ``step``
reports whether clipping happened.

Contact rule (v1, "quasi-static push")
--------------------------------------
1. Proposed agent position ``p' = clip_to_walls(p + a)``.
2. If the agent disk overlaps the object disk (distance ``d < R``, with
   ``R = agent_radius + object_radius``), the object is displaced along the
   contact normal ``n = (o - p') / d`` by ``push_gain * (R - d)``.
   ``push_gain = 1`` means the object is light and simply moves out of the way;
   ``push_gain < 1`` makes it "heavy": it moves less, and the agent is stopped
   at the object's surface. This is the knob used for the dynamics shift.
3. The object is clipped to the walls. If any overlap remains (heavy object or
   object against a wall) the agent is placed back on the object surface along
   ``n`` and clipped to the walls.

This is a deliberately simplified contact model, not a physics simulator: no
friction, rotation, momentum or sliding along the contact tangent.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

DYNAMICS_VERSION = "push2d-v1"


@dataclass(frozen=True)
class EnvConfig:
    agent_radius: float = 0.05
    object_radius: float = 0.07
    goal_radius: float = 0.08
    max_step: float = 0.03  # per-component action bound, arena units / step
    push_gain: float = 1.0  # contact parameter; < 1 = heavier object
    max_steps: int = 120  # truncation horizon
    spawn_margin: float = 0.18  # object/goal spawn keeps this far from walls
    min_object_goal_dist: float = 0.25

    def to_dict(self) -> dict:
        d = asdict(self)
        d["dynamics_version"] = DYNAMICS_VERSION
        return d


@dataclass
class SimState:
    """Everything needed to restore an exact simulator condition."""

    agent: np.ndarray
    object: np.ndarray
    goal: np.ndarray
    t: int = 0
    seed: int | None = None  # seed that produced this state at reset (metadata)

    def copy(self) -> "SimState":
        return SimState(self.agent.copy(), self.object.copy(), self.goal.copy(), self.t, self.seed)

    def to_dict(self) -> dict:
        return {
            "agent": self.agent.tolist(),
            "object": self.object.tolist(),
            "goal": self.goal.tolist(),
            "t": self.t,
            "seed": self.seed,
        }

    @staticmethod
    def from_dict(d: dict) -> "SimState":
        return SimState(
            np.asarray(d["agent"], float),
            np.asarray(d["object"], float),
            np.asarray(d["goal"], float),
            int(d["t"]),
            d.get("seed"),
        )


@dataclass
class StepInfo:
    success: bool
    terminated: bool  # task finished (success)
    truncated: bool  # ran out of time
    clipped: bool  # action was clipped to bounds
    contact: bool  # agent touched the object this step
    executed_action: np.ndarray = field(default_factory=lambda: np.zeros(2))


class PushEnv:
    def __init__(self, config: EnvConfig | None = None):
        self.cfg = config or EnvConfig()
        self.state: SimState | None = None

    # ---- reset / restore -------------------------------------------------
    def reset(self, seed: int) -> SimState:
        """Sample a random initial condition. Same seed -> same state."""
        rng = np.random.default_rng(seed)
        c = self.cfg
        lo, hi = c.spawn_margin, 1.0 - c.spawn_margin
        while True:
            obj = rng.uniform(lo, hi, 2)
            goal = rng.uniform(lo, hi, 2)
            if np.linalg.norm(obj - goal) >= c.min_object_goal_dist:
                break
        a_lo, a_hi = c.agent_radius, 1.0 - c.agent_radius
        while True:
            agent = rng.uniform(a_lo, a_hi, 2)
            if np.linalg.norm(agent - obj) > c.agent_radius + c.object_radius + 0.05:
                break
        self.state = SimState(agent, obj, goal, 0, seed)
        return self.state.copy()

    def set_state(self, state: SimState) -> None:
        self.state = state.copy()

    def get_state(self) -> SimState:
        assert self.state is not None, "call reset() first"
        return self.state.copy()

    # ---- observation helpers --------------------------------------------
    @staticmethod
    def observation(state: SimState) -> np.ndarray:
        """Observation = [agent_x, agent_y, object_x, object_y] (goal is passed separately)."""
        return np.concatenate([state.agent, state.object])

    def is_success(self, state: SimState) -> bool:
        return bool(np.linalg.norm(state.object - state.goal) < self.cfg.goal_radius)

    # ---- dynamics ---------------------------------------------------------
    def clip_action(self, action) -> tuple[np.ndarray, bool]:
        a = np.asarray(action, float).reshape(2)
        clipped = np.clip(a, -self.cfg.max_step, self.cfg.max_step)
        return clipped, bool(np.any(clipped != a))

    def step(self, action) -> tuple[SimState, StepInfo]:
        assert self.state is not None, "call reset() first"
        c = self.cfg
        a, clipped = self.clip_action(action)
        s = self.state
        R = c.agent_radius + c.object_radius

        p = _clip_disk(s.agent + a, c.agent_radius)
        o = s.object.copy()
        contact = False
        d = np.linalg.norm(o - p)
        if d < R:
            contact = True
            n = (o - p) / d if d > 1e-12 else _safe_dir(a)
            o = _clip_disk(o + c.push_gain * (R - d) * n, c.object_radius)
            # resolve any remaining overlap by stopping the agent at the surface
            d2 = np.linalg.norm(o - p)
            if d2 < R - 1e-12:
                n2 = (o - p) / d2 if d2 > 1e-12 else n
                p = _clip_disk(o - R * n2, c.agent_radius)

        executed = p - s.agent
        self.state = SimState(p, o, s.goal.copy(), s.t + 1, s.seed)
        success = self.is_success(self.state)
        truncated = (not success) and self.state.t >= c.max_steps
        info = StepInfo(success, success, truncated, clipped, contact, executed)
        return self.state.copy(), info


def _clip_disk(pos: np.ndarray, radius: float) -> np.ndarray:
    return np.clip(pos, radius, 1.0 - radius)


def _safe_dir(a: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(a)
    return a / n if n > 1e-12 else np.array([1.0, 0.0])
