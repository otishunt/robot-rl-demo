"""Scripted demonstration policy: get behind the object, then push it to the goal.

Closed-loop: it looks at the current state each step and decides an action.
Phases (recorded so we can later split errors by task phase):
  * "approach": move to the point behind the object (opposite the goal),
    detouring around the object if it is in the way.
  * "push": move through the object toward the goal while staying aligned.
Optional Gaussian action noise adds diversity (and some failures) to the data.
"""

from __future__ import annotations

import numpy as np

from .env import EnvConfig, SimState


class ScriptedPusher:
    def __init__(self, cfg: EnvConfig, noise_std: float = 0.0, seed: int = 0):
        self.cfg = cfg
        self.noise_std = noise_std
        self.rng = np.random.default_rng(seed)
        self.phase = "approach"

    def reset(self, seed: int | None = None) -> None:
        self.phase = "approach"
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    def act(self, s: SimState) -> np.ndarray:
        c = self.cfg
        R = c.agent_radius + c.object_radius
        to_goal = s.goal - s.object
        u = to_goal / max(np.linalg.norm(to_goal), 1e-9)  # push direction
        perp = np.array([-u[1], u[0]])
        behind = s.object - u * (R + 0.02)  # staging point
        rel = s.agent - s.object
        along = rel @ u  # >0 means agent is on the goal side of the object
        lateral = rel @ perp
        misalign = np.linalg.norm(s.agent - (s.object - u * R))

        if self.phase == "push" and misalign > 0.05:
            self.phase = "approach"
        if self.phase == "approach" and np.linalg.norm(s.agent - behind) < 0.015:
            self.phase = "push"

        if self.phase == "approach":
            if along > -0.5 * R:
                # agent is beside/in front of the object: go around it on the near side
                side = 1.0 if lateral >= 0 else -1.0
                # waypoint sits at along = -R, safely past the -0.5R switch threshold
                # (at exactly -0.5R the agent parks there forever)
                target = s.object + side * perp * (R + 0.04) - u * R
            else:
                target = behind
        else:
            # aim slightly past the contact point so the agent keeps pushing,
            # with a correction that keeps it on the object-goal line
            target = s.object - u * R + u * 2 * c.max_step

        a = _toward(s.agent, target, c.max_step)
        if self.noise_std > 0:
            a = a + self.rng.normal(0, self.noise_std, 2)
        return np.clip(a, -c.max_step, c.max_step)


def _toward(p: np.ndarray, target: np.ndarray, max_step: float) -> np.ndarray:
    d = target - p
    dist = np.linalg.norm(d)
    if dist < 1e-12:
        return np.zeros(2)
    # scale so the larger component hits the box bound, but don't overshoot
    scale = min(max_step / np.max(np.abs(d)), 1.0)
    return d * scale
