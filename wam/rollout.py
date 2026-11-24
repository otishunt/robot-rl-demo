"""Run a policy in the environment and record an episode."""

from __future__ import annotations

import numpy as np

from .env import PushEnv, SimState


def run_episode(env: PushEnv, policy, seed: int, init_state: SimState | None = None) -> dict:
    """Closed-loop rollout. Returns arrays aligned so that
    states[t] --actions[t]--> states[t+1]  (len(states) == len(actions) + 1)."""
    if init_state is not None:
        env.set_state(init_state)
        s = env.get_state()
    else:
        s = env.reset(seed)
    if hasattr(policy, "reset"):
        policy.reset(seed)
    init = s.copy()
    states, actions, executed, phases, contacts, clipped = [s], [], [], [], [], []
    success, truncated = env.is_success(s), False
    while not (success or truncated):
        a = policy.act(s)
        phases.append(getattr(policy, "phase", ""))
        s, info = env.step(a)
        states.append(s)
        actions.append(np.asarray(a, float))
        executed.append(info.executed_action)
        contacts.append(info.contact)
        clipped.append(info.clipped)
        success, truncated = info.success, info.truncated
    return {
        "seed": seed,
        "init_state": init.to_dict(),
        "agent": np.array([x.agent for x in states]),
        "object": np.array([x.object for x in states]),
        "goal": init.goal.copy(),
        "actions": np.array(actions).reshape(-1, 2),
        "executed": np.array(executed).reshape(-1, 2),
        "phase": np.array(phases),
        "contact": np.array(contacts, bool),
        "clipped": np.array(clipped, bool),
        "success": bool(success),
        "length": len(actions),
    }
