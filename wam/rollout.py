"""Run a policy in the environment and record an episode."""

from __future__ import annotations

import numpy as np

from .env import EnvConfig, PushEnv, SimState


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


def replay_actions(init: np.ndarray, actions: np.ndarray, push_gain: float,
                   hold_after_success: bool = False, return_info: bool = False):
    """Open-loop: execute `actions` from init = [agent_xy, object_xy, goal_xy].
    Returns (len(actions) + 1, 4) agent+object positions, starting with the initial ones.

    hold_after_success: once the object reaches the goal the episode is over, so the
    remaining actions are NOT executed and the state is held (the same convention as
    the dataset's hold padding). `return_info` adds {"success_step": k or None}, where
    k counts executed actions (1-based)."""
    init = np.asarray(init, float)
    env = PushEnv(EnvConfig(push_gain=push_gain))
    env.set_state(SimState(init[:2].copy(), init[2:4].copy(), init[4:6].copy()))
    out, success_step = [init[:4].copy()], None
    for k, a in enumerate(actions, 1):
        if success_step is not None and hold_after_success:
            out.append(out[-1].copy())
            continue
        s, info = env.step(a)
        out.append(np.concatenate([s.agent, s.object]))
        if info.success and success_step is None:
            success_step = k
    out = np.array(out)
    return (out, {"success_step": success_step}) if return_info else out
