import numpy as np
import pytest

from wam.env import EnvConfig, PushEnv, SimState
from wam.rollout import run_episode
from wam.scripted import ScriptedPusher


def _state(agent, obj, goal=(0.8, 0.8)):
    return SimState(np.array(agent, float), np.array(obj, float), np.array(goal, float))


def test_reset_same_seed_same_state():
    a, b = PushEnv().reset(7), PushEnv().reset(7)
    assert a.to_dict() == b.to_dict()
    assert PushEnv().reset(8).to_dict() != a.to_dict()


def test_replay_same_actions_same_rollout():
    env = PushEnv()
    ep = run_episode(env, ScriptedPusher(env.cfg, noise_std=0.01), seed=3)
    env.set_state(SimState.from_dict(ep["init_state"]))
    objs = [env.get_state().object]
    for a in ep["actions"]:
        objs.append(env.step(a)[0].object)
    np.testing.assert_array_equal(np.array(objs), ep["object"])


def test_state_is_complete_mid_episode_restore():
    """Restoring a mid-episode state from its dict gives the same continuation."""
    env = PushEnv()
    env.reset(11)
    rng = np.random.default_rng(0)
    for a in rng.uniform(-0.03, 0.03, (10, 2)):
        env.step(a)
    snap = env.get_state().to_dict()
    acts = rng.uniform(-0.03, 0.03, (20, 2))
    traj1 = [env.step(a)[0].to_dict() for a in acts]
    env2 = PushEnv()
    env2.set_state(SimState.from_dict(snap))
    traj2 = [env2.step(a)[0].to_dict() for a in acts]
    assert traj1 == traj2


def test_action_clipping():
    env = PushEnv()
    env.set_state(_state((0.5, 0.5), (0.2, 0.2)))
    s, info = env.step([1.0, -1.0])
    assert info.clipped
    np.testing.assert_allclose(s.agent, [0.53, 0.47])
    _, info = env.step([0.01, 0.0])
    assert not info.clipped


def test_walls_keep_bodies_inside():
    cfg = EnvConfig()
    env = PushEnv(cfg)
    env.set_state(_state((cfg.agent_radius, 0.5), (0.5, 0.5)))
    s, _ = env.step([-0.03, 0.0])
    assert s.agent[0] == pytest.approx(cfg.agent_radius)


def test_contact_pushes_object_along_normal_and_removes_overlap():
    cfg = EnvConfig()
    R = cfg.agent_radius + cfg.object_radius
    env = PushEnv(cfg)
    env.set_state(_state((0.3, 0.5), (0.3 + R + 0.01, 0.5)))  # 0.01 gap
    s, info = env.step([0.03, 0.0])
    assert info.contact
    assert s.object[0] == pytest.approx(0.3 + 0.03 + R)  # pushed by penetration (0.02)
    assert s.object[1] == pytest.approx(0.5)
    assert np.linalg.norm(s.object - s.agent) >= R - 1e-9


def test_no_contact_no_object_motion():
    env = PushEnv()
    env.set_state(_state((0.2, 0.2), (0.7, 0.7)))
    s, info = env.step([0.03, 0.03])
    assert not info.contact
    np.testing.assert_array_equal(s.object, [0.7, 0.7])


def test_heavy_object_moves_less_and_stops_agent():
    R = EnvConfig().agent_radius + EnvConfig().object_radius
    start = _state((0.3, 0.5), (0.3 + R, 0.5))  # touching
    light, heavy = PushEnv(EnvConfig(push_gain=1.0)), PushEnv(EnvConfig(push_gain=0.5))
    light.set_state(start)
    heavy.set_state(start)
    sl, _ = light.step([0.03, 0])
    sh, _ = heavy.step([0.03, 0])
    assert sh.object[0] - 0.3 - R == pytest.approx(0.015)
    assert sl.object[0] - 0.3 - R == pytest.approx(0.03)
    assert np.linalg.norm(sh.object - sh.agent) == pytest.approx(R)


def test_success_terminates_and_truncation():
    cfg = EnvConfig(max_steps=5)
    env = PushEnv(cfg)
    env.set_state(_state((0.1, 0.1), (0.8, 0.8), goal=(0.8, 0.8)))
    _, info = env.step([0, 0])
    assert info.success and info.terminated and not info.truncated
    env.set_state(_state((0.1, 0.1), (0.5, 0.5), goal=(0.8, 0.8)))
    for _ in range(5):
        _, info = env.step([0, 0])
    assert info.truncated and not info.success


def test_rollout_alignment():
    env = PushEnv()
    ep = run_episode(env, ScriptedPusher(env.cfg), seed=0)
    T = ep["length"]
    assert ep["agent"].shape == (T + 1, 2) and ep["actions"].shape == (T, 2)
    assert len(ep["phase"]) == len(ep["contact"]) == T
    np.testing.assert_allclose(ep["agent"][1:] - ep["agent"][:-1], ep["executed"])


def test_scripted_policy_solves_most_seeds():
    env = PushEnv()
    pol = ScriptedPusher(env.cfg)
    succ = [run_episode(env, pol, seed=s)["success"] for s in range(50)]
    assert np.mean(succ) >= 0.9
