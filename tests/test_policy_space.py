import numpy as np

from wam.env import EnvConfig, PushEnv
from wam.policy_space import ScriptedPolicy, closed_loop, knn_predict, rankdata, spearman
from wam.rollout import run_episode
from wam.scripted import ScriptedPusher


def test_rankdata_ties_and_spearman():
    assert rankdata([3, 1, 1, 2]).tolist() == [3.0, 0.5, 0.5, 2.0]
    assert spearman([1, 2, 3], [10, 20, 30]) == 1.0
    assert spearman([1, 2, 3], [3, 2, 1]) == -1.0


def test_knn_excludes_held_out():
    D = np.array([[0, 1, 5], [1, 0, 5], [5, 5, 0]], float)
    y = np.array([0.0, 10.0, 20.0])
    assert knn_predict(D, y, np.array([False, False, True]), 0, k=1) == 20.0


def test_batched_closed_loop_matches_single_episode_rollout():
    """Scripted policy, chunk length 1: the batched runner must reproduce run_episode exactly."""
    env = PushEnv(EnvConfig())
    seeds = [3, 4, 5]
    rows = []
    for s in seeds:
        st = env.reset(s)
        rows.append(np.r_[st.agent, st.object, st.goal])
    r = closed_loop(ScriptedPolicy(0.0), np.array(rows), gain=1.0)
    for i, s in enumerate(seeds):
        ep = run_episode(PushEnv(EnvConfig()), ScriptedPusher(EnvConfig()), s)
        assert r["steps"][i] == ep["length"] and r["success"][i] == ep["success"]
