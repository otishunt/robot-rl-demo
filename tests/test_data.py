import dataclasses

import numpy as np
import pytest

from wam.data import (DEFAULT_SPLITS, Normalizer, assign_seeds, collect_split,
                      goal_in_held_out_region, make_windows)
from wam.env import EnvConfig, PushEnv, SimState

H = 10
SMALL = [dataclasses.replace(s, n_episodes=8) for s in DEFAULT_SPLITS]


@pytest.fixture(scope="module")
def seeds():
    return assign_seeds(SMALL)


@pytest.fixture(scope="module")
def splits(seeds):
    return {sp.name: (sp, collect_split(sp, seeds[sp.name], noise_std=0.01)) for sp in SMALL}


def test_seeds_disjoint_across_splits(seeds):
    all_seeds = [s for v in seeds.values() for s in v]
    assert len(all_seeds) == len(set(all_seeds))
    assert all(len(seeds[sp.name]) == sp.n_episodes for sp in SMALL)


def test_goal_regions_respected(splits):
    for name, (sp, d) in splits.items():
        held = [goal_in_held_out_region(g) for g in d["ep_goal"]]
        assert all(held) if sp.goal_region == "held_out" else not any(held), name


def test_windows_never_cross_episodes(splits):
    _, d = splits["train"]
    w = make_windows(d, H)
    for i, (off, T) in enumerate(zip(d["ep_offset"], d["ep_length"])):
        sel = w["episode"] == i
        assert sel.sum() == T
        # every window's obs comes from that episode's own steps
        np.testing.assert_array_equal(w["obs"][sel], d["obs"][off:off + T])


def test_window_alignment_by_replay(splits):
    """Executing a window's actions from its start state reproduces its future,
    including hold-padded steps after the episode ended."""
    for name, (sp, d) in splits.items():
        env = PushEnv(EnvConfig(push_gain=sp.push_gain))
        w = make_windows(d, H)
        for j in range(0, len(w["obs"]), 7):
            o, g = w["obs"][j], w["goal"][j]
            env.set_state(SimState(o[:2].copy(), o[2:].copy(), g.copy()))
            fut = []
            for a in w["actions"][j]:
                s, _ = env.step(a)
                fut.append(np.concatenate([s.agent, s.object]))
            np.testing.assert_allclose(np.array(fut), w["future"][j], atol=1e-12, err_msg=name)


def test_padding_mask(splits):
    _, d = splits["train"]
    w = make_windows(d, H)
    T0 = d["ep_length"][0]
    last = np.where(w["episode"] == 0)[0][-1]  # window starting at final step
    assert w["t0"][last] == T0 - 1
    assert w["mask"][last].tolist() == [1] + [0] * (H - 1)
    assert np.all(w["actions"][last, 1:] == 0)
    assert np.all(w["future"][last, 1:] == w["future"][last, 0])


def test_no_nans(splits):
    for _, d in splits.values():
        w = make_windows(d, H)
        assert not any(np.isnan(v).any() for v in w.values() if v.dtype.kind == "f")


def test_normalizer_train_only_and_roundtrip(splits):
    wtr = make_windows(splits["train"][1], H)
    wte = make_windows(splits["test_heavy"][1], H)
    n = Normalizer().fit(wtr)
    np.testing.assert_allclose(n.stats["obs"]["mean"], wtr["obs"].mean(0))
    assert not np.allclose(n.stats["obs"]["mean"], wte["obs"].mean(0))
    z = n.norm("obs", wtr["obs"])
    np.testing.assert_allclose(z.mean(0), 0, atol=1e-9)
    np.testing.assert_allclose(z.std(0), 1, atol=1e-9)
    np.testing.assert_allclose(n.denorm("obs", n.norm("obs", wte["obs"])), wte["obs"])
    n2 = Normalizer.from_json(n.to_json())
    np.testing.assert_allclose(n2.norm("delta", Normalizer.deltas(wte)), n.norm("delta", Normalizer.deltas(wte)))


def test_heavy_split_uses_heavy_dynamics(splits):
    """Same start state, same push: heavy env moves the object less."""
    sp, d = splits["test_heavy"]
    assert sp.push_gain == 0.5
    R = EnvConfig().agent_radius + EnvConfig().object_radius
    st = SimState(np.array([0.3, 0.5]), np.array([0.3 + R, 0.5]), np.array([0.8, 0.5]))
    moves = []
    for g in (1.0, sp.push_gain):
        env = PushEnv(EnvConfig(push_gain=g))
        env.set_state(st)
        moves.append(env.step([0.03, 0])[0].object[0] - st.object[0])
    assert moves[1] == pytest.approx(moves[0] / 2)
