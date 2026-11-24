import dataclasses

import numpy as np
import pytest
import torch

from wam.data import DEFAULT_SPLITS, Normalizer, assign_seeds, collect_split, make_windows
from wam.env import EnvConfig
from wam.models import Agent, TrainConfig, losses, masked_mse, to_tensors, train
from wam.rollout import replay_actions
from wam.stats import bootstrap_mean, episode_means, position_error

H = 10


@pytest.fixture(scope="module")
def small():
    specs = [dataclasses.replace(s, n_episodes=6) for s in DEFAULT_SPLITS[:2]]
    seeds = assign_seeds(specs)
    w = {sp.name: make_windows(collect_split(sp, seeds[sp.name], 0.01), H) for sp in specs}
    norm = Normalizer().fit(w["train"])
    return w, norm


# ---- metrics on hand-constructed cases -----------------------------------------

def test_position_error_hand_case():
    assert position_error([0, 0], [3, 4]) == pytest.approx(5.0)
    np.testing.assert_allclose(position_error(np.zeros((2, 3, 2)), np.ones((2, 3, 2))), np.sqrt(2))


def test_episode_means_and_bootstrap():
    vals = np.array([1.0, 3.0, 10.0, 10.0, 10.0])
    ep = np.array([0, 0, 1, 1, 1])
    eps, m = episode_means(vals, ep)
    np.testing.assert_allclose(m, [2.0, 10.0])  # each episode weighted once, not by window count
    mean, lo, hi = bootstrap_mean(np.full(20, 0.3))
    assert mean == lo == hi == pytest.approx(0.3)
    mean, lo, hi = bootstrap_mean(np.r_[np.zeros(50), np.ones(50)])
    assert mean == pytest.approx(0.5) and lo < 0.5 < hi


def test_masked_mse_ignores_padding():
    pred = torch.zeros(1, 3, 2)
    tgt = torch.tensor([[[1.0, 1.0], [5.0, 5.0], [5.0, 5.0]]])
    assert float(masked_mse(pred, tgt, torch.tensor([[1.0, 0.0, 0.0]]))) == pytest.approx(1.0)


# ---- replay / early termination -----------------------------------------------

def test_hold_after_success():
    R = EnvConfig().agent_radius + EnvConfig().object_radius
    init = np.array([0.3, 0.5, 0.3 + R, 0.5, 0.3 + R + 0.06, 0.5])  # goal 0.06 ahead of object
    acts = np.tile([0.03, 0.0], (6, 1))
    held, info = replay_actions(init, acts, 1.0, hold_after_success=True, return_info=True)
    free = replay_actions(init, acts, 1.0)
    k = info["success_step"]
    assert k is not None and k < 6
    np.testing.assert_array_equal(held[k:], np.repeat(held[k:k + 1], len(held) - k, 0))
    assert free[-1, 2] > held[-1, 2]  # without holding, the object is pushed past


# ---- models ------------------------------------------------------------------------

def test_training_reduces_loss(small):
    w, norm = small
    tr, va = to_tensors(w["train"], norm), to_tensors(w["val"], norm)
    for kind in ("bc", "dyn", "joint"):
        cfg = TrainConfig(kind=kind, epochs=3, width=32, depth=2)
        from wam.models import build
        torch.manual_seed(0)
        with torch.no_grad():
            before = float(losses(kind, build(cfg), va)["loss"])
        model, hist = train(cfg, tr, va, log=lambda *_: None)
        assert hist[-1]["train"]["loss"] < before


def test_joint_proposal_is_paired_and_in_physical_units(small):
    w, norm = small
    tr, va = to_tensors(w["train"], norm), to_tensors(w["val"], norm)
    model, _ = train(TrainConfig(kind="joint", epochs=1, width=32, depth=2), tr, va, log=lambda *_: None)
    agent = Agent(norm, joint=model)
    obs, goal = w["val"]["obs"][:4], w["val"]["goal"][:4]
    acts, fut = agent.joint_propose(obs, goal)
    assert acts.shape == (4, H, 2) and fut.shape == (4, H, 4)
    # same forward pass: row i of actions and row i of the future belong to the same input
    a, d = model(torch.as_tensor(norm.norm("obs", obs), dtype=torch.float32),
                 torch.as_tensor(norm.norm("goal", goal), dtype=torch.float32))
    np.testing.assert_allclose(acts, norm.denorm("actions", a.detach().numpy()), atol=1e-6)
    np.testing.assert_allclose(fut, norm.denorm("delta", d.detach().numpy()) + obs[:, None], atol=1e-6)
    assert np.all(np.isfinite(fut))
