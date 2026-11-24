import dataclasses

import numpy as np
import pytest
import torch

from wam.data import DEFAULT_SPLITS, Normalizer, assign_seeds, collect_split, make_windows
from wam.flow import FlowAgent, FlowConfig, FlowWAM, flow_loss, sample, train_flow
from wam.models import to_tensors

H = 10


@pytest.fixture(scope="module")
def setup():
    specs = [dataclasses.replace(s, n_episodes=5) for s in DEFAULT_SPLITS[:2]]
    seeds = assign_seeds(specs)
    w = {sp.name: make_windows(collect_split(sp, seeds[sp.name], 0.01), H) for sp in specs}
    norm = Normalizer().fit(w["train"])
    tr, va = to_tensors(w["train"], norm), to_tensors(w["val"], norm)
    model, hist = train_flow(FlowConfig(epochs=3, width=64, depth=2, n_steps=4), tr, va, log=lambda *_: None)
    return w, norm, model, hist, tr


def test_shapes_and_finite(setup):
    w, norm, model, _, _ = setup
    fa = FlowAgent(model, norm)
    obs, goal = w["val"]["obs"][:3], w["val"]["goal"][:3]
    a, f = fa.propose(obs, goal, seed=0)
    assert a.shape == (3, H, 2) and f.shape == (3, H, 4)
    assert np.isfinite(a).all() and np.isfinite(f).all()
    assert fa.dynamics(obs, goal, a, n_samples=5).shape == (5, 3, H, 4)
    assert fa.inverse(obs, goal, f).shape == (3, H, 2)
    assert fa.policy(obs, goal).shape == (3, H, 2)


def test_seeded_sampling_is_deterministic(setup):
    w, norm, model, _, _ = setup
    fa = FlowAgent(model, norm)
    obs, goal = w["val"]["obs"][:2], w["val"]["goal"][:2]
    a1, f1 = fa.propose(obs, goal, seed=5)
    a2, f2 = fa.propose(obs, goal, seed=5)
    a3, _ = fa.propose(obs, goal, seed=6)
    np.testing.assert_array_equal(a1, a2)
    np.testing.assert_array_equal(f1, f2)
    assert not np.allclose(a1, a3)


def test_dynamics_mode_keeps_given_actions_fixed(setup):
    w, norm, model, _, tr = setup
    obs, goal, act = tr["obs"][:4], tr["goal"][:4], tr["act"][:4]
    y = sample(model, obs, goal, "dynamics", given_act=act, seed=0, n_steps=4)
    torch.testing.assert_close(y[:, :2 * H], act.flatten(1))  # the condition is never overwritten


def test_dynamics_samples_differ_but_share_actions(setup):
    w, norm, model, _, _ = setup
    fa = FlowAgent(model, norm)
    obs, goal = w["val"]["obs"][:2], w["val"]["goal"][:2]
    a, _ = fa.propose(obs, goal)
    s = fa.dynamics(obs, goal, a, n_samples=3)
    assert not np.allclose(s[0], s[1])  # different noise -> different futures for the SAME actions


def test_loss_ignores_given_parts():
    torch.manual_seed(0)
    cfg = FlowConfig(width=16, depth=1, p_clean=1.0, p_noise=0.0)  # every clock pinned to 1
    m = FlowWAM(cfg)
    b = {"obs": torch.randn(8, 4), "goal": torch.randn(8, 2), "act": torch.randn(8, H, 2),
         "delta": torch.randn(8, H, 4), "mask": torch.ones(8, H)}
    out = flow_loss(m, b, torch.Generator().manual_seed(0))
    assert float(out["loss"].detach()) == 0.0  # both parts given -> nothing to predict


def test_training_improves_val_loss(setup):
    _, _, _, hist, _ = setup
    assert hist[-1]["val"]["loss"] < hist[0]["val"]["loss"]
