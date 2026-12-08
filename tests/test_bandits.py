import numpy as np

from wam.bandits import eb_radius, successive_elimination


def _instance(seed=0):
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.3, 0.8, 2000)  # shared start-state difficulty
    gaps = np.array([0.10, 0.06, 0.0, -0.1])
    return np.clip(base[None] + gaps[:, None] + rng.normal(0, 0.03, (4, 2000)), 0, 1)


def test_both_designs_find_best_arm_and_pairing_is_cheaper():
    R = _instance()
    res = {p: [successive_elimination(R, p, 0.005, 0.05, np.random.default_rng(i)) for i in range(5)]
           for p in (False, True)}
    for runs in res.values():
        assert all(r["arm"] == 0 for r in runs)
    assert np.median([r["pulls"] for r in res[True]]) < np.median([r["pulls"] for r in res[False]])


def test_eb_radius_shrinks_with_n_and_variance():
    assert eb_radius(0.01, 400, 1.0, 0.05) < eb_radius(0.01, 100, 1.0, 0.05)
    assert eb_radius(0.001, 100, 1.0, 0.05) < eb_radius(0.01, 100, 1.0, 0.05)
