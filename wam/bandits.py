"""Best-arm identification for policy evaluation (fixed confidence, epsilon-best).

Arms are policies; a pull is one closed-loop episode from a start state; reward in [0, 1]
(1 - steps / max_steps, so a timeout scores 0). Pulls are simulated by sampling start-state
indices from a precomputed table R (n_arms, n_states), whose row means are the true values.

Two designs of successive elimination, same confidence machinery:

  unpaired   each round, every active arm runs on its OWN freshly drawn start state.
             Arm i is eliminated when its upper bound falls below the best lower bound.
  paired     each round, ONE start state is drawn and every active arm runs on it.
             Confidence intervals are on per-state DIFFERENCES r_i(s) - r_lead(s), which cancel
             the variation that comes from the start state (common random numbers).

Stop when one arm is within epsilon of being certainly best. Bounds: empirical Bernstein
(Audibert, Munos & Szepesvari 2009), union-bounded over arms (or pairs) and rounds, so they are
variance-adaptive: a difference with small variance gets a narrow interval quickly.
"""

from __future__ import annotations

import numpy as np


def eb_radius(var, n, b, delta):
    """Empirical-Bernstein half-width for the mean of n samples with range b."""
    L = np.log(3.0 / delta)
    return np.sqrt(2.0 * var * L / n) + 3.0 * b * L / n


def _delta_t(delta, k, t):
    # union over k comparisons and all rounds t (sum of 1/t^2 = pi^2/6)
    return delta / (k * t * t * np.pi ** 2 / 6)


def successive_elimination(R: np.ndarray, paired: bool, eps: float, delta: float = 0.05,
                           rng=None, max_rounds: int = 200_000) -> dict:
    rng = rng or np.random.default_rng()
    K, N = R.shape
    active = np.ones(K, bool)
    S1, S2 = np.zeros(K), np.zeros(K)  # per-arm sums of r and r^2
    G = np.zeros((K, K)) if paired else None  # paired: sums of r_i * r_j over shared rounds
    pulls, t = 0, 0
    while t < max_rounds:
        t += 1
        idx = np.flatnonzero(active)
        if paired:
            r = R[idx, rng.integers(N)]
            S1[idx] += r
            G[np.ix_(idx, idx)] += np.outer(r, r)
        else:
            s = rng.integers(N, size=len(idx))
            r = R[idx, s]
            S1[idx] += r
            S2[idx] += r * r
        pulls += len(idx)
        if t < 2:
            continue
        dt = _delta_t(delta, K, t)
        if paired:
            # every active arm has been pulled in every round so far, so all pairs share t rounds
            mean = S1[idx] / t
            lead = int(np.argmax(mean))
            gl = G[np.ix_(idx, idx)]
            dmean = mean - mean[lead]  # differences to the empirical leader, range [-1, 1]
            dvar = (np.diag(gl) - 2 * gl[:, lead] + gl[lead, lead]) / t - dmean ** 2
            rad = eb_radius(np.maximum(dvar, 0) * t / (t - 1), t, 2.0, dt)
            ucb_diff = dmean + rad
            ucb_diff[lead] = np.inf
            kill = ucb_diff < 0
            if np.all(ucb_diff[np.arange(len(idx)) != lead] < eps):
                return {"arm": int(idx[lead]), "pulls": pulls, "rounds": t}
            active[idx[kill]] = False
        else:
            n = t
            m = S1[idx] / n
            var = np.maximum(S2[idx] / n - m * m, 0) * n / (n - 1)
            rad = eb_radius(var, n, 1.0, dt)
            lead = int(np.argmax(m))
            lcb_lead = m[lead] - rad[lead]
            others = np.arange(len(idx)) != lead
            if np.all(m[others] + rad[others] < lcb_lead + eps):
                return {"arm": int(idx[lead]), "pulls": pulls, "rounds": t}
            active[idx[(m + rad) < lcb_lead]] = False
        if active.sum() == 1:
            return {"arm": int(np.flatnonzero(active)[0]), "pulls": pulls, "rounds": t}
    return {"arm": int(np.flatnonzero(active)[0]), "pulls": pulls, "rounds": t, "hit_cap": True}


def uniform_needed(R: np.ndarray, eps: float, delta: float = 0.05, paired: bool = True,
                   step: int = 50, rng=None) -> int:
    """Reference: smallest n (per arm, in multiples of `step`) at which equal allocation would
    already satisfy the same stopping rule, i.e. what a fixed evaluation plan must budget."""
    rng = rng or np.random.default_rng()
    K, N = R.shape
    n = step
    while n < 100_000:
        if paired:
            s = rng.integers(N, size=n)
            H = R[:, s].T
            lead = int(np.argmax(H.mean(0)))
            D = H - H[:, [lead]]
            rad = eb_radius(D.var(0, ddof=1), n, 2.0, delta / K)
            u = D.mean(0) + rad
            u[lead] = -np.inf
            if np.all(u < eps):
                return n * K
        else:
            Hs = R[np.arange(K)[:, None], rng.integers(N, size=(K, n))]
            m, v = Hs.mean(1), Hs.var(1, ddof=1)
            rad = eb_radius(v, n, 1.0, delta / K)
            lead = int(np.argmax(m))
            o = np.arange(K) != lead
            if np.all(m[o] + rad[o] < m[lead] - rad[lead] + eps):
                return n * K
        n += step
    return -1
