"""Metrics and episode-level uncertainty.

The episode (not the window or frame) is the unit of resampling: windows from
the same episode are strongly correlated, so treating them as independent
would make intervals far too narrow.
"""

from __future__ import annotations

import numpy as np


def position_error(pred: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Euclidean distance over the last axis (x, y)."""
    return np.linalg.norm(np.asarray(pred) - np.asarray(actual), axis=-1)


def episode_means(values: np.ndarray, episode: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average `values` (N, ...) within each episode -> (n_episodes, ...)."""
    eps = np.unique(episode)
    return eps, np.stack([values[episode == e].mean(0) for e in eps])


def bootstrap_mean(per_episode: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Mean over episodes with a percentile-bootstrap CI that resamples episodes.
    Works on (n,) or (n, k) arrays (CI per column). Returns (mean, lo, hi)."""
    x = np.asarray(per_episode, float)
    if len(x) == 0:
        nan = np.full(x.shape[1:], np.nan)
        return nan, nan, nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    boots = x[idx].mean(1)
    return x.mean(0), np.percentile(boots, 100 * alpha / 2, axis=0), np.percentile(boots, 100 * (1 - alpha / 2), axis=0)


def windowed_error_curve(err: np.ndarray, episode: np.ndarray, **kw):
    """err (N, H) per window -> per-k mean and episode-bootstrap CI."""
    _, pe = episode_means(err, episode)
    return bootstrap_mean(pe, **kw)
