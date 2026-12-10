"""Simultaneous confidence intervals for feature ranks.

Input: a matrix ``G`` of shape (n_models, n_features). Row ``s`` holds the
global importance of every feature in a model trained with seed ``s``, for
example the mean absolute SHAP value. The rows are independent draws, so
``theta_j = E[G[:, j]]`` is the feature's expected importance over seeds.

Two features are ordered when their mean difference, measured on the same
models, is larger than a critical value that holds for all pairs at once. The
rank interval of feature ``j`` is::

    [1 + #features declared more important than j,
     p - #features declared less important than j]

This is the construction of Mogstad, Romano, Shaikh & Wilhelm (2024),
"Inference for Ranks", Review of Economic Studies 91(1). The critical value
comes from a bootstrap of the maximum studentised deviation over all pairs,
with standard errors from the original sample.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

__all__ = ["rank_intervals"]


def _diff_stats(G: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of G[:, j] - G[:, l] for every pair."""
    mean = G.mean(axis=0)
    d_mean = mean[:, None] - mean[None, :]
    cov = np.atleast_2d(np.cov(G, rowvar=False, ddof=1))
    var = np.diag(cov)
    d_var = np.maximum(var[:, None] + var[None, :] - 2 * cov, 0.0)
    return d_mean, np.sqrt(d_var)


def _t_stats(d_mean: np.ndarray, d_sd: np.ndarray, m: int) -> np.ndarray:
    se = d_sd / np.sqrt(m)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, d_mean / se, np.sign(d_mean) * np.inf)
    t[(se == 0) & (d_mean == 0)] = 0.0
    return t


def _maxt_critical(G: np.ndarray, level: float, n_boot: int,
                   rng: np.random.Generator) -> float:
    m, p = G.shape
    _, d_sd = _diff_stats(G)
    iu = np.triu_indices(p, 1)
    se = d_sd[iu] / np.sqrt(m)
    ok = se > 0
    if not ok.any():
        return 0.0
    mu = G.mean(axis=0)
    mx = np.empty(n_boot)
    for b in range(n_boot):
        dev = G[rng.integers(0, m, m)].mean(axis=0) - mu
        mx[b] = np.max(np.abs(dev[:, None] - dev[None, :])[iu][ok] / se[ok])
    return float(np.quantile(mx, level))


def _holm_ordered(t: np.ndarray, m: int, level: float) -> np.ndarray:
    p = t.shape[0]
    iu = np.triu_indices(p, 1)
    tu = t[iu]
    pv = 2 * stats.t.sf(np.abs(tu), df=m - 1)
    order = np.argsort(pv)
    n = len(pv)
    reject = np.zeros(n, dtype=bool)
    for i, idx in enumerate(order):
        if pv[idx] > (1 - level) / (n - i):
            break
        reject[idx] = True
    A = np.zeros((p, p), dtype=bool)
    j, l = iu[0][reject], iu[1][reject]
    up = tu[reject] > 0
    A[j[up], l[up]] = True
    A[l[~up], j[~up]] = True
    return A


def ordered_pairs(G: np.ndarray, level: float = 0.90, method: str = "maxt",
                  n_boot: int = 2000, random_state: int | None = 0) -> np.ndarray:
    """Boolean matrix ``A`` with ``A[j, l]`` True when feature ``j`` is declared
    more important than feature ``l``, simultaneously over all pairs."""
    G = np.asarray(G, dtype=float)
    if G.ndim != 2 or G.shape[0] < 2:
        raise ValueError("G must be (n_models, n_features) with at least 2 models")
    m = G.shape[0]
    d_mean, d_sd = _diff_stats(G)
    t = _t_stats(d_mean, d_sd, m)
    if method == "maxt":
        crit = _maxt_critical(G, level, n_boot, np.random.default_rng(random_state))
        return t > crit
    if method == "holm":
        return _holm_ordered(t, m, level)
    raise ValueError(f"method must be 'maxt' or 'holm', got {method!r}")


def rank_intervals(G, level: float = 0.90, method: str = "maxt", n_boot: int = 2000,
                   random_state: int | None = 0) -> tuple[np.ndarray, np.ndarray]:
    """Simultaneous rank intervals (rank 1 = most important).

    Parameters
    ----------
    G : array of shape (n_models, n_features)
        Global importance of each feature in each independently seeded model.
    level : float
        Simultaneous coverage level, e.g. 0.90.
    method : {"maxt", "holm"}
        ``"maxt"`` (default) is the bootstrap max-t construction. ``"holm"`` uses
        Holm-corrected t-tests; it is valid without the bootstrap but much
        wider when there are many features.

    Returns
    -------
    low, high : integer arrays of shape (n_features,)
    """
    A = ordered_pairs(G, level, method, n_boot, random_state)
    p = A.shape[0]
    low = 1 + A.sum(axis=0)
    high = p - A.sum(axis=1)
    return low, high
