from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from .utils import clip_prob


def pointwise_log_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    p = clip_prob(p)
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))


def stationary_bootstrap_indices(n: int, expected_block: int, rng: np.random.Generator) -> np.ndarray:
    if n <= 0:
        return np.array([], dtype=int)
    restart_prob = 1.0 / expected_block
    out = np.empty(n, dtype=int)
    out[0] = rng.integers(0, n)
    for t in range(1, n):
        if rng.random() < restart_prob:
            out[t] = rng.integers(0, n)
        else:
            out[t] = (out[t - 1] + 1) % n
    return out


def stationary_bootstrap_ci(
    values: np.ndarray,
    statistic=np.mean,
    expected_block: int = 42,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 17,
    chunk_size: int = 128,
) -> tuple[float, float, float]:
    """Stationary-bootstrap interval with a vectorized mean fast path.

    The paper uses means of loss differentials.  Constructing every bootstrap path
    in nested Python loops is unnecessarily expensive, so paths are generated in
    bounded chunks.  A generic fallback is retained for non-mean statistics.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("values must be a non-empty one-dimensional array")
    if expected_block < 1 or n_boot < 1:
        raise ValueError("expected_block and n_boot must be positive")
    rng = np.random.default_rng(seed)
    estimates = np.empty(n_boot, dtype=float)
    is_mean = statistic is np.mean or getattr(statistic, "__name__", "") == "mean"
    if not is_mean:
        for b in range(n_boot):
            idx = stationary_bootstrap_indices(len(values), expected_block, rng)
            estimates[b] = statistic(values[idx])
    else:
        n = len(values)
        restart_probability = 1.0 / float(expected_block)
        for left in range(0, n_boot, chunk_size):
            size = min(chunk_size, n_boot - left)
            indices = np.empty((size, n), dtype=np.int64)
            indices[:, 0] = rng.integers(0, n, size=size)
            restart = rng.random((size, max(n - 1, 0))) < restart_probability
            random_starts = rng.integers(0, n, size=(size, max(n - 1, 0)))
            for t in range(1, n):
                indices[:, t] = np.where(
                    restart[:, t - 1], random_starts[:, t - 1], (indices[:, t - 1] + 1) % n
                )
            estimates[left:left + size] = values[indices].mean(axis=1)
    point = float(statistic(values))
    return point, float(np.quantile(estimates, alpha / 2)), float(np.quantile(estimates, 1 - alpha / 2))


def newey_west_long_run_variance(x: np.ndarray, max_lag: int | None = None) -> float:
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = len(x)
    if max_lag is None:
        max_lag = int(np.floor(4 * (n / 100) ** (2 / 9)))
    gamma0 = float(np.dot(x, x) / n)
    lrv = gamma0
    for lag in range(1, min(max_lag, n - 1) + 1):
        cov = float(np.dot(x[lag:], x[:-lag]) / n)
        weight = 1.0 - lag / (max_lag + 1)
        lrv += 2.0 * weight * cov
    return max(lrv, 1e-18)


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, max_lag: int | None = None) -> dict[str, float]:
    d = np.asarray(loss_a) - np.asarray(loss_b)
    lrv = newey_west_long_run_variance(d, max_lag=max_lag)
    statistic = float(d.mean() / np.sqrt(lrv / len(d)))
    p_two = float(2 * norm.sf(abs(statistic)))
    return {"mean_difference_a_minus_b": float(d.mean()), "dm_statistic": statistic, "p_value_two_sided": p_two}


def holm_adjust(p_values: dict[str, float]) -> pd.DataFrame:
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted = []
    running = 0.0
    for rank, (name, p) in enumerate(items, start=1):
        adj = min(1.0, (m - rank + 1) * p)
        running = max(running, adj)
        adjusted.append({"comparison": name, "p_value": p, "holm_adjusted": running})
    return pd.DataFrame(adjusted).sort_values("comparison").reset_index(drop=True)
