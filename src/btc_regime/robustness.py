from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .utils import clip_prob


@dataclass(frozen=True)
class TargetSpecification:
    horizon_bars: int = 1
    dead_zone_bps: float = 0.0
    target_name: str = "target"


def apply_target_specification(
    df: pd.DataFrame,
    spec: TargetSpecification,
    close_col: str = "close",
    open_col: str = "open",
) -> pd.DataFrame:
    """Create a causal alternative target and feasible next-open economic return.

    A dead zone removes observations whose absolute forward return is no larger than
    the specified threshold.  It is intentionally implemented by assigning a missing
    target, so the researcher cannot accidentally treat neutral observations as a
    third class in a binary classifier.
    """
    if spec.horizon_bars < 1:
        raise ValueError("horizon_bars must be at least one")
    out = df.copy()
    h = int(spec.horizon_bars)
    forward = np.log(out[close_col].shift(-h)) - np.log(out[close_col])
    threshold = float(spec.dead_zone_bps) / 10000.0
    target = pd.Series(pd.NA, index=out.index, dtype="Int8")
    target.loc[forward > threshold] = 1
    target.loc[forward < -threshold] = 0
    out[f"forward_return_{4*h}h"] = forward
    out[spec.target_name] = target
    out["label_end_time"] = out["bar_close"].shift(-h)
    # Forecast at the close of t, enter at the next bar open, and hold h bars.
    out[f"open_to_open_forward_{4*h}h"] = (
        np.log(out[open_col].shift(-(h + 1))) - np.log(out[open_col].shift(-1))
    )
    return out


def block_permute_regime_features(
    df: pd.DataFrame,
    regime_columns: list[str],
    block_size: int = 42,
    seed: int = 17,
) -> pd.DataFrame:
    """Permute contiguous regime blocks while preserving within-block dependence."""
    if block_size < 1:
        raise ValueError("block_size must be positive")
    out = df.copy()
    n = len(out)
    blocks = [np.arange(i, min(i + block_size, n)) for i in range(0, n, block_size)]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(blocks))
    source = np.concatenate([blocks[i] for i in order])[:n]
    out.loc[:, regime_columns] = out.iloc[source][regime_columns].to_numpy()
    q_cols = [c for c in regime_columns if c.startswith("regime_q")]
    if q_cols:
        q = np.clip(out[q_cols].to_numpy(float), 0.0, None)
        q /= np.clip(q.sum(axis=1, keepdims=True), 1e-12, None)
        out.loc[:, q_cols] = q
    return out


def lag_regime_features(
    df: pd.DataFrame,
    regime_columns: list[str],
    lag_bars: int = 6,
) -> pd.DataFrame:
    """Create the predeclared lagged-regime placebo without backfilling."""
    if lag_bars < 1:
        raise ValueError("lag_bars must be positive")
    out = df.copy()
    out.loc[:, regime_columns] = out[regime_columns].shift(lag_bars)
    return out


def regime_only_columns(df: pd.DataFrame) -> list[str]:
    return [
        c for c in df.columns
        if c.startswith("regime_q") or c in {"regime_entropy", "regime_transition_intensity"}
    ]


def normalize_probability_columns(df: pd.DataFrame, q_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    q = np.asarray(out[q_cols], dtype=float)
    q = clip_prob(q)
    q /= q.sum(axis=1, keepdims=True)
    out.loc[:, q_cols] = q
    return out
