import numpy as np
import pandas as pd

from btc_regime.robustness import (
    TargetSpecification,
    apply_target_specification,
    block_permute_regime_features,
    lag_regime_features,
)


def test_alternative_target_uses_future_horizon_and_dead_zone():
    times = pd.date_range("2024-01-01", periods=8, freq="4h", tz="UTC")
    df = pd.DataFrame({
        "bar_close": times + pd.Timedelta(hours=4),
        "close": [100, 101, 101, 99, 100, 102, 102, 103],
        "open": [100, 100, 101, 101, 99, 100, 102, 102],
    })
    out = apply_target_specification(df, TargetSpecification(horizon_bars=2, dead_zone_bps=5))
    assert out["label_end_time"].iloc[0] == out["bar_close"].iloc[2]
    assert pd.isna(out["target"].iloc[-1])
    assert "open_to_open_forward_8h" in out


def test_regime_placebos_do_not_break_simplex():
    df = pd.DataFrame({
        "regime_q1": np.linspace(0.1, 0.9, 100),
        "regime_q2": np.linspace(0.9, 0.1, 100),
        "regime_entropy": np.linspace(0.2, 0.8, 100),
    })
    cols = list(df.columns)
    permuted = block_permute_regime_features(df, cols, block_size=10, seed=3)
    np.testing.assert_allclose(permuted[["regime_q1", "regime_q2"]].sum(axis=1), 1.0)
    lagged = lag_regime_features(df, cols, lag_bars=3)
    assert lagged.iloc[:3].isna().all().all()
