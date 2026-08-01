from __future__ import annotations

import numpy as np
import pandas as pd

from .features import FeatureSet


def make_synthetic_model_dataset(n: int = 3200, seed: int = 17) -> tuple[pd.DataFrame, FeatureSet]:
    """Create a deterministic regime-switching dataset for unit and smoke tests."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2020-01-01 04:00", periods=n, freq="4h", tz="UTC")
    states = np.zeros(n, dtype=int)
    A = np.array([[0.96, 0.03, 0.01], [0.04, 0.92, 0.04], [0.03, 0.07, 0.90]])
    for t in range(1, n):
        states[t] = rng.choice(3, p=A[states[t - 1]])
    means = np.array([0.0006, -0.0008, 0.0])
    vols = np.array([0.006, 0.014, 0.004])
    ret = means[states] + vols[states] * rng.standard_t(6, n) / np.sqrt(6 / 4)
    forward = np.roll(ret, -1)
    forward[-1] = np.nan
    df = pd.DataFrame({"bar_close": times, "bar_open": times - pd.Timedelta(hours=4), "r_1": ret})
    df["label_end_time"] = df["bar_close"].shift(-1)
    df["forward_return_4h"] = forward
    df["target"] = pd.Series((forward > 0).astype(int), dtype="Int8")
    df.loc[df.index[-1], "target"] = pd.NA
    df["open_to_open_forward"] = forward + rng.normal(0, 0.0003, n)

    # Economically named synthetic features with state-dependent distributions.
    df["log_rv"] = np.log(np.square(vols[states]) + 1e-8) + rng.normal(0, 0.2, n)
    df["vol_ratio_6_42"] = np.array([0.1, 0.7, -0.4])[states] + rng.normal(0, 0.2, n)
    df["volume_rz_126"] = np.array([0.3, 1.0, -0.2])[states] + rng.normal(0, 0.5, n)
    df["illiquidity_rz_126"] = np.array([-0.3, 1.2, 0.0])[states] + rng.normal(0, 0.4, n)
    df["taker_imbalance"] = np.array([0.15, -0.2, 0.0])[states] + rng.normal(0, 0.12, n)
    df["basis_rz_126"] = np.array([0.5, -1.0, 0.0])[states] + rng.normal(0, 0.35, n)
    df["funding_rz_126"] = np.array([0.7, -0.8, 0.0])[states] + rng.normal(0, 0.4, n)
    df["vix_rz_126"] = np.array([-0.4, 1.3, 0.0])[states] + rng.normal(0, 0.3, n)
    for lag in [1, 2, 3, 6, 12, 18, 42]:
        df[f"r_lag_{lag}"] = df["r_1"].shift(lag).fillna(0)
    for L in [3, 6, 18, 42]:
        df[f"mom_{L}"] = df["r_1"].rolling(L, min_periods=1).sum()
    for L in [6, 18, 42, 126]:
        df[f"vol_{L}"] = df["r_1"].rolling(L, min_periods=2).std().bfill()
    extras = {
        "log_amihud": df["illiquidity_rz_126"] - 10,
        "basis": df["basis_rz_126"] * 0.001,
        "funding_rate": df["funding_rz_126"] * 0.0001,
        "log_vix": 3 + df["vix_rz_126"] * 0.1,
        "vix_1d_change": rng.normal(0, 0.05, n),
        "sp500_ret_1d": rng.normal(0, 0.01, n),
        "sp500_ret_5d": rng.normal(0, 0.02, n),
        "dxy_ret_1d": rng.normal(0, 0.003, n),
        "dxy_ret_5d": rng.normal(0, 0.006, n),
        "DGS2": 3 + rng.normal(0, 0.3, n),
        "DGS10": 3.5 + rng.normal(0, 0.3, n),
        "dgs2_change_1d": rng.normal(0, 0.05, n),
        "dgs10_change_1d": rng.normal(0, 0.05, n),
        "yield_slope": rng.normal(0.5, 0.2, n),
    }
    for k, v in extras.items():
        df[k] = v
    slot = df["bar_open"].dt.hour / 4
    dow = df["bar_open"].dt.dayofweek
    df["slot_sin"], df["slot_cos"] = np.sin(2 * np.pi * slot / 6), np.cos(2 * np.pi * slot / 6)
    df["dow_sin"], df["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    df["weekend"] = (dow >= 5).astype(int)
    for sid in ["VIXCLS", "SP500", "DTWEXBGS", "DGS2", "DGS10"]:
        df[f"{sid}_stale_bars"] = rng.integers(0, 18, n)
    df["u_log_rv"] = df["log_rv"].shift(1).bfill()
    df["u_illiquidity"] = df["illiquidity_rz_126"].shift(1).bfill()
    df["u_funding"] = df["funding_rz_126"].shift(1).bfill()
    df["u_basis"] = df["basis_rz_126"].shift(1).bfill()
    df["u_vix"] = df["vix_rz_126"].shift(1).bfill()
    df["u_dxy"] = df["dxy_ret_1d"].shift(1).bfill()
    df["true_state"] = states

    regime = ["r_1", "log_rv", "vol_ratio_6_42", "volume_rz_126", "illiquidity_rz_126", "taker_imbalance", "basis_rz_126", "funding_rz_126", "vix_rz_126"]
    transition = ["u_log_rv", "u_illiquidity", "u_funding", "u_basis", "u_vix", "u_dxy"]
    prediction = [
        "r_1", "r_lag_1", "r_lag_2", "r_lag_3", "r_lag_6", "r_lag_12", "r_lag_18", "r_lag_42",
        "mom_3", "mom_6", "mom_18", "mom_42", "vol_6", "vol_18", "vol_42", "vol_126",
        "log_rv", "vol_ratio_6_42", "volume_rz_126", "log_amihud", "illiquidity_rz_126", "taker_imbalance",
        "basis", "basis_rz_126", "funding_rate", "funding_rz_126", "log_vix", "vix_1d_change",
        "sp500_ret_1d", "sp500_ret_5d", "dxy_ret_1d", "dxy_ret_5d", "DGS2", "DGS10",
        "dgs2_change_1d", "dgs10_change_1d", "yield_slope", "slot_sin", "slot_cos", "dow_sin", "dow_cos", "weekend",
    ] + [f"{sid}_stale_bars" for sid in ["VIXCLS", "SP500", "DTWEXBGS", "DGS2", "DGS10"]]
    interaction = ["r_1", "r_lag_1", "r_lag_2", "mom_6", "mom_18", "mom_42", "vol_6", "vol_42", "log_rv", "illiquidity_rz_126", "taker_imbalance", "basis_rz_126", "funding_rz_126", "vix_rz_126", "dxy_ret_1d", "yield_slope"]
    return df.iloc[:-1].reset_index(drop=True), FeatureSet(regime, prediction, transition, interaction)
