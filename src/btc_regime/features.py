from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

EPS = 1e-12


@dataclass(frozen=True)
class FeatureSet:
    regime: list[str]
    prediction: list[str]
    transition: list[str]
    interaction: list[str]


def rolling_robust_z(series: pd.Series, window: int, min_periods: int | None = None) -> pd.Series:
    """Trailing robust z-score whose reference window excludes the current row."""
    min_periods = min_periods or max(20, int(window * 0.8))
    lagged = series.shift(1)
    median = lagged.rolling(window, min_periods=min_periods).median()
    mad = lagged.rolling(window, min_periods=min_periods).apply(
        lambda x: np.nanmedian(np.abs(x - np.nanmedian(x))), raw=True
    )
    return (series - median) / (1.4826 * mad + EPS)


def _log_return(s: pd.Series, periods: int = 1) -> pd.Series:
    return np.log(s).diff(periods)


def merge_market_sources(
    spot_4h: pd.DataFrame,
    mark_4h: pd.DataFrame,
    funding: pd.DataFrame,
    macro_aligned: pd.DataFrame | None = None,
) -> pd.DataFrame:
    df = spot_4h.merge(mark_4h[["bar_open", "bar_close", "mark_close"]], on=["bar_open", "bar_close"], how="inner")
    f = funding.sort_values("funding_time").copy()
    df = pd.merge_asof(
        df.sort_values("bar_close"),
        f,
        left_on="bar_close",
        right_on="funding_time",
        direction="backward",
        allow_exact_matches=True,
    )
    if macro_aligned is not None:
        macro = macro_aligned.copy().sort_values("bar_close")
        if macro["bar_close"].duplicated().any():
            raise ValueError("Macro panel contains duplicate bar_close timestamps")
        df = df.merge(macro, on="bar_close", how="left", validate="one_to_one")
    return df.sort_values("bar_close").reset_index(drop=True)


def build_features(df: pd.DataFrame, macro_series: Iterable[str] = ("VIXCLS", "SP500", "DTWEXBGS", "DGS2", "DGS10")) -> tuple[pd.DataFrame, FeatureSet]:
    """Construct the prespecified four-hour feature and target panels."""
    x = df.copy().sort_values("bar_close").reset_index(drop=True)
    x["r_1"] = _log_return(x["close"])
    for lag in [1, 2, 3, 6, 12, 18, 42]:
        x[f"r_lag_{lag}"] = x["r_1"].shift(lag)
    for L in [3, 6, 18, 42]:
        x[f"mom_{L}"] = np.log(x["close"]) - np.log(x["close"].shift(L))
    for L in [6, 18, 42, 126]:
        x[f"vol_{L}"] = x["r_1"].rolling(L, min_periods=L).std(ddof=1)
    x["log_rv"] = np.log(x["realized_variance"].clip(lower=EPS))
    x["vol_ratio_6_42"] = np.log((x["vol_6"] + EPS) / (x["vol_42"] + EPS))
    x["log_quote_volume"] = np.log(x["quote_volume"].clip(lower=EPS))
    x["volume_rz_126"] = rolling_robust_z(x["log_quote_volume"], 126)
    x["amihud"] = x["r_1"].abs() / (x["quote_volume"] + EPS)
    x["log_amihud"] = np.log(x["amihud"].clip(lower=EPS))
    x["illiquidity_rz_126"] = rolling_robust_z(x["log_amihud"], 126)
    x["taker_imbalance"] = (2.0 * x["taker_buy_quote_volume"] - x["quote_volume"]) / (x["quote_volume"] + EPS)
    x["basis"] = np.log(x["mark_close"]) - np.log(x["close"])
    x["basis_rz_126"] = rolling_robust_z(x["basis"], 126)
    x["funding_rz_126"] = rolling_robust_z(x["funding_rate"], 126)

    macro_series = list(macro_series)
    if "VIXCLS" in x:
        x["log_vix"] = np.log(x["VIXCLS"].clip(lower=EPS))
        x["vix_1d_change"] = x["log_vix"].diff(6)
        x["vix_rz_126"] = rolling_robust_z(x["log_vix"], 126)
    else:
        x[["log_vix", "vix_1d_change", "vix_rz_126"]] = np.nan
    if "SP500" in x:
        x["sp500_ret_1d"] = _log_return(x["SP500"], 6)
        x["sp500_ret_5d"] = _log_return(x["SP500"], 30)
    else:
        x[["sp500_ret_1d", "sp500_ret_5d"]] = np.nan
    if "DTWEXBGS" in x:
        x["dxy_ret_1d"] = _log_return(x["DTWEXBGS"], 6)
        x["dxy_ret_5d"] = _log_return(x["DTWEXBGS"], 30)
    else:
        x[["dxy_ret_1d", "dxy_ret_5d"]] = np.nan
    if "DGS2" in x and "DGS10" in x:
        x["dgs2_change_1d"] = x["DGS2"].diff(6)
        x["dgs10_change_1d"] = x["DGS10"].diff(6)
        x["yield_slope"] = x["DGS10"] - x["DGS2"]
    else:
        x[["dgs2_change_1d", "dgs10_change_1d", "yield_slope"]] = np.nan

    slot = x["bar_open"].dt.hour / 4.0
    dow = x["bar_open"].dt.dayofweek
    x["slot_sin"] = np.sin(2 * np.pi * slot / 6)
    x["slot_cos"] = np.cos(2 * np.pi * slot / 6)
    x["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    x["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    x["weekend"] = (dow >= 5).astype(int)

    # Transition variables are shifted so every U_t value is available before S_t.
    x["u_log_rv"] = x["log_rv"].shift(1)
    x["u_illiquidity"] = x["illiquidity_rz_126"].shift(1)
    x["u_funding"] = x["funding_rz_126"].shift(1)
    x["u_basis"] = x["basis_rz_126"].shift(1)
    x["u_vix"] = x["vix_rz_126"].shift(1)
    x["u_dxy"] = x["dxy_ret_1d"].shift(1)

    x["forward_return_4h"] = np.log(x["close"].shift(-1)) - np.log(x["close"])
    x["target"] = (x["forward_return_4h"] > 0).astype("Int8")
    x.loc[x["forward_return_4h"].isna(), "target"] = pd.NA
    x["open_to_open_forward"] = np.log(x["open"].shift(-2)) - np.log(x["open"].shift(-1))
    x["label_end_time"] = x["bar_close"].shift(-1)

    regime = [
        "r_1", "log_rv", "vol_ratio_6_42", "volume_rz_126", "illiquidity_rz_126",
        "taker_imbalance", "basis_rz_126", "funding_rz_126", "vix_rz_126",
    ]
    transition = ["u_log_rv", "u_illiquidity", "u_funding", "u_basis", "u_vix", "u_dxy"]
    prediction = [
        "r_1", "r_lag_1", "r_lag_2", "r_lag_3", "r_lag_6", "r_lag_12", "r_lag_18", "r_lag_42",
        "mom_3", "mom_6", "mom_18", "mom_42", "vol_6", "vol_18", "vol_42", "vol_126",
        "log_rv", "vol_ratio_6_42", "volume_rz_126", "log_amihud", "illiquidity_rz_126",
        "taker_imbalance", "basis", "basis_rz_126", "funding_rate", "funding_rz_126",
        "log_vix", "vix_1d_change", "sp500_ret_1d", "sp500_ret_5d", "dxy_ret_1d", "dxy_ret_5d",
        "DGS2", "DGS10", "dgs2_change_1d", "dgs10_change_1d", "yield_slope",
        "slot_sin", "slot_cos", "dow_sin", "dow_cos", "weekend",
    ]
    prediction += [f"{sid}_stale_bars" for sid in macro_series if f"{sid}_stale_bars" in x]
    interaction = [
        "r_1", "r_lag_1", "r_lag_2", "mom_6", "mom_18", "mom_42", "vol_6", "vol_42",
        "log_rv", "illiquidity_rz_126", "taker_imbalance", "basis_rz_126", "funding_rz_126",
        "vix_rz_126", "dxy_ret_1d", "yield_slope",
    ]
    return x, FeatureSet(regime=regime, prediction=prediction, transition=transition, interaction=interaction)


def assert_information_set(df: pd.DataFrame, feature_cols: list[str]) -> None:
    if not df["bar_close"].is_monotonic_increasing:
        raise AssertionError("bar_close is not strictly chronological")
    if df["bar_close"].duplicated().any():
        raise AssertionError("Duplicate forecast origins")
    if "availability_time" in df:
        invalid = df["availability_time"].notna() & (df["availability_time"] > df["bar_close"])
        if invalid.any():
            raise AssertionError(f"{invalid.sum()} rows contain future macro information")
    missing = [c for c in feature_cols if c not in df]
    if missing:
        raise AssertionError(f"Missing feature columns: {missing}")
    if (df["label_end_time"].dropna() <= df.loc[df["label_end_time"].notna(), "bar_close"]).any():
        raise AssertionError("Target end time is not after the forecast origin")


def eligible_rows(df: pd.DataFrame, features: FeatureSet, include_macro: bool = True) -> pd.DataFrame:
    cols = list(dict.fromkeys(features.regime + features.transition + features.prediction))
    if not include_macro:
        macro_tokens = ("vix", "sp500", "dxy", "DGS", "dgs", "yield", "stale")
        cols = [c for c in cols if not any(tok in c for tok in macro_tokens)]
    mask = df[cols].notna().all(axis=1) & df["target"].notna()
    return df.loc[mask].copy().reset_index(drop=True)
