from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from .crossfit import RegimeSpec, fit_scaled_regime
from .regime import regime_entropy, transition_intensity


def invalid_full_sample_regime_features(
    df: pd.DataFrame,
    regime_cols: list[str],
    transition_cols: list[str],
    spec: RegimeSpec,
    mode: Literal["filtered", "smoothed"] = "filtered",
) -> pd.DataFrame:
    """Generate deliberately invalid regime features for leakage audits only.

    The regime model is fitted once on the complete supplied sample.  In ``filtered``
    mode, early probabilities therefore inherit future information through fitted
    parameters.  ``smoothed`` mode additionally conditions directly on future
    observations.  Neither output may be used for a valid forecast or model choice.
    """
    ordered = df.sort_values("bar_close").reset_index(drop=True)
    model, z_scaler, u_scaler, Z, _ = fit_scaled_regime(
        ordered, regime_cols, transition_cols, spec
    )
    U = u_scaler.transform(ordered[transition_cols]).to_numpy() if u_scaler is not None else None
    if mode == "filtered":
        q, _ = model.filter(Z, U)
    elif mode == "smoothed":
        q = model.smooth(Z, U)
    else:
        raise ValueError(mode)
    out = pd.DataFrame({"bar_close": ordered["bar_close"].to_numpy()})
    for k in range(q.shape[1]):
        out[f"regime_q{k+1}"] = q[:, k]
    out["regime_entropy"] = regime_entropy(q)
    out["regime_transition_intensity"] = transition_intensity(q)
    out["audit_mode"] = mode
    out["valid_for_forecasting"] = False
    return out


def probability_difference_summary(valid: pd.DataFrame, invalid: pd.DataFrame) -> pd.DataFrame:
    merged = valid.merge(invalid, on="bar_close", suffixes=("_valid", "_invalid"), how="inner")
    valid_cols = sorted(c for c in valid if c.startswith("regime_q"))
    rows = []
    for col in valid_cols:
        difference = merged[f"{col}_invalid"] - merged[f"{col}_valid"]
        rows.append({
            "state_probability": col,
            "n": len(difference),
            "mean_absolute_difference": float(np.mean(np.abs(difference))),
            "root_mean_squared_difference": float(np.sqrt(np.mean(np.square(difference)))),
            "max_absolute_difference": float(np.max(np.abs(difference))),
        })
    return pd.DataFrame(rows)
