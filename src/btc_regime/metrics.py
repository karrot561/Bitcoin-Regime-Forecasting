from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)

from .utils import clip_prob


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    y, p = np.asarray(y), clip_prob(p)
    ranks = pd.qcut(pd.Series(p), q=min(n_bins, len(np.unique(p))), duplicates="drop")
    frame = pd.DataFrame({"y": y, "p": p, "bin": ranks})
    grouped = frame.groupby("bin", observed=True)
    return float(sum(len(g) / len(frame) * abs(g["y"].mean() - g["p"].mean()) for _, g in grouped))


def calibration_intercept_slope(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    y = np.asarray(y, dtype=int)
    p = clip_prob(p)
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    z = logit(p).reshape(-1, 1)
    if np.ptp(z) < 1e-12:
        prevalence = np.clip(y.mean(), 1e-9, 1 - 1e-9)
        return float(logit(prevalence) - z[0, 0]), 0.0
    try:
        model = LogisticRegression(C=1e6, l1_ratio=0.0, solver="lbfgs", max_iter=1000).fit(z, y)
        return float(model.intercept_[0]), float(model.coef_[0, 0])
    except Exception:
        return np.nan, np.nan


def classification_metrics(y: np.ndarray, p: np.ndarray, threshold: float | np.ndarray = 0.5) -> dict[str, float]:
    y = np.asarray(y, dtype=int)
    p = clip_prob(p)
    threshold_array = np.asarray(threshold, dtype=float)
    pred = (p >= threshold_array).astype(int)
    intercept, slope = calibration_intercept_slope(y, p)
    out = {
        "n": int(len(y)),
        "positive_rate": float(y.mean()),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "ece_10": expected_calibration_error(y, p, 10),
        "threshold": float(np.mean(threshold_array)),
    }
    try:
        out["roc_auc"] = float(roc_auc_score(y, p))
    except ValueError:
        out["roc_auc"] = np.nan
    return out


def reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    y, p = np.asarray(y), clip_prob(p)
    bins = pd.qcut(pd.Series(p), q=min(n_bins, len(np.unique(p))), duplicates="drop")
    frame = pd.DataFrame({"target": y, "prob": p, "bin": bins})
    return frame.groupby("bin", observed=True).agg(n=("target", "size"), mean_probability=("prob", "mean"), observed_rate=("target", "mean")).reset_index()
