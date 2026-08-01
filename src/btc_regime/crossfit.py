from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from .preprocessing import RobustFoldPreprocessor
from .regime import (
    GaussianMixtureRegime,
    HiddenMarkovRegime,
    alignment_permutation,
    regime_entropy,
    state_signatures,
    transition_intensity,
)
from .utils import atomic_parquet, dataframe_sha256, get_logger, read_frame, stable_hash

LOGGER = get_logger(__name__)


@dataclass
class RegimeSpec:
    kind: Literal["gmm", "hmm", "nhhmm"]
    n_states: int
    emission: Literal["student", "gaussian"] = "student"
    transition_penalty: float = 0.1
    n_init: int = 5
    max_iter: int = 250
    seed: int = 17

    def key(self) -> str:
        return stable_hash(self.__dict__)


def make_regime_model(spec: RegimeSpec):
    if spec.kind == "gmm":
        return GaussianMixtureRegime(spec.n_states, seed=spec.seed, n_init=spec.n_init)
    return HiddenMarkovRegime(
        n_states=spec.n_states,
        kind=spec.kind,
        emission=spec.emission,
        transition_penalty=spec.transition_penalty,
        max_iter=spec.max_iter,
        seed=spec.seed,
    )


def fit_scaled_regime(
    fit_df: pd.DataFrame,
    regime_cols: list[str],
    transition_cols: list[str],
    spec: RegimeSpec,
) -> tuple[Any, RobustFoldPreprocessor, RobustFoldPreprocessor | None, np.ndarray, np.ndarray]:
    z_scaler = RobustFoldPreprocessor().fit(fit_df[regime_cols])
    Z = z_scaler.transform(fit_df[regime_cols]).to_numpy()
    u_scaler = None
    U = None
    if spec.kind == "nhhmm":
        u_scaler = RobustFoldPreprocessor().fit(fit_df[transition_cols])
        U = u_scaler.transform(fit_df[transition_cols]).to_numpy()
    model = make_regime_model(spec).fit(Z, U, n_init=spec.n_init) if spec.kind != "gmm" else make_regime_model(spec).fit(Z)
    q_fit, _ = model.filter(Z, U)
    return model, z_scaler, u_scaler, Z, q_fit


def select_regime_spec(
    full_train: pd.DataFrame,
    inner_folds: list[Any],
    regime_cols: list[str],
    transition_cols: list[str],
    kind: str,
    k_grid: list[int],
    penalty_grid: list[float],
    emission: str,
    n_init: int,
    max_iter: int,
    seed: int,
) -> tuple[RegimeSpec, pd.DataFrame]:
    """Select state count/transition penalty using only one-step regime predictive NLL."""
    rows = []
    penalties = penalty_grid if kind == "nhhmm" else [0.0]
    for K in k_grid:
        for penalty in penalties:
            fold_scores = []
            fold_bics = []
            fold_min_occupancy = []
            fold_convergence = []
            valid = True
            for fold in inner_folds:
                tr = full_train[(full_train["bar_close"] >= fold.train_start) & (full_train["bar_close"] < fold.train_end)].copy()
                va = full_train[(full_train["bar_close"] >= fold.test_start) & (full_train["bar_close"] < fold.test_end)].copy()
                if len(tr) < 500 or len(va) < 50:
                    continue
                spec = RegimeSpec(kind=kind, n_states=K, emission=emission, transition_penalty=penalty, n_init=n_init, max_iter=max_iter, seed=seed)
                try:
                    model, zs, us, _, _ = fit_scaled_regime(tr, regime_cols, transition_cols, spec)
                    Zv = zs.transform(va[regime_cols]).to_numpy()
                    Uv = us.transform(va[transition_cols]).to_numpy() if us is not None else None
                    fold_scores.append(model.score_predictive(Zv, Uv, getattr(model, "last_alpha_", None)))
                    Ztr = zs.transform(tr[regime_cols]).to_numpy()
                    Utr = None if us is None else us.transform(tr[transition_cols]).to_numpy()
                    fold_bics.append(float(model.bic(Ztr) if kind == "gmm" else model.bic(Ztr, Utr)))
                    occupancy = model.occupancy_ if hasattr(model, "occupancy_") else model.occupancy(Ztr, Utr)
                    fold_min_occupancy.append(float(np.min(occupancy)))
                    fold_convergence.append(bool(getattr(model, "converged_", True)))
                except Exception as exc:
                    LOGGER.warning("Regime selection failed for %s K=%d penalty=%g: %s", kind, K, penalty, exc)
                    valid = False
                    break
            mean_score = float(np.mean(fold_scores)) if fold_scores and valid else np.inf
            se = float(np.std(fold_scores, ddof=1) / np.sqrt(len(fold_scores))) if len(fold_scores) > 1 else np.nan
            rows.append({
                "kind": kind, "K": K, "penalty": penalty,
                "mean_nll": mean_score, "se_nll": se, "n_folds": len(fold_scores),
                "mean_bic": float(np.mean(fold_bics)) if fold_bics else np.nan,
                "minimum_state_occupancy": float(np.min(fold_min_occupancy)) if fold_min_occupancy else np.nan,
                "all_folds_converged": bool(all(fold_convergence)) if fold_convergence else False,
                "valid": valid,
            })
    table = pd.DataFrame(rows).sort_values(["mean_nll", "K", "penalty"]).reset_index(drop=True)
    finite = table[np.isfinite(table["mean_nll"])].copy()
    if finite.empty:
        raise RuntimeError(f"No valid {kind} regime candidate")
    best = finite.iloc[0]
    best_se = 0.0 if pd.isna(best["se_nll"]) else float(best["se_nll"])
    eligible = finite[finite["mean_nll"] <= float(best["mean_nll"]) + best_se]
    chosen = eligible.sort_values(["K", "mean_nll", "penalty"]).iloc[0]
    return RegimeSpec(
        kind=kind,
        n_states=int(chosen["K"]),
        emission=emission,
        transition_penalty=float(chosen["penalty"]),
        n_init=n_init,
        max_iter=max_iter,
        seed=seed,
    ), table


def _signature_indices(regime_cols: list[str]) -> list[int]:
    desired = ["r_1", "log_rv", "illiquidity_rz_126", "basis_rz_126", "funding_rz_126"]
    return [regime_cols.index(c) for c in desired if c in regime_cols]


def _regime_output(times: pd.Series, q: np.ndarray, kind: str, previous_q: np.ndarray | None = None) -> pd.DataFrame:
    out = pd.DataFrame({"bar_close": pd.to_datetime(times, utc=True)})
    for k in range(q.shape[1]):
        out[f"regime_q{k+1}"] = q[:, k]
    out["regime_entropy"] = regime_entropy(q)
    out["regime_transition_intensity"] = transition_intensity(q, previous_q)
    out["regime_kind"] = kind
    return out


def crossfit_regime_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    regime_cols: list[str],
    transition_cols: list[str],
    spec: RegimeSpec,
    initialization_days: int = 365,
    cache_dir: str | Path | None = None,
    cache_key_extra: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Generate leakage-safe quarterly cross-fitted training and frozen-parameter test states."""
    train_df = train_df.sort_values("bar_close").reset_index(drop=True)
    test_df = test_df.sort_values("bar_close").reset_index(drop=True)
    fingerprint_columns = list(dict.fromkeys(["bar_close", *regime_cols, *transition_cols]))
    cache_key = stable_hash({
        "spec": spec.__dict__,
        "train_start": str(train_df["bar_close"].min()),
        "train_end": str(train_df["bar_close"].max()),
        "test_start": str(test_df["bar_close"].min()),
        "test_end": str(test_df["bar_close"].max()),
        "train_fingerprint": dataframe_sha256(train_df, fingerprint_columns),
        "test_fingerprint": dataframe_sha256(test_df, fingerprint_columns),
        "extra": cache_key_extra or {},
    })
    if cache_dir:
        cache_dir = Path(cache_dir)
        train_cache = cache_dir / f"crossfit_train_{cache_key}.parquet"
        test_cache = cache_dir / f"crossfit_test_{cache_key}.parquet"
        metadata_cache = cache_dir / f"crossfit_metadata_{cache_key}.json"
        if train_cache.exists() and test_cache.exists():
            cached_metadata: dict[str, Any] = {"cache_key": cache_key, "cached": True, "test_mean_predictive_nll": float("nan")}
            if metadata_cache.exists():
                with metadata_cache.open("r", encoding="utf-8") as handle:
                    cached_metadata.update(json.load(handle))
                cached_metadata["cached"] = True
            return read_frame(train_cache), read_frame(test_cache), cached_metadata

    init_end = train_df["bar_close"].min() + pd.Timedelta(days=initialization_days)
    quarter_anchor = pd.Timestamp(year=init_end.year, month=((init_end.month - 1) // 3) * 3 + 1, day=1, tz="UTC")
    quarter_starts = pd.date_range(quarter_anchor, train_df["bar_close"].max() + pd.Timedelta(seconds=1), freq="QS")
    outputs = []
    reference_signature = None
    last_signature = None
    diagnostics = []
    sig_idx = _signature_indices(regime_cols)

    for qstart in quarter_starts:
        block_start = max(qstart, init_end)
        block_end = qstart + pd.DateOffset(months=3)
        fit = train_df[train_df["bar_close"] < block_start].copy()
        block = train_df[(train_df["bar_close"] >= block_start) & (train_df["bar_close"] < block_end)].copy()
        if len(block) == 0:
            continue
        if len(fit) < 500:
            raise RuntimeError(f"Insufficient regime initialization observations before {block_start}")
        model, zs, us, Zfit, qfit = fit_scaled_regime(fit, regime_cols, transition_cols, spec)
        signature = state_signatures(fit[regime_cols].to_numpy(), qfit, sig_idx)
        if reference_signature is not None:
            perm = alignment_permutation(signature, reference_signature)
            model.reorder_states(perm)
            qfit = qfit[:, perm]
            signature = signature[perm]
        else:
            # First fit uses deterministic ordering by return, then volatility.
            order = np.lexsort((signature[:, 1] if signature.shape[1] > 1 else np.zeros(spec.n_states), signature[:, 0]))
            model.reorder_states(order)
            qfit = qfit[:, order]
            signature = signature[order]
        reference_signature = signature
        last_signature = signature
        Zb = zs.transform(block[regime_cols]).to_numpy()
        Ub = us.transform(block[transition_cols]).to_numpy() if us is not None else None
        initial_alpha = getattr(model, "last_alpha_", None)
        qb, logpred = model.filter(Zb, Ub, initial_alpha)
        outputs.append(_regime_output(block["bar_close"], qb, spec.kind, initial_alpha))
        diagnostics.append({
            "block_start": block_start, "block_end": block_end, "fit_rows": len(fit), "block_rows": len(block),
            "mean_predictive_nll": float(-np.mean(logpred)), "min_occupancy": float(qfit.mean(axis=0).min()),
            "converged": bool(getattr(model, "converged_", True)), "iterations": int(getattr(model, "n_iter_", 0)),
        })
    if not outputs:
        raise RuntimeError("No cross-fitting blocks were generated")
    train_regime = pd.concat(outputs, ignore_index=True).sort_values("bar_close")

    # Final outer-train fit, aligned to the latest historical signature, then frozen test filtering.
    model, zs, us, Zfit, qfit = fit_scaled_regime(train_df, regime_cols, transition_cols, spec)
    final_signature = state_signatures(train_df[regime_cols].to_numpy(), qfit, sig_idx)
    if last_signature is not None:
        perm = alignment_permutation(final_signature, last_signature)
        model.reorder_states(perm)
        qfit = qfit[:, perm]
        final_signature = final_signature[perm]
    Ztest = zs.transform(test_df[regime_cols]).to_numpy()
    Utest = us.transform(test_df[transition_cols]).to_numpy() if us is not None else None
    initial_alpha = getattr(model, "last_alpha_", None)
    qtest, test_logpred = model.filter(Ztest, Utest, initial_alpha)
    test_regime = _regime_output(test_df["bar_close"], qtest, spec.kind, initial_alpha)

    metadata = {
        "cache_key": cache_key,
        "cached": False,
        "spec": spec.__dict__,
        "crossfit_blocks": diagnostics,
        "test_mean_predictive_nll": float(-np.mean(test_logpred)),
        "test_q": qtest,
        "train_signature": final_signature,
        "model": model,
    }
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
        atomic_parquet(train_regime, train_cache)
        atomic_parquet(test_regime, test_cache)
        serializable_metadata = {
            "cache_key": cache_key,
            "cached": False,
            "spec": spec.__dict__,
            "crossfit_blocks": diagnostics,
            "test_mean_predictive_nll": float(-np.mean(test_logpred)),
            "train_signature": final_signature.tolist(),
        }
        with metadata_cache.open("w", encoding="utf-8") as handle:
            json.dump(serializable_metadata, handle, indent=2, default=str)
    return train_regime, test_regime, metadata
