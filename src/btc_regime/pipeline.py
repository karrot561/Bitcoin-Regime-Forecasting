from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .calibration import ProbabilityCalibrator
from .config import config_hash as compute_config_hash
from .crossfit import crossfit_regime_features, select_regime_spec
from .metrics import classification_metrics
from .economic import select_probability_band, summarize_economic_predictions
from .lstm import tune_lstm_robustness
from .provenance import write_completion_manifest, write_run_provenance
from .models import (
    choose_classification_threshold,
    fit_naive_baselines,
    tune_elastic_logistic,
    tune_lightgbm,
    tune_partial_pool,
)
from .splits import inner_validation_folds, quarterly_outer_folds, split_frame
from .statistics import diebold_mariano, holm_adjust, pointwise_log_loss, stationary_bootstrap_ci
from .utils import atomic_parquet, ensure_dirs, get_logger, read_frame, stable_hash

LOGGER = get_logger(__name__)


_FOLD_TABLES = {
    "predictions": "predictions.parquet",
    "tuning": "tuning.parquet",
    "regime_selection": "regime_selection.parquet",
    "diagnostics": "diagnostics.parquet",
    "regime_probabilities": "regime_probabilities.parquet",
}


def _prepare_results_directory(cfg: dict[str, Any]) -> tuple[Path, bool]:
    """Prepare a result directory without permitting cross-configuration contamination."""
    results_dir = Path(cfg["paths"]["results_dir"])
    execution_cfg = cfg.get("execution", {})
    overwrite = bool(execution_cfg.get("overwrite", False))
    resume = bool(execution_cfg.get("resume", True))

    if overwrite and results_dir.exists():
        shutil.rmtree(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = results_dir / "run_manifest.json"
    if manifest_path.exists() and not overwrite:
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(
                f"Existing run manifest is unreadable: {manifest_path}. "
                "Repair it or set execution.overwrite=true for a deliberate fresh run."
            ) from exc
        previous_hash = existing.get("config_hash")
        if previous_hash and previous_hash != cfg.get("config_hash"):
            raise RuntimeError(
                "The configured results directory already belongs to a different configuration "
                f"({previous_hash} != {cfg.get('config_hash')}). Choose a new results_dir or set "
                "execution.overwrite=true deliberately."
            )
    else:
        write_run_provenance(cfg, results_dir)
    return results_dir, resume


def _load_completed_fold(fold_dir: Path, config_hash: str) -> dict[str, pd.DataFrame] | None:
    marker = fold_dir / "COMPLETE.json"
    if not marker.exists():
        return None
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Unreadable fold checkpoint marker: {marker}") from exc
    if payload.get("config_hash") != config_hash:
        raise RuntimeError(
            f"Fold checkpoint {fold_dir.name} was created by a different configuration. "
            "Use a clean results directory or execution.overwrite=true."
        )
    loaded: dict[str, pd.DataFrame] = {}
    for key, filename in _FOLD_TABLES.items():
        path = fold_dir / filename
        loaded[key] = read_frame(path) if path.exists() else pd.DataFrame()
    if loaded["predictions"].empty:
        raise RuntimeError(f"Completed fold checkpoint has no predictions: {fold_dir}")
    return loaded


def _persist_fold_checkpoint(
    fold_dir: Path, config_hash: str, tables: dict[str, pd.DataFrame], metadata: dict[str, Any]
) -> None:
    """Atomically mark a fold complete only after all fold outputs have been written."""
    fold_dir.mkdir(parents=True, exist_ok=True)
    for key, filename in _FOLD_TABLES.items():
        frame = tables.get(key, pd.DataFrame())
        path = fold_dir / filename
        if not frame.empty:
            atomic_parquet(frame, path)
        elif path.exists():
            path.unlink()
    marker = fold_dir / "COMPLETE.json"
    tmp = marker.with_suffix(".json.tmp")
    payload = {"config_hash": config_hash, **metadata}
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(marker)


def _append_prediction_rows(
    store: list[pd.DataFrame],
    test: pd.DataFrame,
    probability: np.ndarray,
    model_name: str,
    fold_name: str,
    is_holdout: bool,
    train_end: pd.Timestamp,
    config_hash: str,
    threshold: float,
    calibration: str,
    extra: dict[str, Any] | None = None,
) -> None:
    out = pd.DataFrame({
        "bar_close": test["bar_close"].to_numpy(),
        "label_end_time": test["label_end_time"].to_numpy(),
        "target": test["target"].astype(int).to_numpy(),
        "forward_return_4h": test["forward_return_4h"].to_numpy(),
        "open_to_open_forward": test["open_to_open_forward"].to_numpy(),
        "probability": np.asarray(probability, dtype=float),
        "model": model_name,
        "fold": fold_name,
        "is_holdout": is_holdout,
        "training_cutoff": train_end,
        "config_hash": config_hash,
        "threshold": threshold,
        "calibration": calibration,
    })
    if extra:
        for key, value in extra.items():
            out[key] = value
    store.append(out)


def _economic_tau_map(
    validation: pd.DataFrame | None, validation_probability: np.ndarray | None, economic_cfg: dict[str, Any]
) -> dict[str, float]:
    costs = list(economic_cfg.get("costs_bps", [5, 10, 20]))
    tau_grid = list(economic_cfg.get("tau_grid", [0.0, 0.025, 0.05, 0.075, 0.10]))
    if validation is None or validation_probability is None or len(validation) == 0:
        return {f"economic_tau_{int(cost)}bps": 0.0 for cost in costs}
    returns = validation["open_to_open_forward"].to_numpy(float)
    output: dict[str, float] = {}
    for cost in costs:
        tau, _ = select_probability_band(validation_probability, returns, float(cost), tau_grid)
        output[f"economic_tau_{int(cost)}bps"] = tau
    return output


def _predict_with_optional_calibration(
    fitted, test: pd.DataFrame, allow_calibration: bool, economic_cfg: dict[str, Any]
) -> tuple[np.ndarray, float, str, dict[str, float]]:
    raw = fitted.predict_proba(test)
    validation = fitted.validation_predictions
    threshold = 0.5
    calibrator = ProbabilityCalibrator("raw")
    validation_probability = None
    if validation is not None and len(validation):
        if allow_calibration:
            calibrator.fit(validation["target"].to_numpy(), validation["prob"].to_numpy())
        validation_probability = calibrator.transform(validation["prob"].to_numpy())
        threshold = choose_classification_threshold(
            validation["target"].to_numpy(), validation_probability
        )
    taus = _economic_tau_map(validation, validation_probability, economic_cfg)
    return calibrator.transform(raw), threshold, calibrator.method, taus




def _calibrate_validation_predictions(
    raw_probability: np.ndarray, validation: pd.DataFrame, economic_cfg: dict[str, Any],
    allow_calibration: bool = True,
) -> tuple[np.ndarray, float, str, dict[str, float]]:
    calibrator = ProbabilityCalibrator("raw")
    if allow_calibration:
        calibrator.fit(validation["target"].to_numpy(), validation["prob"].to_numpy())
    validation_probability = calibrator.transform(validation["prob"].to_numpy())
    threshold = choose_classification_threshold(
        validation["target"].to_numpy(), validation_probability
    )
    taus = _economic_tau_map(validation, validation_probability, economic_cfg)
    return calibrator.transform(raw_probability), threshold, calibrator.method, taus

def run_experiment(
    cfg: dict[str, Any],
    dataset: pd.DataFrame | None = None,
    feature_manifest: dict[str, Any] | None = None,
) -> dict[str, pd.DataFrame]:
    """Run the leakage-safe quarterly experiment and persist immutable predictions."""
    cfg["config_hash"] = compute_config_hash(cfg)
    paths = cfg["paths"]
    ensure_dirs(paths["cache_dir"])
    results_dir, resume = _prepare_results_directory(cfg)
    if dataset is None:
        dataset = read_frame(Path(paths["processed_dir"]) / "model_dataset.parquet")
    if feature_manifest is None:
        with (Path(paths["processed_dir"]) / "feature_manifest.json").open("r", encoding="utf-8") as f:
            feature_manifest = json.load(f)
    df = dataset.sort_values("bar_close").reset_index(drop=True)
    feature_cfg = cfg.get("features", {})
    prediction_cols = list(feature_manifest["prediction"])
    if not feature_cfg.get("include_macro_prediction", True):
        macro_tokens = ("vix", "sp500", "dxy", "DGS", "dgs", "yield", "stale")
        prediction_cols = [c for c in prediction_cols if not any(token in c for token in macro_tokens)]
    regime_cols = list(feature_cfg.get("regime_columns") or feature_manifest["regime"])
    transition_cols = list(feature_cfg.get("transition_columns") or feature_manifest["transition"])
    interaction_cols = [c for c in feature_manifest["interaction"] if c in prediction_cols]
    required_columns = set(prediction_cols + regime_cols + transition_cols + interaction_cols)
    missing_columns = sorted(required_columns.difference(df.columns))
    if missing_columns:
        raise KeyError(f"Configured features are absent from the dataset: {missing_columns}")

    validation_cfg = cfg["validation"]
    folds = quarterly_outer_folds(
        validation_cfg["supervised_start"], validation_cfg["development_start"], validation_cfg["development_end"],
        validation_cfg["holdout_start"], validation_cfg["holdout_end"],
    )
    if validation_cfg.get("max_outer_folds"):
        folds = folds[: int(validation_cfg["max_outer_folds"])]
    run_development = bool(validation_cfg.get("run_development_folds", True))
    run_holdout = bool(validation_cfg.get("run_locked_holdout", False))
    if run_holdout:
        required_phrase = str(validation_cfg.get("holdout_unlock_phrase", "I_HAVE_FROZEN_THE_DESIGN"))
        supplied_phrase = os.getenv("BTC_REGIME_HOLDOUT_UNLOCK", "")
        if supplied_phrase != required_phrase:
            raise RuntimeError(
                "Locked holdout execution was requested, but the explicit unlock phrase was not supplied. "
                "Freeze all development choices, then set the BTC_REGIME_HOLDOUT_UNLOCK environment variable "
                "to the phrase declared in the configuration."
            )
        development_manifest_path = cfg.get("execution", {}).get("development_manifest_path")
        if development_manifest_path:
            manifest_path = Path(development_manifest_path)
            if not manifest_path.exists():
                raise RuntimeError(
                    f"Locked holdout requires a completed development manifest: {manifest_path}"
                )
            development_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if development_manifest.get("config_hash") != cfg["config_hash"]:
                raise RuntimeError(
                    "The locked-holdout configuration does not match the completed development run "
                    f"({development_manifest.get('config_hash')} != {cfg['config_hash']})."
                )

    predictions: list[pd.DataFrame] = []
    tuning_tables: list[pd.DataFrame] = []
    regime_tables: list[pd.DataFrame] = []
    fold_diagnostics = []
    regime_feature_tables: list[pd.DataFrame] = []
    seed = int(cfg["seeds"]["global"])
    model_cfg = cfg["models"]
    regime_cfg = cfg["regime"]
    economic_cfg = cfg.get("economic", {"costs_bps": [5, 10, 20], "tau_grid": [0.0, 0.025, 0.05, 0.075, 0.10]})

    for fold in folds:
        if not fold.is_holdout and not run_development:
            LOGGER.info("Development fold %s skipped by configuration.", fold.name)
            continue
        if fold.is_holdout and not run_holdout:
            LOGGER.info("Locked holdout fold %s skipped. Set validation.run_locked_holdout=true only after freezing development decisions.", fold.name)
            continue

        fold_dir = results_dir / "folds" / fold.name
        if resume:
            checkpoint = _load_completed_fold(fold_dir, cfg["config_hash"])
            if checkpoint is not None:
                predictions.append(checkpoint["predictions"])
                if not checkpoint["tuning"].empty:
                    tuning_tables.append(checkpoint["tuning"])
                if not checkpoint["regime_selection"].empty:
                    regime_tables.append(checkpoint["regime_selection"])
                if not checkpoint["diagnostics"].empty:
                    fold_diagnostics.extend(checkpoint["diagnostics"].to_dict("records"))
                if not checkpoint["regime_probabilities"].empty:
                    regime_feature_tables.append(checkpoint["regime_probabilities"])
                LOGGER.info("Loaded completed fold %s from checkpoint.", fold.name)
                continue

        fold_start = {
            "predictions": len(predictions),
            "tuning": len(tuning_tables),
            "regime_selection": len(regime_tables),
            "diagnostics": len(fold_diagnostics),
            "regime_probabilities": len(regime_feature_tables),
        }
        train, test = split_frame(df, fold)
        if len(train) < 500 or len(test) == 0:
            LOGGER.warning("Skipping %s due to insufficient rows", fold.name)
            continue
        inner = inner_validation_folds(fold.train_start, fold.train_end, int(validation_cfg.get("inner_quarters", 3)))
        LOGGER.info("Outer fold %s: %d training rows, %d test rows", fold.name, len(train), len(test))

        # Naive baselines.
        for name, p in fit_naive_baselines(train, test).items():
            naive_taus = {f"economic_tau_{int(cost)}bps": 0.0 for cost in economic_cfg.get("costs_bps", [5, 10, 20])}
            _append_prediction_rows(
                predictions, test, p, name, fold.name, fold.is_holdout, fold.train_end,
                cfg["config_hash"], 0.5, "raw", naive_taus,
            )

        # Full-sample no-regime logistic benchmark.
        if model_cfg["elasticnet"].get("enabled", True):
            base_fit, tune = tune_elastic_logistic(
                train, prediction_cols, inner,
                model_cfg["elasticnet"]["C_grid"], model_cfg["elasticnet"]["l1_ratio_grid"], seed,
            )
            p, threshold, calibration, taus = _predict_with_optional_calibration(base_fit, test, True, economic_cfg)
            _append_prediction_rows(predictions, test, p, "elasticnet_global", fold.name, fold.is_holdout, fold.train_end, cfg["config_hash"], threshold, calibration, taus)
            tune["fold"], tune["model"] = fold.name, "elasticnet_global"
            tuning_tables.append(tune)

        if model_cfg["lightgbm"].get("enabled", True):
            lgb_fit, tune = tune_lightgbm(
                train, prediction_cols, inner, model_cfg["lightgbm"]["search_space"],
                int(model_cfg["lightgbm"].get("n_trials", 24)), seed,
            )
            p, threshold, calibration, taus = _predict_with_optional_calibration(lgb_fit, test, True, economic_cfg)
            _append_prediction_rows(predictions, test, p, "lightgbm_global", fold.name, fold.is_holdout, fold.train_end, cfg["config_hash"], threshold, calibration, taus)
            tune["fold"], tune["model"] = fold.name, "lightgbm_global"
            tuning_tables.append(tune)

        lstm_cfg = model_cfg.get("lstm", {})
        if lstm_cfg.get("enabled", False):
            raw_p, val_pred, tune = tune_lstm_robustness(
                train, test, prediction_cols, inner, list(lstm_cfg["learning_rate_grid"]),
                list(cfg["seeds"].get("lstm", [seed])),
                sequence_length=int(lstm_cfg.get("sequence_length", 42)),
                hidden_size=int(lstm_cfg.get("hidden_size", 32)),
                dropout=float(lstm_cfg.get("dropout", 0.1)),
                batch_size=int(lstm_cfg.get("batch_size", 128)),
                max_epochs=int(lstm_cfg.get("max_epochs", 50)),
                patience=int(lstm_cfg.get("patience", 7)),
            )
            p, threshold, calibration, taus = _calibrate_validation_predictions(raw_p, val_pred, economic_cfg, True)
            _append_prediction_rows(
                predictions, test, p, "lstm_global", fold.name, fold.is_holdout,
                fold.train_end, cfg["config_hash"], threshold, calibration, taus,
            )
            tune["fold"], tune["model"] = fold.name, "lstm_global"
            tuning_tables.append(tune)

        # Regime-aware matched comparisons.
        for kind in regime_cfg["kinds"]:
            spec, selection = select_regime_spec(
                train, inner, regime_cols, transition_cols, kind,
                list(regime_cfg["k_grid"]), list(regime_cfg["transition_penalty_grid"]), regime_cfg["emission"],
                int(regime_cfg["n_init"][kind]), int(regime_cfg["max_iter"]), seed,
            )
            selection["fold"], selection["regime_kind"] = fold.name, kind
            regime_tables.append(selection)
            train_reg, test_reg, meta = crossfit_regime_features(
                train, test, regime_cols, transition_cols, spec,
                initialization_days=int(regime_cfg.get("initialization_days", 365)),
                cache_dir=Path(paths["cache_dir"]) / "regime_features",
                cache_key_extra={"fold": fold.name, "config": cfg["config_hash"]},
            )
            for split_name, regime_frame in (("crossfit_train", train_reg), ("outer_test", test_reg)):
                audit_frame = regime_frame.copy()
                audit_frame["fold"] = fold.name
                audit_frame["split"] = split_name
                audit_frame["K"] = spec.n_states
                regime_feature_tables.append(audit_frame)
            enriched_train = train.merge(train_reg.drop(columns=["regime_kind"]), on="bar_close", how="inner")
            enriched_test = test.merge(test_reg.drop(columns=["regime_kind"]), on="bar_close", how="inner")
            if len(enriched_test) != len(test):
                raise AssertionError(f"Regime test join lost rows in {fold.name}/{kind}: {len(test)} -> {len(enriched_test)}")
            q_cols_all = sorted([c for c in enriched_train if c.startswith("regime_q")], key=lambda c: int(c.replace("regime_q", "")))
            augmentation_cols = q_cols_all[:-1] + ["regime_entropy", "regime_transition_intensity"]
            matched_inner = inner_validation_folds(enriched_train["bar_close"].min(), fold.train_end, int(validation_cfg.get("inner_quarters", 3)))

            if model_cfg["elasticnet"].get("enabled", True):
                matched_fit, tune = tune_elastic_logistic(
                    enriched_train, prediction_cols, matched_inner,
                    model_cfg["elasticnet"]["C_grid"], model_cfg["elasticnet"]["l1_ratio_grid"], seed,
                )
                p, threshold, calibration, taus = _predict_with_optional_calibration(matched_fit, enriched_test, True, economic_cfg)
                _append_prediction_rows(predictions, enriched_test, p, f"elasticnet_{kind}_matched_base", fold.name, fold.is_holdout, fold.train_end, cfg["config_hash"], threshold, calibration, {"K": spec.n_states, **taus})
                tune["fold"], tune["model"] = fold.name, f"elasticnet_{kind}_matched_base"
                tuning_tables.append(tune)

                aug_fit, tune = tune_elastic_logistic(
                    enriched_train, prediction_cols + augmentation_cols, matched_inner,
                    model_cfg["elasticnet"]["C_grid"], model_cfg["elasticnet"]["l1_ratio_grid"], seed,
                )
                p, threshold, calibration, taus = _predict_with_optional_calibration(aug_fit, enriched_test, True, economic_cfg)
                _append_prediction_rows(predictions, enriched_test, p, f"elasticnet_{kind}_augmented", fold.name, fold.is_holdout, fold.train_end, cfg["config_hash"], threshold, calibration, {"K": spec.n_states, **taus})
                tune["fold"], tune["model"] = fold.name, f"elasticnet_{kind}_augmented"
                tuning_tables.append(tune)

                representation_cfg = model_cfg.get("representation_ablation", {})
                if representation_cfg.get("enabled", False):
                    regime_only_fit, tune = tune_elastic_logistic(
                        enriched_train, augmentation_cols, matched_inner,
                        model_cfg["elasticnet"]["C_grid"], model_cfg["elasticnet"]["l1_ratio_grid"], seed,
                    )
                    p, threshold, calibration, taus = _predict_with_optional_calibration(
                        regime_only_fit, enriched_test, True, economic_cfg
                    )
                    _append_prediction_rows(
                        predictions, enriched_test, p, f"elasticnet_{kind}_regime_only",
                        fold.name, fold.is_holdout, fold.train_end, cfg["config_hash"],
                        threshold, calibration, {"K": spec.n_states, **taus},
                    )
                    tune["fold"], tune["model"] = fold.name, f"elasticnet_{kind}_regime_only"
                    tuning_tables.append(tune)

                if kind in model_cfg["partial_pool"].get("regime_kinds", ["nhhmm"]) and model_cfg["partial_pool"].get("enabled", True):
                    pp_fit, tune = tune_partial_pool(
                        enriched_train, prediction_cols, interaction_cols, q_cols_all, matched_inner,
                        model_cfg["partial_pool"]["lambda_grid"], model_cfg["partial_pool"]["l1_ratio_grid"],
                        model_cfg["partial_pool"]["gamma_grid"], seed,
                    )
                    p, threshold, calibration, taus = _predict_with_optional_calibration(pp_fit, enriched_test, True, economic_cfg)
                    _append_prediction_rows(predictions, enriched_test, p, f"partial_pool_{kind}", fold.name, fold.is_holdout, fold.train_end, cfg["config_hash"], threshold, calibration, {"K": spec.n_states, **taus})
                    tune["fold"], tune["model"] = fold.name, f"partial_pool_{kind}"
                    tuning_tables.append(tune)

            if model_cfg["lightgbm"].get("enabled", True):
                matched_fit, tune = tune_lightgbm(
                    enriched_train, prediction_cols, matched_inner, model_cfg["lightgbm"]["search_space"],
                    int(model_cfg["lightgbm"].get("n_trials", 24)), seed,
                )
                p, threshold, calibration, taus = _predict_with_optional_calibration(matched_fit, enriched_test, True, economic_cfg)
                _append_prediction_rows(predictions, enriched_test, p, f"lightgbm_{kind}_matched_base", fold.name, fold.is_holdout, fold.train_end, cfg["config_hash"], threshold, calibration, {"K": spec.n_states, **taus})
                tune["fold"], tune["model"] = fold.name, f"lightgbm_{kind}_matched_base"
                tuning_tables.append(tune)

                aug_fit, tune = tune_lightgbm(
                    enriched_train, prediction_cols + augmentation_cols, matched_inner, model_cfg["lightgbm"]["search_space"],
                    int(model_cfg["lightgbm"].get("n_trials", 24)), seed,
                )
                p, threshold, calibration, taus = _predict_with_optional_calibration(aug_fit, enriched_test, True, economic_cfg)
                _append_prediction_rows(predictions, enriched_test, p, f"lightgbm_{kind}_augmented", fold.name, fold.is_holdout, fold.train_end, cfg["config_hash"], threshold, calibration, {"K": spec.n_states, **taus})
                tune["fold"], tune["model"] = fold.name, f"lightgbm_{kind}_augmented"
                tuning_tables.append(tune)

            if (
                lstm_cfg.get("enabled", False)
                and kind in lstm_cfg.get("regime_kinds", ["nhhmm"])
            ):
                raw_p, val_pred, tune = tune_lstm_robustness(
                    enriched_train, enriched_test, prediction_cols + augmentation_cols,
                    matched_inner, list(lstm_cfg["learning_rate_grid"]),
                    list(cfg["seeds"].get("lstm", [seed])),
                    sequence_length=int(lstm_cfg.get("sequence_length", 42)),
                    hidden_size=int(lstm_cfg.get("hidden_size", 32)),
                    dropout=float(lstm_cfg.get("dropout", 0.1)),
                    batch_size=int(lstm_cfg.get("batch_size", 128)),
                    max_epochs=int(lstm_cfg.get("max_epochs", 50)),
                    patience=int(lstm_cfg.get("patience", 7)),
                )
                p, threshold, calibration, taus = _calibrate_validation_predictions(raw_p, val_pred, economic_cfg, True)
                _append_prediction_rows(
                    predictions, enriched_test, p, f"lstm_{kind}_augmented",
                    fold.name, fold.is_holdout, fold.train_end, cfg["config_hash"],
                    threshold, calibration, {"K": spec.n_states, **taus},
                )
                tune["fold"], tune["model"] = fold.name, f"lstm_{kind}_augmented"
                tuning_tables.append(tune)

            q_train = enriched_train[q_cols_all].to_numpy(float)
            effective_n = np.square(q_train.sum(axis=0)) / np.clip(np.square(q_train).sum(axis=0), 1e-12, None)
            fold_diagnostics.append({
                "fold": fold.name, "regime_kind": kind, "K": spec.n_states, "transition_penalty": spec.transition_penalty,
                "crossfit_cache_key": meta["cache_key"], "test_regime_nll": meta["test_mean_predictive_nll"],
                "train_rows": len(enriched_train), "test_rows": len(enriched_test),
                "min_train_state_occupancy": float(q_train.mean(axis=0).min()),
                "min_train_state_effective_n": float(effective_n.min()),
                "mean_train_regime_entropy": float(enriched_train["regime_entropy"].mean()),
                "mean_test_regime_entropy": float(enriched_test["regime_entropy"].mean()),
            })

        # Fold-level checkpoint: a COMPLETE marker is written only after every table succeeds.
        fold_prediction = pd.concat(predictions[fold_start["predictions"]:], ignore_index=True)
        fold_tuning = (
            pd.concat(tuning_tables[fold_start["tuning"]:], ignore_index=True)
            if len(tuning_tables) > fold_start["tuning"] else pd.DataFrame()
        )
        fold_regime = (
            pd.concat(regime_tables[fold_start["regime_selection"]:], ignore_index=True)
            if len(regime_tables) > fold_start["regime_selection"] else pd.DataFrame()
        )
        fold_diag = pd.DataFrame(fold_diagnostics[fold_start["diagnostics"]:])
        fold_probs = (
            pd.concat(regime_feature_tables[fold_start["regime_probabilities"]:], ignore_index=True)
            if len(regime_feature_tables) > fold_start["regime_probabilities"] else pd.DataFrame()
        )
        _persist_fold_checkpoint(
            fold_dir, cfg["config_hash"],
            {
                "predictions": fold_prediction,
                "tuning": fold_tuning,
                "regime_selection": fold_regime,
                "diagnostics": fold_diag,
                "regime_probabilities": fold_probs,
            },
            {
                "fold": fold.name,
                "is_holdout": fold.is_holdout,
                "training_cutoff": fold.train_end,
                "test_start": fold.test_start,
                "test_end": fold.test_end,
                "prediction_rows": len(fold_prediction),
            },
        )
        LOGGER.info("Completed and checkpointed fold %s", fold.name)

    prediction_df = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()
    tuning_df = pd.concat(tuning_tables, ignore_index=True) if tuning_tables else pd.DataFrame()
    regime_df = pd.concat(regime_tables, ignore_index=True) if regime_tables else pd.DataFrame()
    diagnostics_df = pd.DataFrame(fold_diagnostics)
    regime_features_df = pd.concat(regime_feature_tables, ignore_index=True) if regime_feature_tables else pd.DataFrame()
    if not tuning_df.empty:
        atomic_parquet(tuning_df, results_dir / "tuning_results.parquet")
    if not regime_df.empty:
        atomic_parquet(regime_df, results_dir / "regime_selection.parquet")
    if not diagnostics_df.empty:
        atomic_parquet(diagnostics_df, results_dir / "fold_diagnostics.parquet")
    if not regime_features_df.empty:
        atomic_parquet(regime_features_df, results_dir / "regime_probabilities.parquet")
    if not prediction_df.empty:
        summary = summarize_predictions(prediction_df, int(cfg["statistics"].get("bootstrap_replicates", 2000)), int(cfg["statistics"].get("expected_block", 42)), seed)
        atomic_parquet(summary["metrics"], results_dir / "metric_summary.parquet")
        if not summary["comparisons"].empty:
            atomic_parquet(summary["comparisons"], results_dir / "forecast_comparisons.parquet")
        if not summary["holm"].empty:
            atomic_parquet(summary["holm"], results_dir / "holm_adjusted_tests.parquet")
        economic_summary = summarize_economic_predictions(
            prediction_df, list(economic_cfg.get("costs_bps", [5, 10, 20]))
        )
        atomic_parquet(economic_summary, results_dir / "economic_summary.parquet")
    else:
        summary = {"metrics": pd.DataFrame(), "comparisons": pd.DataFrame(), "holm": pd.DataFrame()}
        economic_summary = pd.DataFrame()
    write_completion_manifest(
        cfg, results_dir,
        {
            "predictions": len(prediction_df), "tuning": len(tuning_df),
            "regime_selection": len(regime_df), "diagnostics": len(diagnostics_df),
            "regime_probabilities": len(regime_features_df),
            "metrics": len(summary["metrics"]), "comparisons": len(summary["comparisons"]),
            "economic": len(economic_summary),
        },
    )
    return {
        "predictions": prediction_df, "tuning": tuning_df,
        "regime_selection": regime_df, "diagnostics": diagnostics_df,
        "regime_probabilities": regime_features_df, "economic": economic_summary, **summary,
    }


def summarize_predictions(pred: pd.DataFrame, n_boot: int = 2000, expected_block: int = 42, seed: int = 17) -> dict[str, pd.DataFrame]:
    metrics_rows = []
    for (period, model), group in pred.assign(period=np.where(pred["is_holdout"], "holdout", "development")).groupby(["period", "model"]):
        group = group.sort_values("bar_close")
        metric = classification_metrics(
            group["target"].to_numpy(), group["probability"].to_numpy(),
            group["threshold"].to_numpy(),
        )
        losses = pointwise_log_loss(group["target"].to_numpy(), group["probability"].to_numpy())
        _, low, high = stationary_bootstrap_ci(losses, expected_block=expected_block, n_boot=n_boot, seed=seed)
        metric.update({"period": period, "model": model, "log_loss_ci_low": low, "log_loss_ci_high": high})
        metrics_rows.append(metric)
    metrics_df = pd.DataFrame(metrics_rows)

    comparisons = []
    pvals = {}
    pairs = []
    models = set(pred["model"])
    for kind in ["gmm", "hmm", "nhhmm"]:
        pairs += [
            (f"elasticnet_{kind}_augmented", f"elasticnet_{kind}_matched_base", f"H1_elasticnet_{kind}"),
            (f"lightgbm_{kind}_augmented", f"lightgbm_{kind}_matched_base", f"H1_lightgbm_{kind}"),
        ]
    pairs.append(("partial_pool_nhhmm", "elasticnet_nhhmm_augmented", "H3_partial_pool"))
    for a, b, label in pairs:
        if a not in models or b not in models:
            continue
        merged = pred[pred["model"] == a][["bar_close", "is_holdout", "target", "probability"]].merge(
            pred[pred["model"] == b][["bar_close", "is_holdout", "probability"]],
            on=["bar_close", "is_holdout"], suffixes=("_a", "_b"), how="inner",
        )
        for period, group in merged.assign(period=np.where(merged["is_holdout"], "holdout", "development")).groupby("period"):
            la = pointwise_log_loss(group["target"], group["probability_a"])
            lb = pointwise_log_loss(group["target"], group["probability_b"])
            dm = diebold_mariano(la, lb)
            diff = la - lb
            point, low, high = stationary_bootstrap_ci(diff, expected_block=expected_block, n_boot=n_boot, seed=seed)
            row = {"comparison": label, "model_a": a, "model_b": b, "period": period, "n": len(group), "mean_loss_difference_a_minus_b": point, "ci_low": low, "ci_high": high, **dm}
            comparisons.append(row)
            if period == "holdout" and label in {"H1_elasticnet_nhhmm", "H1_lightgbm_nhhmm", "H3_partial_pool"}:
                pvals[label] = dm["p_value_two_sided"]
    comp_df = pd.DataFrame(comparisons)
    holm = holm_adjust(pvals) if pvals else pd.DataFrame()
    return {"metrics": metrics_df, "comparisons": comp_df, "holm": holm}
