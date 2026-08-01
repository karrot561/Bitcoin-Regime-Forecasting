# Output Schema

## predictions.parquet

| Field | Meaning |
|---|---|
| `bar_close` | Forecast origin in UTC. |
| `label_end_time` | End timestamp of the realized target. |
| `target` | Realized binary direction. |
| `forward_return_4h` | Close-to-close target return. |
| `open_to_open_forward` | Feasible next-open economic return. |
| `probability` | Forecast probability of a positive return. |
| `model` | Fully qualified model specification. |
| `fold` | Outer quarterly fold. |
| `is_holdout` | Whether the row belongs to the locked holdout. |
| `training_cutoff` | Latest timestamp admitted to model development for the fold. |
| `config_hash` | Hash of the resolved run configuration. |
| `threshold` | Inner-validation classification threshold. |
| `calibration` | Raw, Platt, or isotonic. |
| `economic_tau_*bps` | Validation-selected no-trade band for each cost assumption. |
| `K` | State count where applicable. |

## regime_probabilities.parquet

Contains `regime_q1` through `regime_qK`, normalized entropy, transition intensity, regime kind, outer fold, split (`crossfit_train` or `outer_test`), and selected state count.

## regime_selection.parquet

Contains candidate regime kind, state count, transition penalty, mean one-step validation NLL, standard error, valid-fold count, and selected outer fold.

## tuning_results.parquet

Contains every tried prediction hyperparameter combination, validation log loss, fold, model name, and model-specific diagnostics such as LightGBM best iteration.

## fold_diagnostics.parquet

Contains selected regime configuration, predictive NLL, sample sizes, minimum posterior occupancy, minimum soft effective sample size, and mean posterior entropy.

## metric_summary.parquet

Contains log loss, Brier score, accuracy, balanced accuracy, F1, MCC, ROC-AUC, calibration intercept/slope, ECE, and stationary-bootstrap log-loss confidence intervals.

## forecast_comparisons.parquet

Contains matched model pairs, mean log-loss differential, stationary-bootstrap confidence interval, Diebold-Mariano statistic, and two-sided p-value.

## economic_summary.parquet

Contains validation-selected probability band, assumed one-way cost, annualized log return, annualized volatility, zero-risk-free Sharpe, maximum drawdown, turnover, exposure, and position changes.
