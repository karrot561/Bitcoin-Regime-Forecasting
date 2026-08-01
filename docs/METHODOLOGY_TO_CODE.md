# Methodology-to-Code Map

| Manuscript component | Implementation |
|---|---|
| Fixed four-hour target | `features.build_features` |
| Binance archive and REST acquisition | `data_binance.BinanceDownloader` |
| Point-in-time FRED/ALFRED acquisition | `data_macro.FredDownloader` |
| Per-series availability-time joins | `data_macro.align_macro_to_grid` |
| Four-hour aggregation and realized variance | `data_binance.aggregate_spot_5m_to_4h` |
| Causal rolling robust scores | `features.rolling_robust_z` |
| Fold-local robust preprocessing | `preprocessing.RobustFoldPreprocessor` |
| Gaussian mixture model | `regime.GaussianMixtureRegime` |
| Homogeneous HMM | `regime.HiddenMarkovRegime(kind="hmm")` |
| Nonhomogeneous HMM | `regime.HiddenMarkovRegime(kind="nhhmm")` |
| Regime-specification selection | `crossfit.select_regime_spec` |
| Prior-only blockwise regime features | `crossfit.crossfit_regime_features` |
| State alignment | `regime.alignment_permutation` |
| Elastic Net pipelines | `models.tune_elastic_logistic` |
| Partially pooled state interactions | `models.WeightedElasticNetLogistic`, `models.tune_partial_pool` |
| LightGBM pipelines | `models.tune_lightgbm` |
| Validation-only calibration | `calibration.ProbabilityCalibrator` |
| Nested quarterly evaluation | `splits`, `pipeline.run_experiment` |
| Proper scoring and calibration diagnostics | `metrics` |
| Stationary bootstrap and Diebold-Mariano tests | `statistics` |
| Secondary economic diagnostics | `economic` |
| Run provenance and output checksums | `provenance` |

The transition step of the nonhomogeneous HMM uses an analytic gradient with L-BFGS-B within the generalized EM procedure.

Optional LSTM and additional robustness utilities remain in the frozen source tree for provenance, but they were not executed as part of the empirical study reported in the manuscript.
