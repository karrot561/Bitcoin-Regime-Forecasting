# Bitcoin Regime Forecasting

This repository contains the code, frozen configurations, tests, and archived outputs for the study **“Evaluating the Incremental Predictive Value of Latent Regime Probabilities for Bitcoin Directional Forecasting.”**

The study asks whether filtered probabilities from latent market-state models improve four-hour Bitcoin direction forecasts when they are added to otherwise matched forecasting pipelines. The reported evaluation does not establish a statistically reliable incremental forecasting gain from the regime features. The code emphasizes chronological evaluation, prior-only construction of generated regime features, fold-local preprocessing, and matched forecast comparisons.

## Repository contents

- `src/btc_regime/` — data acquisition, feature construction, regime estimation, forecasting, inference, and reporting.
- `config/research.yaml` — frozen development configuration used by the reported study.
- `config/holdout_confirmation.yaml` — frozen evaluation configuration.
- `config/smoke.yaml` and `config/quick_live.yaml` — software and live-data integration checks.
- `scripts/` — environment checks, synthetic validation, and command-line runners.
- `tests/` — automated tests for data alignment, cross-fitting, models, inference, and resumption.
- `docs/` — implementation map, output schema, and reproducibility checklist.
- `artifacts/bitcoin_regime_paper_artifacts_v1.1.0.zip` — frozen predictions, selected specifications, diagnostics, manifests, resolved configurations, and supporting audit outputs.

The archived bundle is the authoritative source for the numerical outputs reported in the manuscript. It also contains a compact snapshot of the executed code and configurations.

## Installation

The project targets Python 3.11 on macOS or Linux. Miniconda is recommended.

```bash
conda env create -f environment.yml
conda activate bitcoin-regime-research
python -m pip install -e ".[dev]"
```

Verify the installation before attempting a live-data run:

```bash
python scripts/check_environment.py
python -m pytest -q
python scripts/run_synthetic_smoke.py
```

The synthetic check does not require internet access or an API key.

## Reproducing the study

Publication-grade macroeconomic retrieval requires a FRED API key. Set it only in the local shell; never place it in a configuration file or commit it to the repository.

```bash
export FRED_API_KEY="YOUR_FRED_API_KEY"
bash scripts/reproduce_study.sh
```

The script checks the environment, runs the tests, reconstructs the research dataset, executes the development folds, and executes the frozen evaluation configuration. Full reproduction is computationally expensive and also depends on continued availability of the external source data.

The same stages can be run separately:

```bash
python scripts/run_pipeline.py prepare --config config/research.yaml
python scripts/run_pipeline.py run --config config/research.yaml

export BTC_REGIME_HOLDOUT_UNLOCK="I_HAVE_FROZEN_THE_DESIGN"
python scripts/run_pipeline.py run --config config/holdout_confirmation.yaml
```

Detailed file descriptions and integrity information for the frozen outputs are provided in [`artifacts/README.md`](artifacts/README.md). Additional execution notes are in [`REPRODUCTION.md`](REPRODUCTION.md).

## Data availability

The repository does not redistribute the complete raw Binance, FRED, or ALFRED caches. Retrieval code, source identifiers, release-aware alignment rules, raw-file hashes, and processed-data manifests are included so that the dataset can be reconstructed subject to source availability and provider terms. See [`DATA_AVAILABILITY.md`](DATA_AVAILABILITY.md).

## Scope of the reported experiment

The reported study uses the configurations named above and the frozen outputs in `artifacts/`. The source tree also retains optional experimental utilities that were not used to produce the paper’s empirical results. In particular, the disabled LSTM and unused robustness branches should not be interpreted as completed analyses.

## Citation and license

Citation metadata are provided in [`CITATION.cff`](CITATION.cff). The software is released under the [MIT License](LICENSE). Original third-party data remain governed by their providers’ terms; generated documentation and output tables are covered as described in [`DATA_AVAILABILITY.md`](DATA_AVAILABILITY.md).
