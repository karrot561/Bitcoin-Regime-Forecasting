# Reproduction Procedure

This procedure reconstructs the dataset and reruns the frozen development and evaluation configurations used for the manuscript.

## Requirements

- Python 3.11
- several gigabytes of free storage for downloaded and processed data
- internet access to the Binance, FRED, and ALFRED sources
- a FRED API key
- sufficient compute time for the complete model grid

## Environment

```bash
conda env create -f environment.yml
conda activate bitcoin-regime-research
python -m pip install -e ".[dev]"
python scripts/check_environment.py
python -m pytest -q
python scripts/run_synthetic_smoke.py
```

All checks should pass before live data are downloaded.

## Complete reproduction

```bash
export FRED_API_KEY="YOUR_FRED_API_KEY"
bash scripts/reproduce_study.sh
```

The script uses:

1. `config/research.yaml` for the development folds;
2. `config/holdout_confirmation.yaml` for the frozen evaluation folds.

Results are written to `results/research/` and `results/holdout_confirmation/`. Preserve `run_complete.json`, `run_manifest.json`, `resolved_config.yaml`, all fold directories, and every Parquet output.

## Separate execution

```bash
export FRED_API_KEY="YOUR_FRED_API_KEY"

python scripts/run_pipeline.py prepare --config config/research.yaml
python scripts/run_pipeline.py run --config config/research.yaml

export BTC_REGIME_HOLDOUT_UNLOCK="I_HAVE_FROZEN_THE_DESIGN"
python scripts/run_pipeline.py run --config config/holdout_confirmation.yaml
```

The evaluation runner checks that a matching completed development manifest exists before it starts.

## Verifying against the archived outputs

The authoritative public-release outputs are stored in `artifacts/bitcoin_regime_paper_artifacts_v1.1.0.zip`. Compare regenerated manifests, configuration hashes, origin-set hashes, row counts, and output checksums with the corresponding files in that archive. Exact numerical agreement can also depend on the operating system, package versions, and continued availability of the original external records; use the supplied environment specifications and manifests when investigating any discrepancy.
