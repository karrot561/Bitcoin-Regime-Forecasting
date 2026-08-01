#!/usr/bin/env bash
set -euo pipefail

# Reproduce the frozen development and evaluation runs reported in the paper.
# Usage:
#   export FRED_API_KEY="your_key_here"
#   bash scripts/reproduce_study.sh

if [[ -z "${FRED_API_KEY:-}" ]]; then
  echo "ERROR: FRED_API_KEY is not set." >&2
  exit 1
fi

DEV_CONFIG="config/research.yaml"
EVAL_CONFIG="config/holdout_confirmation.yaml"

printf '%s\n' "=== Bitcoin Regime Forecasting: complete reproduction ==="
printf 'Started at: %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')"

printf '\n[1/5] Checking the environment...\n'
python scripts/check_environment.py

printf '\n[2/5] Running automated tests...\n'
python -m pytest -q

printf '\n[3/5] Preparing the research dataset...\n'
python scripts/run_pipeline.py prepare --config "$DEV_CONFIG"

printf '\n[4/5] Running the development folds...\n'
python scripts/run_pipeline.py run --config "$DEV_CONFIG"

printf '\n[5/5] Running the frozen evaluation folds...\n'
export BTC_REGIME_HOLDOUT_UNLOCK="I_HAVE_FROZEN_THE_DESIGN"
python scripts/run_pipeline.py run --config "$EVAL_CONFIG"

printf '\nCompleted at: %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')"
printf '%s\n' "Development outputs: results/research"
printf '%s\n' "Evaluation outputs: results/holdout_confirmation"
