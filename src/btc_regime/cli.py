from __future__ import annotations

import argparse
import json

from .config import load_config
from .data_prepare import prepare_research_dataset
from .pipeline import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Leakage-safe Bitcoin regime forecasting pipeline")
    parser.add_argument("command", choices=["prepare", "run", "all"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.command in {"prepare", "all"}:
        dataset, manifest = prepare_research_dataset(cfg, force_download=args.force_download)
    else:
        dataset = manifest = None
    if args.command in {"run", "all"}:
        result = run_experiment(cfg, dataset, manifest)
        print(json.dumps({k: len(v) for k, v in result.items()}, indent=2))


if __name__ == "__main__":
    main()
