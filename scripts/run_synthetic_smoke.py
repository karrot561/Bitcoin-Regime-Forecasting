from __future__ import annotations

import tempfile
from pathlib import Path

from btc_regime.config import load_config
from btc_regime.pipeline import run_experiment
from btc_regime.synthetic import make_synthetic_model_dataset


def main() -> None:
    cfg = load_config("config/smoke.yaml")
    with tempfile.TemporaryDirectory(prefix="btc_regime_smoke_") as temp:
        cfg["paths"]["results_dir"] = str(Path(temp) / "results")
        cfg["paths"]["cache_dir"] = str(Path(temp) / "cache")
        data, features = make_synthetic_model_dataset(3800, seed=int(cfg["seeds"]["global"]))
        manifest = {
            "regime": features.regime,
            "prediction": features.prediction,
            "transition": features.transition,
            "interaction": features.interaction,
        }
        result = run_experiment(cfg, data, manifest)
        required = {"unconditional", "elasticnet_global", "elasticnet_hmm_augmented"}
        observed = set(result["predictions"]["model"])
        missing = required.difference(observed)
        if missing:
            raise RuntimeError(f"Smoke test did not produce required models: {sorted(missing)}")
        if not result["predictions"]["probability"].between(0, 1).all():
            raise RuntimeError("Smoke test produced invalid probabilities")
        print(result["metrics"].sort_values("log_loss").to_string(index=False))
        print("Synthetic end-to-end smoke test passed.")


if __name__ == "__main__":
    main()
