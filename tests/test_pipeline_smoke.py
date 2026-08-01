import pytest

from btc_regime.config import load_config
from btc_regime.pipeline import run_experiment
from btc_regime.synthetic import make_synthetic_model_dataset


@pytest.mark.slow
def test_end_to_end_synthetic_smoke(tmp_path):
    cfg = load_config("config/smoke.yaml")
    cfg["paths"]["results_dir"] = str(tmp_path / "results")
    cfg["paths"]["cache_dir"] = str(tmp_path / "cache")
    df, fs = make_synthetic_model_dataset(3800, seed=17)
    manifest = {"regime": fs.regime, "prediction": fs.prediction, "transition": fs.transition, "interaction": fs.interaction}
    result = run_experiment(cfg, df, manifest)
    assert not result["predictions"].empty
    assert {"unconditional", "elasticnet_global", "elasticnet_hmm_augmented"}.issubset(set(result["predictions"]["model"]))
    assert result["predictions"]["probability"].between(0, 1).all()
