from copy import deepcopy

from btc_regime.config import config_hash, load_config
from btc_regime.pipeline import run_experiment
from btc_regime.synthetic import make_synthetic_model_dataset


def test_scientific_hash_ignores_operational_controls():
    cfg = load_config("config/smoke.yaml")
    changed = deepcopy(cfg)
    changed["paths"]["results_dir"] = "/tmp/a-different-result-directory"
    changed["execution"]["resume"] = not changed["execution"]["resume"]
    changed["execution"]["overwrite"] = not changed["execution"]["overwrite"]
    changed["validation"]["run_locked_holdout"] = not changed["validation"]["run_locked_holdout"]
    changed["validation"]["run_development_folds"] = not changed["validation"]["run_development_folds"]
    assert config_hash(cfg) == config_hash(changed)
