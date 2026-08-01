from btc_regime.crossfit import RegimeSpec, crossfit_regime_features
from btc_regime.synthetic import make_synthetic_model_dataset


def test_crossfit_cache_roundtrip_contains_diagnostics(tmp_path):
    df, fs = make_synthetic_model_dataset(1200, seed=31)
    train, test = df.iloc[:1050].copy(), df.iloc[1050:].copy()
    spec = RegimeSpec("hmm", 2, n_init=1, max_iter=6, seed=31)
    _, _, first = crossfit_regime_features(
        train, test, fs.regime, fs.transition, spec,
        initialization_days=100, cache_dir=tmp_path,
    )
    _, _, second = crossfit_regime_features(
        train, test, fs.regime, fs.transition, spec,
        initialization_days=100, cache_dir=tmp_path,
    )
    assert first["cached"] is False
    assert second["cached"] is True
    assert "test_mean_predictive_nll" in second


def test_crossfit_cache_key_changes_when_feature_values_change(tmp_path):
    df, fs = make_synthetic_model_dataset(1200, seed=37)
    train, test = df.iloc[:1050].copy(), df.iloc[1050:].copy()
    spec = RegimeSpec("hmm", 2, n_init=1, max_iter=6, seed=37)
    _, _, first = crossfit_regime_features(
        train, test, fs.regime, fs.transition, spec,
        initialization_days=100, cache_dir=tmp_path,
    )
    changed = train.copy()
    changed.loc[changed.index[-1], fs.regime[0]] += 0.25
    _, _, second = crossfit_regime_features(
        changed, test, fs.regime, fs.transition, spec,
        initialization_days=100, cache_dir=tmp_path,
    )
    assert first["cache_key"] != second["cache_key"]
    assert second["cached"] is False
