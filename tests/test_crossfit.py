import numpy as np

from btc_regime.crossfit import RegimeSpec, crossfit_regime_features
from btc_regime.synthetic import make_synthetic_model_dataset


def test_crossfit_earlier_probabilities_do_not_change_when_future_is_perturbed(tmp_path):
    df, fs = make_synthetic_model_dataset(1900, seed=19)
    train, test = df.iloc[:1700].copy(), df.iloc[1700:].copy()
    spec = RegimeSpec("hmm", 2, n_init=1, max_iter=10, seed=23)
    q1, _, _ = crossfit_regime_features(train, test, fs.regime, fs.transition, spec, initialization_days=120)
    perturbed = train.copy()
    cutoff = perturbed["bar_close"].iloc[1350]
    mask = perturbed["bar_close"] >= cutoff
    perturbed.loc[mask, fs.regime] += 50.0
    q2, _, _ = crossfit_regime_features(perturbed, test, fs.regime, fs.transition, spec, initialization_days=120)
    a = q1[q1["bar_close"] < cutoff].reset_index(drop=True)
    b = q2[q2["bar_close"] < cutoff].reset_index(drop=True)
    cols = [c for c in a if c.startswith("regime_q")]
    np.testing.assert_allclose(a[cols], b[cols], atol=1e-8)
