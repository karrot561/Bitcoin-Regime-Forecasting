import numpy as np

from btc_regime.models import WeightedElasticNetLogistic


def test_weighted_elastic_logistic_learns_signal():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(1000, 4))
    y = (X[:, 0] - 0.8 * X[:, 1] + rng.normal(scale=0.7, size=1000) > 0).astype(int)
    model = WeightedElasticNetLogistic(lam=1e-3, l1_ratio=0.2, max_iter=1000).fit(X, y)
    p = model.predict_proba(X)[:, 1]
    assert np.isfinite(p).all()
    assert ((p > 0) & (p < 1)).all()
    assert np.corrcoef(p, y)[0, 1] > 0.5
