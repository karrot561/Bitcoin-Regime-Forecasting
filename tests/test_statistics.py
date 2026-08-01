import numpy as np

from btc_regime.statistics import diebold_mariano, stationary_bootstrap_ci


def test_stationary_bootstrap_and_dm_are_finite():
    rng = np.random.default_rng(2)
    a = rng.normal(0.5, 0.1, 500)
    b = a + 0.02 + rng.normal(0, 0.01, 500)
    point, low, high = stationary_bootstrap_ci(a-b, n_boot=100, expected_block=20)
    assert low <= point <= high
    result = diebold_mariano(a, b)
    assert np.isfinite(list(result.values())).all()
