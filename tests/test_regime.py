import numpy as np

from btc_regime.regime import HiddenMarkovRegime, regime_entropy, transition_intensity


def _data(n=700, seed=3):
    rng = np.random.default_rng(seed)
    state = np.zeros(n, dtype=int)
    for t in range(1, n):
        state[t] = state[t-1] if rng.random() < 0.95 else 1-state[t-1]
    X = rng.normal(np.where(state[:, None] == 0, -1.0, 1.0), 0.5, size=(n, 3))
    U = np.column_stack([np.r_[0, state[:-1]], rng.normal(size=n)])
    return X, U


def test_student_hmm_probabilities_and_likelihood():
    X, _ = _data()
    model = HiddenMarkovRegime(2, kind="hmm", max_iter=30, patience=2, seed=11).fit(X, n_init=2)
    q, log_pred = model.filter(X)
    assert np.isfinite(model.loglik_)
    assert np.isfinite(log_pred).all()
    np.testing.assert_allclose(q.sum(axis=1), 1.0, atol=1e-8)
    assert q.mean(axis=0).min() > 0.02
    assert np.all((regime_entropy(q) >= 0) & (regime_entropy(q) <= 1 + 1e-10))
    assert np.isfinite(transition_intensity(q)).all()


def test_nhhmm_fits_and_reorders():
    X, U = _data(500)
    model = HiddenMarkovRegime(2, kind="nhhmm", max_iter=12, patience=2, seed=5).fit(X, U, n_init=1)
    q1, _ = model.filter(X, U)
    model.reorder_states(np.array([1, 0]))
    q2, _ = model.filter(X, U)
    np.testing.assert_allclose(q1[:, ::-1], q2, atol=1e-6)
