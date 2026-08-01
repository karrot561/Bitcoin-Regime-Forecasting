from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import gammaln, logsumexp, softmax
from sklearn.mixture import GaussianMixture

from .utils import get_logger

LOGGER = get_logger(__name__)
EPS = 1e-12


def _normalize_rows(a: np.ndarray) -> np.ndarray:
    a = np.clip(a, EPS, None)
    return a / a.sum(axis=1, keepdims=True)


def _student_t_logpdf_diag(X: np.ndarray, means: np.ndarray, scales: np.ndarray, nu: float) -> np.ndarray:
    """True multivariate Student-t log density with diagonal scale matrix."""
    X = np.asarray(X, dtype=float)
    means = np.asarray(means, dtype=float)
    scales = np.clip(np.asarray(scales, dtype=float), 1e-8, None)
    d = X.shape[1]
    diff = X[:, None, :] - means[None, :, :]
    mahal = np.sum(np.square(diff) / np.square(scales[None, :, :]), axis=2)
    logdet = np.sum(np.log(np.square(scales)), axis=1)
    const = gammaln((nu + d) / 2.0) - gammaln(nu / 2.0) - 0.5 * (d * np.log(nu * np.pi) + logdet)
    return const[None, :] - 0.5 * (nu + d) * np.log1p(mahal / nu)


def _gaussian_logpdf_diag(X: np.ndarray, means: np.ndarray, scales: np.ndarray) -> np.ndarray:
    scales = np.clip(np.asarray(scales, dtype=float), 1e-8, None)
    diff = (X[:, None, :] - means[None, :, :]) / scales[None, :, :]
    return -0.5 * (
        X.shape[1] * np.log(2 * np.pi)
        + 2 * np.sum(np.log(scales), axis=1)[None, :]
        + np.sum(np.square(diff), axis=2)
    )


def _forward_backward(log_b: np.ndarray, pi: np.ndarray, A_seq: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Scaled forward-backward recursion.

    Emission rows are normalized before exponentiation, preserving numerical
    stability while avoiding the high overhead of thousands of logsumexp calls.
    A_seq[t] maps state t-1 to state t; A_seq[0] is ignored.
    """
    T, K = log_b.shape
    row_max = np.max(log_b, axis=1)
    b = np.exp(log_b - row_max[:, None])
    alpha = np.empty((T, K), dtype=float)
    scales = np.empty(T, dtype=float)
    first = np.clip(pi, EPS, None) * b[0]
    scales[0] = max(first.sum(), EPS)
    alpha[0] = first / scales[0]
    for t in range(1, T):
        current = (alpha[t - 1] @ A_seq[t]) * b[t]
        scales[t] = max(current.sum(), EPS)
        alpha[t] = current / scales[t]
    loglik = float(np.sum(np.log(scales) + row_max))

    beta = np.ones((T, K), dtype=float)
    for t in range(T - 2, -1, -1):
        beta[t] = A_seq[t + 1] @ (b[t + 1] * beta[t + 1]) / scales[t + 1]
    gamma = alpha * beta
    gamma /= np.clip(gamma.sum(axis=1, keepdims=True), EPS, None)
    xi = np.empty((max(T - 1, 0), K, K), dtype=float)
    for t in range(1, T):
        x = alpha[t - 1][:, None] * A_seq[t] * (b[t] * beta[t])[None, :]
        xi[t - 1] = x / max(x.sum(), EPS)
    # Return log-alpha-compatible values for the final filtered distribution.
    log_alpha = np.log(np.clip(alpha, EPS, 1.0))
    return loglik, gamma, xi, log_alpha


@dataclass
class GaussianMixtureRegime:
    n_states: int
    seed: int = 17
    n_init: int = 10
    min_covar: float = 1e-4
    model: GaussianMixture | None = field(default=None, init=False)

    def fit(self, X: np.ndarray, U: np.ndarray | None = None) -> "GaussianMixtureRegime":
        self.model = GaussianMixture(
            n_components=self.n_states,
            covariance_type="diag",
            n_init=self.n_init,
            reg_covar=self.min_covar,
            random_state=self.seed,
            max_iter=500,
        ).fit(np.asarray(X, dtype=float))
        self.means_ = self.model.means_.copy()
        self.scales_ = np.sqrt(self.model.covariances_)
        self.pi_ = self.model.weights_.copy()
        self.loglik_ = float(self.model.score(X) * len(X))
        self.converged_ = bool(self.model.converged_)
        self.n_iter_ = int(self.model.n_iter_)
        return self

    def filter(self, X: np.ndarray, U: np.ndarray | None = None, initial_alpha: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        if self.model is None:
            raise RuntimeError("Model not fitted")
        q = self.model.predict_proba(np.asarray(X, dtype=float))
        log_pred = self.model.score_samples(np.asarray(X, dtype=float))
        return q, log_pred

    def smooth(self, X: np.ndarray, U: np.ndarray | None = None) -> np.ndarray:
        return self.filter(X, U)[0]

    def score_predictive(self, X: np.ndarray, U: np.ndarray | None = None, initial_alpha: np.ndarray | None = None) -> float:
        return float(-np.mean(self.filter(X, U, initial_alpha)[1]))

    def occupancy(self, X: np.ndarray, U: np.ndarray | None = None) -> np.ndarray:
        return self.filter(X, U)[0].mean(axis=0)

    def bic(self, X: np.ndarray) -> float:
        if self.model is None:
            raise RuntimeError("Model not fitted")
        return float(self.model.bic(X))

    def reorder_states(self, old_for_new: np.ndarray) -> "GaussianMixtureRegime":
        if self.model is None:
            raise RuntimeError("Model not fitted")
        idx = np.asarray(old_for_new, dtype=int)
        self.model.weights_ = self.model.weights_[idx]
        self.model.means_ = self.model.means_[idx]
        self.model.covariances_ = self.model.covariances_[idx]
        self.model.precisions_ = self.model.precisions_[idx]
        self.model.precisions_cholesky_ = self.model.precisions_cholesky_[idx]
        self.means_, self.scales_, self.pi_ = self.model.means_.copy(), np.sqrt(self.model.covariances_), self.model.weights_.copy()
        return self


@dataclass
class HiddenMarkovRegime:
    n_states: int
    kind: Literal["hmm", "nhhmm"] = "hmm"
    emission: Literal["student", "gaussian"] = "student"
    nu: float = 5.0
    transition_penalty: float = 0.1
    max_iter: int = 250
    tol: float = 1e-6
    patience: int = 5
    min_scale: float = 1e-4
    min_occupancy: float = 0.02
    seed: int = 17
    verbose: bool = False

    def _emission_logpdf(self, X: np.ndarray) -> np.ndarray:
        if self.emission == "student":
            return _student_t_logpdf_diag(X, self.means_, self.scales_, self.nu)
        return _gaussian_logpdf_diag(X, self.means_, self.scales_)

    def _transition_matrices(self, T: int, U: np.ndarray | None = None) -> np.ndarray:
        K = self.n_states
        if self.kind == "hmm":
            return np.broadcast_to(self.A_[None, :, :], (T, K, K)).copy()
        if U is None:
            raise ValueError("NHHMM requires transition covariates U")
        U = np.asarray(U, dtype=float)
        if len(U) != T:
            raise ValueError("X and U lengths differ")
        Xaug = np.column_stack([np.ones(T), U])
        logits_nonref = np.einsum("tp,ikp->tik", Xaug, self.transition_coef_)
        logits = np.concatenate([logits_nonref, np.zeros((T, K, 1))], axis=2)
        return softmax(logits, axis=2)

    def _initialize(self, X: np.ndarray, U: np.ndarray | None, seed: int) -> None:
        K, d = self.n_states, X.shape[1]
        gmm = GaussianMixture(
            n_components=K,
            covariance_type="diag",
            reg_covar=self.min_scale**2,
            random_state=seed,
            n_init=1,
            max_iter=300,
        ).fit(X)
        labels = gmm.predict(X)
        self.means_ = gmm.means_.copy()
        self.scales_ = np.maximum(np.sqrt(gmm.covariances_), self.min_scale)
        self.pi_ = np.full(K, 1.0 / K)
        self.pi_[labels[0]] += 1.0
        self.pi_ /= self.pi_.sum()
        counts = np.full((K, K), 0.5)
        for a, b in zip(labels[:-1], labels[1:]):
            counts[a, b] += 1
        self.A_ = _normalize_rows(counts)
        if self.kind == "nhhmm":
            p = 0 if U is None else np.asarray(U).shape[1]
            self.transition_coef_ = np.zeros((K, K - 1, p + 1), dtype=float)
            # Initialize intercepts from the homogeneous transition matrix.
            for i in range(K):
                ref = np.clip(self.A_[i, -1], EPS, 1)
                self.transition_coef_[i, :, 0] = np.log(np.clip(self.A_[i, :-1], EPS, 1) / ref)

    def _update_emissions(self, X: np.ndarray, gamma: np.ndarray) -> None:
        K, d = self.n_states, X.shape[1]
        means = np.empty((K, d))
        scales = np.empty((K, d))
        for k in range(K):
            g = np.clip(gamma[:, k], EPS, None)
            if self.emission == "student":
                diff = X - self.means_[k]
                mahal = np.sum(np.square(diff) / np.square(np.clip(self.scales_[k], self.min_scale, None)), axis=1)
                latent = (self.nu + d) / (self.nu + mahal)
                w = g * latent
            else:
                w = g
            means[k] = np.sum(w[:, None] * X, axis=0) / np.sum(w)
            diff_new = X - means[k]
            # For t emissions, denominator remains posterior mass, not latent-weight mass.
            denom = np.sum(g) if self.emission == "student" else np.sum(w)
            scales[k] = np.sqrt(np.sum(w[:, None] * np.square(diff_new), axis=0) / max(denom, EPS))
        self.means_ = means
        self.scales_ = np.maximum(scales, self.min_scale)

    def _update_nhhmm_transitions(self, U: np.ndarray, xi: np.ndarray) -> None:
        K = self.n_states
        Xaug = np.column_stack([np.ones(len(U) - 1), np.asarray(U)[1:]])
        for i in range(K):
            counts = xi[:, i, :]
            total = counts.sum(axis=1)
            keep = total > 1e-12
            Xa, C, total = Xaug[keep], counts[keep], total[keep]
            if len(Xa) == 0:
                continue
            x0 = self.transition_coef_[i].ravel()

            def objective(flat: np.ndarray) -> tuple[float, np.ndarray]:
                W = flat.reshape(K - 1, Xa.shape[1])
                nonref = Xa @ W.T
                logits = np.column_stack([nonref, np.zeros(len(Xa))])
                logp = logits - logsumexp(logits, axis=1, keepdims=True)
                loss = -float(np.sum(C * logp))
                probs = np.exp(logp)
                grad = (probs[:, : K - 1] * total[:, None] - C[:, : K - 1]).T @ Xa
                # Penalize slopes; leave intercepts effectively unpenalized.
                loss += self.transition_penalty * float(np.sum(np.square(W[:, 1:])))
                grad[:, 1:] += 2.0 * self.transition_penalty * W[:, 1:]
                return loss, grad.ravel()

            result = minimize(objective, x0, jac=True, method="L-BFGS-B", options={"maxiter": 100, "ftol": 1e-10})
            if not result.success and self.verbose:
                LOGGER.warning("Transition optimization origin %d: %s", i, result.message)
            self.transition_coef_[i] = result.x.reshape(K - 1, Xaug.shape[1])

    def fit(self, X: np.ndarray, U: np.ndarray | None = None, n_init: int = 1) -> "HiddenMarkovRegime":
        X = np.asarray(X, dtype=float)
        if self.kind == "nhhmm":
            if U is None:
                raise ValueError("NHHMM requires U")
            U = np.asarray(U, dtype=float)
        best = None
        init_diagnostics = []
        for init in range(n_init):
            candidate = copy.deepcopy(self)
            candidate._initialize(X, U, self.seed + 1009 * init)
            history: list[float] = []
            stable = 0
            converged = False
            for iteration in range(candidate.max_iter):
                log_b = candidate._emission_logpdf(X)
                A_seq = candidate._transition_matrices(len(X), U)
                loglik, gamma, xi, _ = _forward_backward(log_b, candidate.pi_, A_seq)
                penalized = loglik
                if candidate.kind == "nhhmm":
                    penalized -= candidate.transition_penalty * float(np.sum(np.square(candidate.transition_coef_[:, :, 1:])))
                history.append(penalized)
                candidate.pi_ = np.clip(gamma[0], EPS, None)
                candidate.pi_ /= candidate.pi_.sum()
                candidate._update_emissions(X, gamma)
                if candidate.kind == "hmm":
                    candidate.A_ = _normalize_rows(xi.sum(axis=0) + 1e-3)
                else:
                    candidate._update_nhhmm_transitions(U, xi)
                if len(history) > 1:
                    rel = abs(history[-1] - history[-2]) / max(1.0, abs(history[-2]))
                    stable = stable + 1 if rel < candidate.tol else 0
                    if stable >= candidate.patience:
                        converged = True
                        break
            # Re-evaluate final parameters.
            log_b = candidate._emission_logpdf(X)
            A_seq = candidate._transition_matrices(len(X), U)
            loglik, gamma, xi, log_alpha = _forward_backward(log_b, candidate.pi_, A_seq)
            candidate.loglik_ = float(loglik)
            candidate.gamma_ = gamma
            candidate.last_alpha_ = np.exp(log_alpha[-1] - logsumexp(log_alpha[-1]))
            candidate.occupancy_ = gamma.mean(axis=0)
            candidate.converged_ = converged or len(history) < candidate.max_iter
            candidate.n_iter_ = len(history)
            candidate.history_ = history
            candidate.valid_ = bool(
                np.isfinite(loglik)
                and np.isfinite(candidate.means_).all()
                and np.isfinite(candidate.scales_).all()
                and candidate.scales_.min() >= candidate.min_scale
                and candidate.occupancy_.min() >= candidate.min_occupancy
            )
            score = loglik - (candidate.transition_penalty * np.sum(np.square(candidate.transition_coef_[:, :, 1:])) if candidate.kind == "nhhmm" else 0)
            init_diagnostics.append({"init": init, "score": float(score), "valid": candidate.valid_, "iterations": candidate.n_iter_})
            if candidate.valid_ and (best is None or score > best[0]):
                best = (float(score), candidate)
        self.init_diagnostics_ = init_diagnostics
        if best is None:
            raise RuntimeError(f"All {n_init} {self.kind} initializations failed: {init_diagnostics}")
        chosen = best[1]
        self.__dict__.update(chosen.__dict__)
        self.init_diagnostics_ = init_diagnostics
        return self

    def filter(self, X: np.ndarray, U: np.ndarray | None = None, initial_alpha: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=float)
        log_b = self._emission_logpdf(X)
        A_seq = self._transition_matrices(len(X), U)
        T, K = log_b.shape
        row_max = np.max(log_b, axis=1)
        b = np.exp(log_b - row_max[:, None])
        q = np.empty((T, K), dtype=float)
        log_pred = np.empty(T, dtype=float)
        alpha_prev = None if initial_alpha is None else np.asarray(initial_alpha, dtype=float) / np.sum(initial_alpha)
        for t in range(T):
            prior = self.pi_.copy() if alpha_prev is None else alpha_prev @ A_seq[t]
            unnormalized = np.clip(prior, EPS, None) * b[t]
            normalizer = max(unnormalized.sum(), EPS)
            q[t] = unnormalized / normalizer
            log_pred[t] = np.log(normalizer) + row_max[t]
            alpha_prev = q[t]
        return q, log_pred

    def smooth(self, X: np.ndarray, U: np.ndarray | None = None) -> np.ndarray:
        log_b = self._emission_logpdf(np.asarray(X, dtype=float))
        A_seq = self._transition_matrices(len(X), U)
        return _forward_backward(log_b, self.pi_, A_seq)[1]

    def score_predictive(self, X: np.ndarray, U: np.ndarray | None = None, initial_alpha: np.ndarray | None = None) -> float:
        _, log_pred = self.filter(X, U, initial_alpha)
        return float(-np.mean(log_pred))

    def n_parameters(self, n_features: int, n_transition_features: int = 0) -> int:
        K = self.n_states
        p = (K - 1) + 2 * K * n_features
        if self.kind == "hmm":
            p += K * (K - 1)
        else:
            p += K * (K - 1) * (n_transition_features + 1)
        return p

    def bic(self, X: np.ndarray, U: np.ndarray | None = None) -> float:
        p = self.n_parameters(X.shape[1], 0 if U is None else U.shape[1])
        return float(-2 * self.loglik_ + p * np.log(len(X)))

    def reorder_states(self, old_for_new: np.ndarray) -> "HiddenMarkovRegime":
        idx = np.asarray(old_for_new, dtype=int)
        self.means_ = self.means_[idx]
        self.scales_ = self.scales_[idx]
        self.pi_ = self.pi_[idx]
        if hasattr(self, "gamma_"):
            self.gamma_ = self.gamma_[:, idx]
            self.occupancy_ = self.occupancy_[idx]
            self.last_alpha_ = self.last_alpha_[idx]
        if self.kind == "hmm":
            self.A_ = self.A_[np.ix_(idx, idx)]
        else:
            K = self.n_states
            p1 = self.transition_coef_.shape[2]
            full = np.concatenate([self.transition_coef_, np.zeros((K, 1, p1))], axis=1)
            full = full[idx][:, idx, :]
            full = full - full[:, -1:, :]
            self.transition_coef_ = full[:, :-1, :]
        return self


def regime_entropy(q: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(q, dtype=float), EPS, 1.0)
    return -np.sum(q * np.log(q), axis=1) / np.log(q.shape[1])


def transition_intensity(q: np.ndarray, previous: np.ndarray | None = None) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    out = np.zeros(len(q), dtype=float)
    if len(q) == 0:
        return out
    if previous is not None:
        out[0] = 1.0 - float(np.dot(q[0], previous))
    if len(q) > 1:
        out[1:] = 1.0 - np.sum(q[1:] * q[:-1], axis=1)
    return out


def state_signatures(X_original: np.ndarray, q: np.ndarray, signature_indices: list[int]) -> np.ndarray:
    vals = np.asarray(X_original)[:, signature_indices]
    q = np.asarray(q)
    signatures = []
    for k in range(q.shape[1]):
        w = q[:, k]
        signatures.append(np.sum(w[:, None] * vals, axis=0) / max(w.sum(), EPS))
    return np.asarray(signatures)


def alignment_permutation(current: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Return old-state indices ordered by reference-state index."""
    if current.shape != reference.shape:
        raise ValueError("Signature matrices must have equal shape")
    combined = np.vstack([current, reference])
    scale = np.nanstd(combined, axis=0)
    scale[scale < 1e-8] = 1.0
    cost = np.sqrt(np.sum(np.square((current[:, None, :] - reference[None, :, :]) / scale[None, None, :]), axis=2))
    old, new = linear_sum_assignment(cost)
    old_for_new = np.empty(len(old), dtype=int)
    old_for_new[new] = old
    return old_for_new
