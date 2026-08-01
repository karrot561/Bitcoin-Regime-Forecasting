from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, matthews_corrcoef
from sklearn.model_selection import ParameterSampler

from .preprocessing import RobustFoldPreprocessor
from .utils import clip_prob, get_logger

LOGGER = get_logger(__name__)


@dataclass
class FittedTabularModel:
    model: Any
    preprocessor: RobustFoldPreprocessor
    feature_cols: list[str]
    params: dict[str, Any]
    validation_predictions: pd.DataFrame | None = None

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self.preprocessor.transform(df[self.feature_cols])
        p = self.model.predict_proba(X)
        return p[:, 1] if p.ndim == 2 else p


class WeightedElasticNetLogistic:
    """Binary logistic regression with per-coefficient elastic-net penalty weights.

    This convex FISTA solver enables stronger shrinkage of regime deviations than
    global coefficients without requiring a heavyweight probabilistic framework.
    """

    def __init__(
        self,
        lam: float = 1e-3,
        l1_ratio: float = 0.5,
        penalty_weights: np.ndarray | None = None,
        max_iter: int = 3000,
        tol: float = 1e-7,
        seed: int = 17,
    ):
        self.lam = float(lam)
        self.l1_ratio = float(l1_ratio)
        self.penalty_weights = penalty_weights
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.seed = int(seed)

    @staticmethod
    def _soft_threshold(x: np.ndarray, threshold: np.ndarray) -> np.ndarray:
        return np.sign(x) * np.maximum(np.abs(x) - threshold, 0.0)

    def _objective(self, Xa: np.ndarray, y: np.ndarray, w: np.ndarray, pw: np.ndarray) -> float:
        z = Xa @ w
        data = float(np.mean(np.logaddexp(0.0, z) - y * z))
        l1 = self.lam * self.l1_ratio * float(np.sum(pw * np.abs(w)))
        l2 = 0.5 * self.lam * (1.0 - self.l1_ratio) * float(np.sum(pw * np.square(w)))
        return data + l1 + l2

    def fit(self, X: np.ndarray, y: np.ndarray) -> "WeightedElasticNetLogistic":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        Xa = np.column_stack([np.ones(len(X)), X])
        p = Xa.shape[1]
        pw = np.ones(p) if self.penalty_weights is None else np.asarray(self.penalty_weights, dtype=float)
        if len(pw) == p - 1:
            pw = np.r_[0.0, pw]
        if len(pw) != p:
            raise ValueError("penalty_weights has incorrect length")
        pw[0] = 0.0
        w = np.zeros(p)
        v = w.copy()
        t = 1.0
        # Conservative Lipschitz bound based on spectral norm plus smooth L2.
        spectral_sq = float(np.linalg.norm(Xa, ord=2) ** 2)
        L = max(1e-6, 0.25 * spectral_sq / len(Xa) + self.lam * (1.0 - self.l1_ratio) * max(1.0, pw.max()))
        history = []
        previous = np.inf
        for iteration in range(self.max_iter):
            z = Xa @ v
            prob = expit(z)
            grad = Xa.T @ (prob - y) / len(y)
            grad += self.lam * (1.0 - self.l1_ratio) * pw * v
            proposal = self._soft_threshold(v - grad / L, self.lam * self.l1_ratio * pw / L)
            obj = self._objective(Xa, y, proposal, pw)
            # Monotone restart guards against numerical acceleration oscillation.
            if obj > previous and iteration > 0:
                v = w.copy()
                t = 1.0
                z = Xa @ v
                prob = expit(z)
                grad = Xa.T @ (prob - y) / len(y)
                grad += self.lam * (1.0 - self.l1_ratio) * pw * v
                proposal = self._soft_threshold(v - grad / L, self.lam * self.l1_ratio * pw / L)
                obj = self._objective(Xa, y, proposal, pw)
            history.append(obj)
            if abs(previous - obj) / max(1.0, abs(previous)) < self.tol:
                w = proposal
                break
            t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            v = proposal + ((t - 1.0) / t_new) * (proposal - w)
            w = proposal
            t = t_new
            previous = obj
        self.intercept_ = float(w[0])
        self.coef_ = w[1:].copy()
        self.n_iter_ = iteration + 1
        self.objective_history_ = history
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = clip_prob(expit(self.intercept_ + np.asarray(X) @ self.coef_))
        return np.column_stack([1.0 - p, p])


def build_partial_pool_design(
    X: pd.DataFrame,
    q: pd.DataFrame,
    interaction_cols: list[str],
    gamma: float,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Create global plus soft-regime interaction design and penalty weights."""
    global_design = X.copy()
    blocks = [global_design]
    weights = [np.ones(global_design.shape[1])]
    q_cols = [c for c in q.columns if c.startswith("regime_q")]
    # Omit the final probability as reference state.
    for qcol in q_cols[:-1]:
        block = pd.DataFrame(index=X.index)
        block[f"{qcol}__intercept"] = q[qcol].to_numpy()
        for col in interaction_cols:
            block[f"{qcol}__x__{col}"] = q[qcol].to_numpy() * X[col].to_numpy()
        blocks.append(block)
        weights.append(np.full(block.shape[1], float(gamma)))
    design = pd.concat(blocks, axis=1)
    return design, np.concatenate(weights)


def _fold_subset(df: pd.DataFrame, fold: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = df[(df["bar_close"] >= fold.train_start) & (df["bar_close"] < fold.train_end)].copy()
    va = df[(df["bar_close"] >= fold.test_start) & (df["bar_close"] < fold.test_end)].copy()
    if "label_end_time" in tr:
        tr = tr[tr["label_end_time"] <= fold.train_end]
    return tr, va


def tune_elastic_logistic(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    inner_folds: list[Any],
    c_grid: Iterable[float],
    l1_grid: Iterable[float],
    seed: int = 17,
) -> tuple[FittedTabularModel, pd.DataFrame]:
    rows = []
    best = None
    for C, l1 in itertools.product(c_grid, l1_grid):
        preds = []
        scores = []
        for fold in inner_folds:
            tr, va = _fold_subset(train_df, fold)
            if len(tr) < 200 or len(va) == 0:
                continue
            prep = RobustFoldPreprocessor().fit(tr[feature_cols])
            Xtr = prep.transform(tr[feature_cols])
            Xva = prep.transform(va[feature_cols])
            model = LogisticRegression(
                solver="saga", C=float(C), l1_ratio=float(l1),
                max_iter=3000, tol=1e-3, random_state=seed,
            ).fit(Xtr, tr["target"].astype(int))
            p = clip_prob(model.predict_proba(Xva)[:, 1])
            score = log_loss(va["target"].astype(int), p, labels=[0, 1])
            scores.append(score)
            preds.append(pd.DataFrame({"bar_close": va["bar_close"], "target": va["target"].astype(int), "prob": p, "open_to_open_forward": va["open_to_open_forward"]}))
        mean = float(np.mean(scores)) if scores else np.inf
        rows.append({"C": C, "l1_ratio": l1, "mean_logloss": mean, "n_folds": len(scores)})
        if best is None or mean < best[0]:
            best = (mean, C, l1, pd.concat(preds, ignore_index=True) if preds else None)
    if best is None or not np.isfinite(best[0]):
        raise RuntimeError("Elastic-net tuning produced no valid candidate")
    _, C, l1, validation_predictions = best
    prep = RobustFoldPreprocessor().fit(train_df[feature_cols])
    model = LogisticRegression(
        solver="saga", C=float(C), l1_ratio=float(l1), max_iter=3000,
        tol=1e-3, random_state=seed,
    ).fit(prep.transform(train_df[feature_cols]), train_df["target"].astype(int))
    fitted = FittedTabularModel(model, prep, feature_cols, {"C": C, "l1_ratio": l1}, validation_predictions)
    return fitted, pd.DataFrame(rows).sort_values("mean_logloss")


def tune_partial_pool(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    interaction_cols: list[str],
    regime_cols: list[str],
    inner_folds: list[Any],
    lambda_grid: Iterable[float],
    l1_grid: Iterable[float],
    gamma_grid: Iterable[float],
    seed: int = 17,
) -> tuple[FittedTabularModel, pd.DataFrame]:
    rows = []
    best = None
    for lam, l1, gamma in itertools.product(lambda_grid, l1_grid, gamma_grid):
        scores, preds = [], []
        for fold in inner_folds:
            tr, va = _fold_subset(train_df, fold)
            if len(tr) < 200 or len(va) == 0:
                continue
            prep = RobustFoldPreprocessor().fit(tr[feature_cols])
            Xtr_base = prep.transform(tr[feature_cols])
            Xva_base = prep.transform(va[feature_cols])
            qtr = tr[regime_cols].reset_index(drop=True)
            qva = va[regime_cols].reset_index(drop=True)
            Dtr, weights = build_partial_pool_design(Xtr_base.reset_index(drop=True), qtr, interaction_cols, gamma)
            Dva, _ = build_partial_pool_design(Xva_base.reset_index(drop=True), qva, interaction_cols, gamma)
            model = WeightedElasticNetLogistic(lam=lam, l1_ratio=l1, penalty_weights=weights, seed=seed).fit(Dtr.to_numpy(), tr["target"].astype(int).to_numpy())
            p = model.predict_proba(Dva.to_numpy())[:, 1]
            scores.append(log_loss(va["target"].astype(int), p, labels=[0, 1]))
            preds.append(pd.DataFrame({"bar_close": va["bar_close"].to_numpy(), "target": va["target"].astype(int).to_numpy(), "prob": p, "open_to_open_forward": va["open_to_open_forward"].to_numpy()}))
        mean = float(np.mean(scores)) if scores else np.inf
        rows.append({"lambda": lam, "l1_ratio": l1, "gamma": gamma, "mean_logloss": mean, "n_folds": len(scores)})
        if best is None or mean < best[0]:
            best = (mean, lam, l1, gamma, pd.concat(preds, ignore_index=True) if preds else None)
    if best is None or not np.isfinite(best[0]):
        raise RuntimeError("Partial-pool tuning produced no valid candidate")
    _, lam, l1, gamma, validation_predictions = best
    prep = RobustFoldPreprocessor().fit(train_df[feature_cols])
    Xbase = prep.transform(train_df[feature_cols]).reset_index(drop=True)
    q = train_df[regime_cols].reset_index(drop=True)
    design, weights = build_partial_pool_design(Xbase, q, interaction_cols, gamma)
    model = WeightedElasticNetLogistic(lam=lam, l1_ratio=l1, penalty_weights=weights, seed=seed).fit(design.to_numpy(), train_df["target"].astype(int).to_numpy())

    class PartialPoolWrapper:
        def __init__(self, model, prep, feature_cols, interaction_cols, regime_cols, gamma):
            self.model, self.prep = model, prep
            self.feature_cols, self.interaction_cols, self.regime_cols, self.gamma = feature_cols, interaction_cols, regime_cols, gamma

        def predict_proba(self, Xraw):
            # Xraw is a DataFrame containing both base and regime columns.
            base = self.prep.transform(Xraw[self.feature_cols]).reset_index(drop=True)
            qdf = Xraw[self.regime_cols].reset_index(drop=True)
            design, _ = build_partial_pool_design(base, qdf, self.interaction_cols, self.gamma)
            return self.model.predict_proba(design.to_numpy())

    wrapper = PartialPoolWrapper(model, prep, feature_cols, interaction_cols, regime_cols, gamma)
    fitted = FittedTabularModel(wrapper, prep, feature_cols + regime_cols, {"lambda": lam, "l1_ratio": l1, "gamma": gamma}, validation_predictions)
    # Override to avoid double preprocessing in generic method.
    fitted.predict_proba = lambda df: wrapper.predict_proba(df)[:, 1]  # type: ignore[method-assign]
    return fitted, pd.DataFrame(rows).sort_values("mean_logloss")


def tune_lightgbm(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    inner_folds: list[Any],
    search_space: dict[str, list[Any]],
    n_trials: int = 24,
    seed: int = 17,
) -> tuple[FittedTabularModel, pd.DataFrame]:
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise ImportError("Install lightgbm from requirements.txt to run tree models") from exc
    candidates = list(ParameterSampler(search_space, n_iter=min(n_trials, np.prod([len(v) for v in search_space.values()])), random_state=seed))
    rows = []
    best = None
    for idx, params in enumerate(candidates):
        scores, preds, best_iterations = [], [], []
        for fold in inner_folds:
            tr, va = _fold_subset(train_df, fold)
            if len(tr) < 200 or len(va) == 0:
                continue
            prep = RobustFoldPreprocessor().fit(tr[feature_cols])
            Xtr = prep.transform(tr[feature_cols])
            Xva = prep.transform(va[feature_cols])
            model = lgb.LGBMClassifier(
                objective="binary", n_estimators=2000, random_state=seed, n_jobs=1,
                verbosity=-1, deterministic=True, force_col_wise=True, **params,
            )
            model.fit(
                Xtr, tr["target"].astype(int), eval_set=[(Xva, va["target"].astype(int))], eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
            )
            p = clip_prob(model.predict_proba(Xva, num_iteration=model.best_iteration_)[:, 1])
            scores.append(log_loss(va["target"].astype(int), p, labels=[0, 1]))
            best_iterations.append(model.best_iteration_)
            preds.append(pd.DataFrame({"bar_close": va["bar_close"], "target": va["target"].astype(int), "prob": p, "open_to_open_forward": va["open_to_open_forward"]}))
        mean = float(np.mean(scores)) if scores else np.inf
        row = {"trial": idx, "mean_logloss": mean, "mean_best_iteration": float(np.mean(best_iterations)) if best_iterations else np.nan, **params}
        rows.append(row)
        if best is None or mean < best[0]:
            best = (mean, params, int(np.median(best_iterations)) if best_iterations else 200, pd.concat(preds, ignore_index=True) if preds else None)
    if best is None or not np.isfinite(best[0]):
        raise RuntimeError("LightGBM tuning produced no valid candidate")
    _, params, n_estimators, validation_predictions = best
    prep = RobustFoldPreprocessor().fit(train_df[feature_cols])
    model = lgb.LGBMClassifier(
        objective="binary", n_estimators=max(10, n_estimators), random_state=seed, n_jobs=1,
        verbosity=-1, deterministic=True, force_col_wise=True, **params,
    ).fit(prep.transform(train_df[feature_cols]), train_df["target"].astype(int))
    fitted = FittedTabularModel(model, prep, feature_cols, {**params, "n_estimators": n_estimators}, validation_predictions)
    return fitted, pd.DataFrame(rows).sort_values("mean_logloss")


def fit_naive_baselines(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    prevalence = float(train["target"].astype(int).mean())
    unconditional = np.full(len(test), prevalence)
    current_sign = (test["r_1"] > 0).astype(int)
    conditional = train.assign(sign=(train["r_1"] > 0).astype(int)).groupby("sign")["target"].mean().to_dict()
    sign_prob = current_sign.map(lambda s: conditional.get(int(s), prevalence)).to_numpy(float)
    return {"unconditional": clip_prob(unconditional), "sign_persistence": clip_prob(sign_prob)}


def choose_classification_threshold(y: np.ndarray, p: np.ndarray, grid: np.ndarray | None = None) -> float:
    grid = np.linspace(0.30, 0.70, 81) if grid is None else np.asarray(grid)
    scores = [matthews_corrcoef(y, p >= threshold) for threshold in grid]
    return float(grid[int(np.nanargmax(scores))])
