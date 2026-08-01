from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from .utils import clip_prob


@dataclass
class ProbabilityCalibrator:
    """Chronology-respecting probability calibration selected on a tail holdout.

    The supplied probabilities are expected to be out-of-fold validation forecasts in
    chronological order.  Candidate calibrators are fit on the first 70% and selected
    on the final 30%; the selected method is then refit on the complete validation set.
    This avoids choosing isotonic or Platt scaling on the same observations used to fit
    it, which would make calibration selection optimistically biased.
    """

    method: str = "raw"
    model: object | None = None
    min_observations: int = 300
    selection_fraction: float = 0.70

    @staticmethod
    def _fit_platt(y: np.ndarray, p: np.ndarray) -> LogisticRegression:
        logits = np.log(p / (1.0 - p)).reshape(-1, 1)
        return LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(logits, y)

    @staticmethod
    def _predict_platt(model: LogisticRegression, p: np.ndarray) -> np.ndarray:
        logits = np.log(p / (1.0 - p)).reshape(-1, 1)
        return model.predict_proba(logits)[:, 1]

    def fit(self, y: np.ndarray, p: np.ndarray) -> "ProbabilityCalibrator":
        y = np.asarray(y, dtype=int)
        p = clip_prob(p)
        if len(y) < self.min_observations or len(np.unique(y)) < 2:
            self.method, self.model = "raw", None
            return self

        cut = int(np.floor(len(y) * self.selection_fraction))
        cut = min(max(cut, 100), len(y) - 50)
        y_fit, y_eval = y[:cut], y[cut:]
        p_fit, p_eval = p[:cut], p[cut:]
        candidates: list[tuple[float, str]] = [
            (log_loss(y_eval, p_eval, labels=[0, 1]), "raw")
        ]

        if len(np.unique(y_fit)) == 2:
            platt = self._fit_platt(y_fit, p_fit)
            candidates.append(
                (log_loss(y_eval, clip_prob(self._predict_platt(platt, p_eval)), labels=[0, 1]), "platt")
            )
            # Isotonic calibration is only attempted with enough distinct forecasts.
            if len(np.unique(p_fit)) >= 20:
                iso = IsotonicRegression(out_of_bounds="clip").fit(p_fit, y_fit)
                candidates.append(
                    (log_loss(y_eval, clip_prob(iso.predict(p_eval)), labels=[0, 1]), "isotonic")
                )

        _, self.method = min(candidates, key=lambda item: item[0])
        if self.method == "platt":
            self.model = self._fit_platt(y, p)
        elif self.method == "isotonic":
            self.model = IsotonicRegression(out_of_bounds="clip").fit(p, y)
        else:
            self.model = None
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        p = clip_prob(p)
        if self.method == "raw" or self.model is None:
            return p
        if self.method == "platt":
            return clip_prob(self._predict_platt(self.model, p))
        return clip_prob(self.model.predict(p))
