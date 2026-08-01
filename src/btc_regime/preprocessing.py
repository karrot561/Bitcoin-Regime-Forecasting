from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class RobustFoldPreprocessor:
    clip_lower: float = 0.001
    clip_upper: float = 0.999
    min_iqr: float = 1e-8

    def fit(self, X: pd.DataFrame) -> "RobustFoldPreprocessor":
        arr = X.astype(float)
        self.columns_ = list(arr.columns)
        self.median_ = arr.median()
        q25 = arr.quantile(0.25)
        q75 = arr.quantile(0.75)
        self.iqr_ = (q75 - q25).where((q75 - q25).abs() >= self.min_iqr, 1.0)
        self.lower_ = arr.quantile(self.clip_lower)
        self.upper_ = arr.quantile(self.clip_upper)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "columns_"):
            raise RuntimeError("Preprocessor is not fitted")
        arr = X[self.columns_].astype(float).copy()
        arr = arr.clip(self.lower_, self.upper_, axis=1)
        arr = arr.fillna(self.median_)
        arr = (arr - self.median_) / self.iqr_
        if not np.isfinite(arr.to_numpy()).all():
            raise ValueError("Non-finite values after preprocessing")
        return arr

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X) * self.iqr_.to_numpy() + self.median_.to_numpy()
