import numpy as np
import pandas as pd

from btc_regime.features import rolling_robust_z


def test_rolling_robust_z_excludes_current_and_future():
    s = pd.Series(np.arange(300, dtype=float))
    baseline = rolling_robust_z(s, 50)
    altered = s.copy()
    altered.iloc[200:] += 1_000_000
    changed = rolling_robust_z(altered, 50)
    np.testing.assert_allclose(baseline.iloc[:200], changed.iloc[:200], equal_nan=True)
