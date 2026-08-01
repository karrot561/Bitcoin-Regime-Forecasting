"""Leakage-safe regime-aware Bitcoin forecasting research package."""

from .config import load_config
from .regime import GaussianMixtureRegime, HiddenMarkovRegime

__all__ = ["load_config", "GaussianMixtureRegime", "HiddenMarkovRegime"]
__version__ = "1.1.0"
