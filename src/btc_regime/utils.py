from __future__ import annotations

import hashlib
import json
import logging
import os
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


def get_logger(name: str = "btc_regime", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def ensure_dirs(*paths: str | Path) -> None:
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)
    except Exception:
        pass


def stable_hash(obj: Any, length: int = 16) -> str:
    raw = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:length]




def dataframe_sha256(df: pd.DataFrame, columns: Iterable[str] | None = None) -> str:
    """Stable content fingerprint for cache invalidation and provenance."""
    frame = df if columns is None else df[list(columns)]
    h = hashlib.sha256()
    h.update(json.dumps(list(frame.columns), default=str).encode("utf-8"))
    h.update(json.dumps([str(dtype) for dtype in frame.dtypes], default=str).encode("utf-8"))
    values = pd.util.hash_pandas_object(frame, index=False, categorize=True).to_numpy(dtype="uint64")
    h.update(values.tobytes())
    return h.hexdigest()

def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def month_starts(start: str | pd.Timestamp, end: str | pd.Timestamp) -> list[pd.Timestamp]:
    start_ts = pd.Timestamp(start, tz="UTC") if pd.Timestamp(start).tzinfo is None else pd.Timestamp(start).tz_convert("UTC")
    end_ts = pd.Timestamp(end, tz="UTC") if pd.Timestamp(end).tzinfo is None else pd.Timestamp(end).tz_convert("UTC")
    return list(pd.date_range(start_ts.normalize().replace(day=1), end_ts.normalize().replace(day=1), freq="MS", tz="UTC"))


def infer_epoch_unit(values: Iterable[int | float]) -> str:
    arr = np.asarray(list(values), dtype="float64")
    med = np.nanmedian(np.abs(arr))
    if med >= 1e17:
        return "ns"
    if med >= 1e14:
        return "us"
    if med >= 1e11:
        return "ms"
    return "s"


def to_utc_datetime(values: pd.Series | np.ndarray) -> pd.DatetimeIndex:
    arr = pd.to_numeric(pd.Series(values), errors="coerce")
    unit = infer_epoch_unit(arr.dropna().head(100).tolist())
    return pd.to_datetime(arr, unit=unit, utc=True, errors="coerce")


def atomic_parquet(df: pd.DataFrame, path: str | Path, **kwargs: Any) -> None:
    """Atomically persist a frame as Parquet, with a pickle fallback for minimal test environments."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        df.to_parquet(tmp, index=False, **kwargs)
    except ImportError:
        df.to_pickle(tmp)
    tmp.replace(path)


def read_frame(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    try:
        return pd.read_parquet(path)
    except (ImportError, ValueError):
        return pd.read_pickle(path)


def clip_prob(p: np.ndarray | pd.Series, eps: float = 1e-9) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
