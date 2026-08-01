from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TimeFold:
    name: str
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    is_holdout: bool = False


def _utc(ts: str | pd.Timestamp) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def quarterly_outer_folds(
    supervised_start: str,
    development_start: str,
    development_end: str,
    holdout_start: str,
    holdout_end: str,
) -> list[TimeFold]:
    supervised_start = _utc(supervised_start)
    development_start = _utc(development_start)
    development_end = _utc(development_end)
    holdout_start = _utc(holdout_start)
    holdout_end = _utc(holdout_end)
    starts = list(pd.date_range(development_start, development_end, freq="QS", inclusive="both"))
    starts += list(pd.date_range(holdout_start, holdout_end, freq="QS", inclusive="both"))
    folds = []
    for start in starts:
        end = min(start + pd.offsets.QuarterBegin(startingMonth=1), holdout_end + pd.Timedelta(seconds=1))
        if end <= start:
            end = start + pd.DateOffset(months=3)
        is_holdout = start >= holdout_start
        folds.append(TimeFold(
            name=f"{start:%YQ}{start.quarter}",
            train_start=supervised_start,
            train_end=start,
            test_start=start,
            test_end=end,
            is_holdout=is_holdout,
        ))
    return [f for f in folds if f.test_start <= holdout_end]


def inner_validation_folds(outer_train_start: pd.Timestamp, outer_train_end: pd.Timestamp, n_quarters: int = 3) -> list[TimeFold]:
    outer_train_start, outer_train_end = _utc(outer_train_start), _utc(outer_train_end)
    starts = [outer_train_end - pd.DateOffset(months=3 * i) for i in range(n_quarters, 0, -1)]
    folds = []
    for start in starts:
        end = min(start + pd.DateOffset(months=3), outer_train_end)
        if start <= outer_train_start:
            continue
        folds.append(TimeFold(
            name=f"inner_{start:%Y%m}",
            train_start=outer_train_start,
            train_end=start,
            test_start=start,
            test_end=end,
            is_holdout=False,
        ))
    return folds


def split_frame(df: pd.DataFrame, fold: TimeFold, time_col: str = "bar_close", purge_bars: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = df[(df[time_col] >= fold.train_start) & (df[time_col] < fold.train_end)].copy()
    test = df[(df[time_col] >= fold.test_start) & (df[time_col] < fold.test_end)].copy()
    if "label_end_time" in train:
        train = train[train["label_end_time"] <= fold.train_end]
    elif purge_bars:
        train = train.iloc[:-purge_bars]
    return train.reset_index(drop=True), test.reset_index(drop=True)


def contiguous_quarter_blocks(times: pd.Series, after: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    times = pd.to_datetime(times, utc=True)
    start = max(_utc(after), times.min())
    starts = pd.date_range(start.to_period("Q").start_time.tz_localize("UTC"), times.max() + pd.Timedelta(seconds=1), freq="QS")
    blocks = []
    for s in starts:
        e = s + pd.DateOffset(months=3)
        if e <= start:
            continue
        blocks.append((max(s, start), e))
    return blocks
