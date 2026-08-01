from __future__ import annotations

import io
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .utils import ensure_dirs, file_sha256, get_logger, month_starts, to_utc_datetime

LOGGER = get_logger(__name__)


def _as_utc_timestamp(value: str | pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")

KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "n_trades", "taker_buy_base_volume", "taker_buy_quote_volume", "ignore",
]


@dataclass(frozen=True)
class DownloadRecord:
    dataset: str
    symbol: str
    interval: str
    month: str
    url: str
    path: str
    sha256: str
    rows: int
    min_event_time: str
    max_event_time: str
    retrieved_at_utc: str


class BinanceDownloader:
    """Download Binance public archives, with REST fallbacks for missing files.

    Public archive paths follow Binance's official binance-public-data layout.
    No API key is required for market-data downloads.
    """

    ARCHIVE_ROOT = "https://data.binance.vision/data"
    SPOT_API = "https://api.binance.com"
    FUTURES_API = "https://fapi.binance.com"

    def __init__(self, raw_dir: str | Path, timeout: int = 60, retries: int = 5, verify_checksum: bool = True):
        self.raw_dir = Path(raw_dir)
        self.timeout = timeout
        self.verify_checksum = verify_checksum
        ensure_dirs(self.raw_dir)
        retry = Retry(
            total=retries,
            backoff_factor=1.0,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET", "HEAD"}),
            respect_retry_after_header=True,
        )
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "btc-regime-research/0.1"})
        self.session.mount("https://", HTTPAdapter(max_retries=retry))

    @staticmethod
    def archive_url(dataset: Literal["spot_klines", "mark_klines", "funding"], symbol: str, interval: str, month: pd.Timestamp) -> str:
        ym = month.strftime("%Y-%m")
        if dataset == "spot_klines":
            return f"{BinanceDownloader.ARCHIVE_ROOT}/spot/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{ym}.zip"
        if dataset == "mark_klines":
            return f"{BinanceDownloader.ARCHIVE_ROOT}/futures/um/monthly/markPriceKlines/{symbol}/{interval}/{symbol}-{interval}-{ym}.zip"
        if dataset == "funding":
            return f"{BinanceDownloader.ARCHIVE_ROOT}/futures/um/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{ym}.zip"
        raise ValueError(dataset)

    def _download_file(self, url: str, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > 0:
            return
        partial = path.with_suffix(path.suffix + ".part")
        with self.session.get(url, stream=True, timeout=self.timeout) as response:
            if response.status_code == 404:
                raise FileNotFoundError(url)
            response.raise_for_status()
            with partial.open("wb") as f:
                for chunk in response.iter_content(1 << 20):
                    if chunk:
                        f.write(chunk)
        partial.replace(path)

    def _verify_remote_checksum(self, url: str, path: Path) -> None:
        if not self.verify_checksum:
            return
        response = self.session.get(url + ".CHECKSUM", timeout=self.timeout)
        if response.status_code == 404:
            LOGGER.warning("No checksum published for %s", url)
            return
        response.raise_for_status()
        expected = response.text.strip().split()[0].lower()
        actual = file_sha256(path)
        if expected != actual:
            path.unlink(missing_ok=True)
            raise IOError(f"Checksum mismatch for {path.name}: expected {expected}, got {actual}")

    @staticmethod
    def _read_zip_csv(path: Path, header: int | None = None) -> pd.DataFrame:
        with zipfile.ZipFile(path) as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if len(csv_names) != 1:
                raise ValueError(f"Expected one CSV in {path}, found {csv_names}")
            with zf.open(csv_names[0]) as f:
                return pd.read_csv(f, header=header, low_memory=False)

    @staticmethod
    def parse_kline_archive(path: str | Path) -> pd.DataFrame:
        path = Path(path)
        df = BinanceDownloader._read_zip_csv(path, header=None)
        # Recent archives can contain a header; detect it rather than assuming.
        if str(df.iloc[0, 0]).lower().replace(" ", "_") in {"open_time", "opentime"}:
            df = df.iloc[1:].reset_index(drop=True)
        if df.shape[1] < 12:
            raise ValueError(f"Unexpected kline schema in {path}: {df.shape[1]} columns")
        df = df.iloc[:, :12]
        df.columns = KLINE_COLUMNS
        for col in ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base_volume", "taker_buy_quote_volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["n_trades"] = pd.to_numeric(df["n_trades"], errors="coerce").fillna(0).astype("int64")
        df["open_time"] = to_utc_datetime(df["open_time"])
        df["close_time"] = to_utc_datetime(df["close_time"])
        df = df.dropna(subset=["open_time", "close", "open", "high", "low"])
        return df

    @staticmethod
    def parse_mark_archive(path: str | Path) -> pd.DataFrame:
        df = BinanceDownloader.parse_kline_archive(path)
        return df[["open_time", "open", "high", "low", "close", "close_time"]].copy()

    @staticmethod
    def parse_funding_archive(path: str | Path) -> pd.DataFrame:
        path = Path(path)
        raw = BinanceDownloader._read_zip_csv(path, header=None)
        # Funding archives have changed schema over time. Preserve a flexible parser.
        first = [str(x).strip().lower() for x in raw.iloc[0].tolist()]
        has_header = any("fund" in x or "time" in x for x in first)
        if has_header:
            header = [str(x).strip() for x in raw.iloc[0].tolist()]
            df = raw.iloc[1:].copy()
            df.columns = header
            lower = {c: c.lower().replace("_", "") for c in df.columns}
            time_candidates = [c for c, lc in lower.items() if "time" in lc or "calctime" in lc]
            rate_candidates = [c for c, lc in lower.items() if "fundingrate" in lc or lc in {"rate", "lastfundingrate"}]
            if not time_candidates or not rate_candidates:
                raise ValueError(f"Could not identify funding columns in {path}: {list(df.columns)}")
            time_col, rate_col = time_candidates[0], rate_candidates[0]
        else:
            df = raw.copy()
            # Official monthly archives generally place time first and rate last or second.
            time_col = df.columns[0]
            numeric = df.apply(pd.to_numeric, errors="coerce")
            candidates = []
            for col in df.columns[1:]:
                vals = numeric[col].dropna()
                if len(vals) and vals.abs().quantile(0.99) < 0.1:
                    candidates.append(col)
            if not candidates:
                raise ValueError(f"Could not infer funding-rate column in {path}")
            rate_col = candidates[-1]
        out = pd.DataFrame({
            "funding_time": to_utc_datetime(df[time_col]),
            "funding_rate": pd.to_numeric(df[rate_col], errors="coerce"),
        }).dropna().drop_duplicates("funding_time").sort_values("funding_time")
        return out

    def download_archives(
        self,
        dataset: Literal["spot_klines", "mark_klines", "funding"],
        symbol: str,
        interval: str,
        start: str,
        end: str,
        allow_rest_fallback: bool = True,
        force: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        frames: list[pd.DataFrame] = []
        records: list[DownloadRecord] = []
        for month in month_starts(start, end):
            url = self.archive_url(dataset, symbol, interval, month)
            path = self.raw_dir / dataset / symbol / f"{month:%Y-%m}.zip"
            if force:
                path.unlink(missing_ok=True)
                path.with_suffix(path.suffix + ".part").unlink(missing_ok=True)
            try:
                self._download_file(url, path)
                self._verify_remote_checksum(url, path)
                if dataset == "spot_klines":
                    frame = self.parse_kline_archive(path)
                elif dataset == "mark_klines":
                    frame = self.parse_mark_archive(path)
                else:
                    frame = self.parse_funding_archive(path)
                frames.append(frame)
                records.append(DownloadRecord(
                    dataset, symbol, interval, month.strftime("%Y-%m"), url, str(path),
                    file_sha256(path), len(frame), str(frame.iloc[:, 0].min()),
                    str(frame.iloc[:, 0].max()), datetime.now(timezone.utc).isoformat(),
                ))
            except FileNotFoundError:
                if not allow_rest_fallback:
                    raise
                LOGGER.warning("Archive unavailable; using REST fallback for %s %s", dataset, month.strftime("%Y-%m"))
                month_end = min(month + pd.offsets.MonthBegin(1), _as_utc_timestamp(end) + pd.Timedelta(seconds=1))
                frame = self.download_rest(dataset, symbol, interval, month, month_end)
                frames.append(frame)
                records.append(DownloadRecord(
                    dataset, symbol, interval, month.strftime("%Y-%m"), "REST", "", "",
                    len(frame), str(frame.iloc[:, 0].min()) if len(frame) else "",
                    str(frame.iloc[:, 0].max()) if len(frame) else "",
                    datetime.now(timezone.utc).isoformat(),
                ))
        if not frames:
            raise RuntimeError(f"No {dataset} data were downloaded")
        out = pd.concat(frames, ignore_index=True).sort_values(frames[0].columns[0]).drop_duplicates(frames[0].columns[0])
        start_ts, end_ts = _as_utc_timestamp(start), _as_utc_timestamp(end)
        time_col = "funding_time" if dataset == "funding" else "open_time"
        out = out[(out[time_col] >= start_ts) & (out[time_col] <= end_ts)].reset_index(drop=True)
        return out, pd.DataFrame([r.__dict__ for r in records])

    def download_rest(self, dataset: str, symbol: str, interval: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        start_ms = int(pd.Timestamp(start).timestamp() * 1000)
        end_ms = int(pd.Timestamp(end).timestamp() * 1000) - 1
        if dataset == "funding":
            rows: list[dict] = []
            cursor = start_ms
            while cursor <= end_ms:
                response = self.session.get(
                    self.FUTURES_API + "/fapi/v1/fundingRate",
                    params={"symbol": symbol, "startTime": cursor, "endTime": end_ms, "limit": 1000},
                    timeout=self.timeout,
                )
                response.raise_for_status()
                batch = response.json()
                if not batch:
                    break
                rows.extend(batch)
                next_cursor = int(batch[-1]["fundingTime"]) + 1
                if next_cursor <= cursor:
                    break
                cursor = next_cursor
                time.sleep(0.05)
            return pd.DataFrame({
                "funding_time": pd.to_datetime([r["fundingTime"] for r in rows], unit="ms", utc=True),
                "funding_rate": pd.to_numeric([r["fundingRate"] for r in rows]),
            })

        if dataset == "spot_klines":
            base, endpoint, limit = self.SPOT_API, "/api/v3/klines", 1000
        elif dataset == "mark_klines":
            base, endpoint, limit = self.FUTURES_API, "/fapi/v1/markPriceKlines", 1500
        else:
            raise ValueError(dataset)
        rows: list[list] = []
        cursor = start_ms
        interval_ms = pd.Timedelta(interval).total_seconds() * 1000 if interval.endswith("min") else 5 * 60 * 1000
        while cursor <= end_ms:
            response = self.session.get(
                base + endpoint,
                params={"symbol": symbol, "interval": interval, "startTime": cursor, "endTime": end_ms, "limit": limit},
                timeout=self.timeout,
            )
            response.raise_for_status()
            batch = response.json()
            if not batch:
                break
            rows.extend(batch)
            next_cursor = int(batch[-1][0]) + int(interval_ms)
            if next_cursor <= cursor:
                break
            cursor = next_cursor
            time.sleep(0.05)
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        while df.shape[1] < 12:
            df[df.shape[1]] = 0
        df = df.iloc[:, :12]
        df.columns = KLINE_COLUMNS
        for col in ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base_volume", "taker_buy_quote_volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
        return df if dataset == "spot_klines" else df[["open_time", "open", "high", "low", "close", "close_time"]]


def aggregate_spot_5m_to_4h(spot: pd.DataFrame, min_complete: int = 46) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate spot 5-minute klines into UTC-aligned four-hour bars."""
    df = spot.copy().sort_values("open_time").drop_duplicates("open_time")
    bad = (
        (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
        | (df["volume"] < 0)
        | (df["quote_volume"] < 0)
        | (df["high"] < df["low"])
    )
    audit = pd.DataFrame({"open_time": df["open_time"], "bad_market_record": bad})
    df = df.loc[~bad].copy()
    df["log_close"] = np.log(df["close"])
    df["ret_5m"] = df["log_close"].diff()
    df["bar_open"] = df["open_time"].dt.floor("4h")
    grouped = df.groupby("bar_open", sort=True)
    bars = grouped.agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
        volume=("volume", "sum"), quote_volume=("quote_volume", "sum"),
        taker_buy_quote_volume=("taker_buy_quote_volume", "sum"), n_trades=("n_trades", "sum"),
        n_5m=("open_time", "size"), realized_variance=("ret_5m", lambda x: np.nansum(np.square(x))),
        last_5m_time=("open_time", "max"),
    ).reset_index()
    bars["bar_close"] = bars["bar_open"] + pd.Timedelta(hours=4)
    bars["complete"] = bars["n_5m"] >= min_complete
    incomplete = bars.loc[~bars["complete"], ["bar_open", "n_5m", "last_5m_time"]].copy()
    bars = bars.loc[bars["complete"]].drop(columns=["complete", "last_5m_time"]).reset_index(drop=True)
    return bars, pd.concat([audit, incomplete], ignore_index=True, sort=False)


def aggregate_mark_5m_to_4h(mark: pd.DataFrame, min_complete: int = 46) -> pd.DataFrame:
    df = mark.copy().sort_values("open_time").drop_duplicates("open_time")
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1) & (df["high"] >= df["low"])]
    df["bar_open"] = df["open_time"].dt.floor("4h")
    bars = df.groupby("bar_open", sort=True).agg(
        mark_open=("open", "first"), mark_high=("high", "max"), mark_low=("low", "min"),
        mark_close=("close", "last"), mark_n_5m=("open_time", "size"),
    ).reset_index()
    bars = bars[bars["mark_n_5m"] >= min_complete].copy()
    bars["bar_close"] = bars["bar_open"] + pd.Timedelta(hours=4)
    return bars.reset_index(drop=True)
