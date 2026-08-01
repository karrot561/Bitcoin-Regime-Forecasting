from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .utils import atomic_parquet, ensure_dirs, get_logger

LOGGER = get_logger(__name__)


class FredDownloader:
    """Download FRED/ALFRED observations with first-release values when possible."""

    ENDPOINT = "https://api.stlouisfed.org/fred/series/observations"
    GRAPH_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"

    def __init__(self, cache_dir: str | Path, api_key: str | None = None, strict_vintage: bool = True):
        self.cache_dir = Path(cache_dir)
        ensure_dirs(self.cache_dir)
        self.api_key = api_key or os.getenv("FRED_API_KEY")
        self.strict_vintage = strict_vintage
        retry = Retry(total=5, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504))
        self.session = requests.Session()
        self.session.mount("https://", HTTPAdapter(max_retries=retry))

    def cache_path(self, series_id: str, start: str, end: str) -> Path:
        start_tag = pd.Timestamp(start).date().isoformat()
        end_tag = pd.Timestamp(end).date().isoformat()
        mode = "initial_release" if self.api_key else "current_release"
        return self.cache_dir / f"{series_id}_{mode}_{start_tag}_{end_tag}.parquet"

    def download_series(self, series_id: str, start: str, end: str, force: bool = False) -> pd.DataFrame:
        path = self.cache_path(series_id, start, end)
        if path.exists() and not force:
            return pd.read_parquet(path)
        if self.api_key:
            params = {
                "api_key": self.api_key,
                "file_type": "json",
                "series_id": series_id,
                "observation_start": pd.Timestamp(start).date().isoformat(),
                "observation_end": pd.Timestamp(end).date().isoformat(),
                # output_type=4 still obeys the real-time period.  Use a fixed
                # period spanning the sample, rather than the API default of today.
                "realtime_start": pd.Timestamp(start).date().isoformat(),
                "realtime_end": (pd.Timestamp(end).normalize() + pd.Timedelta(days=2)).date().isoformat(),
                "output_type": 4,  # Observations, initial release only.
                "limit": 100000,
            }
            try:
                df = self._request_fred_observations(params=params, series_id=series_id)
            except requests.HTTPError as exc:
                # Some FRED daily financial-market series (for example SP500) exist in
                # FRED but not ALFRED.  They reject historical realtime_start /
                # realtime_end queries with: "series does not exist in ALFRED".
                # First retry the ALFRED-compatible real-time-period shape.  If that
                # still fails because the series is FRED-only, fall back to ordinary
                # FRED observations with the realtime parameters removed.  This fallback
                # is acceptable for market-price series that are not revised in the same
                # way as macro releases; the point-in-time guarantee is then enforced by
                # conservative availability timestamps before 4h-bar alignment.
                status = getattr(exc.response, "status_code", None)
                body = getattr(exc.response, "text", "")[:800]
                if status != 400:
                    raise RuntimeError(
                        f"FRED request failed for {series_id} with status {status}: {body}"
                    ) from exc

                LOGGER.warning(
                    "FRED output_type=4 rejected for %s; retrying with output_type=1 real-time-period fallback. Response: %s",
                    series_id, body.replace("\n", " ")[:350],
                )
                fallback_params = dict(params)
                fallback_params["output_type"] = 1
                try:
                    df = self._request_fred_observations(params=fallback_params, series_id=series_id)
                    if "vintage_date" in df.columns:
                        df = (
                            df.sort_values(["event_date", "vintage_date"])
                              .drop_duplicates("event_date", keep="first")
                              .sort_values("event_date")
                        )
                except requests.HTTPError as fallback_exc:
                    fallback_status = getattr(fallback_exc.response, "status_code", None)
                    fallback_body = getattr(fallback_exc.response, "text", "")[:800]
                    alfred_unavailable = (
                        fallback_status == 400
                        and "does not exist in ALFRED" in fallback_body
                    )
                    if not alfred_unavailable:
                        raise RuntimeError(
                            f"FRED fallback request failed for {series_id} with status "
                            f"{fallback_status}: {fallback_body}"
                        ) from fallback_exc

                    LOGGER.warning(
                        "FRED series %s is not available in ALFRED; retrying as ordinary FRED current-release market series with realtime parameters removed. Response: %s",
                        series_id, fallback_body.replace("\n", " ")[:350],
                    )
                    fred_only_params = dict(params)
                    fred_only_params.pop("realtime_start", None)
                    fred_only_params.pop("realtime_end", None)
                    fred_only_params.pop("output_type", None)
                    df = self._request_fred_observations(params=fred_only_params, series_id=series_id)
                    df["source_mode"] = "fred_current_release_non_alfred"
        else:
            if self.strict_vintage:
                raise RuntimeError(
                    "FRED_API_KEY is required for initial-release ALFRED data. "
                    "Create a free key and set os.environ['FRED_API_KEY']; or set macro.strict_vintage=false for a non-paper smoke run."
                )
            LOGGER.warning("FRED_API_KEY missing: using current-release CSV for %s. Do not use this fallback for final paper results.", series_id)
            response = self.session.get(self.GRAPH_CSV, params={"id": series_id, "cosd": start, "coed": end}, timeout=60)
            response.raise_for_status()
            df = pd.read_csv(io.StringIO(response.text))
            df.columns = ["event_date", series_id]
            df["event_date"] = pd.to_datetime(df["event_date"], utc=True)
            df[series_id] = pd.to_numeric(df[series_id], errors="coerce")
            df = df.dropna(subset=[series_id])
        df["availability_time"] = (
            df["event_date"].dt.normalize() + pd.Timedelta(days=1, hours=22)
        )
        atomic_parquet(df, path)
        return df


    def _request_fred_observations(self, params: dict, series_id: str) -> pd.DataFrame:
        response = self.session.get(self.ENDPOINT, params=params, timeout=60)
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            raise exc
        payload = response.json()
        obs = payload.get("observations", [])
        df = pd.DataFrame(obs)
        if df.empty:
            raise RuntimeError(f"FRED returned no observations for {series_id}")
        if "date" not in df.columns or "value" not in df.columns:
            raise RuntimeError(f"Unexpected FRED response for {series_id}: columns={list(df.columns)}")
        df = df.rename(columns={"date": "event_date", "value": series_id})
        df["event_date"] = pd.to_datetime(df["event_date"], utc=True)
        df[series_id] = pd.to_numeric(df[series_id].replace(".", pd.NA), errors="coerce")
        keep = ["event_date", series_id]
        if "realtime_start" in df.columns:
            df["vintage_date"] = pd.to_datetime(df["realtime_start"], utc=True)
            keep.append("vintage_date")
        return df[keep].dropna(subset=[series_id]).sort_values("event_date")

    def download_panel(self, series_ids: Iterable[str], start: str, end: str, force: bool = False) -> pd.DataFrame:
        """Return a wide point-in-time panel with a separate availability timestamp per series.

        Series are intentionally not merged on a shared availability timestamp: FRED
        series can have different release calendars.  Keeping series-specific timestamps
        prevents an as-of join from accidentally discarding all but the most recently
        released variable.
        """
        panel: pd.DataFrame | None = None
        for series_id in series_ids:
            df = self.download_series(series_id, start, end, force=force).copy()
            avail_col = f"{series_id}__availability_time"
            part = df[["event_date", "availability_time", series_id]].rename(
                columns={"availability_time": avail_col}
            )
            panel = part if panel is None else panel.merge(part, on="event_date", how="outer", validate="one_to_one")
        if panel is None:
            raise ValueError("No series IDs supplied")
        return panel.sort_values("event_date").reset_index(drop=True)


def align_macro_to_grid(grid_close: pd.Series, macro_panel: pd.DataFrame, series_ids: list[str]) -> pd.DataFrame:
    """Backward as-of join each macro series by its own declared availability time.

    The output stores per-series staleness and a row-wise maximum availability timestamp
    used by the global information-set assertion.
    """
    base = pd.DataFrame({"bar_close": pd.to_datetime(grid_close, utc=True)}).sort_values("bar_close").reset_index(drop=True)
    joined = base.copy()
    availability_columns: list[str] = []
    for sid in series_ids:
        avail_col = f"{sid}__availability_time"
        if avail_col not in macro_panel or sid not in macro_panel:
            raise KeyError(f"Macro panel is missing {sid} or {avail_col}")
        right = macro_panel[[avail_col, sid]].dropna(subset=[avail_col, sid]).sort_values(avail_col)
        if right[avail_col].duplicated().any():
            right = right.drop_duplicates(avail_col, keep="last")
        aligned = pd.merge_asof(
            base, right, left_on="bar_close", right_on=avail_col,
            direction="backward", allow_exact_matches=True,
        )
        joined[sid] = aligned[sid].to_numpy()
        joined[avail_col] = aligned[avail_col].to_numpy()
        joined[f"{sid}_stale_bars"] = (
            (joined["bar_close"] - joined[avail_col]).dt.total_seconds() / 14400.0
        ).clip(lower=0)
        availability_columns.append(avail_col)
    joined["availability_time"] = joined[availability_columns].max(axis=1)
    return joined

