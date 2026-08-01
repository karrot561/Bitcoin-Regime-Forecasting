from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .data_binance import BinanceDownloader, aggregate_mark_5m_to_4h, aggregate_spot_5m_to_4h
from .data_macro import FredDownloader, align_macro_to_grid
from .features import assert_information_set, build_features, eligible_rows, merge_market_sources
from .utils import atomic_parquet, ensure_dirs, file_sha256, get_logger, read_frame, stable_hash

LOGGER = get_logger(__name__)

FEATURE_PROTOCOL_VERSION = "2026-07-14-v3"


def prepare_research_dataset(cfg: dict, force_download: bool = False) -> tuple[pd.DataFrame, dict]:
    paths = cfg["paths"]
    ensure_dirs(paths["raw_dir"], paths["processed_dir"], paths["cache_dir"], paths["results_dir"])
    processed_path = Path(paths["processed_dir"]) / "model_dataset.parquet"
    feature_manifest_path = Path(paths["processed_dir"]) / "feature_manifest.json"
    preparation_hash = stable_hash({
        "feature_protocol_version": FEATURE_PROTOCOL_VERSION,
        "data": cfg["data"],
        "macro": cfg["macro"],
    })
    if processed_path.exists() and feature_manifest_path.exists() and not force_download:
        with feature_manifest_path.open("r", encoding="utf-8") as f:
            cached_manifest = json.load(f)
        if cached_manifest.get("preparation_hash") == preparation_hash:
            cached = read_frame(processed_path)
            if file_sha256(processed_path) != cached_manifest.get("dataset_sha256"):
                raise IOError(
                    f"Processed dataset checksum does not match its manifest: {processed_path}. "
                    "Delete the processed files or rerun with --force-download."
                )
            return cached, cached_manifest
        LOGGER.warning("Processed dataset configuration changed; rebuilding the feature panel.")

    data_cfg = cfg["data"]
    downloader = BinanceDownloader(
        paths["raw_dir"],
        timeout=int(data_cfg.get("timeout_seconds", 60)),
        retries=int(data_cfg.get("retries", 5)),
        verify_checksum=bool(data_cfg.get("verify_checksums", True)),
    )
    symbol, interval = data_cfg["symbol"], data_cfg["source_interval"]
    start, end = data_cfg["start"], data_cfg["end"]
    spot, manifest_spot = downloader.download_archives(
        "spot_klines", symbol, interval, start, end, data_cfg.get("allow_rest_fallback", True), force=force_download
    )
    mark, manifest_mark = downloader.download_archives(
        "mark_klines", symbol, interval, start, end, data_cfg.get("allow_rest_fallback", True), force=force_download
    )
    funding, manifest_funding = downloader.download_archives(
        "funding", symbol, interval, start, end, data_cfg.get("allow_rest_fallback", True), force=force_download
    )
    spot_4h, audit = aggregate_spot_5m_to_4h(spot, int(data_cfg.get("min_five_minute_rows", 46)))
    mark_4h = aggregate_mark_5m_to_4h(mark, int(data_cfg.get("min_five_minute_rows", 46)))

    macro_cfg = cfg["macro"]
    macro_series = list(macro_cfg["series"])
    fred = FredDownloader(paths["raw_dir"] + "/fred", strict_vintage=bool(macro_cfg.get("strict_vintage", True)))
    macro = fred.download_panel(macro_series, start, end, force=force_download)
    macro_manifest_rows = []
    for series_id in macro_series:
        cache_path = fred.cache_path(series_id, start, end)
        series_frame = pd.read_parquet(cache_path)
        macro_manifest_rows.append({
            "dataset": "fred_alfred",
            "series_id": series_id,
            "release_mode": "initial_release" if fred.api_key else "current_release",
            "path": str(cache_path),
            "sha256": file_sha256(cache_path),
            "rows": len(series_frame),
            "min_event_time": str(series_frame["event_date"].min()),
            "max_event_time": str(series_frame["event_date"].max()),
        })
    macro_aligned = align_macro_to_grid(spot_4h["bar_close"], macro, macro_series)
    merged = merge_market_sources(spot_4h, mark_4h, funding, macro_aligned)
    featured, feature_set = build_features(merged, macro_series)
    assert_information_set(featured, feature_set.regime + feature_set.transition + feature_set.prediction)
    model_df = eligible_rows(featured, feature_set, include_macro=True)

    atomic_parquet(featured, Path(paths["processed_dir"]) / "feature_panel_all.parquet")
    atomic_parquet(model_df, processed_path)
    atomic_parquet(audit, Path(paths["processed_dir"]) / "market_data_audit.parquet")
    combined_manifest = pd.concat([manifest_spot, manifest_mark, manifest_funding], ignore_index=True)
    atomic_parquet(combined_manifest, Path(paths["processed_dir"]) / "data_manifest.parquet")
    atomic_parquet(pd.DataFrame(macro_manifest_rows), Path(paths["processed_dir"]) / "macro_data_manifest.parquet")
    feature_manifest = {
        "regime": feature_set.regime,
        "prediction": feature_set.prediction,
        "transition": feature_set.transition,
        "interaction": feature_set.interaction,
        "dataset_rows": len(model_df),
        "dataset_start": str(model_df["bar_close"].min()),
        "dataset_end": str(model_df["bar_close"].max()),
        "dataset_sha256": file_sha256(processed_path),
        "preparation_hash": preparation_hash,
        "feature_protocol_version": FEATURE_PROTOCOL_VERSION,
    }
    with feature_manifest_path.open("w", encoding="utf-8") as f:
        json.dump(feature_manifest, f, indent=2)
    LOGGER.info("Prepared %d model rows at %s", len(model_df), processed_path)
    return model_df, feature_manifest
