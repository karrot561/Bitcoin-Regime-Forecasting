import io
import zipfile

import numpy as np
import pandas as pd

from btc_regime.data_binance import BinanceDownloader
from btc_regime.data_macro import align_macro_to_grid


def _write_zip(path, rows):
    buffer = io.StringIO()
    for row in rows:
        buffer.write(",".join(map(str, row)) + "\n")
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("data.csv", buffer.getvalue())


def test_kline_parser_accepts_microsecond_epochs(tmp_path):
    base = pd.Timestamp("2025-01-01 00:00:00", tz="UTC")
    open_us = int(base.timestamp() * 1_000_000)
    close_us = open_us + 5 * 60 * 1_000_000 - 1_000
    row = [open_us, 100, 101, 99, 100.5, 10, close_us, 1005, 7, 6, 603, 0]
    path = tmp_path / "kline.zip"
    _write_zip(path, [row])
    parsed = BinanceDownloader.parse_kline_archive(path)
    assert parsed.loc[0, "open_time"] == base
    assert np.isclose(parsed.loc[0, "close"], 100.5)


def test_macro_alignment_preserves_independent_release_calendars():
    grid = pd.Series(pd.to_datetime([
        "2024-01-03 00:00:00+00:00", "2024-01-04 00:00:00+00:00"
    ]))
    panel = pd.DataFrame({
        "event_date": pd.to_datetime(["2024-01-01", "2024-01-02"], utc=True),
        "VIXCLS": [12.0, 13.0],
        "VIXCLS__availability_time": pd.to_datetime([
            "2024-01-02 22:00:00+00:00", "2024-01-03 22:00:00+00:00"
        ]),
        "DGS10": [4.0, 4.1],
        "DGS10__availability_time": pd.to_datetime([
            "2024-01-02 18:00:00+00:00", "2024-01-03 18:00:00+00:00"
        ]),
    })
    aligned = align_macro_to_grid(grid, panel, ["VIXCLS", "DGS10"])
    assert aligned.loc[0, "VIXCLS"] == 12.0
    assert aligned.loc[0, "DGS10"] == 4.0
    assert aligned.loc[1, "VIXCLS"] == 13.0
    assert aligned.loc[1, "DGS10"] == 4.1
    assert (aligned["availability_time"] <= aligned["bar_close"]).all()


def test_market_macro_merge_uses_timestamps_not_row_positions():
    from btc_regime.features import merge_market_sources

    times = pd.date_range("2024-01-01", periods=3, freq="4h", tz="UTC")
    spot = pd.DataFrame({
        "bar_open": times, "bar_close": times + pd.Timedelta(hours=4),
        "open": [1, 2, 3], "high": [1, 2, 3], "low": [1, 2, 3], "close": [1, 2, 3],
        "volume": 1.0, "quote_volume": 1.0, "taker_buy_quote_volume": 0.5,
        "n_trades": 1, "n_5m": 48, "realized_variance": 0.01,
    })
    # Deliberately remove the middle mark bar; an inner merge must not shift macro rows.
    mark = pd.DataFrame({
        "bar_open": times[[0, 2]], "bar_close": (times + pd.Timedelta(hours=4))[[0, 2]],
        "mark_close": [1.0, 3.0],
    })
    funding = pd.DataFrame({
        "funding_time": [times[0]], "funding_rate": [0.0],
    })
    macro = pd.DataFrame({
        "bar_close": times + pd.Timedelta(hours=4),
        "VIXCLS": [10.0, 20.0, 30.0],
        "availability_time": times,
    })
    merged = merge_market_sources(spot, mark, funding, macro)
    assert merged["bar_close"].tolist() == [times[0] + pd.Timedelta(hours=4), times[2] + pd.Timedelta(hours=4)]
    assert merged["VIXCLS"].tolist() == [10.0, 30.0]
