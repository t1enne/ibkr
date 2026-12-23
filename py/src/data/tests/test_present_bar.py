"""The read rule a 30m-native store demands: `present_bar` and its two callers."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from src.data.db import query_candles
from src.data.dl import _window
from src.data.resample import present_bar
from src.data.tests.support import env_vars, ohlcv_frame, write_candle_db
from src.data.types import CandleWindow
from src.intervals import NATIVE_BAR, CandleBarError
from src.timestamps import parse_timestamp
from src.utils import LocalCandleRequest, get_local_candles

_DAY = "2024-01-02"


def _stamps(step: int) -> pd.DatetimeIndex:
    start = parse_timestamp(f"{_DAY} 14:30")
    return pd.DatetimeIndex(
        [start + pd.Timedelta(minutes=30 * i * step) for i in range(13 // step)]
    )


@pytest.fixture()
def seeded(tmp_path: Path) -> Iterator[Path]:
    db = tmp_path / "candles.db"
    write_candle_db(
        db,
        [
            ("SPY", int(ts.value // 1_000_000), 10.0 + i, 11.0, 9.0, 10.5 + i, 100.0)
            for i, ts in enumerate(_stamps(1))
        ],
    )
    with env_vars(IBKR_DB_PATH=str(db)):
        yield db


def test_native_passthrough_and_coarser_resample(
    capsys: pytest.CaptureFixture[str],
) -> None:
    df = ohlcv_frame(_stamps(1))
    assert present_bar(df, NATIVE_BAR) is df
    assert capsys.readouterr().err == ""
    out = present_bar(df, "1h")
    assert list(out.index) == [
        parse_timestamp(f"2024-01-02 {h}:30") for h in range(14, 21)
    ]
    assert out["open"].iloc[0] == 10.0
    assert out["close"].iloc[0] == 11.5
    assert out["volume"].iloc[0] == 300.0
    assert out["volume"].iloc[-1] == 1300.0


@pytest.mark.parametrize(("bar", "word"), [("5m", "finer"), ("hourly", "unparseable")])
def test_bad_bar_warns_then_raises(
    capsys: pytest.CaptureFixture[str], bar: str, word: str
) -> None:
    with pytest.raises(CandleBarError):
        present_bar(ohlcv_frame(_stamps(1)), bar)
    assert word in capsys.readouterr().err


def test_off_cadence_passthrough_warns_but_returns_rows(
    capsys: pytest.CaptureFixture[str],
) -> None:
    df = ohlcv_frame(_stamps(2))
    out = present_bar(df, NATIVE_BAR)
    assert len(out) == len(df)
    assert "cadence" in capsys.readouterr().err
    present_bar(ohlcv_frame(_stamps(2)[:2]), NATIVE_BAR)
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("bar", ["5m", "1m"])
def test_both_loaders_share_the_refusal_and_the_1h_view(seeded: Path, bar: str) -> None:
    with pytest.raises(CandleBarError):
        query_candles("SPY", CandleWindow(bar=bar), db_path=str(seeded))
    if bar == "5m":
        with pytest.raises(CandleBarError):
            get_local_candles(LocalCandleRequest("SPY", bar="5m"))
    via_query = query_candles("SPY", CandleWindow(bar="1h"), db_path=str(seeded))
    via_utils = get_local_candles(LocalCandleRequest("SPY", bar="1h"))
    pd.testing.assert_frame_equal(via_query, via_utils)
    assert len(via_query) == 7


def test_download_guard_refuses_non_native_and_accepts_alias(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(CandleBarError, match="stored"):
        _window(date(2024, 1, 1), date(2024, 1, 2), "1d")
    assert "refusing to download" in capsys.readouterr().err
    for bar in (NATIVE_BAR, "30min"):
        assert _window(date(2024, 1, 1), date(2024, 1, 2), bar).bar == bar
