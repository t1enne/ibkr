from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import numpy as np
import pandas as pd
import pytest

from src.bt.strategies import vwatr_div_dsl as vwatr
from src.bt.strategies.dsl import StrategyContext
from src.indicators.macro.vix_band import VIX_BAND_FACTOR


def _series(defaults: float, overrides: dict[str, float], days: int = 30) -> pd.Series:
    idx = pd.date_range("2025-01-01", periods=days, freq="D")
    values = [defaults] * days
    for day, value in overrides.items():
        values[idx.get_loc(pd.Timestamp(day))] = value
    return pd.Series(values, index=idx, name="vix")


def _score(series: pd.Series, stamp: str, interval: str) -> float:
    dates = np.asarray(series.index.values, dtype="datetime64[ns]")
    values = series.to_numpy(dtype=float)
    ctx = SimpleNamespace(
        shared={vwatr._FRED_CACHE_KEY: {vwatr.VIX_ASSET: (dates, values)}},
        interval=interval,
        candle=SimpleNamespace(timestamp=pd.Timestamp(stamp)),
    )
    return vwatr._fred_band_score(cast(StrategyContext, ctx))


def test_intraday_cursor_reads_prior_completed_session() -> None:
    series = _series(20.0, {"2025-01-21": 10.0, "2025-01-22": 30.0})
    assert _score(series, "2025-01-22 13:30", "30m") == pytest.approx(VIX_BAND_FACTOR)


def test_daily_cursor_keeps_strict_before_timestamp_lookup() -> None:
    series = _series(5.0, {"2025-01-20": 20.0, "2025-01-21": 1.0})
    assert _score(series, "2025-01-21 00:00", "1d") == 1.0
