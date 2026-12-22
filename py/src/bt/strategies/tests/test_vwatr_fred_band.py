"""VIX band visibility on the intraday vs daily venue.

Methodology: patch ``load_daily`` to hand-built daily VIX series and call
``_fred_band_score`` on a minimal context whose cursor is the only variable.
The intraday case puts a low print on day T and a high print on T+1: a cursor
on T+1 must still read T's print (factor 0.80), not T+1's own close (factor
1.0). The daily case pins the pre-existing strict-before-timestamp lookup: at
midnight T the score sees T-1's print, not T's.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pandas as pd
import pytest

from src.bt.strategies import vwatr_div_dsl as vwatr
from src.bt.strategies.dsl import StrategyContext
from src.indicators.macro.vix_band import VIX_BAND_FACTOR


def _series(defaults: float, overrides: dict[str, float], days: int = 30) -> pd.Series:
    """Daily VIX grid from 2025-01-01 with ``overrides`` by date."""
    idx = pd.date_range("2025-01-01", periods=days, freq="D")
    values = [defaults] * days
    for day, value in overrides.items():
        values[idx.get_loc(pd.Timestamp(day))] = value
    return pd.Series(values, index=idx, name="vix")


def _score(
    monkeypatch: pytest.MonkeyPatch,
    series: pd.Series,
    stamp: str,
    interval: str,
) -> float:
    """Score at ``stamp`` on ``interval`` over a fresh per-run cache."""
    monkeypatch.setattr(vwatr, "load_daily", lambda _: series)
    ctx = SimpleNamespace(
        shared={},
        interval=interval,
        candle=SimpleNamespace(timestamp=pd.Timestamp(stamp)),
    )
    return vwatr._fred_band_score(cast(StrategyContext, ctx))


def test_intraday_cursor_reads_prior_completed_session(monkeypatch):
    """T+1 intraday sees T's low print, never T+1's own high close."""
    series = _series(20.0, {"2025-01-21": 10.0, "2025-01-22": 30.0})
    assert _score(monkeypatch, series, "2025-01-22 13:30", "30m") == pytest.approx(
        VIX_BAND_FACTOR
    )


def test_daily_cursor_keeps_strict_before_timestamp_lookup(monkeypatch):
    """Daily venue stays identical: midnight T reads T-1, not T's print."""
    series = _series(5.0, {"2025-01-20": 20.0, "2025-01-21": 1.0})
    assert _score(monkeypatch, series, "2025-01-21 00:00", "1d") == 1.0
