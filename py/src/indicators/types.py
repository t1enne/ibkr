"""Shared value types for the indicator packages.

Frozen OHLC(V) bar bundles and MACD parameters let callers pass one immutable
domain value instead of re-threading the same price series as separate
arguments through the batch and online indicator layers.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class OhlcBars:
    """High, low and close price series for one instrument."""

    high: pd.Series
    low: pd.Series
    close: pd.Series


@dataclass(frozen=True)
class OhlcvBars:
    """OHLC price series plus trade volume for one instrument."""

    high: pd.Series
    low: pd.Series
    close: pd.Series
    volume: pd.Series


@dataclass(frozen=True)
class MacdParams:
    """MACD periods used by :func:`src.indicators.ta.macd`."""

    fast: int = 12
    slow: int = 26
    signal: int = 9
