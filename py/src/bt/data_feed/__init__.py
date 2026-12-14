"""Functional data feed module.

Provides pure functions for loading and transforming market data into Candles.
Can be injected into Backtest engine via EngineDependencies.

Usage:
    from src.bt.data_feed import load_candles, candles_from_dataframe

    # Load data
    df = load_candles(["AAPL", "MSFT"], start, end, "1h")

    # Generate candles
    async for candle in candles_from_dataframe(df, ["AAPL", "MSFT"]):
        process(candle)
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import List, cast

import numpy as np
import pandas as pd
from pandas import Timestamp

from src.bt.state import Candle
from src.data import sync_data
from src.data.symbols import market_for_ticker
from src.data.xcal import is_non_trading_day
from src.utils import get_local_candles

# Maximum tolerated discontinuity between consecutive bars of a symbol.
# Any gap strictly greater than this is treated as missing/corrupt data and
# aborts the load — indicators across an unresolved hole are meaningless.
DEFAULT_MAX_GAP: pd.Timedelta = cast(pd.Timedelta, pd.Timedelta(hours=96))


@dataclass(frozen=True)
class GapBreak:
    """A single discontinuity in a symbol's bars exceeding a threshold."""

    symbol: str
    prev_ts: pd.Timestamp
    next_ts: pd.Timestamp
    duration: pd.Timedelta


def _trading_days_between(
    prev_ts: pd.Timestamp,
    next_ts: pd.Timestamp,
    market: str | None = None,
) -> int:
    """Trading days strictly between two bar timestamps.

    A multi-day hole that lands entirely on weekends/holidays (e.g. the
    Christmas/Thanksgiving long weekend) is a normal market closure, not
    missing data, so the gap guard must not flag it. *market* picks the holiday
    calendar (see :mod:`src.data.xcal`); ``None`` is the New York one.
    """
    day = cast(pd.Timestamp, prev_ts + pd.Timedelta(days=1)).normalize()
    end = next_ts.normalize()
    missing = 0
    while day < end:
        if not is_non_trading_day(day.to_pydatetime(), market):
            missing += 1
        day = cast(pd.Timestamp, day + pd.Timedelta(days=1))
    return missing


def detect_gaps(
    df: pd.DataFrame,
    symbols: list[str],
    max_gap: pd.Timedelta = DEFAULT_MAX_GAP,
    markets: Mapping[str, str] | None = None,
) -> dict[str, tuple[GapBreak, ...]]:
    """Return, per symbol, the gaps (delta between consecutive bars) > max_gap.

    A gap is the time elapsed between a bar's timestamp and the *previous*
    bar's timestamp. A pre-existing first bar is not a gap (no prior bar).

    Args:
        df: MultiIndex-column frame (symbol, field) as produced by load_candles.
        symbols: Symbols whose columns to inspect.
        max_gap: Threshold; only gaps strictly greater than this are reported.
        markets: Per-symbol venue whose holiday calendar applies. A symbol
            absent from the map (or ``None`` for the whole map) falls back to
            the New York calendar — the historical US-only behaviour.

    Returns:
        Mapping ``symbol -> tuple[GapBreak, ...]``. Symbols with no gaps do not
        appear as keys (use ``.get(symbol, ())`` for a safe default).
    """
    venues = markets or {}
    report: dict[str, tuple[GapBreak, ...]] = {}
    for symbol in symbols:
        venue = venues.get(symbol)
        try:
            block = df.xs(symbol, axis=1)
        except KeyError:
            continue
        # The MultiIndex-column frame is outer-joined across symbols, so other
        # symbols' timestamps appear as all-NaN rows in this block. Only the
        # symbol's own (non-NaN) bars are real — drop the padding before
        # measuring continuity.
        time_idx = pd.DatetimeIndex(block["close"].dropna().index)
        if len(time_idx) < 2:
            continue
        # Vectorized delta scan: one int64 diff per symbol instead of a
        # Timedelta-index subtraction plus a Python loop over every bar. Only
        # the candidate breaks (rare) fall through to the trading-day check.
        ns = time_idx.to_numpy(dtype="datetime64[ns]").astype("int64")
        deltas_ns = np.diff(ns)
        over = np.flatnonzero(deltas_ns > max_gap.value)
        breaks: list[GapBreak] = []
        for i in over:
            prev_ts, next_ts = time_idx[int(i)], time_idx[int(i) + 1]
            # Time threshold AND a genuinely skipped trading day: a long
            # weekend (or holiday cluster) can exceed max_gap without any data
            # being missing.
            if _trading_days_between(prev_ts, next_ts, venue) == 0:
                continue
            breaks.append(
                GapBreak(
                    symbol=symbol,
                    prev_ts=prev_ts,
                    next_ts=next_ts,
                    duration=cast(
                        pd.Timedelta, pd.Timedelta(int(deltas_ns[i]), unit="ns")
                    ),
                )
            )
        if breaks:
            report[symbol] = tuple(breaks)
    return report


class DataIntegrityError(Exception):
    """Raised when a symbol's candle series contains a gap > the limit."""


def _markets_for(symbols: list[str]) -> dict[str, str]:
    """The stored venue of each symbol, read ONCE here at the load boundary.

    Resolving at the boundary (not inside :func:`detect_gaps`) keeps the
    detector pure and testable without a DB, while each symbol still gets its
    own holiday calendar. A symbol with no stored row is absent from the map and
    falls back to the New York calendar.
    """
    found: dict[str, str] = {}
    for symbol in symbols:
        venue = market_for_ticker(symbol)
        if venue:
            found[symbol] = venue
    return found


def load_candles(
    symbols: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    bar: str,
    max_gap: pd.Timedelta = DEFAULT_MAX_GAP,
) -> pd.DataFrame:
    """Pure function - loads candles for given symbols and date range.

    Data integrity: after assembling the MultiIndex frame, every symbol's bar
    sequence is checked for discontinuities. If any symbol contains a gap
    strictly greater than ``max_gap`` (default 96h) between consecutive bars,
    a :class:`DataIntegrityError` is raised and loading aborts — a hole that
    wide is presumed to be missing/corrupt data, and indicators computed across
    it would be meaningless. Each symbol is judged on ITS OWN venue's calendar
    (the stored ``symbol.market``), so a pan-European universe does not report
    a Ferragosto hole that is really a market closure. Pass ``max_gap`` as
    ``pd.Timedelta.max`` (or a large sentinel) to skip the check.

    Args:
        symbols: List of ticker symbols
        start: Start timestamp
        end: End timestamp
        bar: Bar size (e.g., "1h", "1d")
        max_gap: Maximum tolerated discontinuity between consecutive bars.

    Returns:
        DataFrame with MultiIndex (symbol, timestamp) containing OHLCV data

    Raises:
        DataIntegrityError: If any symbol has a gap > ``max_gap``.
    """
    time_series = [get_local_candles(s, start, end, bar) for s in symbols]
    df = pd.concat(time_series, axis=1, keys=symbols, sort=False)
    # The engine iterates candles by index order (per-symbol arrays aligned by
    # row). Guarantee chronological order regardless of source row order so
    # downstream consumers (benchmarks, generators) never see reversed/shuffled
    # timestamps.
    df = df.sort_index()

    # ``pd.Timedelta.max`` is the documented "skip the check" sentinel — don't
    # scan for gaps when the caller explicitly opted out. (NB: pandas returns a
    # fresh ``Timedelta.max`` object per access, so compare by value, not id.)
    if max_gap == pd.Timedelta.max:
        return df

    report = detect_gaps(
        df, list(symbols), max_gap=max_gap, markets=_markets_for(list(symbols))
    )
    if report:
        lines = [
            f"{sym}: {', '.join(f'{b.prev_ts} -> {b.next_ts} (gap {b.duration})' for b in breaks)}"
            for sym, breaks in report.items()
        ]
        raise DataIntegrityError(
            f"Candle data contains gaps > {max_gap}: {'; '.join(lines)}"
        )
    return df


def candles_from_dataframe(
    df: pd.DataFrame,
    symbols: list[str],
):
    """Pure async generator - yields Candles (OHLCV bars) from a DataFrame.

    This function is stateless - given the same DataFrame and symbols,
    it will always yield the same sequence of Candles.

    Args:
        df: DataFrame with MultiIndex (symbol, timestamp) containing OHLCV
        symbols: List of symbols to generate candles for

    Yields:
        Candle objects for each symbol at each timestamp
    """
    if df.empty or len(df.index) == 0:
        return

    all_timestamps = sorted(
        set().union(*[set(df.xs(s, axis=1).index) for s in symbols])
    )

    for ts in all_timestamps:
        for s in symbols:
            try:
                row = df.xs(s, axis=1).loc[ts]
                pdt = cast(pd.Timestamp, Timestamp(ts))
                assert not pd.isna(pdt)
                yield Candle(
                    timestamp=pdt,
                    symbol=s,
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    volume=float(row["volume"]),
                )
            except KeyError:
                continue


def sync_and_load(
    symbols: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    bar: str,
) -> pd.DataFrame:
    """Sync data from IBKR and load into DataFrame.

    This is the main entry point for production use.
    """
    import asyncio

    async def _sync():
        await sync_data(symbols, from_date=start.date())

    asyncio.run(_sync())
    return load_candles(symbols, start, end, bar)
