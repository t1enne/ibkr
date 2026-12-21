"""Pure functional OHLCV resampling utilities.

Provides bt-agnostic resampling with lookahead protection, plus the one read
rule (:func:`present_bar`) every candle loader applies to a requested bar.
"""

from dataclasses import dataclass
from typing import Any, cast

import pandas as pd

from src.intervals import (
    NATIVE_BAR,
    CandleBarError,
    bar_minutes,
    is_finer_than_native,
    is_native,
    needs_resample,
)
from src.shared.runtime_log import warn

OHLCV_COLS: list[str] = ["open", "high", "low", "close", "volume"]


@dataclass(frozen=True)
class ResampleOptions:
    """Completion filtering knobs shared by both resampling entry points."""

    completed_only: bool = True
    current_ts: pd.Timestamp | None = None


def _intraday_hours(freq: str) -> int | None:
    """Whole hours for an hour-sized frequency, else ``None``.

    ``"1h"`` -> 1: a 1h view of the stored series is an OUTPUT like any other
    hour size, and is session-anchored so its buckets line up with the session's
    first bar instead of the midnight-floored wall clock. ``None`` for sub-hour
    sizes (``"30m"`` is the stored granularity, never a resample target), for
    day-and-coarser spans that stay calendar-aligned, and for anything the bar
    grammar cannot parse.
    """
    minutes = bar_minutes(freq)
    if minutes is None or minutes < 60 or minutes >= 1440:
        return None
    if minutes % 60 != 0:
        return None
    return minutes // 60


def _session_anchored_resample(df: pd.DataFrame, hours: int) -> pd.DataFrame:
    """Aggregate a day's bars into ``hours``-wide buckets anchored at that
    day's first bar.

    Bucket count is ``ceil(session_hours / hours)`` -- independent of the
    midnight offset -- so a 6.5h US session gives exactly 2 ``"4h"`` bars
    instead of the midnight-floored 12:00 stub + 16:00 bucket + 20:00 singleton
    (which fragmented the old series into ~2.3 bars/day). Partial sessions
    (holidays, half days) legitimately yield fewer buckets.
    """
    idx = pd.DatetimeIndex(df.index)
    stamps = idx.to_series()
    starts = stamps.groupby(pd.Grouper(freq="D")).transform("min")
    width = pd.Timedelta(hours=hours)
    offset = ((stamps - starts) // width).astype("int64")
    agg = (
        df.assign(__bucket=starts + offset * width)
        .groupby("__bucket")
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }
        )
    )
    agg.index.name = idx.name
    return agg


def _normalize_freq(freq: str) -> str:
    """Normalize a pandas offset string to avoid deprecated aliases.

    pandas 4.x deprecates the lowercase ``'d'`` daily offset in favor of
    ``'D'``. Rewrite a ``'d'`` frequency suffix to ``'D'`` (e.g. "1d" → "1D")
    so ``resample``/``floor`` calls don't emit the Pandas4Warning.
    Idempotent for already-normalized inputs.
    """
    if freq and freq[-1] == "d":
        return freq[:-1] + "D"
    return freq


def warn_if_off_cadence(df: pd.DataFrame) -> None:
    """Warn (never raise) when a passthrough series is off the stored cadence.

    Defense-in-depth for a mis-swapped db: the schema cannot state the cadence a
    series holds, so 1h rows inside a 30m-native store would otherwise be passed
    off as native. The MEDIAN index delta is robust to overnight and weekend
    gaps; fewer than three rows cannot distinguish a cadence from a single
    interval, so they are skipped.
    """
    if len(df) < 3:
        return
    expected_minutes = bar_minutes(NATIVE_BAR)
    assert expected_minutes is not None, NATIVE_BAR
    deltas = pd.Series(pd.DatetimeIndex(df.index)).diff().dropna()
    median = deltas.median()
    expected = pd.Timedelta(minutes=expected_minutes)
    if median != expected:
        warn(f"stored candle cadence is {median}, expected {expected} ({NATIVE_BAR})")


def resample_ohlcv(
    df: pd.DataFrame,
    freq: str,
    options: ResampleOptions = ResampleOptions(),
) -> pd.DataFrame:
    """Resample OHLCV data to a higher timeframe.

    Args:
        df: DataFrame with timestamp index and OHLCV columns
        freq: Resample frequency (e.g., "1h", "4h", "1D")
        options: Completed-bar filtering rules (drop the forming bucket?)

    Returns:
        Resampled DataFrame with OHLCV columns
    """
    freq = _normalize_freq(freq)
    if df.empty:
        return pd.DataFrame(columns=cast(Any, OHLCV_COLS))

    # Intraday hour buckets are session-anchored (see _session_anchored_resample)
    # so an N-hour frequency tiles the trading session evenly; daily and coarser
    # frequencies keep calendar alignment via pandas resample.
    hours = _intraday_hours(freq)
    if hours is not None:
        resampled = _session_anchored_resample(df, hours)
        if options.completed_only and options.current_ts is not None:
            width = pd.Timedelta(hours=hours)
            cur = pd.Timestamp(options.current_ts)
            forming = (resampled.index <= cur) & (cur < resampled.index + width)
            resampled = resampled[~forming]
        return resampled

    resampled = df.resample(freq).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    resampled = resampled.dropna()

    if options.completed_only and options.current_ts is not None:
        bucket_end = pd.Timestamp(options.current_ts.floor(freq))
        resampled = resampled[resampled.index < bucket_end]

    return resampled


def present_bar(
    df: pd.DataFrame,
    bar: str,
    *,
    current_ts: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """The one read rule: stored rows in, the requested *bar* out.

    Native requests pass through (cadence-checked); coarser requests resample.
    An unparseable bar, or one finer than ``NATIVE_BAR``, warns then raises — a
    finer request must never be answered with coarser stored rows labelled as
    the finer bar.
    """
    if bar_minutes(bar) is None:
        warn(f"unparseable candle bar {bar!r}")
        raise CandleBarError(f"Unparseable candle bar: {bar!r}")
    if is_finer_than_native(bar):
        warn(f"candle bar {bar!r} is finer than the stored {NATIVE_BAR}")
        raise CandleBarError(
            f"candle bar {bar!r} is finer than the stored {NATIVE_BAR}"
        )
    if is_native(bar):
        warn_if_off_cadence(df)
        return df
    assert needs_resample(bar), bar
    return resample_ohlcv(
        df, bar, ResampleOptions(completed_only=True, current_ts=current_ts)
    )


def resample_multiindex(
    df: pd.DataFrame,
    freq: str,
    options: ResampleOptions = ResampleOptions(),
) -> pd.DataFrame:
    """Resample MultiIndex (symbol, timestamp) OHLCV data.

    Args:
        df: MultiIndex DataFrame with (symbol, timestamp) index and OHLCV columns
        freq: Resample frequency (e.g., "1h", "4h", "1D")
        options: Completed-bar filtering rules (drop the forming bucket?)

    Returns:
        Resampled DataFrame with MultiIndex (symbol, timestamp)
    """
    freq = _normalize_freq(freq)
    if df.empty:
        return pd.DataFrame(
            columns=cast(Any, OHLCV_COLS),
            index=pd.MultiIndex.from_tuples([], names=["symbol", "timestamp"]),
        )

    if isinstance(df.index, pd.MultiIndex):
        symbols = df.index.get_level_values("symbol").unique()
        resampled_frames = []

        for symbol in symbols:
            sym_df = df.xs(symbol, level="symbol")
            sym_resampled = resample_ohlcv(
                sym_df, freq, ResampleOptions(completed_only=False)
            )
            if not sym_resampled.empty:
                sym_resampled = sym_resampled.reset_index()
                sym_resampled["symbol"] = symbol
                sym_resampled = sym_resampled.set_index(["symbol", "timestamp"])
                resampled_frames.append(sym_resampled)

        if not resampled_frames:
            return pd.DataFrame(
                columns=cast(Any, OHLCV_COLS),
                index=pd.MultiIndex.from_tuples([], names=["symbol", "timestamp"]),
            )

        result = pd.concat(resampled_frames)

        if options.completed_only and options.current_ts is not None:
            bucket_end = pd.Timestamp(options.current_ts.floor(freq))
            result = result[result.index.get_level_values("timestamp") < bucket_end]

        return cast(pd.DataFrame, result)
    else:
        return resample_ohlcv(df, freq, options)
