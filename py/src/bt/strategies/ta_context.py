"""TaContext — prefetched, cursor-safe indicator context for the strategy DSL.

Built once at engine start from the complete OHLCV feed, then handed to a
decorated strategy. Every indicator is computed **once** over the full series
(memoised per ``(indicator, symbol, interval, *args)``), cached as a numpy
array, and exposed as a cursor-truncated
:class:`~src.bt.strategies.series.SeriesView` bounded by the engine's
``CandleStore`` cursor. Passing ``interval="4h"`` reads a higher-timeframe
feed; HTF reads expose **completed buckets only** (Pine ``lookahead=false``).

This structurally fixes the hot path in the old ``on_candle`` style, where
``ta.ema(closes, period).iloc[-1]`` recomputed the whole EMA *per symbol per
candle* (O(N²) total) and ``state.candles[(s, iv)]`` rebuilt a DataFrame per
access. Here a per-candle ``fast[-1]`` costs O(1) after a single full-series
compute.

Example from a DSL strategy::

    fast = ctx.ta.ema(\"AAPL\", 9)    # one EMA compute per engine run
    if ctx.cross_over(fast, slow):    # reads cursor-truncated O(1)

"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd

from src.bt.strategies.series import SeriesView
from src.bt.strategies.types import RollingSpan, TaInit
from src.indicators.types import OhlcBars, OhlcvBars

if TYPE_CHECKING:
    from src.bt.engine.candle_store import CandleStore
    from src.bt.strategies._fund_amp import FundMetric, _FundPIT
    from src.bt.strategies.fundamentals_context import Fundamentals

_FIELDS = ("open", "high", "low", "close", "volume")

# A single indicator + its args on a specific (symbol, interval) identifies a
# cache entry. Hashable because all members are ints/strings. The interval is a
# distinct field (not folded into args) so a 4h EMA of period 9 can never
# collide with a 1h EMA of period 9.
CacheKey = tuple[str, str, str, tuple]

# Internal registry key: one feed per (symbol, interval).
FeedKey = tuple[str, str]

# Guard for the volume-weighted denominator: a window whose volume sums to
# (near) zero has no meaningful VWATR and must yield NaN, not inf.
_EPS = 1e-12

#: Frozen default span for :meth:`TaContext.vwatr_baseline` (immutable, so one
#: shared instance is equivalent to constructing one per call; B008).
_DEFAULT_SPAN = RollingSpan()


@dataclass(frozen=True)
class OhlcvView:
    """Cursor-truncated OHLCV for one symbol (``ctx.ohlcv``)."""

    open: SeriesView
    high: SeriesView
    low: SeriesView
    close: SeriesView
    volume: SeriesView

    @property
    def count(self) -> int:
        return len(self.close)


class TaContext:
    """Prefetched, cursor-safe indicator context over a complete OHLCV feed.

    ``data`` is a DataFrame whose columns are a MultiIndex of ``(symbol, field)``
    (the same shape ``candle_generator`` consumes). All per-symbol arrays are
    extracted up front; indicators are computed lazily and memoised. The cursor
    is read from a bound ``CandleStore`` at access time, never cached, so reads
    are always safe against lookahead.
    """

    __slots__ = (
        "_base_interval",
        "_cache",
        "_complete",
        "_compute_count",
        "_fund_pits",
        "_fund_segments",
        "_fundamentals",
        "_store",
        "_symbols",
        "_timestamps",
    )

    def __init__(
        self,
        complete: dict[FeedKey, dict[str, np.ndarray]],
        init: TaInit,
        timestamps: dict[FeedKey, np.ndarray] | None = None,
    ) -> None:
        self._complete = complete
        self._symbols = tuple(init.symbols)
        self._base_interval = init.base_interval
        self._cache: dict[CacheKey, np.ndarray] = {}
        self._store: CandleStore | None = None
        self._compute_count = 0  # number of full-series indicator computes
        # Bar timestamps per feed, aligned 1:1 with ``_complete`` arrays: the
        # filing-visibility axis for the fundamentals accessors.
        self._timestamps: dict[FeedKey, np.ndarray] = timestamps or {}
        self._fundamentals: Fundamentals | None = None
        self._fund_pits: dict[str, _FundPIT] = {}
        self._fund_segments: dict[
            tuple[str, str],
            tuple[tuple[pd.Timestamp, ...], tuple[float | None, ...]],
        ] = {}

    # -- construction ---------------------------------------------------------

    @classmethod
    def from_data(cls, data: pd.DataFrame, init: TaInit) -> TaContext:
        """Build a TaContext from a MultiIndex-column OHLCV DataFrame.

        Extracts per-symbol numpy arrays once (a cheap copy of the base arrays,
        shared by every indicator via cached compute). ``init.htf_feeds`` (from
        :func:`src.bt.engine.utils.build_htf_feeds`) adds one feed per
        ``(symbol, freq)``, keyed by ``freq``; it must be the SAME mapping
        instance handed to ``candle_generator`` so HTF feed rows equal the HTF
        rows the engine accumulates. ``init.fundamentals``, when given, is bound
        for the ``ctx.fundamentals`` metric accessors.
        """
        cols = data.columns if isinstance(data.columns, pd.MultiIndex) else None
        syms = tuple(init.symbols)
        base_interval = init.base_interval

        complete: dict[FeedKey, dict[str, np.ndarray]] = {}
        timestamps: dict[FeedKey, np.ndarray] = {}
        for sym in syms:
            arrays, stamps = _extract_symbol_arrays(data, cols, sym)
            complete[(sym, base_interval)] = arrays
            timestamps[(sym, base_interval)] = stamps
        for freq, feed in (init.htf_feeds or {}).items():
            if freq == base_interval:
                raise ValueError(
                    f"HTF feed interval {freq!r} collides with the base interval"
                )
            for sym in syms:
                arrays, stamps = _extract_htf_arrays(feed, sym)
                complete[(sym, freq)] = arrays
                timestamps[(sym, freq)] = stamps
        ta = cls(complete, init, timestamps)
        if init.fundamentals is not None:
            ta.bind_fundamentals(init.fundamentals)
        return ta

    def bind(self, store: CandleStore) -> None:
        """Bind the engine's CandleStore to share its cursor."""
        self._store = store

    def bind_fundamentals(self, store: Fundamentals) -> None:
        """Bind the per-run fundamentals store (idempotent; clears fund caches).

        Mirrors :meth:`bind` for the candle cursor: the DSL adapter binds the
        store it already hands to ``ctx.fundamentals``, and this context hands
        back a bar-aligned metric reader so ``ctx.fundamentals.<metric>(sym)``
        reads the same as-first-stated rows on the bar axis. Rebinding drops
        every cached segment, which was derived from the previous store.
        """
        if self._fundamentals is store:
            return
        self._fundamentals = store
        store.bind_bar_view(self._fundamental_series)
        self._fund_pits = {}
        self._fund_segments = {}
        self._cache = {
            key: arr for key, arr in self._cache.items() if key[0] != "fundamental"
        }

    @property
    def compute_count(self) -> int:
        """Number of full-series indicator computations performed so far.

        A strategy should pay exactly one compute per ``(sym, indicator, period)"
        access; a later read of the same key is a cache hit (count unchanged).
        """
        return self._compute_count

    # -- internal helpers -----------------------------------------------------

    def _ck(self, kind: str, sym: str, interval: str | None, *args: object) -> CacheKey:
        """Cache key for one indicator on one ``(symbol, interval)``.

        ``interval=None`` aliases to the base interval, so every existing call
        site is unchanged. The interval is part of the key so the same indicator
        + period on two intervals caches separately.
        """
        return (kind, sym, interval or self._base_interval, args)

    def _series(self, sym: str, interval: str | None) -> dict[str, np.ndarray]:
        """Per-``(symbol, interval)`` field arrays.

        ``interval=None`` aliases to the base interval (every existing call site
        is byte-identical). An unknown ``(symbol, interval)`` raises ``KeyError``
        listing the available intervals.
        """
        iv = interval or self._base_interval
        try:
            return self._complete[(sym, iv)]
        except KeyError:
            if not any(s == sym for (s, _) in self._complete):
                raise KeyError(f"symbol {sym!r} not in TaContext feed") from None
            available = sorted({i for (s, i) in self._complete if s == sym})
            raise KeyError(
                f"interval {iv!r} not in TaContext feed for {sym!r}; "
                f"available intervals: {available}"
            ) from None

    def _lengther(self, sym: str, interval: str | None) -> Callable[[], int]:
        """Return a lengther reading the cursor-truncated count from the store."""
        iv = interval or self._base_interval
        store = self._store
        feed = self._complete[(sym, iv)]

        def _len() -> int:
            if store is None:
                arr = feed.get("close")
                return len(arr) if arr is not None else 0
            # ``cursor_count`` already applies the HTF completion lag (the store
            # is constructed with the HTF interval set), so we must NOT subtract
            # another bucket here — that would double-apply the lag.
            n = store.cursor_count(sym, iv)
            close_arr = feed.get("close")
            feed_n = len(close_arr) if close_arr is not None else 0
            if n > feed_n:
                # The store accumulated more bars than this symbol's aligned feed
                # holds - the feed was gapped/NaN-filtered inconsistently, so
                # ``values[idx]`` would read a future/stale bar. Fail loudly rather
                # than serve misaligned data.
                raise RuntimeError(
                    f"TaContext feed for {sym!r} has {feed_n} rows but CandleStore "
                    f"accumulated {n} up to the cursor; feed and store are "
                    "misaligned (NaN/data-gap rows were not filtered consistently)."
                )
            return n

        return _len

    def _view(self, sym: str, values: np.ndarray, interval: str | None) -> SeriesView:
        return SeriesView(values, self._lengther(sym, interval))

    def _compute(
        self,
        key: CacheKey,
        fn,
    ) -> np.ndarray:
        """Memoised full-series indicator compute, keyed by ``key``."""
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        self._compute_count += 1
        result = fn()
        arr = np.asarray(result, dtype=np.float64)
        self._cache[key] = arr
        return arr

    # -- raw OHLCV ---------------------------------------------------------------

    def ohlcv(self, sym: str, interval: str | None = None) -> OhlcvView:
        """Cursor-truncated OHLCV for ``sym`` (fields as SeriesViews).

        An HTF ``interval`` exposes COMPLETED buckets only.
        """
        arrays = self._series(sym, interval)
        iv = interval or self._base_interval
        return OhlcvView(
            open=self._view(sym, arrays["open"], iv),
            high=self._view(sym, arrays["high"], iv),
            low=self._view(sym, arrays["low"], iv),
            close=self._view(sym, arrays["close"], iv),
            volume=self._view(sym, arrays["volume"], iv),
        )

    def field(self, sym: str, field: str, interval: str | None = None) -> SeriesView:
        """Cursor-truncated raw field (``'open'|'high'|'low'|'close'|'volume'``)."""
        if field not in _FIELDS:
            raise ValueError(f"unknown field {field!r}; choose from {_FIELDS}")
        return self._view(sym, self._series(sym, interval)[field], interval)

    # -- indicator accessors (single full-series compute, then O(1) reads) -------

    def ema(self, sym: str, period: int, interval: str | None = None) -> SeriesView:
        """Pine ``ema`` — exponential moving average over ``period`` bars."""
        from src.indicators.ta import ema as _ema

        key = self._ck("ema", sym, interval, period)
        arr = self._compute(
            key, lambda: _pnl(self._series(sym, interval)["close"], period, _ema)
        )
        return self._view(sym, arr, interval)

    def sma(self, sym: str, period: int, interval: str | None = None) -> SeriesView:
        """Pine ``sma`` — simple moving average over ``period`` bars."""
        from src.indicators.ta import sma as _sma

        key = self._ck("sma", sym, interval, period)
        arr = self._compute(
            key, lambda: _pnl(self._series(sym, interval)["close"], period, _sma)
        )
        return self._view(sym, arr, interval)

    def atr(
        self, sym: str, period: int = 14, interval: str | None = None
    ) -> SeriesView:
        """Pine ``atr`` — Wilder average true range over ``period`` bars."""
        from src.indicators.ta import atr as _atr

        key = self._ck("atr", sym, interval, period)
        a = self._series(sym, interval)

        def _calc() -> np.ndarray:
            return _atr(_ohlc_bars(a), period).to_numpy()

        return self._view(sym, self._compute(key, _calc), interval)

    def adx(
        self, sym: str, period: int = 14, interval: str | None = None
    ) -> SeriesView:
        """Pine ``adx`` — average directional index over ``period`` bars."""
        from src.indicators.ta import adx as _adx

        key = self._ck("adx", sym, interval, period)
        a = self._series(sym, interval)

        def _calc() -> np.ndarray:
            return _adx(_ohlc_bars(a), period).to_numpy()

        return self._view(sym, self._compute(key, _calc), interval)

    def rsi(
        self, sym: str, period: int = 14, interval: str | None = None
    ) -> SeriesView:
        """Pine ``rsi`` — relative strength index over ``period`` bars."""
        from src.indicators.ta import rsi as _rsi

        key = self._ck("rsi", sym, interval, period)
        arr = self._compute(
            key, lambda: _pnl(self._series(sym, interval)["close"], period, _rsi)
        )
        return self._view(sym, arr, interval)

    def mfi(
        self, sym: str, period: int = 14, interval: str | None = None
    ) -> SeriesView:
        """Pine ``mfi`` — money flow index over ``period`` bars (0..100)."""
        from src.indicators.ta import mfi as _mfi

        key = self._ck("mfi", sym, interval, period)
        a = self._series(sym, interval)

        def _calc() -> np.ndarray:
            return _mfi(_ohlcv_bars(a), period).to_numpy()

        return self._view(sym, self._compute(key, _calc), interval)

    def obv_z(
        self, sym: str, window: int = 40, interval: str | None = None
    ) -> SeriesView:
        """OBV level z-score over ``window`` bars — the direct cumulative-flow
        read (sign = flow direction, magnitude = strength off the names' own
        noise floor).
        """
        from src.indicators.ta import obv_z as _obv_z

        key = self._ck("obv_z", sym, interval, window)
        a = self._series(sym, interval)

        def _calc() -> np.ndarray:
            return _obv_z(_ser(a["close"]), _ser(a["volume"]), window).to_numpy()

        return self._view(sym, self._compute(key, _calc), interval)

    def vwatr(
        self, sym: str, period: int = 14, interval: str | None = None
    ) -> SeriesView:
        """Volume-weighted ATR: ``smooth(TR * volume) / smooth(volume)``.

        ``smooth`` is the plain trailing rolling mean over ``period`` bars (NOT
        Wilder-smoothed like :meth:`atr`) and ``TR`` is the standard true range.
        Same units as price, so a stop distance in VWATR is a dollar distance.
        """
        key = self._ck("vwatr", sym, interval, period)
        a = self._series(sym, interval)

        def _calc() -> np.ndarray:
            return _vwatr_np(a, period)

        return self._view(sym, self._compute(key, _calc), interval)

    def true_range(self, sym: str, interval: str | None = None) -> SeriesView:
        """Standard true range ``max(high-low, |high-prev_close|, |low-prev_close|)``.

        First bar is NaN (no prior close). The Wilder-*smoothed* form is
        :meth:`atr`; this accessor exposes the raw bar ranges so a caller can
        smooth them its own way.
        """
        key = self._ck("true_range", sym, interval)
        a = self._series(sym, interval)
        arr = self._compute(
            key, lambda: _true_range_np(a["high"], a["low"], a["close"])
        )
        return self._view(sym, arr, interval)

    def plain_atr(
        self, sym: str, period: int = 14, interval: str | None = None
    ) -> SeriesView:
        """**Plain** rolling-mean average true range over ``period`` bars.

        Distinct from :meth:`atr`, which is Wilder-smoothed (``ewm(alpha=1/n)``).
        Same units and same true range, different smoothing — the divergence
        exits that normalize by range want this one.
        """
        key = self._ck("plain_atr", sym, interval, period)
        a = self._series(sym, interval)
        arr = self._compute(
            key,
            lambda: _rolling_mean_np(
                _true_range_np(a["high"], a["low"], a["close"]), period
            ),
        )
        return self._view(sym, arr, interval)

    def vwatr_baseline(
        self,
        sym: str,
        span: RollingSpan = _DEFAULT_SPAN,
        interval: str | None = None,
    ) -> SeriesView:
        """Plain trailing rolling mean of :meth:`vwatr` over ``span.window`` bars.

        The strategy's ``vwatr_base_win`` baseline: an expansion reference, not
        a signal. Computed from the VWATR series itself, so the head is NaN
        until both the VWATR warm-up (``span.period`` bars) and the baseline
        window are satisfied (``period + window - 1`` bars).
        """
        key = self._ck("vwatr_baseline", sym, interval, span.period, span.window)
        arr = self._compute(
            key, lambda: self._vwatr_baseline_array(sym, span, interval)
        )
        return self._view(sym, arr, interval)

    def _vwatr_baseline_array(
        self, sym: str, span: RollingSpan, interval: str | None
    ) -> np.ndarray:
        """``vwatr(span.period)`` rolled by the plain mean over ``span.window``."""
        a = self._series(sym, interval)
        return _rolling_mean_np(_vwatr_np(a, span.period), span.window)

    def highest(self, sym: str, period: int, interval: str | None = None) -> SeriesView:
        """Pine ``highest`` — rolling maximum over ``period`` bars (incl. current)."""
        key = self._ck("highest", sym, interval, period)
        arr = self._compute(
            key,
            lambda: _rolling_extreme_np(
                self._series(sym, interval)["close"], "highest", period
            ),
        )
        return self._view(sym, arr, interval)

    def lowest(self, sym: str, period: int, interval: str | None = None) -> SeriesView:
        """Pine ``lowest`` — rolling minimum over ``period`` bars (incl. current)."""
        key = self._ck("lowest", sym, interval, period)
        arr = self._compute(
            key,
            lambda: _rolling_extreme_np(
                self._series(sym, interval)["close"], "lowest", period
            ),
        )
        return self._view(sym, arr, interval)

    def sum(self, sym: str, period: int, interval: str | None = None) -> SeriesView:
        """Pine ``sum`` — rolling sum (e.g. volume) over ``period`` bars."""
        key = self._ck("sum", sym, interval, period)
        values = self._series(sym, interval)["close"]
        arr = self._compute(key, lambda: _rolling_sum_np(values, period))
        return self._view(sym, arr, interval)

    def close(self, sym: str, interval: str | None = None) -> SeriesView:
        """Cursor-truncated close series (shorthand for ``ctx.ta.field(...)``)."""
        return self.field(sym, "close", interval)

    # -- fundamentals metrics (private backing for ctx.fundamentals) ---------

    def _fundamental_series(
        self, metric: str, sym: str, interval: str | None = None
    ) -> SeriesView:
        """Bar-aligned raw fundamental ``metric`` for ``sym`` (no scoring).

        Backs the named ``ctx.fundamentals.<metric>(sym)`` accessors: the
        value at a bar is the metric of the filings *filed at or before* that
        bar's timestamp (as-first-stated, cursor-truncated exactly like
        ``ctx.ta`` indicators). Unreadable windows are NaN, mirroring an
        indicator's warm-up head. Raises when no store is bound, never serves
        an empty one.
        """
        from src.bt.strategies._fund_amp import _FUND_READERS

        if metric not in _FUND_READERS:
            raise ValueError(
                f"unknown fundamental metric {metric!r}; "
                f"choose from {sorted(_FUND_READERS)}"
            )
        self._require_fundamentals()
        key = self._ck("fundamental", sym, interval, metric)
        arr = self._compute(key, lambda: self._fundamental_array(sym, metric, interval))
        return self._view(sym, arr, interval)

    def _require_fundamentals(self) -> Fundamentals:
        """The bound fundamentals store, or a loud error naming the fix."""
        if self._fundamentals is None:
            raise RuntimeError(
                "ctx.fundamentals metric accessors require a fundamentals store; "
                "run through `src.bt.engine.backtest.run` (it binds one per "
                "run) so filings can be placed on bars."
            )
        return self._fundamentals

    def _fund_pit_for(self, sym: str) -> _FundPIT:
        """``sym``'s PIT series off the bound store, cached per bind."""
        from src.bt.strategies._fund_amp import fund_pit

        hit = self._fund_pits.get(sym)
        if hit is None:
            hit = fund_pit(self._require_fundamentals(), sym)
            self._fund_pits[sym] = hit
        return hit

    def _segments_for(
        self, sym: str, kind: FundMetric
    ) -> tuple[tuple[pd.Timestamp, ...], tuple[float | None, ...]]:
        """``kind``'s filing-step segments for ``sym``, cached per bind."""
        from src.bt.strategies._fund_amp import metric_segments

        key = (sym, kind)
        hit = self._fund_segments.get(key)
        if hit is None:
            hit = metric_segments(self._fund_pit_for(sym), kind)
            self._fund_segments[key] = hit
        return hit

    def _bar_stamps(self, sym: str, interval: str | None) -> np.ndarray:
        """Feed timestamps for ``(sym, interval)``, aligned with its arrays."""
        iv = interval or self._base_interval
        stamps = self._timestamps.get((sym, iv))
        n = len(self._series(sym, interval)["close"])
        if stamps is None or len(stamps) != n:
            # No datetime axis was extracted (hand-built context): no filing
            # can be placed, so every bar reads as unreadable, never future.
            return np.array([], dtype="datetime64[ns]")
        return stamps

    def _fundamental_array(
        self, sym: str, metric: FundMetric, interval: str | None
    ) -> np.ndarray:
        """Per-bar metric: last segment filed at/before each bar, else NaN."""
        from src.bt.strategies._fund_amp import metric_at

        n = len(self._series(sym, interval)["close"])
        out = np.full(n, np.nan, dtype=np.float64)
        stamps = self._bar_stamps(sym, interval)
        segments = self._segments_for(sym, metric)
        for i in range(min(n, len(stamps))):
            stamp = pd.Timestamp(stamps[i])
            # stamps come from the bar datetime axis; NaT cannot occur here
            value = metric_at(segments, cast("pd.Timestamp", stamp))
            out[i] = np.nan if value is None else value
        return out


# ---------------------------------------------------------------------------
# small pandas/numpy helpers (indicator compute is once-per-series, so pandas
# overhead here is amortised across every per-candle read)
# ---------------------------------------------------------------------------


def _extract_symbol_arrays(
    data: pd.DataFrame,
    cols: pd.Index | None,
    sym: str,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Per-field numpy arrays for one symbol of the base feed.

    Aligns the TaContext feed with the engine's CandleStore 1:1: the generator
    skips a symbol's candle whenever its close is non-finite (data gap / closed
    market), so the store only accumulates finite-close rows. Dropping the same
    rows here keeps ``cursor_count`` (store) and ``values[idx]`` (this feed) on
    the same timestamps. The returned stamps are the surviving index rows,
    filtered by the same mask so they stay aligned 1:1 with the arrays.
    """
    arrays: dict[str, np.ndarray] = {}
    stamps = _index_stamps(data.index)
    if cols is not None and (sym, "close") in cols:
        mask = np.isfinite(data[(sym, "close")].to_numpy(dtype=np.float64))
        for f in _FIELDS:
            if (sym, f) in cols:
                arrays[f] = data[(sym, f)].to_numpy(dtype=np.float64)[mask]
            else:
                arrays[f] = np.array([], dtype=np.float64)
        stamps = stamps[mask] if len(stamps) == len(mask) else stamps[:0]
    else:
        for f in _FIELDS:
            arrays[f] = np.array([], dtype=np.float64)
        stamps = stamps[:0]
    return arrays, stamps


def _extract_htf_arrays(
    feed: pd.DataFrame, sym: str
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Per-field numpy arrays for one symbol of a resampled HTF frame.

    The HTF frame is ``(symbol, timestamp)``-MultiIndex; row order matches the
    order ``candle_generator`` yields those candles, so the feed and the store
    share one index space. ``dropna`` was applied by ``build_htf_feeds``, so no
    further filtering happens here. Stamps are the bucket labels, same order.
    """
    arrays: dict[str, np.ndarray] = {}
    try:
        sym_df = feed.xs(sym, level="symbol")
    except KeyError:
        sym_df = None
    for f in _FIELDS:
        if sym_df is not None and f in sym_df.columns:
            arrays[f] = sym_df[f].to_numpy(dtype=np.float64)
        else:
            arrays[f] = np.array([], dtype=np.float64)
    stamps = (
        _index_stamps(sym_df.index)
        if sym_df is not None
        else np.array([], dtype="datetime64[ns]")
    )
    return arrays, stamps


def _index_stamps(index: pd.Index) -> np.ndarray:
    """Datetime index as a ``datetime64[ns]`` array; empty for non-datetimes."""
    if isinstance(index, pd.DatetimeIndex):
        return index.values
    return np.array([], dtype="datetime64[ns]")


def _ser(arr: np.ndarray) -> pd.Series:
    return pd.Series(arr, dtype=np.float64)


def _ohlc_bars(a: Mapping[str, np.ndarray]) -> OhlcBars:
    """``high``/``low``/``close`` as the shared :class:`OhlcBars` bundle."""
    return OhlcBars(high=_ser(a["high"]), low=_ser(a["low"]), close=_ser(a["close"]))


def _ohlcv_bars(a: Mapping[str, np.ndarray]) -> OhlcvBars:
    """``high``/``low``/``close``/``volume`` as the shared :class:`OhlcvBars` bundle."""
    return OhlcvBars(
        high=_ser(a["high"]),
        low=_ser(a["low"]),
        close=_ser(a["close"]),
        volume=_ser(a["volume"]),
    )


def _pnl(values: np.ndarray, period: int, fn) -> np.ndarray:
    """Run a pandas indicator over one series, returning the numpy result."""
    return fn(_ser(values), period).to_numpy()


def _rolling_extreme_np(values: np.ndarray, kind: str, period: int) -> np.ndarray:
    """Rolling ``max``/``min`` (window includes current bar), NaN head preserved."""
    out = np.full(values.shape, np.nan, dtype=np.float64)
    if period < 1 or len(values) == 0:
        return out
    from numpy.lib.stride_tricks import sliding_window_view

    out[period - 1 :] = (
        sliding_window_view(values, period).max(axis=1)
        if kind == "highest"
        else sliding_window_view(values, period).min(axis=1)
    )
    return out


def _rolling_sum_np(values: np.ndarray, period: int) -> np.ndarray:
    """Rolling sum over ``period`` bars, NaN head preserved (Pine ``sum``)."""
    out = np.full(values.shape, np.nan, dtype=np.float64)
    if period < 1 or len(values) == 0:
        return out
    from numpy.lib.stride_tricks import sliding_window_view

    out[period - 1 :] = sliding_window_view(values, period).sum(axis=1)
    return out


def _rolling_mean_np(values: np.ndarray, window: int) -> np.ndarray:
    """Plain trailing rolling mean (NaN propagates, ``skipna`` is NOT used)."""
    out = np.full(values.shape, np.nan, dtype=np.float64)
    if window < 1 or len(values) < window:
        return out
    from numpy.lib.stride_tricks import sliding_window_view

    out[window - 1 :] = sliding_window_view(values, window).mean(axis=1)
    return out


def _true_range_np(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """True range; the first bar is NaN (no previous close)."""
    n = len(close)
    tr = np.full(n, np.nan, dtype=np.float64)
    if n < 2:
        return tr
    prev_close = close[:-1]
    hl = high[1:] - low[1:]
    hc = np.abs(high[1:] - prev_close)
    lc = np.abs(low[1:] - prev_close)
    tr[1:] = np.maximum(np.maximum(hl, hc), lc)
    return tr


def _vwatr_np(a: Mapping[str, np.ndarray], period: int) -> np.ndarray:
    """Volume-weighted ATR: ``smooth(TR * volume) / smooth(volume)``.

    ``a`` is one feed's field arrays (``high``/``low``/``close``/``volume``).
    ``smooth`` is a plain trailing rolling mean, and true range is itself NaN on
    bar 0, so the first ``period`` bars are NaN (NOT ``period - 1``: the NaN
    propagates through the window rather than being skip-filled). A window whose
    volume sum is ~0 yields NaN rather than inf.
    """
    tr = _true_range_np(a["high"], a["low"], a["close"])
    num = _rolling_mean_np(tr * a["volume"], period)
    den = _rolling_mean_np(a["volume"], period)
    return _safe_div_np(num, den)


def _safe_div_np(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Elementwise ``num / den``; non-finite or ~zero denominator -> NaN."""
    out = np.full(num.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(num) & np.isfinite(den) & (np.abs(den) > _EPS)
    out[ok] = num[ok] / den[ok]
    return out


__all__ = ["OhlcvView", "TaContext", "init_ta"]


def init_ta(data: pd.DataFrame, init: TaInit) -> TaContext:
    """Convenience factory: build a TaContext from the base OHLCV feed.

    ``data`` must be the same MultiIndex-column DataFrame underlying the candle
    generator so indicator arrays line up 1:1 with the engine's cursor.
    ``init.htf_feeds`` (from ``build_htf_feeds``) must be the SAME mapping
    instance handed to ``candle_generator``, so HTF feed rows equal the
    accumulated rows. ``init.fundamentals``, when given, is bound for the
    ``ctx.fundamentals`` metric accessors (raw per-metric SeriesViews, no
    scoring).
    """
    return TaContext.from_data(data, init)
