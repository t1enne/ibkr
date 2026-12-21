"""Vol-only VWATR squeeze-expansion strategy -- long only, no price signals.

Archetype: Trend (volatility-state release) with direction supplied by an
EXPLICIT LONG-ONLY BETA ASSUMPTION. Volatility predicts the WIDTH of the next
move, never its sign, so the long leg is an equity risk-premium claim, not a
vol-derived direction signal; no close, SMA or return rule gates the entry.

Vol-only rewrite of ``vwatr_div_dsl``: the close-vs-prior-high breakout, the
breadth leg-up gate, the SMA-slope trend amp and the dollar-volume top-K are
dropped. What survives is the thesis core -- a VWATR expansion that RELEASES a
squeeze (prior VWATR compressed against the name's own baseline) -- plus a
continuous VIX-rank size score (VIX is the only leading input) and a VWATR-decay
exit.

Venues (same switch as the original): ``bars=["1d"]`` reads and fills daily;
``bars=["1h","1d"]`` reads completed daily buckets and fills on the base bar.

Entry: VWATR now exceeds ``expand_ratio`` x its value ``_SLOPE_BARS`` earlier
AND the coil before the expansion is at or below ``squeeze_ratio`` x baseline.

Exit: VWATR decay only -- slope deceleration, or VWATR falling below its entry
value (the expansion is over). No new-high gate, no running-best chandelier.
The one price anchor is the protective stop ``price - _VWATR_MULT * VWATR``:
``ctx.set_stops`` takes an ABSOLUTE price level by engine necessity.

Sizing: ``risk_pct`` x continuous VIX-rank score (de-risk as VIX rank rises) x
inverse-vol cross-sectional amp x optional fundamentals amp, damped by the
structural book-slot cap. Per-name implied volatility is absent from the local
data; VWATR% (VWATR / close) is the documented backward-looking proxy, and close
appears ONLY to state a range as a percent -- never as a direction input.

Selection (``select_top_n`` > 0): rolling top-N by VWATR% percentile plus
shares-volume percentile; deselected names are not force-closed.

Optional confirmation gates (all default to a strict no-op): a VIX-rank cap,
VIX/VIX3M term-structure stress, a short-window VIX spike ratio, a per-name
volume-percentile floor and a cross-sectional VWATR-percentile band. They only
veto an entry the vol-only trigger already produced; absent, short or
non-finite history passes rather than blocks. An optional term-structure SIZING
damp (``vix_ts_size``, default 0 = off) instead multiplies the size score by a
structural factor when the VIX/VIX3M ratio exceeds the threshold, and a
structural term-structure BAND (module switch ``_VIX_TS_BAND_MODE``, default
off) de-risks one trailing-percentile tail of the ratio series.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd

from src.bt.size.pure import RiskSizingRequest, risk_sized_qty
from src.bt.strategies._fund_amp import FundKind, FundTilt, fund_score, pct_rank
from src.bt.strategies.dsl import StrategyContext, strategy
from src.bt.strategies.types import (
    CloseSpec,
    OrderSpec,
    RollingSpan,
    StrategyParams,
)
from src.indicators.macro._shared import load_daily

STRATEGY_TYPE = "volonly_vwatr_div_dsl"
_STATE_KEY = "volonly_vwatr_div_state"

#: Completed daily buckets are the signal feed; ``bars[0]`` only times fills.
_SIGNAL_INTERVAL = "1d"
_BASE_INTERVAL_1D = "1d"

# Structural constants reused from the original module (not thresholds).
_VWATR_PERIOD: int = 14
_VWATR_BASE_WIN: int = 60
_VWATR_MULT: float = 3.0  # stop distance AND risk unit
_SLOPE_BARS: int = 2
_SQUEEZE_LOOK: int = 10
_DECEL_RATIO: float = 0.10

#: Book-slot cap: per-name risk is damped once the book exceeds it, so a dense
#: tape throttles size BEFORE the engine silently cohort-scales for cash.
_BOOK_SLOTS: int = 10

#: Continuous VIX-rank size score (structural linear de-risking map): full size
#: at the low-rank end, ``_VIX_FLOOR`` at the high-rank end. No threshold.
_VIX_DERISK: float = 0.6
_VIX_FLOOR: float = 0.4

#: Inverse-vol amp: cross-sectional VWATR% percentile tilted mean-neutral, so a
#: calm name is sized up and a hot name down without changing total budget.
_VOL_AMP: float = 0.5

#: Rolling selection reads (structural: a feature describing a name for months).
_SELECT_BARS: int = 126
_SELECT_LOOK: int = 60

#: Confirmation-gate lookbacks (structural windows, not thresholds): trailing
#: bars used for the VIX change ratio and the volume percentile.
_VIX_CHG_BARS: int = 5
_VOL_LOOK: int = 60

#: Trailing window (signal bars) for the market VWATR%-level percentile.
_VOL_LEVEL_WIN: int = 250

_VIX_CACHE_KEY = "volonly_vwatr_div_vix"
_VIX_RANK_CACHE_KEY = "volonly_vwatr_div_vix_rank"
_VOL_CACHE_KEY = "volonly_vwatr_div_vol"
_COHORT_CACHE_KEY = "volonly_vwatr_div_cohort"
_SELECT_CACHE_KEY = "volonly_vwatr_div_selection"
_GATE_CACHE_KEY = "volonly_vwatr_div_gate"
_NONPRICE_CACHE_KEY = "volonly_vwatr_div_nonprice"
_NONPRICE_HIST_KEY = "volonly_vwatr_div_nonprice_hist"

#: Optional term-structure SIZING damp (structural factor, not a gate): when
#: the VIX/VIX3M ratio exceeds ``vix_ts_size`` the size score is multiplied by
#: ``_VIX_TS_DAMP``. No boost branch; ``vix_ts_size`` 0 keeps it a no-op.
_VIX_TS_DAMP: float = 0.7
_VIX_TS_SIZE_CACHE_KEY = "volonly_vwatr_div_vix_ts_size"

#: Structural term-structure BAND (no config param): trail-percentile read on
#: the VIX/VIX3M ratio, the ratio analogue of ``vwatr_div_dsl._fred_band_score``.
#: ``"lo"`` de-risks the low-percentile (steep-contango) bucket, ``"hi"`` the
#: high-percentile (backwardation) bucket, ``"off"`` keeps a strict no-op.
_VIX_TS_BAND_MODE: str = "off"
_VIX_TS_BAND_WIN: int = 250
_VIX_TS_BAND_LO: float = 0.45
_VIX_TS_BAND_HI: float = 0.55
_VIX_TS_BAND_FACTOR: float = 0.80
_VIX_TS_BAND_CACHE_KEY = "volonly_vwatr_div_vix_ts_band"
_VIX_TS_BAND_FACTOR_CACHE_KEY = "volonly_vwatr_div_vix_ts_band_factor"


@dataclass(frozen=True)
class _State:
    """Per-symbol cross-call state (``ctx.shared``, per run)."""

    #: Signal-feed VWATR at the entry bar: the vol-regime exit baseline.
    entry_vwatr: float | None = None
    #: Visible daily-bucket count at the last base bar (HTF once-per-bucket guard).
    daily_count: int | None = None


@dataclass(frozen=True)
class _SqueezeInputs:
    """Inputs of the squeeze-before-expansion check."""

    vwatr: np.ndarray
    base_now: float
    squeeze_ratio: float
    n: int


@dataclass(frozen=True)
class Params(StrategyParams):
    """Risk budget, VIX window, expansion/squeeze, selection and optional gates."""

    #: Risk budget per entry (equity fraction at the structural stop distance).
    risk_pct: float = 0.005
    #: VIX percentile-rank window, in daily grid rows.
    vix_win: int = 250
    #: Expansion threshold: ``vwatr_now > expand_ratio * vwatr_prev``.
    expand_ratio: float = 1.0
    #: Coil threshold: ``min(coil) <= squeeze_ratio * baseline``.
    squeeze_ratio: float = 1.0
    #: Rolling universe selection; 0 = OFF (trade every configured symbol).
    select_top_n: int = 0
    #: Optional fundamentals amp (the one non-price sizing leg); "off" = no-op.
    risk_fund: FundKind = "off"
    risk_fund_str: float = 0.0
    #: Optional confirmation gates; every default below is a strict no-op.
    vix_max_rank: float = 1.0
    vix_ts_max: float = 0.0
    vix_ts_size: float = 0.0
    vix_chg_max: float = 0.0
    vol_pct_min: float = 0.0
    vol_rank_min: float = 0.0
    vol_rank_max: float = 1.0
    #: Optional non-price gates (0.0 = OFF, strict no-op): cap on the share
    #: of the universe with VWATR above its own baseline (expansion breadth),
    #: cap on the share with volume above its trailing average (surge breadth),
    #: cap on the trailing percentile of the median cross-sectional VWATR%,
    #: cap on the relative IQR dispersion of cross-sectional VWATR%.
    vol_breadth_max: float = 0.0
    vol_surge_max: float = 0.0
    vol_level_pct_max: float = 0.0
    vol_disp_max: float = 0.0

    def __post_init__(self) -> None:
        assert self.risk_pct > 0.0, f"risk_pct must be positive, got {self.risk_pct!r}"
        assert self.vix_win >= 1, f"vix_win needs a window, got {self.vix_win!r}"
        assert self.expand_ratio > 0.0, (
            f"expand_ratio must be positive, got {self.expand_ratio!r}"
        )
        assert self.squeeze_ratio > 0.0, (
            f"squeeze_ratio must be positive, got {self.squeeze_ratio!r}"
        )
        assert self.select_top_n >= 0, (
            f"select_top_n must be >= 0, got {self.select_top_n!r}"
        )
        assert self.risk_fund_str >= 0.0, (
            f"risk_fund_str must be >= 0, got {self.risk_fund_str!r}"
        )
        assert 0.0 <= self.vix_max_rank <= 1.0, (
            f"vix_max_rank must be in [0, 1], got {self.vix_max_rank!r}"
        )
        assert self.vix_ts_max >= 0.0, (
            f"vix_ts_max must be >= 0, got {self.vix_ts_max!r}"
        )
        assert self.vix_ts_size >= 0.0, (
            f"vix_ts_size must be >= 0, got {self.vix_ts_size!r}"
        )
        assert self.vix_chg_max >= 0.0, (
            f"vix_chg_max must be >= 0, got {self.vix_chg_max!r}"
        )
        assert 0.0 <= self.vol_pct_min <= 1.0, (
            f"vol_pct_min must be in [0, 1], got {self.vol_pct_min!r}"
        )
        assert 0.0 <= self.vol_rank_min <= 1.0, (
            f"vol_rank_min must be in [0, 1], got {self.vol_rank_min!r}"
        )
        assert 0.0 <= self.vol_rank_max <= 1.0, (
            f"vol_rank_max must be in [0, 1], got {self.vol_rank_max!r}"
        )
        assert self.vol_rank_min <= self.vol_rank_max, (
            f"vol_rank_min {self.vol_rank_min!r} exceeds "
            f"vol_rank_max {self.vol_rank_max!r}"
        )
        for name in ("vol_breadth_max", "vol_surge_max", "vol_level_pct_max"):
            val = getattr(self, name)
            assert 0.0 <= val <= 1.0, f"{name} must be in [0, 1], got {val!r}"
        assert self.vol_disp_max >= 0.0, (
            f"vol_disp_max must be >= 0, got {self.vol_disp_max!r}"
        )


@strategy(stateful=True)
def on_candle(ctx: StrategyContext) -> None:
    if ctx.phase == "warmup":
        return
    p: Params = ctx.params
    for sym in ctx.symbols:
        if sym.startswith("GATE_"):
            continue
        _process_symbol(ctx, p, sym)


def _state_interval(ctx: StrategyContext) -> str | None:
    """Signal read interval; ``None`` means the base feed (daily venue)."""
    return None if ctx.interval == _BASE_INTERVAL_1D else _SIGNAL_INTERVAL


def _is_htf(ctx: StrategyContext) -> bool:
    """True when the signal reads a higher-timeframe feed (base bar = fill only)."""
    return _state_interval(ctx) is not None


def _new_daily_bucket(ctx: StrategyContext, sym: str, n_daily: int) -> bool:
    """True when ``sym`` has one more visible daily bucket than the last base bar.

    Always True on the daily venue, where every bar is its own bucket.
    """
    if not _is_htf(ctx):
        return True
    holder: dict[str, _State] = ctx.shared[_STATE_KEY]
    state = holder.get(sym) or _State()
    last = state.daily_count
    if last is None:  # first base bar this run processed for ``sym``
        holder[sym] = dataclasses.replace(state, daily_count=n_daily)
        return False
    holder[sym] = dataclasses.replace(state, daily_count=max(last, n_daily))
    return n_daily > last


def _daily_reads(
    ctx: StrategyContext, p: Params, sym: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """``(close, vwatr, baseline)`` on the signal feed, or None; cursor-truncated."""
    iv = _state_interval(ctx)
    o = ctx.ohlcv(sym, iv)
    if o is None or len(o.close) == 0:
        return None
    close = o.close.to_array()
    vwatr = ctx.ta.vwatr(sym, _VWATR_PERIOD, interval=iv).to_array()
    base = ctx.ta.vwatr_baseline(
        sym, RollingSpan(_VWATR_PERIOD, _VWATR_BASE_WIN), interval=iv
    ).to_array()
    if close.size == 0 or vwatr.size < close.size or base.size < close.size:
        return None
    return close, vwatr, base


def _squeezed(inputs: _SqueezeInputs) -> bool:
    """True when VWATR was compressed in the bars before the current expansion.

    The window ends just before the ``_SLOPE_BARS`` expansion bars, so the
    release cannot satisfy its own compression test.
    """
    hi = inputs.n - _SLOPE_BARS
    lo = hi - _SQUEEZE_LOOK
    if lo < 0 or hi <= lo:
        return False
    coil = inputs.vwatr[lo:hi]
    if coil.size < _SQUEEZE_LOOK or not np.all(np.isfinite(coil)):
        return False
    return float(np.min(coil)) <= inputs.squeeze_ratio * inputs.base_now


def _slope_decelerating(vwatr: np.ndarray, n: int) -> bool:
    """VWATR slope at t vs the slope one ``_SLOPE_BARS`` window earlier."""
    if n <= 2 * _SLOPE_BARS:
        return False
    i = n - 1
    v0 = float(vwatr[i])
    v1 = float(vwatr[i - _SLOPE_BARS])
    v2 = float(vwatr[i - 2 * _SLOPE_BARS])
    if not (np.isfinite(v0) and np.isfinite(v1) and np.isfinite(v2)):
        return False
    slope_now = v0 - v1
    slope_prev = v1 - v2
    if slope_prev <= 0.0:  # only while expansion is positive
        return False
    return slope_now < _DECEL_RATIO * slope_prev


def _vix_rank(ctx: StrategyContext, p: Params) -> float:
    """VIX percentile-rank at the cursor, cached per timestamp in ``ctx.shared``.

    A cursor with no prior print is neutral (``0.0``), never a guessed regime.
    """
    cache: dict[object, float] = ctx.shared.setdefault(_VIX_RANK_CACHE_KEY, {})
    ts = ctx.candle.timestamp
    if ts in cache:
        return cache[ts]
    try:
        rank = ctx.macro.vix.rank(p.vix_win)
    except IndexError:
        rank = 0.0  # neutral end of the map
    if len(cache) > 8:  # keep the per-run cache bounded
        cache.clear()
    cache[ts] = rank
    return rank


def _vix_score(ctx: StrategyContext, p: Params) -> float:
    """Continuous VIX-rank de-risking score in ``[_VIX_FLOOR, 1.0]``.

    De-risks as VIX rank rises (vol-of-vol mean reversion: the high-rank end is
    the stress end). Reads the cached rank from :func:`_vix_rank`.
    """
    rank = _vix_rank(ctx, p)
    return float(np.clip(1.0 - _VIX_DERISK * rank, _VIX_FLOOR, 1.0))


def _vix_ts_ratio(ctx: StrategyContext) -> float | None:
    """Latest visible VIX/VIX3M ratio, or ``None`` when absent/non-finite."""
    try:
        vix, vix3m = ctx.macro.vix.last(), ctx.macro.vix3m.last()
    except IndexError:
        return None
    if vix3m > 0.0 and np.isfinite(vix) and np.isfinite(vix3m):
        return float(vix / vix3m)
    return None


def _vix_ts_size_factor(ctx: StrategyContext, p: Params) -> float:
    """Term-structure size multiplier: ``_VIX_TS_DAMP`` above ``vix_ts_size``.

    Strict no-op (``1.0``) while ``vix_ts_size`` is 0 or the ratio is absent;
    the per-timestamp verdict is cached in ``ctx.shared``.
    """
    if p.vix_ts_size <= 0.0:
        return 1.0
    cache: dict[object, float] = ctx.shared.setdefault(_VIX_TS_SIZE_CACHE_KEY, {})
    ts = ctx.candle.timestamp
    if ts in cache:
        return cache[ts]
    ratio = _vix_ts_ratio(ctx)
    factor = _VIX_TS_DAMP if ratio is not None and ratio > p.vix_ts_size else 1.0
    if len(cache) > 8:  # keep the per-run cache bounded
        cache.clear()
    cache[ts] = factor
    return factor


def _vix_ts_band_series(
    ctx: StrategyContext,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Aligned VIX/VIX3M ratio prints, cached per run in ``ctx.shared``.

    Daily forward-filled grids intersected on their shared dates, so the ratio
    only exists where both legs exist; ``None`` when either asset is empty.
    """
    cache: dict[str, tuple[np.ndarray, np.ndarray] | None] = ctx.shared.setdefault(
        _VIX_TS_BAND_CACHE_KEY, {}
    )
    if "ratio" not in cache:
        vix, vix3m = load_daily("vix"), load_daily("vix3m")
        if vix.empty or vix3m.empty:
            cache["ratio"] = None
        else:
            both = pd.concat([vix, vix3m], axis=1, join="inner")
            v = both.to_numpy(dtype=float)
            ratio = v[:, 0] / v[:, 1]
            ok = v[:, 1] > 0.0
            ok &= np.isfinite(ratio)
            dates = np.asarray(both.index.values, dtype="datetime64[ns]")[ok]
            cache["ratio"] = (dates, ratio[ok])
    return cache["ratio"]


def _vix_ts_band_pct(values: np.ndarray, i: int, window: int) -> float:
    """Trailing fraction of prior prints below ``values[i]``; 0.5 neutral."""
    current = values[i]
    hist = values[max(0, i - window) : i]
    hist = hist[np.isfinite(hist)]
    if not np.isfinite(current) or hist.size < 2:
        return 0.5
    return float(np.mean(hist < current))


def _vix_ts_band_factor(ctx: StrategyContext) -> float:
    """Structural ratio-band size factor: ``_VIX_TS_BAND_FACTOR`` in the tail.

    Reads the ratio percentile at the cursor's latest visible print (one
    ``searchsorted``, so nothing dated after the cursor can be seen).
    ``_VIX_TS_BAND_MODE`` selects the de-risked tail (``"lo"`` / ``"hi"``),
    ``"off"`` returns ``1.0``; absent or thin history is neutral (``1.0``),
    never a guessed regime. Cached per timestamp in ``ctx.shared``.
    """
    if _VIX_TS_BAND_MODE not in ("lo", "hi"):
        return 1.0
    cache: dict[object, float] = ctx.shared.setdefault(
        _VIX_TS_BAND_FACTOR_CACHE_KEY, {}
    )
    ts = ctx.candle.timestamp
    if ts in cache:
        return cache[ts]
    factor = 1.0
    series = _vix_ts_band_series(ctx)
    if series is not None:
        dates, values = series
        j = int(np.searchsorted(dates, np.datetime64(ts))) - 1
        if j >= 0:
            pct = _vix_ts_band_pct(values, j, _VIX_TS_BAND_WIN)
            low = pct < _VIX_TS_BAND_LO
            high = pct > _VIX_TS_BAND_HI
            if (_VIX_TS_BAND_MODE == "lo" and low) or (
                _VIX_TS_BAND_MODE == "hi" and high
            ):
                factor = _VIX_TS_BAND_FACTOR
    if len(cache) > 8:
        cache.clear()
    cache[ts] = factor
    return factor


def _nonprice_panel(
    ctx: StrategyContext, iv: str | None
) -> tuple[list[float], int, int, int, int]:
    """Raw cursor-only cross-section: VWATR% list + expansion and surge counts.

    Returns ``(ratios, n_vw, rising, n_vol, surging)`` over the readable
    universe on the signal interval; close only normalizes VWATR to a percent.
    """
    rising = surging = n_vol = n_vw = 0
    ratios: list[float] = []
    for sym in ctx.symbols:
        if sym.startswith("GATE_"):
            continue
        o = ctx.ohlcv(sym, iv)
        if o is None or len(o.close) == 0:
            continue
        px = float(o.close[-1])
        vw = ctx.ta.vwatr(sym, _VWATR_PERIOD, interval=iv).to_array()
        bs = ctx.ta.vwatr_baseline(
            sym, RollingSpan(_VWATR_PERIOD, _VWATR_BASE_WIN), interval=iv
        ).to_array()
        if vw.size and bs.size:
            v_now, b_now = float(vw[-1]), float(bs[-1])
            ok = np.isfinite(v_now) and np.isfinite(b_now)
            if ok and v_now > 0.0 and b_now > 0.0:
                n_vw += 1
                rising += int(v_now > b_now)
                if np.isfinite(px) and px > 0.0:
                    ratios.append(v_now / px)
        vol = o.volume.to_array()
        if vol.size >= _VOL_LOOK + 1:
            last = float(vol[-1])
            prior = vol[-_VOL_LOOK - 1 : -1]
            if np.isfinite(last) and np.all(np.isfinite(prior)):
                n_vol += 1
                surging += int(last > float(np.mean(prior)))
    return ratios, n_vw, rising, n_vol, surging


def _nonprice_state(ctx: StrategyContext) -> dict[str, float]:
    """Cross-sectional, cursor-only non-price volatility/volume state per ts.

    Cached per timestamp in ``ctx.shared``; ``nan`` where history is too short.
    Keys: ``breadth`` (share of names with VWATR above its baseline), ``surge``
    (share with volume above its trailing mean), ``level_pct`` (trailing
    percentile of the median cross-sectional VWATR%) and ``disp`` (relative
    IQR of VWATR%).
    """
    cache: dict[object, dict[str, float]] = ctx.shared.setdefault(
        _NONPRICE_CACHE_KEY, {}
    )
    ts = ctx.candle.timestamp
    if ts in cache:
        return cache[ts]
    ratios, n_vw, rising, n_vol, surging = _nonprice_panel(ctx, _state_interval(ctx))
    nan = float("nan")
    med = float(np.median(ratios)) if ratios else nan
    state = {
        "breadth": rising / n_vw if n_vw else nan,
        "surge": surging / n_vol if n_vol else nan,
        "level_pct": nan,
        "disp": nan,
    }
    if len(ratios) > 1 and med > 0.0:
        lo, hi = np.percentile(ratios, [25.0, 75.0])
        state["disp"] = float((hi - lo) / med)
    if np.isfinite(med) and med > 0.0:
        hist: list[float] = ctx.shared.setdefault(_NONPRICE_HIST_KEY, [])
        if len(hist) >= _VOL_LEVEL_WIN:
            state["level_pct"] = float(np.mean(np.asarray(hist) < med))
        hist.append(med)
        if len(hist) > _VOL_LEVEL_WIN:
            del hist[: len(hist) - _VOL_LEVEL_WIN]
    if len(cache) > 8:
        cache.clear()
    cache[ts] = state
    return state


def _gate_blocked(ctx: StrategyContext, p: Params, sym: str) -> bool:
    """True when any optional confirmation gate vetoes entry for ``sym``.

    VIX-rank cap (cached rank), a per-timestamp cached market verdict
    (VIX/VIX3M stress, short-window VIX spike), the cross-sectional
    VWATR-percentile band and the last signal-feed bar's volume percentile;
    disabled gates skip and absent/short/non-finite data PASSES.
    """
    if p.vix_max_rank < 1.0 and _vix_rank(ctx, p) > p.vix_max_rank:
        return True
    if p.vix_ts_max > 0.0 or p.vix_chg_max > 0.0:
        cache: dict[object, bool] = ctx.shared.setdefault(_GATE_CACHE_KEY, {})
        ts = ctx.candle.timestamp
        blocked = cache.get(ts)
        if blocked is None:
            blocked = False
            try:
                if p.vix_ts_max > 0.0:
                    vix, vix3m = ctx.macro.vix.last(), ctx.macro.vix3m.last()
                    if vix3m > 0.0 and np.isfinite(vix) and np.isfinite(vix3m):
                        blocked = vix / vix3m > p.vix_ts_max
                if not blocked and p.vix_chg_max > 0.0:
                    now = ctx.macro.vix.last()
                    prev = cast("float", ctx.macro.vix[-1 - _VIX_CHG_BARS])
                    if prev > 0.0 and np.isfinite(now) and np.isfinite(prev):
                        blocked = now / prev - 1.0 > p.vix_chg_max
            except IndexError:
                blocked = False
            if len(cache) > 8:
                cache.clear()
            cache[ts] = blocked
        if blocked:
            return True
    if p.vol_rank_min > 0.0 or p.vol_rank_max < 1.0:
        pct = _vol_cross_section(ctx).get(sym)
        if pct is not None and not (p.vol_rank_min <= pct <= p.vol_rank_max):
            return True
    if (
        p.vol_breadth_max > 0.0
        or p.vol_surge_max > 0.0
        or p.vol_level_pct_max > 0.0
        or p.vol_disp_max > 0.0
    ):
        st = _nonprice_state(ctx)
        for key, cap in (
            ("breadth", p.vol_breadth_max),
            ("surge", p.vol_surge_max),
            ("level_pct", p.vol_level_pct_max),
            ("disp", p.vol_disp_max),
        ):
            val = st.get(key, float("nan"))
            if cap > 0.0 and np.isfinite(val) and val > cap:
                return True
    if p.vol_pct_min > 0.0:
        o = ctx.ohlcv(sym, _state_interval(ctx))
        vol = None if o is None else o.volume.to_array()
        if vol is not None and vol.size >= _VOL_LOOK + 1:
            last = float(vol[-1])
            prior = vol[-_VOL_LOOK - 1 : -1]
            if (
                np.isfinite(last)
                and np.all(np.isfinite(prior))
                and float(np.mean(prior < last)) < p.vol_pct_min
            ):
                return True
    return False


def _vol_cross_section(ctx: StrategyContext) -> dict[str, float]:
    """Cross-sectional percentile of VWATR% (VWATR / close) per timestamp.

    Close normalizes the range into a percent -- a volatility read, not a
    direction input. Cached per timestamp in ``ctx.shared`` (bounded).
    """
    cache: dict[object, dict[str, float]] = ctx.shared.setdefault(_VOL_CACHE_KEY, {})
    ts = ctx.candle.timestamp
    if ts in cache:
        return cache[ts]
    vals: dict[str, float] = {}
    iv = _state_interval(ctx)
    for sym in ctx.symbols:
        if sym.startswith("GATE_"):
            continue
        o = ctx.ohlcv(sym, iv)
        if o is None or len(o.close) == 0:
            continue
        px = o.close[-1]
        vw = ctx.ta.vwatr(sym, _VWATR_PERIOD, interval=iv)[-1]
        if not (np.isfinite(px) and np.isfinite(vw) and px > 0.0 and vw > 0.0):
            continue
        vals[sym] = vw / px
    pcts = {s: (pct_rank(vals, s) if len(vals) > 1 else 0.5) for s in vals}
    if len(cache) > 8:
        cache.clear()
    cache[ts] = pcts
    return pcts


def _vol_amp(ctx: StrategyContext, sym: str) -> float:
    """Inverse-vol amp: calm names (low VWATR% rank) sized up, hot names down."""
    pcts = _vol_cross_section(ctx)
    pct = pcts.get(sym)
    if pct is None:  # no vol read is not a low-vol name
        return 1.0
    return 1.0 + _VOL_AMP * (0.5 - pct)


def _selection(ctx: StrategyContext, p: Params) -> frozenset[str]:
    """Rolling top-N by VWATR% percentile + shares-volume percentile.

    Re-selects after ``_SELECT_BARS`` signal-feed bars; names without
    ``_SELECT_LOOK`` bars of history are never picked.
    """
    holder: dict[str, object] = ctx.shared.setdefault(_SELECT_CACHE_KEY, {})
    iv = _state_interval(ctx)
    ref = next((s for s in ctx.symbols if not s.startswith("GATE_")), None)
    frame = ctx.ohlcv(ref, iv) if ref is not None else None
    bars = 0 if frame is None else len(frame.close)
    last_bars = holder.get("bars")
    if (
        isinstance(last_bars, int)
        and bars - last_bars < _SELECT_BARS
        and "picks" in holder
    ):
        return cast("frozenset[str]", holder["picks"])

    vw: dict[str, float] = {}
    vol: dict[str, float] = {}
    for sym in ctx.symbols:
        if sym.startswith("GATE_"):
            continue
        o = ctx.ohlcv(sym, iv)
        if o is None:
            continue
        close = o.close.to_array()
        volume = o.volume.to_array()
        if close.size < _SELECT_LOOK + 1 or volume.size < _SELECT_LOOK:
            continue
        v = ctx.ta.vwatr(sym, _VWATR_PERIOD, interval=iv).to_array()
        if v.size < close.size:
            continue
        tail_px = close[-_SELECT_LOOK:]
        tail_vw = v[-_SELECT_LOOK:] / tail_px
        if np.any(tail_px <= 0.0) or not np.all(np.isfinite(tail_vw)):
            continue
        vw_mean = float(np.mean(tail_vw))
        vol_mean = float(np.mean(volume[-_SELECT_LOOK:]))
        if (
            np.isfinite(vw_mean)
            and np.isfinite(vol_mean)
            and vw_mean > 0
            and vol_mean > 0
        ):
            vw[sym] = vw_mean
            vol[sym] = vol_mean
    common = sorted(set(vw) & set(vol))
    if len(common) <= p.select_top_n:
        picks = frozenset(common)
    else:
        ranked = sorted(
            common, key=lambda s: (-(pct_rank(vw, s) + pct_rank(vol, s)), s)
        )
        picks = frozenset(ranked[: p.select_top_n])
    holder["bars"] = bars
    holder["picks"] = picks
    return picks


def _entry_count(ctx: StrategyContext, p: Params) -> int:
    """Number of flat symbols whose vol-only trigger fires on this bar.

    Cached per timestamp; bounded; read-only. Respects selection so it
    approximates the cohort the engine can actually open, letting the book damp
    act before the engine scales the cohort for cash.
    """
    cache: dict[object, int] = ctx.shared.setdefault(_COHORT_CACHE_KEY, {})
    ts = ctx.candle.timestamp
    if ts in cache:
        return cache[ts]
    tradable = _selection(ctx, p) if p.select_top_n > 0 else None
    count = 0
    for sym in ctx.symbols:
        if sym.startswith("GATE_") or ctx.quantity(sym) != 0:
            continue
        if tradable is not None and sym not in tradable:
            continue
        reads = _daily_reads(ctx, p, sym)
        if reads is None:
            continue
        close, v, b = reads
        n = close.size
        if n <= 2 * _SLOPE_BARS:
            continue
        v_now = float(v[n - 1])
        v_prev = float(v[n - 1 - _SLOPE_BARS])
        base_now = float(b[n - 1])
        if not (np.isfinite(v_now) and np.isfinite(v_prev) and np.isfinite(base_now)):
            continue
        if base_now <= 0.0 or not (v_now > p.expand_ratio * v_prev):
            continue
        if not _squeezed(_SqueezeInputs(v, base_now, p.squeeze_ratio, n)):
            continue
        if _gate_blocked(ctx, p, sym):
            continue
        count += 1
    if len(cache) > 8:
        cache.clear()
    cache[ts] = count
    return count


def _entry(ctx: StrategyContext, sym: str, px: float) -> None:
    """Emit the long when the VWATR squeeze release fires on a bucket bar."""
    p: Params = ctx.params
    holder: dict[str, _State] = ctx.shared[_STATE_KEY]
    reads = _daily_reads(ctx, p, sym)
    if reads is None:
        return
    close_d, v_d, base_d = reads
    nd = close_d.size
    if nd <= 2 * _SLOPE_BARS:
        return
    base_now = float(base_d[nd - 1])
    v_now = float(v_d[nd - 1])
    v_prev = float(v_d[nd - 1 - _SLOPE_BARS])
    if not (np.isfinite(base_now) and np.isfinite(v_now) and np.isfinite(v_prev)):
        return
    if base_now <= 0.0 or not (v_now > p.expand_ratio * v_prev):
        return
    if not _squeezed(_SqueezeInputs(v_d, base_now, p.squeeze_ratio, nd)):
        return
    if p.select_top_n > 0 and sym not in _selection(ctx, p):
        return
    if _gate_blocked(ctx, p, sym):
        return
    stop_price = _VWATR_MULT * v_now
    equity = ctx.current_equity()
    score = _vix_score(ctx, p) * _vol_amp(ctx, sym)
    if p.risk_fund != "off" and p.risk_fund_str != 0.0:
        score *= fund_score(ctx, sym, FundTilt(p.risk_fund, p.risk_fund_str))
    score *= _vix_ts_size_factor(ctx, p) * _vix_ts_band_factor(ctx)
    cohort = _entry_count(ctx, p)
    book = cohort + sum(1 for s in ctx.symbols if ctx.quantity(s) != 0)
    if book > _BOOK_SLOTS:
        score *= _BOOK_SLOTS / book
    risk_eff = p.risk_pct * score
    qty = risk_sized_qty(
        RiskSizingRequest(
            equity=equity, price=px, stop_dist=stop_price, risk_pct=risk_eff
        )
    )
    if qty <= 0.0 or equity <= 0.0:
        return
    size = min(qty * px / equity, 1.0)
    state = holder.get(sym) or _State()
    holder[sym] = dataclasses.replace(state, entry_vwatr=v_now)
    ctx.long(
        sym,
        OrderSpec(
            size=size,
            size_mode="equity",
            reason=(
                f"{sym}: vwatr {v_now:.3f} > {p.expand_ratio:.2f}×{v_prev:.3f}, "
                f"coil ≤ {p.squeeze_ratio:.2f}× base {base_now:.3f}, "
                f"risk {risk_eff:.1%} ×{score:.2f}, stop {stop_price:.3f}, "
                f"fill @ {px:.2f}"
            ),
            sl=px - stop_price,
        ),
    )


def _exit_daily(ctx: StrategyContext, sym: str, state: _State) -> _State:
    """VWATR-decay exit on the signal read: decel first, then vol-regime over."""
    p: Params = ctx.params
    reads = _daily_reads(ctx, p, sym)
    if reads is None:
        return state
    _, v_d, _ = reads
    nd = v_d.size
    entry_v = state.entry_vwatr
    if entry_v is None or nd <= 2 * _SLOPE_BARS:
        return state
    v_now = float(v_d[nd - 1])
    if not np.isfinite(v_now):
        return state
    if _slope_decelerating(v_d, nd):
        ctx.close(
            sym,
            CloseSpec(reason=f"vwatr decel {sym}: slope < {_DECEL_RATIO:.2f}× prior"),
        )
        return dataclasses.replace(state, entry_vwatr=None)
    if v_now < entry_v:
        ctx.close(
            sym,
            CloseSpec(
                reason=f"vol regime over {sym}: vwatr {v_now:.3f} < entry {entry_v:.3f}"
            ),
        )
        return dataclasses.replace(state, entry_vwatr=None)
    return state


def _process_symbol(ctx: StrategyContext, p: Params, sym: str) -> None:
    holder: dict[str, _State] = ctx.shared.setdefault(_STATE_KEY, {})
    state = holder.get(sym) or _State()
    holder[sym] = state
    reads = _daily_reads(ctx, p, sym)
    if reads is None:
        return
    nd = reads[0].size
    new_bucket = _new_daily_bucket(ctx, sym, nd)
    state = holder[sym]
    base = ctx.ohlcv(sym)
    if base is None or len(base.close) == 0:
        return
    px = float(base.close[-1])
    if not np.isfinite(px) or px <= 0.0:
        return
    if ctx.quantity(sym) != 0:
        if new_bucket:
            holder[sym] = _exit_daily(ctx, sym, state)
        return
    if state.entry_vwatr is not None:  # position closed by the engine stop
        holder[sym] = dataclasses.replace(state, entry_vwatr=None)
    if not new_bucket:
        return
    _entry(ctx, sym, px)
