"""Pivot-pair MFI divergence fade with resting stop and VIX-regime entry gate.

Archetype: **Mean Reversion** (absorption divergence fade).

Thesis: a fresh swing LOW that the money-flow index refuses to confirm (MFI
prints a higher low at a lower price low) is selling exhaustion — supply is
absorbed while price makes the low — so the forward return over the following
weeks reverts upward. A close below the entry swing invalidates it, and a
volatility trail in the same ATR unit harvests the reversion.

Why these lean rules preserve that thesis:

* the CARRIER is unchanged: the pivot-pair MFI divergence geometry (two swing
  lows, the later one cheaper in price and richer in money flow). Everything
  else in the original stack only timed or sized it.
* the DIVERGENCE MAGNITUDE, measured in units of the oscillator's own window
  standard deviation, sizes the lot (``tanh(z)``) instead of arming a fixed
  point gate — a marginal wave trades small, a full-wave divergence trades
  full, so the size map degrades gracefully and carries no threshold.
* ONE volatility unit: ATR(14) is the risk unit and ``trail_atr_mult`` is the
  only width — the entry stop and the chandelier trail off the running extreme
  are the same distance.
* VIX (read cursor-safely through ``ctx.macro.vix`` / ``ctx.macro.vix3m``;
  the only forward-looking input available): size is damped continuously as
  implied vol rises above its own 1-year median, and NEW entries are deferred
  in an elevated-contango regime (VIX percentile rank above its structural
  median while VIX <= VIX3M). An inverted curve is acute panic and stays open
  for the fade. When the trailing percentile band itself is rising over
  ``vix_slope_bars`` rows, the lot is halved (structural factor), normal
  otherwise. Open lots always trail normally.
* REALIZED-VOL TARGET (``vol_target``, default 0.0 = off): an annualized
  volatility target on the strategy's OWN equity curve. When armed, the lot is
  scaled by the target divided by the annualized standard deviation of the
  run's recent daily equity returns, so the book de-risks itself while its own
  equity is choppier than the target. The scale is shrink-only and floored, so
  a calm curve trades as sized and the book never disappears. Read from the
  run's own recorded equity, so it is structural rather than a fit to any
  instrument.
* FUNDAMENTAL SIZE TILT (``_fund_amp.fund_score``): among the names firing a
  divergence, the lot is multiplied by a conserved-in-expectation re-rank of
  the TTM free-cash-flow margin's year-over-year change (``fcfmarg_roc``,
  fixed: no knob):
  a business whose cash generation is improving while its stock is being sold
  off is the cleaner absorption fade; a name whose cash margin is
  deteriorating is sized down. The read is point-in-time (only filings visible
  at the cursor), a missing filing is NEUTRAL 1.0 (never 0), and the cohort
  mean multiplier divides it out so the tilt re-ranks the book instead of
  levering it.
* the cohort cash test is structural: no fill is ever scaled or rejected. The
  admitted cohort is funded in rank order while the CUMULATIVE lot notional
  fits cash, so a high-fund-score lot larger than ``lot_unit`` cannot break
  the invariant.
* COHORT MEDIAN-SPLIT ADMISSION (carried from
  ``mfi_pivotdiv_rank_stop``): on bars where several symbols fire a divergence, only
  the strictly above-median score rank half of the cohort is admitted
  (``rank_pct = (n - pos) / n > 0.5``; n=1 admitted) before the cash allowance
  fills the rest in rank order. A broad selloff fires many correlated MFI
  divergences at once; the median split keeps exposure in the strongest
  exhaustion waves and keeps the correlated marginal tail out. Every lot is
  still ``<= lot_unit``, so the cash invariant holds by construction.
* EXPOSURE (``exposure``, default 1.0 = unchanged): scales the notional of the
  SAME admitted set and caps invested equity at ``exposure * equity``. Slots and
  budget are read off the deployable cash above the exposure buffer
  (``cash_eff = min(cash, room)``), so lowering it shrinks the book without
  letting spare cash admit extra candidates and every ratio stays
  scale-invariant; at ``exposure == 1.0`` the buffer vanishes and the slot count
  is the plain cash allowance.
* RESTING STOP (the same as ``mfi_pivotdiv_stop`` vs ``mfi_pivotdiv_lean``): the same
  chandelier level (``best - trail_atr_mult * ATR``) is armed as a ratcheting
  resting stop via ``ctx.set_stops`` instead of being tested against the close
  and exited with ``ctx.close``. The level is the same one ATR unit off the same
  running best, so the entry stop and the trail stay one volatility width; the
  exit simply rests in the book and fires intrabar (gap-adjusted) rather than
  waiting for a close below the level.

Removed from the parent module ``mfi_pivotdiv_dsl`` (each was a live knob) and
what replaced it:

* ``mfi_period`` / ``atr_period`` -> the canonical 14-bar indicator definitions.
* ``min_gap_bars`` -> structurally implied by the fractal width (two same-type
  swing pivots must have an opposite pivot strictly between them, so their
  separation is at least ``2*pivot_bars + 2`` bars).
* ``min_osc_gap`` -> the derived sigma-unit score below.
* ``trail_mode`` / ``trail_len`` / ``entry_stop_atr`` -> one chandelier width.
* ``quality_floor`` / ``quality_amp`` / ``quality_min`` / ``rank_key`` /
  ``slot_refill`` -> the size map is the divergence magnitude alone.
* ``spread_amp`` / ``vix_band_lo`` -> deleted; the parent's ``fund_kind`` /
  ``fund_tilt`` pair -> one fixed, conserved-in-expectation ``fcfmarg_roc``
  tilt (``_FUND_TILT``), applied in the same score map.
* ``cooldown_bars`` -> deleted; re-entry is bounded by the wave's own age
  window (``lookback``), which is the structural invalidation.
* ``rank_topk`` -> deleted; the cash allowance is the cohort cap and the
  ranking only fixes the order candidates are funded in.
* ``tape_min`` -> deleted (price-derived admission gate; the size map carries
  the exposure decision).
* ``allow_longs`` / ``allow_shorts`` / ``warmup_bars`` -> structural: the
  absorption leg is the long leg (the short leg is documented negative), and
  readiness is derived from ``lookback`` and the indicator length.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from src.bt.strategies._fund_amp import FundTilt, fund_score
from src.bt.strategies.divergence_geometry import (
    DivergenceInputs,
    DivergenceParams,
    FractalSpec,
    PivotPair,
    PivotScanner,
    evaluate_from_pivots,
)
from src.bt.strategies.dsl import StrategyContext, strategy
from src.bt.strategies.macro_context import MacroSeries
from src.bt.strategies.series import SeriesView
from src.bt.strategies.types import OrderSpec, StopSpec, StrategyParams
from src.indicators.macro.vix_band import VIX_BAND_WINDOW, percentile_rank

STRATEGY_TYPE = "mfi_pivotdiv_vixregime_fund"

_STATE_KEY = "mfi_pivotdiv_vixregime_state"

#: ctx.shared key for the per-symbol cursor-bound series views.
_VIEW_CACHE_KEY = "mfi_pivotdiv_vixregime_views"

#: Canonical indicator definitions (structural, not fitted): the money-flow
#: index and the average true range both use their standard 14-bar length.
_MFI_PERIOD: int = 14
_ATR_PERIOD: int = 14

#: Structural half-size factor when the VIX percentile band is rising.
_VIX_SLOPE_FACTOR: float = 0.5

#: Realized-vol target structure: trailing equity observations kept per run,
#: the return window length, the shrink-only floor, and the annualization.
_VOL_CACHE_KEY = "mfi_pivotdiv_vixregime_equity"
_VOL_MAX_POINTS: int = 64
_VOL_WINDOW: int = 20
_VOL_FLOOR: float = 0.25
_VOL_ANNUAL_SQRT: float = float(np.sqrt(252.0))


@dataclass(frozen=True)
class Params(StrategyParams):
    """The behavior knobs that remain; nothing else moves."""

    # -- divergence geometry (the carrier's shape) --
    pivot_bars: int = 3  # fractal half-width: the swing scale being faded
    lookback: int = 90  # wave window: pivot scan, max leg gap, max pivot age
    # -- risk unit --
    trail_atr_mult: float = 1.5  # entry-stop distance AND chandelier width
    # -- sizing --
    risk_pct: float = 0.075  # lot at a full-strength (score 1.0) divergence
    vix_damp: float = 0.5  # max size damp at the top of the VIX percentile
    vix_slope_bars: int = 5  # band-rank lookback rows; 0 = slope rule OFF
    vol_target: float = 0.0  # annualized equity-vol target; 0.0 = OFF
    exposure: float = 1.0  # fraction of equity the book may deploy; 1.0 = unchanged


@dataclass(frozen=True)
class _State:
    best: float | None = None  # running best close while long
    lows: PivotScanner | None = None
    highs: PivotScanner | None = None


@dataclass(frozen=True)
class _Bar:
    """One symbol's cursor-truncated bar, shared by the decision helpers."""

    sym: str
    close: float
    atr: float
    prices: np.ndarray  # close series, last element = now
    mfi: np.ndarray  # MFI series, same length


@dataclass(frozen=True)
class _Cand:
    """A ranked long candidate: the symbol, its score and its signal values."""

    sym: str
    score: float  # tanh(divergence gap in sigma units), in [0, 1)
    close: float
    atr: float
    pivot_price: float
    pivot_osc: float


@strategy(stateful=True)
def on_candle(ctx: StrategyContext) -> None:
    if ctx.phase == "warmup":
        return
    p: Params = ctx.params
    # Once per bar (on_candle fires once per timestamp): the run's own equity
    # is the input the realized-vol target reads.
    _record_equity(ctx)
    if p.risk_pct <= 0.0:
        return
    vix_mult = _vix_damp_mult(ctx, p)
    slope_mult = _vix_band_slope_mult(ctx, p)
    vol_mult = _vol_target_mult(ctx, p)
    rank_now, inverted = _vix_state(ctx)
    defer = (rank_now > 0.5) and not inverted
    cands: list[_Cand] = []
    for sym in ctx.symbols:
        bar = _prepare(ctx, p, sym)
        if bar is None:
            continue
        if ctx.quantity(sym) != 0:
            _trail(ctx, p, bar)
            continue
        # Flat: the resting stop may have filled the lot, so drop the stale
        # high-water mark before a new candidate is evaluated (every bar).
        _reset_best(ctx, sym)
        if defer:
            continue
        cand = _candidate(ctx, p, bar)
        if cand is not None:
            cands.append(cand)
    if not cands:
        return
    # Strongest divergence first: the cash allowance funds the best waves first.
    cands.sort(key=lambda c: (-c.score, c.sym))
    equity = ctx.current_equity()
    lot_unit = p.risk_pct * equity
    if equity <= 0 or lot_unit <= 0.0:
        return
    cash = float(ctx.state.portfolio.cash)
    invested = equity - cash
    room = max(0.0, p.exposure * equity - invested)
    cash_eff = max(0.0, min(cash, room))
    lot = lot_unit * p.exposure
    slots = _affordable(cash_eff, lot)
    budget = min(cash, room, slots * lot)
    n = len(cands)
    admitted = [cand for pos, cand in enumerate(cands) if (n - pos) / n > 0.5]
    spent = 0.0
    for cand in admitted:
        if slots <= 0:
            break
        mult = fund_score(ctx, cand.sym, _FUND_TILT)
        size = min(
            1.0,
            lot * cand.score * vix_mult * slope_mult * vol_mult * mult / equity,
        )
        if spent + size * equity > budget:
            continue
        _enter(ctx, cand, size)
        spent += size * equity
        slots -= 1


def _affordable(cash: float, lot_unit: float) -> int:
    """How many full-score lots this bar can fund from cash.

    The base lots (score and VIX damp in ``[0, 1]``) are each ``<= lot_unit``;
    the fundamentals multiplier can lift a lot above it, so the entry loop ALSO
    checks the running notional against ``min(cash, slots * lot_unit)`` in rank
    order. That is the base's own worst-case budget, so the tilt keeps the same
    slack the base had: the engine's shared scale stays at 1 and no fill is
    scaled or rejected.
    """
    if cash <= 0.0 or lot_unit <= 0.0:
        return 0
    return int(cash / lot_unit)


#: The ONE fundamental tilt: TTM FCF-margin YoY change, identity strength
#: (percentile 0..1 -> multiplier 0..2). Fixed, not a knob: the thesis is
#: cash-backed improvement while price is sold off, and 1.0 is the full linear
#: percentile map with no amplification beyond 2x; ``fund_score`` divides by
#: the cohort mean multiplier so the tilt re-ranks instead of levering.
_FUND_TILT = FundTilt("fcfmarg_roc", 1.0)


def _vix_rows(series: MacroSeries, rows: int) -> np.ndarray:
    """Last ``rows`` visible VIX grid values ending one row before the latest.

    ``ctx.macro``'s completed-daily arm exposes the same-day FRED print, while
    the pre-migration ``load_daily`` read (``searchsorted`` at the bar's
    midnight timestamp) saw prints dated strictly before the bar; dropping the
    latest visible grid row keeps that read and the baseline identical.
    ``IndexError`` when fewer than two visible rows exist.
    """
    n = len(series)
    if n < 2:
        raise IndexError("VIX grid needs at least two visible rows")
    return np.asarray(series[-(rows + 1) : -1], dtype=float)


def _vix_state(ctx: StrategyContext) -> tuple[float, bool]:
    """(VIX percentile rank, curve inverted) at the cursor; neutral if absent."""
    try:
        vix = _vix_rows(ctx.macro.vix, VIX_BAND_WINDOW + 1)
        vix3m = _vix_rows(ctx.macro.vix3m, 1)
    except IndexError:
        return 0.5, False
    if vix.size == 0 or vix3m.size == 0:
        return 0.5, False
    cur = float(vix[-1])
    cur3 = float(vix3m[-1])
    if not (np.isfinite(cur) and np.isfinite(cur3)):
        return 0.5, False
    rank = percentile_rank(vix, vix.size - 1, VIX_BAND_WINDOW)
    return rank, bool(cur > cur3)


def _vix_damp_mult(ctx: StrategyContext, p: Params) -> float:
    """Continuous size damp from VIX's own percentile rank, in ``[1-damp, 1]``.

    Above the 1-year median (percentile 0.5) the lot is shrunk in proportion to
    how far into the upper half the implied-vol rank sits, reaching
    ``1 - vix_damp`` at the top of the range. Neutral (1.0) below the median,
    and neutral when the series or the cursor is missing — a missing print is
    not a vol signal. Cursor-safe: the read only sees prints up to now.
    """
    if p.vix_damp <= 0.0:
        return 1.0
    try:
        vix = _vix_rows(ctx.macro.vix, VIX_BAND_WINDOW + 1)
    except IndexError:
        return 1.0
    if vix.size == 0 or not np.isfinite(vix[-1]):
        return 1.0
    pct = percentile_rank(vix, vix.size - 1, VIX_BAND_WINDOW)
    excess = max(0.0, min(1.0, (pct - 0.5) / 0.5))
    return 1.0 - min(1.0, p.vix_damp) * excess


def _record_equity(ctx: StrategyContext) -> None:
    """Append this bar's equity, keeping only the trailing window.

    Called once per bar from ``on_candle`` after the warmup return, so the
    series is the run's own equity curve and nothing is read forward. The
    buffer is capped at ``_VOL_MAX_POINTS`` so it cannot grow without bound.
    """
    points = list(ctx.shared.get(_VOL_CACHE_KEY, ()))
    points.append(float(ctx.current_equity()))
    ctx.shared[_VOL_CACHE_KEY] = points[-_VOL_MAX_POINTS:]


def _vol_target_mult(ctx: StrategyContext, p: Params) -> float:
    """Shrink-only size scale from the run's own realized equity volatility.

    ``vol_target / realized_vol`` where ``realized_vol`` is the annualized
    standard deviation of the last ``_VOL_WINDOW`` daily equity returns,
    capped at 1.0 and floored at ``_VOL_FLOOR``. Neutral (1.0) when the target
    is off, the recorded series is too short to read, or the realized vol is
    not a positive finite number.
    """
    if p.vol_target <= 0.0:
        return 1.0
    points = list(ctx.shared.get(_VOL_CACHE_KEY, ()))
    if len(points) < _VOL_WINDOW + 1:
        return 1.0
    eq = np.asarray(points[-(_VOL_WINDOW + 1) :], dtype=float)
    prev = eq[:-1]
    if np.any(prev <= 0.0):
        return 1.0
    realized = float(np.std((eq[1:] - prev) / prev)) * _VOL_ANNUAL_SQRT
    if not np.isfinite(realized) or realized <= 0.0:
        return 1.0
    return max(_VOL_FLOOR, min(1.0, p.vol_target / realized))


def _vix_band_slope_mult(ctx: StrategyContext, p: Params) -> float:
    """Half size when the VIX percentile band is rising, else 1.0.

    The rank on the prior-session grid row is compared against the rank
    ``vix_slope_bars`` visible rows earlier; a higher rank means the trailing
    band is rising, so the lot takes the structural half-size factor. The tail
    is read through the same ``_vix_rows`` helper as the damp and regime reads
    so they all agree. Missing, short, or non-finite history is neutral.
    """
    k = max(0, p.vix_slope_bars)
    if k <= 0:
        return 1.0
    rows = VIX_BAND_WINDOW + k + 1
    try:
        tail = _vix_rows(ctx.macro.vix, rows)
    except IndexError:
        return 1.0
    if tail.size < rows:
        return 1.0
    if not np.isfinite(float(tail[-1])):
        return 1.0
    now = percentile_rank(tail, tail.size - 1, VIX_BAND_WINDOW)
    prev = percentile_rank(tail, tail.size - 1 - k, VIX_BAND_WINDOW)
    return _VIX_SLOPE_FACTOR if now > prev else 1.0


def _views(ctx: StrategyContext, sym: str) -> tuple[SeriesView, SeriesView, SeriesView]:
    """``sym``'s close/MFI/ATR views, cached per run in ``ctx.shared``.

    What is cached is the cursor-bound SeriesView, never a materialised array:
    its lengther reads the live cursor count, so the view stays cursor-safe.
    ``ctx.shared`` is minted fresh per run/window, so nothing leaks across runs.
    """
    cache: dict[str, tuple[SeriesView, SeriesView, SeriesView]] = ctx.shared.setdefault(
        _VIEW_CACHE_KEY, {}
    )
    hit = cache.get(sym)
    if hit is not None:
        return hit
    views = (
        ctx.ohlcv(sym).close,
        ctx.ta.mfi(sym, period=_MFI_PERIOD),
        ctx.ta.atr(sym, period=_ATR_PERIOD),
    )
    cache[sym] = views
    return views


def _prepare(ctx: StrategyContext, p: Params, sym: str) -> _Bar | None:
    """Build this symbol's bar and advance its pivot scanners, or ``None``.

    Readiness is derived, not a knob: the wave window plus the oscillator's own
    length is the shortest series a divergence can be read on. The scanners are
    fed on EVERY bar (also while a lot is open) so their cache stays warm across
    an exit.
    """
    holder: dict[str, _State] = ctx.shared.setdefault(_STATE_KEY, {})
    state = holder.get(sym) or _State()
    close_view, mfi_view, atr_view = _views(ctx, sym)
    n = len(close_view)
    if n <= p.lookback + _MFI_PERIOD:
        return None
    prices = close_view.to_array()
    mfi = mfi_view.to_array()
    if mfi.size != n:
        return None
    atr = atr_view.last()
    bar = _Bar(
        sym=sym,
        close=float(prices[-1]),
        atr=float(atr) if np.isfinite(atr) else 0.0,
        prices=prices,
        mfi=mfi,
    )
    holder[sym] = _scanners(state, p, bar)
    return bar


def _scanners(state: _State, p: Params, bar: _Bar) -> _State:
    """Return ``state`` with its pivot scanners created and fed up to date.

    Rebuilt whenever the fractal width changes, so a sweep that varies
    ``pivot_bars`` cannot inherit stale pivots.
    """
    rebuild = (
        state.lows is None
        or state.highs is None
        or state.lows.pivot_bars != p.pivot_bars
    )
    if rebuild:
        state = dataclasses.replace(
            state,
            lows=PivotScanner(FractalSpec(p.pivot_bars, high=False)),
            highs=PivotScanner(FractalSpec(p.pivot_bars, high=True)),
        )
    assert state.lows is not None and state.highs is not None
    state.lows.extend(bar.prices, bar.mfi)
    state.highs.extend(bar.prices, bar.mfi)
    return state


def _osc_sigma(osc: np.ndarray, look: int) -> float:
    """Standard deviation of the oscillator over the wave window (0.0 if thin).

    This is the noise floor the divergence gap is measured against, so the
    score is dimensionless and no absolute point threshold is needed.
    """
    seg = osc[-look:]
    seg = seg[np.isfinite(seg)]
    if seg.size < 2:
        return 0.0
    return float(np.std(seg))


def _divergence_params(p: Params) -> DivergenceParams:
    """The geometry the carrier runs on: the two shape knobs, nothing else.

    ``min_gap_bars=1`` is structural (the fractal width already implies a
    separation of at least ``2*pivot_bars + 2`` bars), and ``min_osc_gap=0.0``
    leaves the admission rule as the divergence definition itself -- the later
    swing low is cheaper in price and richer in money flow. The MAGNITUDE of
    that improvement is not a gate here: it sizes the lot (``tanh(z)``).
    """
    return DivergenceParams(
        pivot_bars=p.pivot_bars,
        lookback=p.lookback,
        min_gap_bars=1,
        min_osc_gap=0.0,
        min_osc_gap_frac=0.0,
    )


def _candidate(ctx: StrategyContext, p: Params, bar: _Bar) -> _Cand | None:
    """The long divergence candidate on this bar, scored in sigma units.

    A wave is the last two swing lows inside ``lookback`` with the later one
    cheaper in price and richer in money flow -- the divergence definition
    itself, no point threshold. The lot is sized by ``tanh(z)`` of the gap ``z``
    (in units of the oscillator's own window standard deviation), so a marginal
    wave trades a marginal lot and a full-wave divergence trades the full one.
    """
    holder: dict[str, _State] = ctx.shared.setdefault(_STATE_KEY, {})
    state = holder[bar.sym]
    assert state.lows is not None and state.highs is not None
    lows = state.lows.pivots
    if len(lows) < 2:
        return None
    new = evaluate_from_pivots(
        PivotPair(pivots=lows, opposite=state.highs.pivots, side="long"),
        DivergenceInputs(prices=bar.prices, osc=bar.mfi, atr=bar.atr),
        _divergence_params(p),
    )
    if new is None:
        return None
    gap = new.osc - lows[-2].osc
    if not np.isfinite(gap) or gap <= 0.0:
        return None
    sigma = _osc_sigma(bar.mfi, p.lookback)
    if sigma <= 0.0:
        return None
    return _Cand(
        sym=bar.sym,
        score=float(np.tanh(gap / sigma)),
        close=bar.close,
        atr=bar.atr,
        pivot_price=new.price,
        pivot_osc=new.osc,
    )


def _reset_best(ctx: StrategyContext, sym: str) -> None:
    """Clear the high-water mark while flat so it cannot leak into a new entry."""
    holder: dict[str, _State] = ctx.shared.setdefault(_STATE_KEY, {})
    state = holder.get(sym)
    if state is None or state.best is None:
        return
    holder[sym] = dataclasses.replace(state, best=None)


def _trail(ctx: StrategyContext, p: Params, bar: _Bar) -> None:
    """Ratchet the chandelier trail as a RESTING stop; never close on the close.

    ONE width, same as the lean variant: the stop rests ``trail_atr_mult`` ATRs
    under the best close since entry and the entry stop was placed at that same
    distance. The level is only ever armed via ``ctx.set_stops`` (tighten-only,
    so a re-arm is idempotent) -- there is no close-triggered exit path here.
    """
    holder: dict[str, _State] = ctx.shared.setdefault(_STATE_KEY, {})
    state = holder[bar.sym]
    best = state.best
    if best is None or bar.close > best + 1e-9:
        best = bar.close
    if bar.atr <= 0.0:
        holder[bar.sym] = dataclasses.replace(state, best=best)
        return
    sl = best - p.trail_atr_mult * bar.atr
    ctx.set_stops(
        bar.sym,
        StopSpec(
            sl=sl,
            reason=(
                f"[pivotdiv-rank-stop] trail long {bar.sym}: arm stop {sl:.2f} "
                f"({p.trail_atr_mult:.1f}ATR off best {best:.2f})"
            ),
        ),
    )
    holder[bar.sym] = dataclasses.replace(state, best=best)


def _enter(ctx: StrategyContext, cand: _Cand, size: float) -> None:
    """Emit one long lot at ``size`` with the ATR-width structural stop."""
    p: Params = ctx.params
    if not (cand.atr > 0.0 and cand.close > 0.0 and 0.0 < size <= 1.0):
        return
    reason = (
        f"[pivotdiv-rank-stop] long {cand.sym}: MFI swing div at "
        f"{cand.pivot_price:.2f} (mfi {cand.pivot_osc:.1f}, score {cand.score:.2f}); "
        f"enter {cand.close:.2f}"
    )
    ctx.long(
        cand.sym,
        OrderSpec(
            size=size,
            size_mode="equity",
            sl=cand.close - p.trail_atr_mult * cand.atr,
            reason=reason,
        ),
    )
