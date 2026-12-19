"""Archetype: Trend — volume coil in the MA band, box breakout, chandelier trail.

Hypothesis
----------
A name that has already made a completed run and then goes quiet — price pinned
inside the [SMA_fast, SMA_slow] band while VOLUME CONTRACTS against its own
pre-coil baseline — is being accumulated, not abandoned. The break of the coil
box on VOLUME EXPANSION resumes the run. Volume is the signal: the coil is
defined by contraction, the trigger by expansion, and the expansion strength
scales risk.

Rules (long only, one lot per symbol, daily bars)
------------------------------------------------
1. **Setup band.** The trailing ``big_lookback`` range gained at least
   ``_RUN_MIN`` and at most ``_RUN_MAX`` — a completed run, not a parabolic top.
2. **Coil.** For ``min_hover_bars`` consecutive bars each bar's OWN close sits
   at/inside its OWN fast/slow SMA band (widened by ``_BAND_TOL_ATR`` ATRs), the
   coil bar's own body is small against ATR, and the mean volume over the coil
   streak is below the mean volume of the ``vol_period`` bars before it. The
   box high/low over ``comp_window`` is kept and stays fresh for ``decay_bars``.
3. **Breakout.** Close above the box high with SMA_fast > SMA_slow, and the
   break bar's relative volume (against its own prior ``vol_period`` bars)
   above one: expansion is the trigger, not a filter.
4. **VIX (the only leading input).** The latest cursor-visible
   ``ctx.macro.vix`` print sets a trailing percentile rank: an extreme rank
   refuses the entry (fail closed). Absent or stale prints refuse the entry.
   The rank is a gate ONLY — it never sizes, because a rank→size map was flat
   to negative across the expanded sample and fattened the gap-loss tail.
5. **Size.** ``risk_pct`` of live equity scaled by the break relative volume
   (saturated at ``_RV_CAP``), over the chandelier width.
6. **Exit — chandelier trail only.** The running high since the signal bar
   minus ``chandelier_atr`` ATRs. The channel only arms once the peak has
   cleared the entry decision price by ``_PROFIT_ARM_ATR`` ATRs — before that
   the lot rests on its entry-time stop — so a channel anchored to a peak the
   trade never capitalised cannot close it. The level ratchets tighter; a
   completed bar CLOSING through it exits at the next open with its own tagged
   reason. The entry-time level is the one resting stop (``sl``).

Invariants
----------
* No lookahead: every read is ``[-1]`` of a cursor-truncated view; VIX resolves
  the greatest grid row at or before the cursor behind a freshness gate.
* Fail closed: thin history, NaN inputs, a stale or absent VIX, or a
  non-finite ATR refuse the entry instead of trading on an untrustworthy value.
* Per-symbol state lives in ``ctx.shared`` (minted per run, never module
  globals), so split/sweep/optimize windows are isolated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import cast

import numpy as np
import pandas as pd

from src.bt.size.pure import risk_sized_qty
from src.bt.strategies.dsl import StrategyContext, strategy
from src.bt.strategies.series import SeriesView
from src.bt.strategies.ta_context import OhlcvView
from src.bt.strategies.types import StrategyParams

STRATEGY_TYPE = "momentum_compression_breakout_dsl"

_BOX_KEY = "comp_boxes"  # ctx.shared[_BOX_KEY] -> sym -> _Box
_COOLDOWN_KEY = "cooldowns"
_TRAIL_KEY = "mcb_trail"  # sym -> highest high since the entry
_TRAIL_LEVEL_KEY = "mcb_trail_level"  # sym -> the last ratcheted level
_HELD_KEY = "mcb_held"  # sym -> a lot was open on an earlier bar

#: Read-only macro series live in the feed under this prefix (codebase-wide
#: convention): they are data, never trade targets, so the loop skips them.
_GATE_PREFIX = "GATE_"

# -- structural constants: the pattern's definition, NOT tunable knobs --------
#: Trailing-run band of the setup: below it there is no run to continue, above
#: it the move is a parabolic blow-off.
_RUN_MIN = 0.08
_RUN_MAX = 1.00
#: A coil bar's own body is a small fraction of ATR: the price-tightness leg.
_BODY_ATR_MAX = 0.35
#: The hovering band may be overshot by this fraction of an ATR — the coil's
#: own word is "nowhere FAR outside the MAs", not "inside a ~1% band".
_BAND_TOL_ATR = 0.5
#: Coil volume must sit BELOW its own pre-coil baseline (contraction).
_COIL_VOL_MAX = 1.0
#: Break relative volume must sit ABOVE its own baseline (expansion), and the
#: expansion saturates the size amplifier at this multiple.
_BREAK_RV_MIN = 1.0
_RV_CAP = 2.0
#: The break bar must close in the upper half of its OWN range: a bar that
#: closes back where it opened is rejection, not expansion.
_BREAK_CLOSE_POS_MIN = 0.5
#: VIX rank window (grid rows), print-freshness tolerance in calendar days, and
#: the stress-extreme rank above which no entry is admitted.
_VIX_WIN = 250
_VIX_FRESH_DAYS = 5
_VIX_GATE_PCT = 0.90
#: Exit-reason tag prefix on the chandelier trail.
_TRAIL_TAG = "trail"
#: Profit, in ATRs beyond the entry decision price, the peak must reach before
#: the trail is allowed to ratchet above the entry-time resting stop.
_PROFIT_ARM_ATR = 1.0
_SEED_KEY = "mcb_seed"  # sym -> _TrailSeed, one per open lot


@dataclass(frozen=True)
class Params(StrategyParams):
    """Tunables. Every other threshold is a structural constant above."""

    # -- setup + coil ------------------------------------------------------
    big_lookback: int = 63  # trading bars the completed run is measured over
    ma_fast: int = 10
    ma_slow: int = 20
    comp_window: int = 15  # bars the coil box (and its volume) is measured over
    vol_period: int = 20  # bars of the relative-volume baseline
    min_hover_bars: int = 4  # consecutive band-hovering bars that make a coil
    decay_bars: int = 10  # a detected box stays live for this many bars
    # -- risk --------------------------------------------------------------
    atr_period: int = 14
    chandelier_atr: float = 3.0  # trail width AND the entry stop distance
    risk_pct: float = 0.01  # risk of current equity at the neutral score
    cooldown_bars: int = 5  # bars to wait after an exit before a re-entry


@dataclass(frozen=True)
class _Box:
    """A detected coil box retained for the breakout trigger.

    ``setup_ok`` latches the setup band the first time it is confirmed during
    the coil, so a later range collapse inside the window cannot invalidate an
    already-valid setup. ``bar_counts`` ages the box: it is reset whenever the
    coil re-validates and is the freshness signal for the breakout trigger.
    """

    high: float
    low: float
    bar_counts: int = 0
    setup_ok: bool = False


@dataclass(frozen=True)
class _TrailSeed:
    """Per-lot trail reference: the resting stop and the ratchet arming price.

    ``initial_level`` is the entry-time stop (the lot's ``sl``) and
    ``arm_price`` is the price at which the peak counts as a real advance, so a
    channel anchored to a peak the trade never capitalised cannot close it.
    """

    initial_level: float
    arm_price: float


# ---------------------------------------------------------------------------
# pure helpers
# ---------------------------------------------------------------------------


def _band_mask(
    closes: np.ndarray,
    sma_fast: np.ndarray,
    sma_slow: np.ndarray,
    atr: np.ndarray,
) -> np.ndarray:
    """Elementwise band test over aligned bar windows: does the bar hover?

    The band is the min/max of the two SMAs (a golden cross means both sit
    below price; the point is *price nowhere far outside them*), widened by
    ``_BAND_TOL_ATR`` ATRs so a coil hugging the MAs counts. A bar with any
    non-finite input is NOT hovering — a NaN comparison is likewise False, so
    both routes agree on the untrustworthy-bar case.
    """
    finite = (
        np.isfinite(closes)
        & np.isfinite(sma_fast)
        & np.isfinite(sma_slow)
        & np.isfinite(atr)
    )
    # ``errstate``: an inf in any input makes the widening below inf-inf, which
    # numpy would warn about on a row the ``finite`` mask already rejects.
    with np.errstate(invalid="ignore"):
        tol = _BAND_TOL_ATR * atr
        low = np.minimum(sma_fast, sma_slow) - tol
        high = np.maximum(sma_fast, sma_slow) + tol
    return finite & (low <= closes) & (closes <= high)


def _hovering_streak(
    closes: SeriesView,
    sma_fast: SeriesView,
    sma_slow: SeriesView,
    atr_series: SeriesView,
    p: Params,
) -> int:
    """Trailing bars whose OWN close sat inside its OWN fast/slow band.

    The scan is bounded by ``comp_window`` — the box window IS the coil, so a
    longer streak tells us nothing the box does not already cover. The run is
    trailing by construction: one vector band test over the window, then the
    length of its trailing True run, which is exactly where the old backwards
    scan stopped at the first non-hovering bar.
    """
    if len(closes) < p.ma_slow + p.min_hover_bars:
        return 0
    mask = _band_mask(
        closes.tail(p.comp_window),
        sma_fast.tail(p.comp_window),
        sma_slow.tail(p.comp_window),
        atr_series.tail(p.comp_window),
    )
    back = mask[::-1]  # newest bar first, same direction as the old scan
    if bool(back.all()):  # no break in the window: the streak fills it
        return int(back.size)
    return int(np.argmax(~back))


def _coil_vol_ratio(o: OhlcvView, p: Params) -> float:
    """Mean volume over the coil streak, over the mean of the bars before it.

    Below one is volume CONTRACTION: the coil itself trades quieter than the
    bars that preceded it. The coil leg is the hover streak's own length, so
    the volume read is the same length as the coil that produced it. NaN when
    either window is short or the baseline is unusable.
    """
    vol = o.volume
    leg = max(1, p.min_hover_bars)
    need = leg + p.vol_period
    if len(vol) < need:
        return float("nan")
    window = vol.tail(need)
    coil = float(np.mean(window[-leg:]))
    base = float(np.mean(window[:-leg]))
    if not (math.isfinite(coil) and math.isfinite(base)) or base <= 0.0:
        return float("nan")
    return coil / base


def _break_rv(o: OhlcvView, p: Params) -> float:
    """Break-bar relative volume: ``volume[-1]`` over its own prior baseline.

    The baseline walks the ``vol_period`` bars STRICTLY before the break bar:
    the break bar's volume is the numerator only and never dilutes itself.
    """
    vol = o.volume
    if len(vol) < p.vol_period + 1:
        return float("nan")
    base = float(np.mean(vol.tail(p.vol_period + 1)[:-1]))
    if not math.isfinite(base) or base <= 0.0:
        return float("nan")
    return vol.last() / base


def _run_band_ok(closes: SeriesView, p: Params) -> bool:
    """The trailing ``big_lookback`` range sits inside the setup band.

    Measured peak-over-trough so a pullback inside the window cannot falsify a
    completed run; a parabolic top above the band is excluded.
    """
    if len(closes) < p.big_lookback:
        return False
    arr = closes.tail(p.big_lookback)
    low = float(np.min(arr))
    if low <= 0.0:
        return False
    gain = float(np.max(arr)) / low - 1.0
    return _RUN_MIN <= gain <= _RUN_MAX


def _coil_conditions(ctx: StrategyContext, sym: str, o: OhlcvView, p: Params) -> bool:
    """Coil: band-hover streak, small body, and volume contracted vs baseline."""
    atr_series = ctx.ta.atr(sym, p.atr_period)
    streak = _hovering_streak(
        o.close, ctx.ta.sma(sym, p.ma_fast), ctx.ta.sma(sym, p.ma_slow), atr_series, p
    )
    if streak < p.min_hover_bars:
        return False
    atr_val = atr_series.last()
    if not (math.isfinite(atr_val) and atr_val > 0.0):
        return False
    body = abs(o.close.last() - o.open.last())
    if body > _BODY_ATR_MAX * atr_val:
        return False
    ratio = _coil_vol_ratio(o, p)
    return math.isfinite(ratio) and ratio <= _COIL_VOL_MAX


def _update_box(
    ctx: StrategyContext,
    sym: str,
    o: OhlcvView,
    p: Params,
    box: _Box | None,
) -> _Box | None:
    """The coil box for this bar, or ``None`` when the coil is gone.

    A compressing bar (re)computes the box over ``comp_window`` and latches the
    setup band the first time it holds; a non-compressing bar still closed
    inside the box keeps it armed; a close outside the box disarms it.
    """
    if _coil_conditions(ctx, sym, o, p):
        low = float(np.min(o.low.tail(p.comp_window)))
        high = float(np.max(o.high.tail(p.comp_window)))
        if not (math.isfinite(low) and math.isfinite(high)) or high <= low:
            return None
        setup_ok = _run_band_ok(o.close, p) or (box is not None and box.setup_ok)
        return _Box(high=high, low=low, bar_counts=0, setup_ok=setup_ok)
    if box is not None and box.low <= o.close.last() <= box.high:
        return box
    return None


def _armed_box(
    ctx: StrategyContext,
    sym: str,
    o: OhlcvView,
    p: Params,
    boxes: dict[str, _Box],
) -> _Box | None:
    """Refresh or age this symbol's box; return it only while it is live.

    ``_Box`` is frozen, so ageing replaces the stored value: the dict must be
    written back or the box would never age at all.
    """
    box = boxes.get(sym)
    fresh = _update_box(ctx, sym, o, p, box)
    if fresh is not None:
        boxes[sym] = fresh
        return fresh if fresh.setup_ok else None
    if box is None:
        return None
    aged = replace(box, bar_counts=box.bar_counts + 1)
    boxes[sym] = aged
    return aged if (aged.setup_ok and aged.bar_counts <= p.decay_bars) else None


# ---------------------------------------------------------------------------
# VIX — the leading risk input
# ---------------------------------------------------------------------------


def _vix_read(ctx: StrategyContext) -> tuple[float, float] | None:
    """``(latest print, trailing percentile rank)``; ``None`` fails closed.

    The macro grid is forward-filled, so ``date`` may be a weekend carrying the
    prior session's print; the freshness gate in calendar days is what catches
    a series that simply ends before the cursor.
    """
    vix = ctx.macro.vix
    if len(vix) < _VIX_WIN + 1:
        return None
    stamp = pd.Timestamp(ctx.candle.timestamp)
    if pd.isna(stamp):
        return None
    bar_day = cast("pd.Timestamp", stamp).normalize()
    age_days = (bar_day - vix.date.normalize()).days
    if age_days < 0 or age_days > _VIX_FRESH_DAYS:
        return None
    level = float(vix.last())
    pct = float(vix.rank(_VIX_WIN))
    if not (math.isfinite(level) and math.isfinite(pct)):
        return None
    return level, pct


# ---------------------------------------------------------------------------
# exit — ratcheting chandelier trail
# ---------------------------------------------------------------------------


def _clear_trail(
    trail: dict[str, float],
    levels: dict[str, float],
    seeds: dict[str, _TrailSeed],
    sym: str,
) -> None:
    """Drop every piece of per-symbol trail state (the lot is gone).

    The stores describe ONE position and must die together: a surviving extreme
    would restart the channel, a surviving level would ratchet the next
    position against a level it never reached, and a surviving seed would arm
    the next lot against a peak it never made.
    """
    trail.pop(sym, None)
    levels.pop(sym, None)
    seeds.pop(sym, None)


def _trail_chandelier(
    ctx: StrategyContext,
    p: Params,
    sym: str,
    bars: OhlcvView,
    trail: dict[str, float],
    levels: dict[str, float],
    seeds: dict[str, _TrailSeed],
) -> bool:
    """Extend the ratcheting channel and exit on a close through it.

    Bar t widens the channel with bar t's OWN high and tests bar t's OWN close,
    so no read goes past ``[-1]``. A completed bar CLOSING through the channel
    is the exit: tagged here and filled at the engine's next open. The level is
    monotone (``max`` with the prior one), so an expanding ATR can never loosen
    a channel the position has already paid for. Returns True when it closed.
    """
    if ctx.quantity(sym) == 0.0:
        _clear_trail(trail, levels, seeds, sym)
        return False
    atr = float(ctx.ta.atr(sym, p.atr_period)[-1])
    prev = trail.get(sym)
    high = float(bars.high[-1])
    extreme = high if prev is None else max(prev, high)
    trail[sym] = extreme
    if not (math.isfinite(extreme) and math.isfinite(atr) and atr > 0.0):
        return False
    level = extreme - p.chandelier_atr * atr
    seed = seeds.get(sym)
    if seed is not None and extreme < seed.arm_price:
        # The peak has not cleared the arming price: hold the entry-time stop,
        # never a channel anchored to a peak the trade never capitalised.
        level = seed.initial_level
    prior = levels.get(sym)
    if prior is not None:
        level = max(prior, level)
    levels[sym] = level
    close = float(bars.close[-1])
    if math.isfinite(close) and close <= level:
        _clear_trail(trail, levels, seeds, sym)
        ctx.close(
            sym,
            reason=f"[{_TRAIL_TAG}] close {close:.2f} through trail {level:.2f}",
        )
        return True
    return False


# ---------------------------------------------------------------------------
# entry
# ---------------------------------------------------------------------------


def _close_position(o: OhlcvView) -> float:
    """Where the break bar's close sits inside its own high/low range (0..1).

    A degenerate range (high == low) or any non-finite price returns NaN, which
    every comparison downstream reads as a refusal.
    """
    high = float(o.high.last())
    low = float(o.low.last())
    close = float(o.close.last())
    if not (math.isfinite(high) and math.isfinite(low) and math.isfinite(close)):
        return float("nan")
    span = high - low
    if span <= 0.0:
        return float("nan")
    return (close - low) / span


def _breakout_admitted(
    ctx: StrategyContext,
    p: Params,
    sym: str,
    o: OhlcvView,
    box: _Box,
    vix: tuple[float, float] | None,
) -> tuple[float, float] | None:
    """``(relative volume, VIX rank)`` when the break is admitted, else ``None``.

    The trend must be intact, the close must clear the box high, the break must
    come on volume expansion, and the VIX rank must be readable and inside the
    gate. Every one of those fails closed.
    """
    close = float(o.close.last())
    sma_f = float(ctx.ta.sma(sym, p.ma_fast).last())
    sma_s = float(ctx.ta.sma(sym, p.ma_slow).last())
    if not (math.isfinite(sma_f) and math.isfinite(sma_s) and sma_f > sma_s):
        return None
    if not close > box.high:
        return None
    rv = _break_rv(o, p)
    if not (math.isfinite(rv) and rv > _BREAK_RV_MIN):
        return None
    if _close_position(o) < _BREAK_CLOSE_POS_MIN:
        return None
    if vix is None:
        return None
    _, pct = vix
    if pct >= _VIX_GATE_PCT:
        return None
    return rv, pct


def _entry_size(
    ctx: StrategyContext,
    p: Params,
    close: float,
    stop_dist: float,
    rv: float,
) -> tuple[float, float]:
    """``(order size, score)``: ``risk_pct`` of live equity times the RV scale.

    The score is the break relative volume saturated at ``_RV_CAP`` — the one
    amplifier, so no name can spend more than that multiple of the neutral risk
    budget — and the 0..1 equity fraction returned is the same one
    ``ctx.long(size_mode="equity")`` re-multiplies back to a share count. A zero
    score or a zero equity returns no order.
    """
    score = min(rv, _RV_CAP)
    equity = ctx.current_equity()
    if score <= 0.0 or equity <= 0.0:
        return 0.0, score
    qty = risk_sized_qty(
        equity=equity, price=close, stop_dist=stop_dist, risk_pct=p.risk_pct * score
    )
    if qty <= 0:
        return 0.0, score
    return min(qty * close / equity, 1.0), score


def _try_entry(
    ctx: StrategyContext,
    p: Params,
    sym: str,
    o: OhlcvView,
    boxes: dict[str, _Box],
    vix: tuple[float, float] | None,
    trail: dict[str, float],
    seeds: dict[str, _TrailSeed],
) -> None:
    """Emit this bar's breakout entry when the box and every gate admit it."""
    box = _armed_box(ctx, sym, o, p, boxes)
    if box is None:
        return
    admitted = _breakout_admitted(ctx, p, sym, o, box, vix)
    if admitted is None:
        return
    rv, pct = admitted
    close = float(o.close.last())
    atr = float(ctx.ta.atr(sym, p.atr_period)[-1])
    if not (math.isfinite(atr) and atr > 0.0):
        return
    high = float(o.high.last())
    stop_dist = p.chandelier_atr * atr
    entry_level = high - stop_dist  # the chandelier's own entry-time level
    if not (math.isfinite(entry_level) and entry_level < close):
        return
    size, score = _entry_size(ctx, p, close, stop_dist, rv)
    if size <= 0.0:
        return
    ctx.long(
        sym,
        size=size,
        size_mode="equity",
        sl=entry_level,
        reason=(
            f"[breakout] close {close:.2f} > box {box.high:.2f}, "
            f"rv {rv:.2f}, vix rank {pct:.2f}, score {score:.2f}"
        ),
    )
    boxes.pop(sym, None)  # consume the box: one entry per coil
    trail[sym] = high  # seed the channel from the signal bar's own high
    seeds[sym] = _TrailSeed(
        initial_level=entry_level, arm_price=close + _PROFIT_ARM_ATR * atr
    )


# ---------------------------------------------------------------------------
# strategy
# ---------------------------------------------------------------------------


@strategy(stateful=True)
def on_candle(ctx: StrategyContext) -> None:
    """Advance every symbol one bar: trail the open lot, else look to enter."""
    if ctx.phase == "warmup":
        return
    p: Params = ctx.params
    shared = ctx.shared
    boxes: dict[str, _Box] = shared.setdefault(_BOX_KEY, {})
    cooldowns: dict[str, int] = shared.setdefault(_COOLDOWN_KEY, {})
    trail: dict[str, float] = shared.setdefault(_TRAIL_KEY, {})
    levels: dict[str, float] = shared.setdefault(_TRAIL_LEVEL_KEY, {})
    seeds: dict[str, _TrailSeed] = shared.setdefault(_SEED_KEY, {})
    held: dict[str, bool] = shared.setdefault(_HELD_KEY, {})
    # One VIX read per bar: the gate and the size map are market-wide state.
    vix = _vix_read(ctx)
    for sym in ctx.symbols:
        if sym.startswith(_GATE_PREFIX):
            continue
        # One OHLCV view per symbol-bar: it is a plain per-symbol array lookup,
        # and every helper below would otherwise redo it.
        o = ctx.ohlcv(sym)
        if ctx.position_ids(sym):
            held[sym] = True
            if _trail_chandelier(ctx, p, sym, o, trail, levels, seeds):
                cooldowns[sym] = p.cooldown_bars
            continue
        if held.pop(sym, False):
            # The lot died without our close (the resting stop, or the run's
            # final bar): age the cooldown and drop its trail state.
            cooldowns[sym] = p.cooldown_bars
            _clear_trail(trail, levels, seeds, sym)
        cd = cooldowns.get(sym, 0)
        if cd > 0:
            cooldowns[sym] = cd - 1
            continue
        _try_entry(ctx, p, sym, o, boxes, vix, trail, seeds)
