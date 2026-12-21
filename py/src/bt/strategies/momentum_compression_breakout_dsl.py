"""Archetype: Trend — VWATR squeeze-then-expansion breakout, chandelier trail.

Hypothesis
----------
Volatility is the signal, and ONE volatility unit (VWATR) measures it
everywhere. A name whose VWATR was compressed against its own baseline, then
EXPANDS while price clears the prior range high, is leaving a coil. A
cross-sectional leg-up gate keeps the book long only while market breadth
agrees, and the VIX rank is the one leading input that can refuse an entry.

Rules (long only, one lot per symbol, daily bars)
------------------------------------------------
1. **VIX (the only leading input).** The latest cursor-visible
   ``ctx.macro.vix`` print sets a trailing percentile rank; an extreme rank
   refuses the entry (fail closed). Absent or stale prints refuse. Gate ONLY --
   it never sizes.
2. **Leg-up breadth gate.** The share of the readable universe above its own
   trailing SMA must clear the breadth floor.
3. **Trigger.** Close above the prior ``_BREAKOUT_LOOK`` highs with VWATR
   rising over ``_SLOPE_BARS``, only when VWATR was squeezed against its own
   baseline just before the expansion.
4. **Ranking.** Trailing turnover percentile ranks the universe every
   ``select_bars``; only the top ``select_top_n`` may OPEN. Held names are
   never force-closed (the trail owns them); thin or non-finite reads fail
   closed. ``select_top_n`` 0 turns the layer off.
5. **Size.** ``risk_pct`` of live equity over the chandelier width, times the
   score->size amplifier: trend-percentile re-lever (leg-up gated) and the
   conserved fundamentals re-rank. Continuous; equity fraction capped at 1.0.
6. **Exit — chandelier trail only.** Running high since the signal bar minus
   ``vwatr_mult`` VWATRs; the channel arms once the peak clears the entry
   decision price by ``_PROFIT_ARM_VWATR`` VWATRs and rests on the entry-time
   stop before that. The level ratchets tighter; a completed bar CLOSING
   through it exits at the next open with its own tag.

Invariants
----------
* ONE volatility unit: ``ctx.ta.vwatr`` / ``vwatr_baseline`` (a PLAIN
  rolling-mean ATR) drive trigger, squeeze, stop and trail. ``ctx.ta.atr``
  (Wilder) is never read -- mixing the two rescales every stop distance.
* No lookahead: every read is ``[-1]`` of a cursor-truncated view (``tail``
  only); VIX resolves the greatest grid row at or before the cursor behind a
  freshness gate.
* Fail closed: thin history, NaN inputs, a stale or absent VIX, or a
  non-finite VWATR refuse the entry instead of trading on a bad value.
* State lives in ``ctx.shared`` (minted per run, never module globals).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd

from src.bt.size.pure import RiskSizingRequest, risk_sized_qty
from src.bt.strategies._fund_amp import FundKind, FundTilt, fund_score, pct_rank
from src.bt.strategies.dsl import StrategyContext, strategy
from src.bt.strategies.series import SeriesView
from src.bt.strategies.types import CloseSpec, OrderSpec, RollingSpan, StrategyParams

STRATEGY_TYPE = "momentum_compression_breakout_dsl"

_TRAIL_KEY = "mcb_trail"  # sym -> highest high since the entry
_TRAIL_LEVEL_KEY = "mcb_trail_level"  # sym -> the last ratcheted level
_HELD_KEY = "mcb_held"  # sym -> a lot was open on an earlier bar
_SELECT_KEY = "mcb_selection"  # cache: bars counter + top-N picks
_TREND_CACHE_KEY = "mcb_trend"  # cache: trend slope pcts + leg-up gate
_SEED_KEY = "mcb_seed"  # sym -> _TrailSeed, one per open lot
_COOLDOWN_KEY = "mcb_cooldowns"  # sym -> bars left before a re-entry

#: Read-only macro series live in the feed under this prefix (codebase-wide
#: convention): they are data, never trade targets, so the loop skips them.
_GATE_PREFIX = "GATE_"

# -- structural constants: the pattern's definition, NOT tunable knobs --------
#: VWATR read: plain rolling-mean ATR over ``_VWATR_PERIOD``, its baseline over
#: ``_VWATR_BASE_WIN`` bars, the expansion measured over ``_SLOPE_BARS``.
_VWATR_PERIOD = 14
_VWATR_BASE_WIN = 60
_SLOPE_BARS = 2
#: The close must clear the prior ``_BREAKOUT_LOOK`` highs.
_BREAKOUT_LOOK = 20
#: Squeeze precondition: over the ``_SQUEEZE_LOOK`` bars ending ``_SLOPE_BARS``
#: bars before the current bar, the minimum VWATR must sit at or below
#: ``_SQUEEZE_RATIO`` x the symbol's own baseline.
_SQUEEZE_LOOK = 10
_SQUEEZE_RATIO = 1.00
#: VIX rank window (grid rows), print-freshness tolerance in calendar days, and
#: the stress-extreme rank above which no entry is admitted.
_VIX_WIN = 250
_VIX_FRESH_DAYS = 5
_VIX_GATE_PCT = 0.90
#: Trend cross-section: SMA of length ``_TREND_LOOK`` vs the same SMA one
#: horizon earlier, cross-sectionally ranked; breadth share above their own
#: SMA >= ``_TREND_GATE_LO`` is the leg-up gate.
_TREND_LOOK = 50
_TREND_GATE_LO = 0.5
#: Ranking lookback in daily bars: the window the turnover rank is read over.
_RANK_LOOK = 60
#: Bars to wait after an exit before a re-entry on the same symbol.
_COOLDOWN_BARS = 5
#: Exit-reason tag prefix on the chandelier trail.
_TRAIL_TAG = "trail"
#: Profit, in VWATRs beyond the entry decision price, the peak must reach
#: before the trail may ratchet above the entry-time resting stop.
_PROFIT_ARM_VWATR = 1.0
#: The one fundamentals tilt the score->size map reads (kind is structural).
_FUND_KIND: FundKind = "fcfmarg_roc"


@dataclass(frozen=True)
class Params(StrategyParams):
    """Tunables: the sizing, selection and trail knobs. Every pattern threshold
    is a structural constant above."""

    risk_pct: float = 0.001  # risk of current equity at the neutral score
    risk_amp: float = 3.5  # >0 = trend-percentile re-lever, leg-up gated
    risk_fund_str: float = 1.0  # strength of the fundamentals re-rank; 0 = off
    select_top_n: int = 29  # 0 = off; >0 top-N by turnover may OPEN
    select_bars: int = 189  # re-selection period in daily signal-feed bars
    vwatr_mult: float = 2.5  # trail width AND the entry stop distance


@dataclass(frozen=True)
class _TrailSeed:
    """Per-lot trail reference: the resting stop and the ratchet arming price.

    ``initial_level`` is the entry-time stop (the lot's ``sl``) and
    ``arm_price`` is the price at which the peak counts as a real advance, so a
    channel anchored to a peak the trade never capitalised cannot close it.
    """

    initial_level: float
    arm_price: float


@dataclass(frozen=True)
class _TrailStores:
    """The three per-symbol trail maps, always shared as one bundle."""

    trail: dict[str, float]
    levels: dict[str, float]
    seeds: dict[str, _TrailSeed]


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


def _clear_trail(stores: _TrailStores, sym: str) -> None:
    """Drop every piece of per-symbol trail state (the lot is gone).

    The stores describe ONE position and must die together: a surviving extreme
    would restart the channel, a surviving level would ratchet the next
    position against a level it never reached, and a surviving seed would arm
    the next lot against a peak it never made.
    """
    stores.trail.pop(sym, None)
    stores.levels.pop(sym, None)
    stores.seeds.pop(sym, None)


def _trail_chandelier(ctx: StrategyContext, sym: str, stores: _TrailStores) -> bool:
    """Extend the ratcheting channel and exit on a close through it.

    Bar t widens the channel with bar t's OWN high and tests bar t's OWN close,
    so no read goes past ``[-1]``. A completed bar CLOSING through the channel
    is the exit: tagged here and filled at the engine's next open. The level is
    monotone (``max`` with the prior one), so an expanding VWATR can never
    loosen a channel the position has already paid for. Returns True if closed.
    """
    params: Params = ctx.params
    bars = ctx.ohlcv(sym)
    if ctx.quantity(sym) == 0.0:
        _clear_trail(stores, sym)
        return False
    vol = float(ctx.ta.vwatr(sym, _VWATR_PERIOD)[-1])
    prev = stores.trail.get(sym)
    high = float(bars.high[-1])
    extreme = high if prev is None else max(prev, high)
    stores.trail[sym] = extreme
    if not (math.isfinite(extreme) and math.isfinite(vol) and vol > 0.0):
        return False
    level = extreme - params.vwatr_mult * vol
    seed = stores.seeds.get(sym)
    if seed is not None and extreme < seed.arm_price:
        # The peak has not cleared the arming price: hold the entry-time stop,
        # never a channel anchored to a peak the trade never capitalised.
        level = seed.initial_level
    prior = stores.levels.get(sym)
    if prior is not None:
        level = max(prior, level)
    stores.levels[sym] = level
    close = float(bars.close[-1])
    if math.isfinite(close) and close <= level:
        _clear_trail(stores, sym)
        ctx.close(
            sym,
            CloseSpec(
                reason=f"[{_TRAIL_TAG}] close {close:.2f} through trail {level:.2f}"
            ),
        )
        return True
    return False


# ---------------------------------------------------------------------------
# cross-sectional reads
# ---------------------------------------------------------------------------


def _rank_reads(ctx: StrategyContext, sym: str) -> float | None:
    """Trailing turnover for one symbol, or ``None`` (fail closed).

    Only ``tail`` of the cursor-truncated view is read: turnover is mean dollar
    volume over the lookback. A thin, non-finite or non-positive read refuses
    the name, so an unrankable symbol is never picked.
    """
    o = ctx.ohlcv(sym)
    close = o.close.tail(_RANK_LOOK)
    volume = o.volume.tail(_RANK_LOOK)
    if close.size < _RANK_LOOK or volume.size < _RANK_LOOK:
        return None
    if not (np.all(np.isfinite(close)) and np.all(np.isfinite(volume))):
        return None
    if close[-1] <= 0.0:
        return None
    turnover = float(np.mean(close * volume))
    if not (math.isfinite(turnover) and turnover > 0.0):
        return None
    return turnover


def _rank_picks(ctx: StrategyContext, p: Params) -> frozenset[str]:
    """The top-``select_top_n`` turnover-ranked names eligible for a NEW entry.

    A universe no larger than the cap selects every rankable name; an empty
    cross-section yields an empty pool, so no entry is admitted.
    """
    dv: dict[str, float] = {}
    for sym in ctx.symbols:
        if sym.startswith(_GATE_PREFIX):
            continue
        value = _rank_reads(ctx, sym)
        if value is not None:
            dv[sym] = value
    if not dv:
        return frozenset()
    if len(dv) <= p.select_top_n:
        return frozenset(dv)
    ranked = sorted(dv, key=lambda s: (-pct_rank(dv, s), s))
    return frozenset(ranked[: p.select_top_n])


def _selection(ctx: StrategyContext, p: Params) -> frozenset[str]:
    """Cached top-N pool, recomputed every ``select_bars`` reference bars.

    ``select_top_n == 0`` is OFF. The one cache lives in ``ctx.shared`` under
    ``mcb_selection`` beside the reference symbol's bar count, so the epoch is
    exact in the signal interval's bars and per run.
    """
    if p.select_top_n <= 0:
        return frozenset()
    holder: dict[str, object] = ctx.shared.setdefault(_SELECT_KEY, {})
    ref = next((s for s in ctx.symbols if not s.startswith(_GATE_PREFIX)), None)
    frame = ctx.ohlcv(ref) if ref is not None else None
    bars = 0 if frame is None else len(frame.close)
    last_bars = holder.get("bars")
    cached = holder.get("picks")
    if (
        isinstance(last_bars, int)
        and bars - last_bars < p.select_bars
        and isinstance(cached, frozenset)
    ):
        return cast("frozenset[str]", cached)
    picks = _rank_picks(ctx, p)
    holder["bars"] = bars
    holder["picks"] = picks
    return picks


def _trend_cross_section(ctx: StrategyContext) -> tuple[dict[str, float], bool]:
    """Per-bar map of trend-slope percentile plus the leg-up gate, cached.

    Slope is the ``_TREND_LOOK``-bar SMA against the SMA one horizon earlier as
    a fraction of price; ``pct`` is its cross-sectional rank (0..1). Breadth is
    the share of the readable universe above its own SMA. Tail views only.
    """
    cache: dict[object, tuple[dict[str, float], bool]] = ctx.shared.setdefault(
        _TREND_CACHE_KEY, {}
    )
    ts = ctx.candle.timestamp
    if ts in cache:
        return cache[ts]
    slopes: dict[str, float] = {}
    above: dict[str, bool] = {}
    for sym in ctx.symbols:
        if sym.startswith(_GATE_PREFIX):
            continue
        o = ctx.ohlcv(sym)
        if o is None:
            continue
        arr = o.close.tail(2 * _TREND_LOOK)
        if arr.size < 2 * _TREND_LOOK:
            continue
        now = float(np.mean(arr[-_TREND_LOOK:]))
        prev = float(np.mean(arr[:-_TREND_LOOK]))
        if not (np.isfinite(now) and np.isfinite(prev)) or prev <= 0.0:
            continue
        slopes[sym] = (now - prev) / prev
        above[sym] = float(arr[-1]) > now
    pcts: dict[str, float] = {}
    for sym, v in slopes.items():
        below = sum(1 for u in slopes.values() if u < v)
        ties = sum(1 for u in slopes.values() if u == v) - 1
        pcts[sym] = (
            (below + 0.5 * ties) / max(1, len(slopes) - 1) if len(slopes) > 1 else 0.5
        )
    leg_up = (
        (sum(1 for v in above.values() if v) / len(above)) >= _TREND_GATE_LO
        if above
        else False
    )
    out = (pcts, leg_up)
    if len(cache) > 8:  # keep the per-run cache bounded
        cache.clear()
    cache[ts] = out
    return out


def _amp_score(ctx: StrategyContext, p: Params, sym: str) -> float:
    """Size multiplier from the score->size legs; neutral 1.0 when off.

    1. ``risk_amp``: ``1 + amp*(2*trend_pct - 1)``, gated to the leg up; off or
       gate shut -> flat.
    2. ``risk_fund_str``: conserved fundamentals re-rank via ``fund_score``;
       ``0`` is a no-op and never touches the DB.
    """
    score = 1.0
    if p.risk_amp != 0:
        pcts, leg_up = _trend_cross_section(ctx)
        if leg_up and sym in pcts:
            score *= 1.0 + p.risk_amp * (2.0 * pcts[sym] - 1.0)
    if p.risk_fund_str != 0.0:
        score *= fund_score(ctx, sym, FundTilt(_FUND_KIND, p.risk_fund_str))
    return score


# ---------------------------------------------------------------------------
# entry
# ---------------------------------------------------------------------------


def _entry_size(
    ctx: StrategyContext,
    sym: str,
    stop_dist: float,
) -> tuple[float, float]:
    """``(order size, score)``: ``risk_pct`` of live equity times the amp legs.

    The 0..1 equity fraction returned is the same one ``ctx.long(size_mode=
    "equity")`` re-multiplies back to a share count. A non-positive score or a
    zero equity returns no order.
    """
    params: Params = ctx.params
    score = _amp_score(ctx, params, sym)
    equity = ctx.current_equity()
    close = float(ctx.ohlcv(sym).close.last())
    if score <= 0.0 or equity <= 0.0:
        return 0.0, score
    qty = risk_sized_qty(
        RiskSizingRequest(
            equity=equity,
            price=close,
            stop_dist=stop_dist,
            risk_pct=params.risk_pct * score,
        )
    )
    if qty <= 0:
        return 0.0, score
    return min(qty * close / equity, 1.0), score


def _squeezed(vwatr: SeriesView, base_now: float) -> bool:
    """True when VWATR was compressed in the bars before the expansion.

    The window is the ``_SQUEEZE_LOOK`` bars ending ``_SLOPE_BARS`` bars before
    the current bar, so the expansion itself is excluded. False when the window
    is short or non-finite -- a missing compression read is not a coil.
    """
    need = _SQUEEZE_LOOK + _SLOPE_BARS
    if len(vwatr) < need:
        return False
    coil = vwatr.tail(need)[:_SQUEEZE_LOOK]
    if coil.size != _SQUEEZE_LOOK or not np.all(np.isfinite(coil)):
        return False
    return float(np.min(coil)) <= _SQUEEZE_RATIO * base_now


def _admitted(
    ctx: StrategyContext,
    sym: str,
    vix: tuple[float, float] | None,
) -> tuple[float, float] | None:
    """``(prior high, VIX rank)`` when the entry fires, else ``None``.

    Rising VWATR over ``_SLOPE_BARS`` and a close above the prior
    ``_BREAKOUT_LOOK`` highs, gated by the squeeze precondition, the leg-up
    breadth gate and the VIX rank. Every read fails closed.
    """
    if vix is None:
        return None
    _, pct = vix
    if pct >= _VIX_GATE_PCT:
        return None
    _, leg_up = _trend_cross_section(ctx)
    if not leg_up:
        return None
    o = ctx.ohlcv(sym)
    close = o.close
    if len(close) < _BREAKOUT_LOOK + 1:
        return None
    prior = close.tail(_BREAKOUT_LOOK + 1)[:-1]
    if prior.size != _BREAKOUT_LOOK or not np.all(np.isfinite(prior)):
        return None
    prior_high = float(np.max(prior))
    px = float(close.last())
    if not (math.isfinite(px) and px > prior_high):
        return None
    vwatr = ctx.ta.vwatr(sym, _VWATR_PERIOD)
    if len(vwatr) <= _SLOPE_BARS:
        return None
    v_now = float(vwatr[-1])
    v_prev = float(vwatr[-1 - _SLOPE_BARS])
    if not (math.isfinite(v_now) and math.isfinite(v_prev)) or not (v_now > v_prev):
        return None
    base_now = float(
        ctx.ta.vwatr_baseline(sym, RollingSpan(_VWATR_PERIOD, _VWATR_BASE_WIN)).last()
    )
    if not (math.isfinite(base_now) and base_now > 0.0):
        return None
    if not _squeezed(vwatr, base_now):
        return None
    return prior_high, pct


def _entry(
    ctx: StrategyContext,
    sym: str,
    vix: tuple[float, float] | None,
) -> None:
    """Emit this bar's entry with the score->size map and seed the trail."""
    params: Params = ctx.params
    o = ctx.ohlcv(sym)
    admitted = _admitted(ctx, sym, vix)
    if admitted is None:
        return
    prior_high, pct = admitted
    close = float(o.close.last())
    vol = float(ctx.ta.vwatr(sym, _VWATR_PERIOD)[-1])
    if not (math.isfinite(vol) and vol > 0.0):
        return
    high = float(o.high.last())
    stop_dist = params.vwatr_mult * vol
    entry_level = high - stop_dist  # the chandelier's own entry-time level
    if not (math.isfinite(entry_level) and entry_level < close):
        return
    size, score = _entry_size(ctx, sym, stop_dist)
    if size <= 0.0:
        return
    stores = _TrailStores(
        ctx.shared[_TRAIL_KEY],
        ctx.shared[_TRAIL_LEVEL_KEY],
        ctx.shared[_SEED_KEY],
    )
    ctx.long(
        sym,
        OrderSpec(
            size=size,
            size_mode="equity",
            sl=entry_level,
            reason=(
                f"[vwatr] close {close:.2f} > {prior_high:.2f}, "
                f"vix rank {pct:.2f}, score {score:.2f}"
            ),
        ),
    )
    stores.trail[sym] = high  # seed the channel from the signal bar's own high
    stores.seeds[sym] = _TrailSeed(
        initial_level=entry_level, arm_price=close + _PROFIT_ARM_VWATR * vol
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
    cooldowns: dict[str, int] = shared.setdefault(_COOLDOWN_KEY, {})
    stores = _TrailStores(
        shared.setdefault(_TRAIL_KEY, {}),
        shared.setdefault(_TRAIL_LEVEL_KEY, {}),
        shared.setdefault(_SEED_KEY, {}),
    )
    held: dict[str, bool] = shared.setdefault(_HELD_KEY, {})
    # One VIX read per bar: the gate is market-wide state.
    vix = _vix_read(ctx)
    picks = _selection(ctx, p)
    for sym in ctx.symbols:
        if sym.startswith(_GATE_PREFIX):
            continue
        if ctx.position_ids(sym):
            held[sym] = True
            if _trail_chandelier(ctx, sym, stores):
                cooldowns[sym] = _COOLDOWN_BARS
            continue
        if held.pop(sym, False):
            # The lot died without our close (the resting stop, or the run's
            # final bar): age the cooldown and drop its trail state.
            cooldowns[sym] = _COOLDOWN_BARS
            _clear_trail(stores, sym)
        cd = cooldowns.get(sym, 0)
        if cd > 0:
            cooldowns[sym] = cd - 1
            continue
        if p.select_top_n > 0 and sym not in picks:
            continue
        _entry(ctx, sym, vix)
