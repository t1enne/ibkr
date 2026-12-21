"""Archetype: Mean Reversion — high-fear long reversal confirmed by a two-bar
close-through, exited by a fixed-width chandelier trail.

Hypothesis
----------
A completed bar that clears the prior two bars' highs while VIX is elevated
(``vix >= vix_min``) and participation expands (``volr >= vol_min``) marks a
fear-driven exhaustion, not a trend continuation. Long-only V4: short turns
are ignored (shorts lost in every VIX bucket over full history). The VIX
level gate is ``vix < vma`` (below its 20-day average) for longs.

Rules
-----
1. **Warmup.** ``bars: ["1d"]`` over the configured symbol basket (basket
   must cover the trading window; ``SPY`` + ``RSP`` full history checked).
   Warmup bars return without any signal. Every read is cursor-truncated
   (``[-1]``) on completed bars.
2. **Inputs.** ``vix`` = latest ``ctx.macro.vix`` print dated <= the bar date,
   fail CLOSED (no new entry) when absent, non-finite, or older than
   ``_VIX_FRESH_DAYS`` calendar days. ``vma = SMA(vix, 20)`` over the visible
   print grid. ``volr = volume[-1] / mean(volume[-21:-1])`` (20 prior completed
   bars, excluding the signal bar). ``atr = ATR14`` at the signal bar.
3. **Entry gates (binary, on the completed close; orders fill next open).**
   Long = ``close > max(high[-2], high[-3]) and close - max(high[-2],
   high[-3]) <= _MAX_CLEARANCE_ATR * ATR14 and vix >= vix_min and
   volr >= vol_min and vix < vma and volume[-1] < volume[-2]``; short turns
   are ignored entirely (no short entries, no short flips). The round-4
   declining-volume gate (iter 38) keeps only turns where participation is
   already fading off the prior bar's spike. The round-5 clearance cap
   (iter 42) keeps only TIGHT clearances: extended breakout bars fail
   (Sharpe 1.05 -> 1.10).
   One lot per symbol, no pyramiding; same-direction signals while in position
   are ignored. Portfolio rule is single-slot across the basket: at most one
   open lot portfolio-wide; when flat, the first confirmed signal in
   ``ctx.symbols`` (config) order wins deterministically. Equal-weight
   independent slicing was A/B-tested (round 7) and scored lower (0.89 vs
   1.03 single-slot), and neither beat the SPY-only baseline (1.30), so the
   accepted config stays SPY-only.
4. **Flip.** An opposite signal while a lot is open closes the old lot and
   opens the reverse at the same next open, clearing the old trail state and
   seeding the new one from the new signal bar. If the chandelier breach and an
   opposite signal share a bar, that is ONE flip at the next open.
5. **Exit — chandelier only, no bracket (``sl=None``, ``tp=None``).** Seed
   ``extreme`` = signal bar high (long) / low (short); each completed bar
   updates ``extreme = max``/``min``. Width = ``chandelier_atr * ATR14(signal
   bar)``, FIXED at entry (never re-scaled later). Level = ``extreme - width``
   long / ``extreme + width`` short. Exit when ``close <= level`` long /
   ``close >= level`` short, filling at the signal bar's own close
   (``fill_next_bar=false``). The static entry-time ``sl`` bracket is REMOVED:
   the engine's ``check_position_risk`` tests a stop only when
   ``position.stop_loss`` is truthy, so with ``sl=None`` no residual SL logic
   can fire, and the same-bar pre-entry SL lookback (a stop tested against the
   entry bar's own low/high before the position existed) is gone with it.
   Because no exit reads an intrabar high/low, ``fill_next_bar=false`` carries
   no intrabar lookahead.
   **Partial scale-out (round 5, iter 46; retuned in round 6 iters 51-55).**
   Once the favorable close excursion reaches ``_SCALE_OUT_WIDTHS`` (1.45)
   trail widths, 2/3 of the lot is released (``ctx.partial_close``) and the
   survivor keeps the same fixed-width trail, with a hard survivor profit
   target at ``_SURVIVOR_TARGET_WIDTHS`` (6) trail widths (Sharpe 1.10 ->
   1.12 -> 1.30, MaxDD -13.13% -> -12.18% -> -11.81%).
   **Breakeven ratchet (structural, no new tunable).** Once the favorable
   close excursion (``close - entry`` long / ``entry - close`` short) reaches
   one full trail width, the exit level is floored at the entry price
   (``max(level, entry)`` long / ``min(level, entry)`` short). The arming is
   sticky: once reached it stays armed for the rest of the trade.
   **Loss cooldown (round 2, iter 17; retuned in round 4, iter 33).** A
   chandelier trail exit at a loss (``close < entry`` long) blocks new entries
   for ``_LOSS_COOLDOWN_BARS`` (15) bars, keyed per symbol. It cut the 2022
   bear-market-rally cascade (MaxDD -29.72% -> -14.45%) and lifted Sharpe
   0.76 -> 0.88; 25 bars scored lower in round 4 (0.99 vs 1.01).
6. **Size.** ``_SIZE_FRACTION`` (1.0) of post-close live equity per lot, one
   lot portfolio-wide under the single-slot rule, no pyramiding. The qty
   is solved from the cash left after any closing leg, net of the engine's
   worst-case fill friction and commission (see ``_entry_size``): the strategy
   emits an explicit qty, so it — not the engine — must leave the cash guard
   its costs. On a flip the close and the entry fill in the SAME cohort, so
   both legs' friction and commission are charged; sizing off gross equity
   (``size=1.0``) spends cash the close leg no longer has and the lone-open
   guard rejects the entry. Size is structural, not a tunable: no
   score->size map — n=3 cannot fit a curve, so the gates stay binary.

Invariants
----------
* **No lookahead.** The channel widens with bar t's own high/low and tests bar
  t's own close, filling at that close (``fill_next_bar=false``); no exit reads
  an intrabar high/low, so the fill timing carries no lookahead. VIX is a
  daily print read through the cursor-safe macro store with the daily-bar rule.
* **Fail closed.** Unreadable or stale VIX, short history, non-finite inputs,
  and an entry level on the wrong side of the signal close all suppress the
  entry rather than trading on a value nobody can trust.
* **State.** The trail store lives in ``ctx.shared`` as ``sym -> _Trail`` and
  the loss cooldown as ``sym -> int``; both are cleared per symbol whenever the
  lot goes flat (including an engine-ended lot) and on every trail exit, so a
  stale extreme can never seed a later position.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
import pandas as pd

from src.bt.state import ActionType
from src.bt.strategies.dsl import StrategyContext, strategy
from src.bt.strategies.types import (
    CloseSpec,
    OrderSpec,
    PartialCloseSpec,
    StrategyParams,
)

STRATEGY_TYPE = "spy_swing_chandelier"

#: Structural constants (design_3moves.md §3), not fitted degrees of freedom.
_ATR_LEN = 14
_VIX_MA_LEN = 20
_VOL_MA_LEN = 20
_VIX_FRESH_DAYS = 5
_CONFIRM_BARS = 2
#: Engine fill-cost mirrors the entry qty is solved against. A DSL strategy has
#: no ``StrategyConfig`` handle, so these mirror the cost knobs the engine
#: prices a fill with: ``StrategyConfig`` defaults ``spread_bps=5.0`` /
#: ``slippage_bps=2.0``, ``exchange.sim._ADVERSE_MULTIPLIER=1.5`` and the
#: strategy JSON's flat ``commission=0.10``. Worst-case per-fill friction is
#: half-spread + 1.5x slippage = 5.5 bp; a flip pays it TWICE (close leg and
#: entry leg) and both fills pay commission. If the config raises any cost
#: knob, the entry can be rejected by the lone-open cash guard again.
_SPREAD_BPS = 5.0
_SLIPPAGE_BPS = 2.0
_ADVERSE_MULT = 1.5
_FILL_FRICTION = (_SPREAD_BPS / 2.0 + _SLIPPAGE_BPS * _ADVERSE_MULT) / 10000.0
_FILL_COMMISSION = 0.1
#: Share quantum the portfolio layer rounds a fill's qty to
#: (``portfolio.pure._open_position``). Flooring the entry qty to it keeps the
#: 4 dp rounding in ``StrategyContext._emit`` from stepping over the cash guard.
_QTY_TICK = 0.0001
#: Fraction of post-close live equity one lot may spend (full size baseline).
#: Halving it (0.5) scaled net PnL and drawdown down pro rata without moving
#: Sharpe, so it was reverted to the accepted V1 full-size rule.
_SIZE_FRACTION = 1.0
assert 0.0 < _SIZE_FRACTION <= 1.0, "_SIZE_FRACTION must lie in (0, 1]"

_TRAIL_KEY = "spy_swing_chandelier_trail"
#: iter 17: bars to stand aside after a trail exit at a loss, keyed by symbol.
_LOSS_COOLDOWN_KEY = "spy_swing_chandelier_loss_cooldown"
#: iter 33: 15 bars (25 scored lower; 20 was the round-3 accepted value).
_LOSS_COOLDOWN_BARS = 15
#: Round 5 (iter 41) tried and REJECTED a 60-bar pullback gate.
#: iter 42 (ACCEPTED): cap how far past the prior 2-bar high the confirmed
#: close may sit. Step-0 residual analysis: `(close - prior2h) / ATR` has AUC
#: 0.24 against the trade outcome (winners median 0.32, losers 0.54) and its
#: top quartile is the only bucket with a losing win rate.
_MAX_CLEARANCE_ATR = 0.5
#: iter 43 rejected (1.09) and iter 44 rejected (1.08): VIX peak-recede and
#: VIX-falling gates.
#: iter 45 rejected (0.86, 9 trades): the anchor-z gate needs a 252-bar gap
#: window, which removes the whole 2012 year and halves the sample.
#: iter 46 (ACCEPTED): partial scale-out — shed half the lot once the favorable
#: close excursion reaches 2 trail widths, trail the survivor as before.
#: Round 6 retune (iters 51-55, all ACCEPTED): release 2/3 of the lot at 1.45
#: trail widths, and close the survivor at 6 trail widths.
_SCALE_OUT_WIDTHS = 1.45
_SCALE_OUT_FRACTION = 0.6667
_SURVIVOR_TARGET_WIDTHS = 6.0
#: iter 56 rejected (1.19, 23 trades): VIX-spike exit at 40.
#: iter 57 rejected (0.35, 80 trades): mirrored short side.
#: iter 58 rejected (strict no-op, byte-identical): MTM 10% drawdown throttle.
#: iter 59 rejected (0.94, 25 trades): tightening the post-partial trail.
#: iter 60 rejected (1.27, 19 trades): 60-bar stalled-trade timeout.
assert 0.0 < _SCALE_OUT_FRACTION < 1.0, "a scale-out must be a partial release"
#: iter 47 rejected (0.78, 10 trades): volume > 50-bar mean gate.
#: iter 48 rejected (1.11): hard profit target at 4 trail widths.
#: iter 49 rejected (strict no-op, byte-identical output): a 5%-drawdown size
#: throttle never bound because `ctx.current_equity()` marks an open lot at its
#: fill price, so the high-water mark only ratchets on realized (flat) equity.
#: iter 50 rejected (0.99, 13 trades): 252-bar >=5% drawdown regime gate.
assert 0.0 < _SCALE_OUT_FRACTION < 1.0, "a scale-out must be a partial release"

Side = Literal["long", "short"]


@dataclass(frozen=True)
class Params(StrategyParams):
    """The three tunables from design_3moves.md §3-§4."""

    vix_min: float = 24.0
    vol_min: float = 1.0
    chandelier_atr: float = 3.5


@dataclass(frozen=True)
class _Signal:
    """One confirmed entry candidate on this completed bar."""

    side: Side
    close: float
    high: float
    low: float
    atr: float


@dataclass(frozen=True)
class _Trail:
    """Open-lot chandelier state: side, running extreme, FIXED width."""

    side: Side
    extreme: float
    width: float
    #: Breakeven ratchet armed (favorable close excursion reached one width).
    armed: bool = False
    #: iter 46: the partial scale-out has already been released for this lot.
    scaled: bool = False


def _check_params(p: Params) -> None:
    """Fail fast on a mis-authored config rather than trading nonsense."""
    assert p.vix_min > 0.0, f"vix_min must be positive, got {p.vix_min}"
    assert p.vol_min > 0.0, f"vol_min must be positive, got {p.vol_min}"
    assert p.chandelier_atr > 0.0, (
        f"chandelier_atr must be positive, got {p.chandelier_atr}"
    )


def _vix_snapshot(ctx: StrategyContext, ts: pd.Timestamp) -> tuple[float, float] | None:
    """``(vix, SMA(vix, 20))`` for this bar, or ``None`` to fail closed.

    The macro grid is forward-filled, so ``vix.date`` is the latest visible
    grid row: on a holiday/weekend it carries the prior print. That is why the
    freshness tolerance is measured in calendar days against the grid row and
    the series ending is what actually gates: once the bar date runs past the
    last print, the age grows and crosses ``_VIX_FRESH_DAYS``.
    """
    vix = ctx.macro.vix
    if len(vix) < _VIX_MA_LEN:
        return None
    bar_day = pd.Timestamp(ts)
    if pd.isna(bar_day):
        return None
    bar_day = cast(pd.Timestamp, bar_day).normalize()
    age_days = (bar_day - vix.date.normalize()).days
    if age_days < 0 or age_days > _VIX_FRESH_DAYS:
        return None
    cur = float(vix.last())
    ma = float(np.mean(vix[-_VIX_MA_LEN:]))
    if not (np.isfinite(cur) and np.isfinite(ma)):
        return None
    return cur, ma


def _volume_ratio(ctx: StrategyContext, sym: str) -> float | None:
    """``volume[-1] / mean(volume[-21:-1])``; ``None`` on unusable history.

    The baseline walks the ``_VOL_MA_LEN`` bars STRICTLY before the signal bar:
    the signal bar's volume is the numerator only and must never dilute its own
    baseline.
    """
    volume = ctx.ohlcv(sym).volume
    if len(volume) < _VOL_MA_LEN + 1:
        return None
    baseline = float(
        np.mean(
            np.fromiter(
                (volume[i] for i in range(-_VOL_MA_LEN - 1, -1)),
                dtype=np.float64,
                count=_VOL_MA_LEN,
            )
        )
    )
    if not np.isfinite(baseline) or baseline <= 0.0:
        return None
    ratio = float(volume[-1]) / baseline
    return ratio if np.isfinite(ratio) else None


def _turn(ctx: StrategyContext, sym: str) -> Side | None:
    """Two-bar turn confirmation: close clears the prior 2-bar high/low."""
    bars = ctx.ohlcv(sym)
    if bars.count < _CONFIRM_BARS + 1:
        return None
    close = float(bars.close[-1])
    if not np.isfinite(close):
        return None
    # ``-2`` .. ``-(CONFIRM_BARS + 1)``: the bars preceding the signal bar.
    prior = range(2, _CONFIRM_BARS + 2)
    highs = [float(bars.high[-k]) for k in prior]
    lows = [float(bars.low[-k]) for k in prior]
    if all(np.isfinite(v) for v in highs) and close > max(highs):
        return "long"
    if all(np.isfinite(v) for v in lows) and close < min(lows):
        return "short"
    return None


def _signal(ctx: StrategyContext, sym: str) -> _Signal | None:
    """This bar's entry candidate, or ``None`` when any gate fails closed."""
    p: Params = ctx.params
    ts = ctx.timestamp
    vix_snapshot = _vix_snapshot(ctx, ts)
    if vix_snapshot is None:
        return None
    vix, vma = vix_snapshot
    if vix < p.vix_min:
        return None
    volr = _volume_ratio(ctx, sym)
    if volr is None or volr < p.vol_min:
        return None
    # iter 38: declining signal-bar volume (participation already fading).
    volume = ctx.ohlcv(sym).volume
    if len(volume) < 2 or float(volume[-1]) >= float(volume[-2]):
        return None
    turn = _turn(ctx, sym)
    if turn is None:
        return None
    # Long-only variant: short turns are ignored entirely (no short entries,
    # no short flips); direction gate buys turns below the VIX average.
    if turn == "short" or not vix < vma:
        return None
    atr = float(ctx.ta.atr(sym, _ATR_LEN)[-1])
    if not (np.isfinite(atr) and atr > 0.0):
        return None
    bars = ctx.ohlcv(sym)
    # Round 9: the clearance reference follows the confirmation window, so the
    # gate reads the same prior channel `_turn` tested (identical at 2 bars).
    prior_highs = [float(bars.high[-k]) for k in range(2, _CONFIRM_BARS + 2)]
    if not all(np.isfinite(v) for v in prior_highs):
        return None
    prior_high = max(prior_highs)
    clearance = float(bars.close[-1]) - prior_high
    if not np.isfinite(clearance) or clearance > _MAX_CLEARANCE_ATR * atr:
        return None
    return _Signal(
        side=turn,
        close=float(bars.close[-1]),
        high=float(bars.high[-1]),
        low=float(bars.low[-1]),
        atr=atr,
    )


def _seed(sig: _Signal, p: Params) -> _Trail:
    """Trail state seeded on the SIGNAL bar, width fixed there for the trade."""
    width = p.chandelier_atr * sig.atr
    assert np.isfinite(width) and width > 0.0, "chandelier width must be finite"
    extreme = sig.high if sig.side == "long" else sig.low
    assert np.isfinite(extreme), "signal bar extreme is not finite"
    return _Trail(side=sig.side, extreme=extreme, width=width, armed=False)


def _level(trail: _Trail) -> float:
    """Chandelier exit level for the trail's side (unfloored)."""
    if trail.side == "long":
        return trail.extreme - trail.width
    return trail.extreme + trail.width


def _exit_level(trail: _Trail, entry: float) -> float:
    """Exit level, floored at the entry price once the breakeven ratchet armed."""
    level = _level(trail)
    if not trail.armed:
        return level
    return max(level, entry) if trail.side == "long" else min(level, entry)


def _arm(trail: _Trail, close: float, entry: float) -> _Trail:
    """Arm the breakeven floor once the close excursion reaches one width.

    Sticky: an armed trail stays armed even if price comes back. Note the
    floor is structurally redundant: ``close - entry >= width`` (long) implies
    ``high >= entry + width``, so the ratcheted ``extreme`` already puts the
    chandelier level at or above entry, and ``max(level, entry) == level``.
    It is kept as the explicit expression of the breakeven rule, not as a live
    guard.
    """
    if trail.armed:
        return trail
    excursion = close - entry if trail.side == "long" else entry - close
    if excursion >= trail.width:
        return _Trail(
            trail.side, trail.extreme, trail.width, armed=True, scaled=trail.scaled
        )
    return trail


def _advance(trail: _Trail, bar_high: float, bar_low: float) -> _Trail:
    """Ratchet the extreme with one completed bar's own high/low."""
    if trail.side == "long":
        assert np.isfinite(bar_high), "long trail needs a finite bar high"
        return _Trail(
            trail.side,
            max(trail.extreme, bar_high),
            trail.width,
            trail.armed,
            trail.scaled,
        )
    assert np.isfinite(bar_low), "short trail needs a finite bar low"
    return _Trail(
        trail.side, min(trail.extreme, bar_low), trail.width, trail.armed, trail.scaled
    )


def _breached(trail: _Trail, close: float, entry: float) -> bool:
    """Close-through test on the completed bar (not an intrabar touch)."""
    level = _exit_level(trail, entry)
    return close <= level if trail.side == "long" else close >= level


def _entry_allowed(trail: _Trail, close: float) -> bool:
    """An entry-time stop must sit on the protective side of the signal close."""
    level = _level(trail)
    if not np.isfinite(level):
        return False
    return level < close if trail.side == "long" else level > close


def _entry_price(ctx: StrategyContext, sym: str) -> float:
    """Fill price of the open lot (the breakeven floor's reference)."""
    lots = ctx.state.portfolio.positions.get(sym, ())
    assert len(lots) == 1, "a held lot must be the only lot on the symbol"
    entry = float(lots[0].entry_price)
    assert np.isfinite(entry) and entry > 0.0, "open lot needs a positive fill price"
    return entry


def _available_after_close(ctx: StrategyContext, sym: str, price: float) -> float:
    """Worst-case cash left for an entry once any open lot is closed.

    Mirrors ``portfolio.pure._close_position``: a long close sells at
    ``price * (1 - friction)``; a short close buys back at
    ``price * (1 + friction)`` out of the ``2 * qty * entry`` mirror basis its
    open credited. One fill pays one commission. A flat book books nothing, so
    its cash is the entry budget unchanged.
    """
    assert price > 0.0, f"entry price must be positive, got {price}"
    assert np.isfinite(price), "entry price is not finite"
    portfolio = ctx.state.portfolio
    lots = portfolio.positions.get(sym, ())
    assert len(lots) <= 1, "one lot per symbol"
    if not lots:
        return float(portfolio.cash)
    pos = lots[0]
    qty = abs(pos.qty)
    assert qty > 0.0, "an open lot must hold a positive qty"
    if pos.type is ActionType.long:
        proceeds = qty * price * (1.0 - _FILL_FRICTION) - _FILL_COMMISSION
    else:
        proceeds = (
            2.0 * qty * pos.entry_price
            - qty * price * (1.0 + _FILL_FRICTION)
            - _FILL_COMMISSION
        )
    return float(portfolio.cash + proceeds)


def _entry_size(ctx: StrategyContext, sym: str, price: float) -> float:
    """``_SIZE_FRACTION`` of live equity, funded at worst-case fill cost.

    Solves ``qty * price * (1 + friction) + commission <= available *
    fraction`` where ``available`` is the post-close cash from
    ``_available_after_close``, then floors the qty to the portfolio share
    quantum so the 4 dp rounding inside ``StrategyContext._emit`` can never
    round UP past the cash guard. Returns ``0.0`` when no share quantum fits
    (fail closed, never emit qty=0).
    """
    assert price > 0.0, f"entry price must be positive, got {price}"
    available = _available_after_close(ctx, sym, price)
    budget = available * _SIZE_FRACTION - _FILL_COMMISSION
    if not np.isfinite(budget) or budget <= 0.0:
        return 0.0
    raw = budget / (price * (1.0 + _FILL_FRICTION))
    qty = round(math.floor(raw / _QTY_TICK) * _QTY_TICK, 4)
    if qty <= 0.0:
        return 0.0
    equity = ctx.current_equity()
    assert equity > 0.0, f"entry sizing needs positive equity, got {equity}"
    # ``_emit`` reconstructs qty as ``round(size * current_equity() / price, 4)``
    # -- the same equity and price read here, so the target qty survives intact.
    return qty * price / equity


def _emit_entry(ctx: StrategyContext, sym: str, sig: _Signal) -> None:
    """Seed the trail and emit one lot funded at worst-case fill cost."""
    p: Params = ctx.params
    trail_store: dict[str, _Trail] = ctx.shared[_TRAIL_KEY]
    trail = _seed(sig, p)
    if not _entry_allowed(trail, sig.close):
        return
    price = ctx.price(sym)
    size = _entry_size(ctx, sym, price)
    if size <= 0.0:
        return  # fail closed: not one share quantum fits net of costs
    trail_store[sym] = trail
    emit = ctx.long if sig.side == "long" else ctx.short
    emit(
        sym,
        OrderSpec(
            size=size,
            sl=None,
            tp=None,
            size_mode="equity",
            tag=f"spy-swing-{sig.side}",
            reason=(f"spy_swing_chandelier {sig.side}: turn + vix/vol gate"),
        ),
    )


def _flip(ctx: StrategyContext, sym: str, sig: _Signal) -> None:
    """Close the open lot and open the reverse at the same next open."""
    ctx.close(sym, CloseSpec(reason="spy_swing_chandelier: opposite signal flip"))
    _emit_entry(ctx, sym, sig)


def _manage_open(ctx: StrategyContext, sym: str, sig: _Signal | None) -> None:
    """Trail, flip, or exit a held lot on this completed bar."""
    trail_store: dict[str, _Trail] = ctx.shared[_TRAIL_KEY]
    qty = ctx.quantity(sym)
    trail = trail_store.get(sym)
    assert trail is not None, "a held lot must carry its trail state"
    side: Side = "long" if qty > 0.0 else "short"
    assert trail.side == side, "trail side diverged from the lot's direction"
    # Rule 4: an opposite signal is a flip, even if the trail also breached on
    # this bar (one flip at the same close, not a close plus a separate open).
    if sig is not None and sig.side != trail.side:
        trail_store.pop(sym, None)
        _flip(ctx, sym, sig)
        return
    bars = ctx.ohlcv(sym)
    close = float(bars.close[-1])
    bar_high = float(bars.high[-1])
    bar_low = float(bars.low[-1])
    if not (np.isfinite(close) and np.isfinite(bar_high) and np.isfinite(bar_low)):
        return  # unreadable bar admits no trail update and no exit judgment
    trail = _advance(trail, bar_high, bar_low)
    entry = _entry_price(ctx, sym)
    trail = _arm(trail, close, entry)
    # iter 46: release half the lot once the close excursion reaches 2 widths.
    # The survivor keeps the same fixed-width trail, so the ratchet, breach and
    # cooldown paths below are untouched.
    if (
        not trail.scaled
        and trail.side == "long"
        and close - entry >= _SCALE_OUT_WIDTHS * trail.width
    ):
        trail = _Trail(trail.side, trail.extreme, trail.width, trail.armed, scaled=True)
        ctx.partial_close(
            sym,
            PartialCloseSpec(
                _SCALE_OUT_FRACTION,
                reason="spy_swing_chandelier: scale-out at 1.45 trail widths",
            ),
        )
    trail_store[sym] = trail
    if (
        _SURVIVOR_TARGET_WIDTHS > 0.0
        and trail.scaled
        and trail.side == "long"
        and close - entry >= _SURVIVOR_TARGET_WIDTHS * trail.width
    ):
        trail_store.pop(sym, None)
        ctx.close(sym, CloseSpec(reason="spy_swing_chandelier: survivor profit target"))
        return
    if _breached(trail, close, entry):
        trail_store.pop(sym, None)
        # iter 17: a losing trail exit arms a stand-aside cooldown so a
        # repeated bear-market-rally cascade (2022) cannot chain entries.
        if close < entry:
            cooldowns = ctx.shared.setdefault(_LOSS_COOLDOWN_KEY, {})
            cooldowns[sym] = _LOSS_COOLDOWN_BARS
        ctx.close(sym, CloseSpec(reason="spy_swing_chandelier: chandelier trail"))


def _step_symbol(ctx: StrategyContext, sym: str) -> None:
    """Manage one symbol's lot, or enter it when flat and un-cooldowned."""
    trail_store: dict[str, _Trail] = ctx.shared[_TRAIL_KEY]
    cooldowns: dict[str, int] = ctx.shared[_LOSS_COOLDOWN_KEY]
    sig = _signal(ctx, sym)
    qty = ctx.quantity(sym)
    if qty == 0.0:
        # Also the cleanup hook for a lot the ENGINE ended (stop-out, final
        # bar): a stale trail must never seed the next position.
        trail_store.pop(sym, None)
        if sig is not None and int(cooldowns.get(sym, 0)) == 0:
            _emit_entry(ctx, sym, sig)
        return
    _manage_open(ctx, sym, sig)


@strategy(stateful=True)
def on_candle(ctx: StrategyContext) -> None:
    """Per completed daily bar: manage open lots and consider entries.

    Single-slot portfolio rule across the configured basket: at most one open
    lot portfolio-wide. A held lot consumes the bar's only slot; when flat,
    the first confirmed signal in ``ctx.symbols`` (config) order wins
    deterministically and other symbols' signals are ignored. Cooldown counters
    and trail state are keyed by symbol. Equal-weight independent slicing was
    A/B-tested and scored lower (0.89 vs 1.03 full-history Sharpe), and neither
    beat the SPY-only baseline (1.30), so the accepted config stays SPY-only.
    """
    p: Params = ctx.params
    _check_params(p)
    symbols = ctx.symbols
    assert len(symbols) >= 1, "a basket needs at least one symbol"
    trail_store: dict[str, _Trail] = ctx.shared.setdefault(_TRAIL_KEY, {})
    cooldowns: dict[str, int] = ctx.shared.setdefault(_LOSS_COOLDOWN_KEY, {})
    if ctx.phase == "warmup":
        return
    for sym in symbols:
        remaining = int(cooldowns.get(sym, 0))
        if remaining > 0:
            cooldowns[sym] = remaining - 1
    held = [sym for sym in symbols if ctx.quantity(sym) != 0.0]
    assert len(held) <= 1, f"single-slot rule holds at most one lot, got {held!r}"
    if held:
        _step_symbol(ctx, held[0])
        return
    # Flat: drop any stale trail (engine-ended lot), then take the first
    # confirmed signal in config symbol order.
    for sym in symbols:
        trail_store.pop(sym, None)
    for sym in symbols:
        if int(cooldowns.get(sym, 0)) > 0:
            continue
        sig = _signal(ctx, sym)
        if sig is None:
            continue
        _emit_entry(ctx, sym, sig)
        return
