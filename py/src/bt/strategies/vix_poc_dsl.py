"""VIX-gated POC-stretch arming with EMA confirmation -- long and short.

The VIX has no candle symbol; its FRED print series is read through
``ctx.macro.vix``, cursor-safe and lagged one session intraday (HTF rule: only
base-interval bars trade and no future prints are visible).

Per bar and per symbol:
1. ARMING. POC from the rolling profile over prior bars only. Distance
   ``(close - POC) / POC`` is z-scored against its own trailing prior window,
   then smoothed over the last ``z_smooth`` bars (current included; no arm
   until full). Smoothed z <= ``-arm_z`` arms long, >= ``+arm_z`` short.
2. VIX BAND. Arming and entry require the VIX trailing rank inside
   ``[vix_rank_min, vix_rank_max)``; leaving the band defers entry, no cancel.
3. ENTRY (``entry_mode``). ``"ema"`` needs an armed bar with EMA alignment;
   ``"mr"`` needs none. Entry carries ATR-multiple absolute SL/TP. Arming only
   happens flat: an open position suppresses arm triggers and consumes the arm
   that produced it at entry.
4. INVALIDATION. An arm dies when smoothed z crosses back past zero, on the
   opposite trigger, or after ``arm_timeout_bars`` bars (zero disables).
Exits, per bar in order: SL/TP bracket, MFE giveback trail, ATR chandelier,
pure time-stop, then mode fallback (EMA flip or MR z-normalize). The
chandelier tracks the extreme high/low since entry (current bar included) and
exits on the retracement in current-bar ATRs. Frozen per-symbol state lives in
``ctx.shared``, minted per run; warmup bars feed history but never trade.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import pandas as pd

from src.bt.state import ActionType, Position, TradeExitReason, TradeStatus
from src.bt.strategies._fund_amp import fund_score
from src.bt.strategies.dsl import StrategyContext, strategy
from src.bt.strategies.types import (
    Marker,
    Overlay,
    Panel,
    PlotSpec,
    Profile,
    StrategyParams,
    ms,
)
from src.indicators.volume_profile.online import OnlineVolumeProfile
from src.indicators.volume_profile.strategy import OnlineVP
from src.indicators.volume_profile.types import VolumeProfileSnapshot

STRATEGY_TYPE = "vix_poc_dsl"

_VP_KEY = "vix_poc_profiles"
_STATE_KEY = "vix_poc_state"
# Structural constants (not fitted degrees of freedom worth sweeping).
_VP_BINS = 50
_ATR_PERIOD = 14
_MFE_TRAIL_ARM_ATR = 1.5  # favourable excursion (ATR units) arming the trail
_VIX_RANK_WINDOW = 250  # calendar-grid rows behind the rank (see _vix_rank)
_VIX_MIN_PRINTS = 60  # minimum grid rows before the rank gates anything
_VIX_HI_SPLIT = 0.75  # hi-VIX regime = rank >= split (band midpoint-ish)
_ACCRUALS_TILT_MAX = 3.0  # widening past 1 saturates more of the rank range
_CASH_CAP = 0.95  # structural cohort headroom vs signal-bar free cash


@dataclass(frozen=True)
class Params(StrategyParams):
    vp_window: int = 100  # POC lookback in base bars
    z_window: int = 100  # prior distances behind the z-score mean/std
    z_smooth: int = 5  # rolling-mean window over raw z (current bar included)
    arm_z: float = 1.0  # symmetric arming threshold, z units
    # "ema": armed + EMA-aligned entry, flip fallback exit. "mr": pure mean
    # reversion -- enter at arm, exit when smoothed z normalizes through 0.
    entry_mode: Literal["ema", "mr"] = "ema"
    ema_fast: int = 9  # confirmation EMA, fast leg
    ema_slow: int = 21  # confirmation EMA, slow leg
    vix_rank_min: float = 0.5  # arm/enter only while rank in [min, max)
    vix_rank_max: float = 0.95
    size: float = 0.10  # fraction of capital per entry (ignored if risk_pct > 0)
    # Risk-normalized sizing, off at 0: planned fraction = risk_pct * px / SL
    # distance, so a wider stop shrinks the position. Replaces ``size``.
    risk_pct: float = 0.0
    sl_atr: float = 2.0  # stop distance in ATRs from the signal close
    tp_atr: float = 3.0  # target distance in ATRs from the signal close
    # ATR chandelier trailing exit per direction; zero disables it for that
    # direction and retains the flip exit as its fallback.
    chand_long_mult: float = 3.0
    chand_short_mult: float = 3.0
    flip_confirm: int = 3  # opposing-EMA bars needed to flip-exit (fallback)
    arm_timeout_bars: int = 48  # zero disables arm expiry
    # MFE giveback trail, off at zero: after the excursion from entry close
    # reaches _MFE_TRAIL_ARM_ATR, exit when the giveback from the peak reaches
    # this fraction of the peak. Additive only.
    mfe_trail_pct: float = 0.0
    # Pure time-stop, off at 0: exit when hold_bars exceeds this AND the
    # position is underwater vs entry_px (direction-adjusted).
    time_stop_bars: int = 0
    # MFE gate on the time-stop: when > 0 the stale exit also requires peak
    # MFE (entry-ATR units, bar high/low) below this.
    time_stop_mfe_atr: float = 0.0
    # Strength of the realised-accruals quality tilt (0.0 = off, neutral);
    # multiplier = clamp(1 + accruals_tilt*(2r - 1), 0.05, 2.0) over the
    # cross-sectional percentile r of the accruals rank. fund_score already
    # handles the inverted sign and the conserved-mean normalisation.
    accruals_tilt: float = 0.0
    # Re-arm the setup that produced a position the engine bracket closed on
    # its stop: the original direction and arm age are revived when flat (the
    # arm timeout still governs, so it must be enabled -- a revived arm with
    # arm_timeout_bars == 0 would never expire). Off: bracket closes stay flat.
    rearm_after_stop: bool = False
    # EMA-gap entry gate, off at 0: require |fast-slow|/ATR >= this at entry.
    ema_gap_min: float = 0.0
    # Regime/dir TP and SL brackets (1.0 = centre); lo = rank < _VIX_HI_SPLIT.
    tp_long_lo_mult: float = 1.0
    tp_long_hi_mult: float = 1.0
    tp_short_lo_mult: float = 1.0
    tp_short_hi_mult: float = 1.0
    sl_long_lo_mult: float = 1.0
    sl_long_hi_mult: float = 1.0
    sl_short_lo_mult: float = 1.0
    sl_short_hi_mult: float = 1.0


@dataclass(frozen=True)
class _State:
    """Per-symbol cross-call state: armed direction, age, distance history."""

    armed: int = 0  # +1 long-armed, -1 short-armed, 0 flat
    age: int = 0  # bars since armed (valid while armed != 0)
    dists: tuple[float, ...] = ()  # trailing relative POC distances, capped
    zs: tuple[float, ...] = ()  # trailing raw z values, capped at z_smooth
    flip_streak: int = 0  # consecutive opposing-alignment bars in position
    entry_px: float = 0.0  # signal close at entry (MFE origin)
    entry_atr: float = 0.0  # ATR at entry, the MFE unit
    peak_mfe_atr: float = 0.0  # running peak favourable excursion, ATR units
    extreme_high: float = 0.0  # highest bar high since entry (chandelier)
    extreme_low: float = 0.0  # lowest bar low since entry (chandelier)
    hold_bars: int = 0  # bars since entry (entry bar excluded)
    entry_dir: int = 0  # entry direction (the arm it consumed)
    entry_arm_age: int = 0  # arm age at entry, restored by rearm_after_stop
    # Signal-bar timestamp at entry: the stop-rearm key. A phantom entry (never
    # filled) still leaves these markers behind, so the closed trade's
    # ``entry_time`` must match this before an older stop is allowed to rearm.
    entry_ts: pd.Timestamp | None = None


def _check_params(p: Params) -> None:
    """Fail fast on a mis-authored config rather than trading nonsense."""
    assert p.vp_window > 0 and p.z_window > 1 and p.z_smooth >= 1
    assert p.flip_confirm >= 1 and p.arm_timeout_bars >= 0
    # A revived arm with expiry disabled would outlive every timeout gate.
    assert not p.rearm_after_stop or p.arm_timeout_bars > 0
    assert p.chand_long_mult >= 0.0 and p.chand_short_mult >= 0.0
    assert 0.0 <= p.mfe_trail_pct <= 1.0
    assert p.time_stop_bars >= 0 and p.time_stop_mfe_atr >= 0.0
    assert p.entry_mode in ("ema", "mr")
    assert abs(p.accruals_tilt) <= _ACCRUALS_TILT_MAX
    assert p.ema_gap_min >= 0.0
    assert p.arm_z > 0 and p.ema_fast >= 1 and p.ema_slow > p.ema_fast
    assert 0.0 <= p.vix_rank_min < p.vix_rank_max <= 1.0
    assert 0.0 <= p.risk_pct <= 1.0
    # ``size`` matters only on the fixed-size path; risk_pct replaces it.
    if p.risk_pct == 0.0:
        assert 0.0 < p.size <= 1.0
    assert p.sl_atr > 0 and p.tp_atr > 0
    mults = (
        p.tp_long_lo_mult,
        p.tp_long_hi_mult,
        p.tp_short_lo_mult,
        p.tp_short_hi_mult,
        p.sl_long_lo_mult,
        p.sl_long_hi_mult,
        p.sl_short_lo_mult,
        p.sl_short_hi_mult,
    )
    assert all(m > 0.0 for m in mults)


def _vix_rank(ctx: StrategyContext) -> float | None:
    """Trailing VIX rank; None on thin/missing history (fail closed).

    Rows of the forward-filled calendar grid count (~172 trading prints per
    rank window), not prints; the minimum-history guard counts grid rows too.
    """
    vix = ctx.macro.vix
    if len(vix) < _VIX_MIN_PRINTS:
        return None
    rank = vix.rank(_VIX_RANK_WINDOW)
    assert 0.0 <= rank <= 1.0
    return float(rank)


def _distance_z(prior: tuple[float, ...], current: float, window: int) -> float | None:
    """Z of ``current`` against the trailing prior distances; None if thin."""
    if len(prior) < window:
        return None
    hist = np.asarray(prior[-window:], dtype=float)
    assert hist.size == window and np.all(np.isfinite(hist))
    std = float(np.std(hist))
    if not np.isfinite(current) or std <= 0.0:
        return None
    return float((current - float(np.mean(hist))) / std)


def _smooth_z(zs: tuple[float, ...], window: int) -> float | None:
    """Rolling mean of the last ``window`` raw z values; None until full."""
    assert window >= 1
    if len(zs) < window:
        return None
    tail = zs[-window:]
    assert len(tail) == window and all(np.isfinite(v) for v in tail)
    return float(sum(tail) / window)


def _advance_arm(state: _State, z: float | None, in_band: bool, p: Params) -> _State:
    """One bar of the arming state machine on smoothed z (pure)."""
    armed, age = state.armed, state.age
    if z is not None and in_band:
        if z <= -p.arm_z and armed <= 0:
            armed, age = 1, 0
        elif z >= p.arm_z and armed >= 0:
            armed, age = -1, 0
    if z is not None and ((armed > 0 and z >= 0.0) or (armed < 0 and z <= 0.0)):
        armed, age = 0, 0  # stretch already mean-reverted
    if armed != 0:
        age += 1
        if p.arm_timeout_bars > 0 and age > p.arm_timeout_bars:
            armed, age = 0, 0
    assert armed in (-1, 0, 1)
    assert armed != 0 or age == 0
    return replace(state, armed=armed, age=age)


def _aligned(ctx: StrategyContext, sym: str, p: Params) -> int:
    """+1 fast above slow, -1 fast below slow, 0 equal -- EMA confirmation."""
    fast = ctx.ta.ema(sym, p.ema_fast).last()
    slow = ctx.ta.ema(sym, p.ema_slow).last()
    assert np.isfinite(fast) and np.isfinite(slow)
    return 1 if fast > slow else (-1 if fast < slow else 0)


def _ema_gap_ok(ctx: StrategyContext, sym: str, p: Params, atr: float) -> bool:
    """EMA-gap entry gate: True when off (0) or |fast-slow|/ATR clears it."""
    if p.ema_gap_min <= 0.0:
        return True
    fast = float(ctx.ta.ema(sym, p.ema_fast).last())
    slow = float(ctx.ta.ema(sym, p.ema_slow).last())
    assert np.isfinite(fast) and np.isfinite(slow)
    gap = abs(fast - slow) / atr
    assert np.isfinite(gap) and gap >= 0.0
    return gap >= p.ema_gap_min


def _accruals_mult(ctx: StrategyContext, p: Params, sym: str) -> float:
    """Accruals quality-tilt size multiplier; 1.0 neutral/unreadable."""
    if p.accruals_tilt == 0.0:
        return 1.0
    return fund_score(ctx, "accruals", p.accruals_tilt, sym)


def _bracket_mult(
    p: Params, direction: int, vix_rank: float | None, leg: Literal["sl", "tp"]
) -> float:
    """SL/TP multiplier by direction x entry-time VIX regime; 1.0 if missing.

    lo = rank < _VIX_HI_SPLIT, hi = rank >= split -- entry-time rank only.
    """
    assert direction in (-1, 1)
    if vix_rank is None or not np.isfinite(vix_rank):
        return 1.0
    hi = vix_rank >= _VIX_HI_SPLIT
    if leg == "tp":
        if direction > 0:
            return float(p.tp_long_hi_mult if hi else p.tp_long_lo_mult)
        return float(p.tp_short_hi_mult if hi else p.tp_short_lo_mult)
    if direction > 0:
        return float(p.sl_long_hi_mult if hi else p.sl_long_lo_mult)
    return float(p.sl_short_hi_mult if hi else p.sl_short_lo_mult)


def _base_size(
    ctx: StrategyContext,
    p: Params,
    sym: str,
    direction: int,
    atr: float,
    vix_rank: float | None,
    px: float,
) -> float:
    """Planned equity fraction before the cohort cash-budget scaling.

    Fixed ``size`` unless ``risk_pct`` > 0, where the stop distance sets the
    fraction; then the accruals quality tilt multiplier, capped at 1.0.
    """
    if p.risk_pct > 0.0:
        sl_mult = _bracket_mult(p, direction, vix_rank, "sl")
        assert sl_mult > 0.0 and atr > 0.0 and px > 0.0
        size = min(1.0, p.risk_pct * px / (p.sl_atr * sl_mult * atr))
    else:
        size = p.size
    if p.accruals_tilt != 0.0:
        size = min(1.0, size * _accruals_mult(ctx, p, sym))
    return size


def _enter(
    ctx: StrategyContext,
    sym: str,
    p: Params,
    direction: int,
    atr: float,
    vix_rank: float | None,
    size: float,
) -> None:
    """Open in ``direction`` with ATR-multiple absolute SL/TP legs."""
    px = ctx.price(sym)
    sl_mult = _bracket_mult(p, direction, vix_rank, "sl")
    assert sl_mult > 0.0 and px > 0 and atr > 0
    assert 0.0 < size <= 1.0
    suffix = "armed + EMA aligned" if p.entry_mode == "ema" else "armed (MR)"
    tp_mult = _bracket_mult(p, direction, vix_rank, "tp")
    assert tp_mult > 0.0
    sl_dist = p.sl_atr * sl_mult * atr
    tp_dist = p.tp_atr * tp_mult * atr
    open_leg = ctx.long if direction > 0 else ctx.short
    side = "long" if direction > 0 else "short"
    sl = px - sl_dist if direction > 0 else px + sl_dist
    tp = px + tp_dist if direction > 0 else px - tp_dist
    open_leg(
        sym,
        size=size,
        sl=sl,
        tp=tp,
        reason=f"vix_poc {side}: {suffix}",
    )


def _mfe_trail(
    state: _State, p: Params, close: float, is_long: bool
) -> tuple[_State, bool]:
    """Advance peak MFE (ATR units); True when the giveback trail fires."""
    if p.mfe_trail_pct <= 0.0:
        return state, False
    assert state.entry_px > 0.0 and state.entry_atr > 0.0
    assert np.isfinite(close)
    fav = (
        (close - state.entry_px) if is_long else (state.entry_px - close)
    ) / state.entry_atr
    assert np.isfinite(fav)
    peak = max(state.peak_mfe_atr, float(fav))
    fired = peak >= _MFE_TRAIL_ARM_ATR and peak - fav >= p.mfe_trail_pct * peak
    return replace(state, peak_mfe_atr=peak), bool(fired)


def _advance_peak_mfe(
    state: _State, bar_high: float, bar_low: float, is_long: bool
) -> _State:
    """Peak MFE (ATR units) from this bar's high/low vs entry.

    Called only when ``time_stop_mfe_atr`` > 0, so the trail peak and the
    param-off path stay untouched.
    """
    assert state.entry_px > 0.0 and state.entry_atr > 0.0
    assert np.isfinite(bar_high) and np.isfinite(bar_low)
    assert bar_high >= bar_low > 0.0
    fav = (
        (bar_high - state.entry_px) if is_long else (state.entry_px - bar_low)
    ) / state.entry_atr
    assert np.isfinite(fav)
    return replace(state, peak_mfe_atr=max(state.peak_mfe_atr, float(fav)))


def _chandelier(
    state: _State,
    p: Params,
    close: float,
    bar_high: float,
    bar_low: float,
    atr: float,
    is_long: bool,
) -> tuple[_State, bool]:
    """Advance the since-entry extreme; True when the chandelier fires.

    The extreme includes the current bar (already closed, no lookahead) and
    the distance is in current-bar ATRs against that close. Zero mult disables.
    """
    mult = p.chand_long_mult if is_long else p.chand_short_mult
    if mult <= 0.0:
        return state, False
    assert np.isfinite(close) and np.isfinite(atr) and atr > 0.0
    assert np.isfinite(bar_high) and np.isfinite(bar_low)
    assert bar_high >= bar_low > 0.0
    if is_long:
        extreme = max(state.extreme_high, bar_high)
        fired = close < extreme - mult * atr
        updated = replace(state, extreme_high=float(extreme))
    else:
        extreme = (
            min(state.extreme_low, bar_low) if state.extreme_low > 0.0 else bar_low
        )
        fired = close > extreme + mult * atr
        updated = replace(state, extreme_low=float(extreme))
    return updated, bool(fired)


def _clear_entry(state: _State) -> _State:
    """Drop every per-entry marker, keeping the arming fields untouched."""
    return replace(
        state,
        flip_streak=0,
        entry_px=0.0,
        entry_atr=0.0,
        peak_mfe_atr=0.0,
        extreme_high=0.0,
        extreme_low=0.0,
        hold_bars=0,
        entry_dir=0,
        entry_arm_age=0,
        entry_ts=None,
    )


def _reset_exit(state: _State) -> _State:
    """Clear every per-position exit field (flip, MFE, chandelier extremes)."""
    return _clear_entry(state)


def _last_exit_was_stop(ctx: StrategyContext, sym: str, entry_ts: pd.Timestamp) -> bool:
    """True when ``sym``'s most recent closed trade was this entry's stop-out.

    The engine's bracket closes carry ``close_reason == "sl"`` (or the
    ``TradeExitReason.sl`` enum); TP, strategy and final-flatten closes differ,
    and a strategy close has already cleared ``entry_px`` via ``_reset_exit``.
    Matching ``trade.entry_time`` (the signal bar) against the stored
    ``entry_ts`` rejects the phantom-entry case: an entry the engine never
    filled leaves stale markers behind, and without this the *older* unrelated
    stop would revive an arm the strategy no longer owns.
    """
    for trade in reversed(ctx.state.portfolio.trades):
        if trade.symbol != sym or trade.status == TradeStatus.open:
            continue
        stopped = trade.close_reason == "sl" or trade.close_reason is TradeExitReason.sl
        return bool(stopped) and trade.entry_time == entry_ts
    return False


def _rearm_after_stop(ctx: StrategyContext, sym: str, state: _State) -> _State:
    """Revive the arm behind a position the engine bracket closed on its stop.

    Called only when flat with a stale ``entry_px`` (a bracket close bypasses
    ``_reset_exit``). A stop on *this* entry (``entry_ts`` match) restores the
    consumed direction and arm age so the arm timeout keeps governing its
    lifetime; any other exit, and any stop belonging to an older position, just
    clears.
    """
    cleared = _clear_entry(state)
    # ``_seed_entry_state`` sets entry_px and entry_ts together; both gate this.
    assert state.entry_ts is not None
    if not _last_exit_was_stop(ctx, sym, state.entry_ts):
        return cleared
    assert state.entry_dir in (-1, 1)
    assert state.entry_arm_age >= 0
    return replace(cleared, armed=state.entry_dir, age=state.entry_arm_age)


def _flip_fallback(
    ctx: StrategyContext, sym: str, p: Params, state: _State, is_long: bool
) -> _State:
    """EMA flip exit for a direction whose chandelier is disabled; else 0 streak."""
    if (p.chand_long_mult if is_long else p.chand_short_mult) > 0.0:
        return replace(state, flip_streak=0)
    aligned = _aligned(ctx, sym, p)
    opposing = (is_long and aligned < 0) or (not is_long and aligned > 0)
    streak = state.flip_streak + 1 if opposing else 0
    if opposing and streak >= p.flip_confirm:
        ctx.close(sym, reason="vix_poc: EMA alignment flipped")
        return _reset_exit(state)
    return replace(state, flip_streak=streak)


def _position_bar(
    ctx: StrategyContext,
    p: Params,
    sym: str,
    state: _State,
    close: float,
    pos: Position,
    bar_high: float,
    bar_low: float,
    atr: float,
    z: float | None = None,
) -> _State:
    """One in-position bar: trail, chandelier, time-stop, then mode fallback."""
    assert state.armed == 0
    is_long = pos.type == ActionType.long
    state = replace(state, hold_bars=state.hold_bars + 1)
    state, hit = _mfe_trail(state, p, close, is_long)
    if hit:
        ctx.close(sym, reason="vix_poc: MFE giveback trail")
        return _reset_exit(state)
    state, hit = _chandelier(state, p, close, bar_high, bar_low, atr, is_long)
    if hit:
        ctx.close(sym, reason="vix_poc: ATR chandelier exit")
        return _reset_exit(state)
    # Time-stop sits after bracket/trail/chandelier and before the fallback;
    # the MFE gate is inert at time_stop_mfe_atr == 0.
    if p.time_stop_mfe_atr > 0.0:
        state = _advance_peak_mfe(state, bar_high, bar_low, is_long)
    if p.time_stop_bars > 0 and state.hold_bars > p.time_stop_bars:
        assert state.entry_px > 0.0
        underwater = close < state.entry_px if is_long else close > state.entry_px
        stale = p.time_stop_mfe_atr <= 0.0 or (state.peak_mfe_atr < p.time_stop_mfe_atr)
        if underwater and stale:
            ctx.close(sym, reason="vix_poc: time_stop")
            return _reset_exit(state)
    if p.entry_mode == "mr":
        if z is not None:
            assert np.isfinite(z)
            if z >= 0.0 if is_long else z <= 0.0:
                ctx.close(sym, reason="vix_poc: MR z normalize")
                return _reset_exit(state)
        return replace(state, flip_streak=0)
    return _flip_fallback(ctx, sym, p, state, is_long)


def _entry_bar(
    ctx: StrategyContext,
    p: Params,
    sym: str,
    state: _State,
    close: float,
    z: float | None,
    vix_rank: float | None,
    in_band: bool,
) -> tuple[_State, tuple[int, float] | None]:
    """Arm update plus gated entry signal; every gate defers, none cancels.

    Returns ``(post_arm_state, (direction, atr) | None)``. The caller emits the
    cohort after every symbol is scanned so same-bar entries can be scaled
    uniformly by the structural cash budget.
    """
    state = _advance_arm(state, z, in_band, p)
    # MR mode needs no EMA read: confirmation is unconditional there.
    aligned = _aligned(ctx, sym, p) if p.entry_mode == "ema" else 0
    atr = float(ctx.ta.atr(sym, _ATR_PERIOD).last())
    if (
        state.armed == 0
        or not in_band
        or (p.entry_mode == "ema" and aligned != state.armed)
        or not (np.isfinite(atr) and atr > 0.0)
    ):
        return state, None
    # EMA-gap gate (off at 0): thin EMA separation defers entry.
    if not _ema_gap_ok(ctx, sym, p, atr):
        return state, None
    return state, (state.armed, atr)


def _emit_cohort(
    ctx: StrategyContext,
    p: Params,
    pending: list[tuple[str, _State, int, float, float | None, float]],
) -> None:
    """Emit every same-bar entry, scaled to the structural cash-budget cap.

    Planned notional is compared to ``_CASH_CAP`` times signal-bar free cash
    and the whole cohort is scaled by one factor when it exceeds that budget,
    so cohort ordering cannot decide who gets funded. Next-bar-open fills,
    friction/commission and the engine's own sizing remain the authority, so
    headroom is empirical -- not a guarantee of zero engine Scaled/Rejected.
    Entries with zero funded size keep their arm unconsumed (may enter later).
    """
    if not pending:
        return
    states: dict[str, _State] = ctx.shared.setdefault(_STATE_KEY, {})
    equity = ctx.current_equity()
    if not (np.isfinite(equity) and equity > 0.0):
        return
    plans: list[tuple[str, _State, int, float, float | None, float, float, float]] = []
    for sym, state, direction, atr, vix_rank, close in pending:
        px = ctx.price(sym)
        if not (np.isfinite(px) and px > 0.0):
            continue
        size = _base_size(ctx, p, sym, direction, atr, vix_rank, px)
        plans.append((sym, state, direction, atr, vix_rank, close, px, size))
    if not plans:
        return
    total = sum(plan[7] for plan in plans) * equity
    budget = max(0.0, float(ctx.state.portfolio.cash)) * _CASH_CAP
    scale = budget / total if total > 0.0 and total > budget else 1.0
    if scale <= 0.0:
        return
    for sym, state, direction, atr, vix_rank, close, px, size in plans:
        eff = size * scale
        if eff <= 0.0 or round(eff * equity / px, 4) <= 0.0:
            continue
        _enter(ctx, sym, p, direction, atr, vix_rank, size=eff)
        states[sym] = _seed_entry_state(ctx, sym, state, close, atr)


def _seed_entry_state(
    ctx: StrategyContext,
    sym: str,
    state: _State,
    close: float,
    atr: float,
) -> _State:
    """Entry-bar state: consume the arm, seed MFE/chandelier from this bar."""
    bars = ctx.ohlcv(sym)
    # Seed chandelier extremes with the entry bar itself (closed at signal
    # time); later bars extend them in _chandelier.
    hi, lo = float(bars.high.last()), float(bars.low.last())
    assert state.armed in (-1, 1)
    return replace(
        state,
        armed=0,
        age=0,
        flip_streak=0,
        hold_bars=0,
        entry_px=float(close),
        entry_atr=atr,
        peak_mfe_atr=0.0,
        extreme_high=hi,
        extreme_low=lo,
        entry_dir=state.armed,
        entry_arm_age=state.age,
        entry_ts=ctx.timestamp,
    )


def _position_state(
    ctx: StrategyContext,
    p: Params,
    sym: str,
    state: _State,
    close: float,
    pos: Position,
    z: float | None,
) -> _State:
    """One in-position bar: feed this bar's high/low/ATR into ``_position_bar``."""
    bars = ctx.ohlcv(sym)
    return _position_bar(
        ctx,
        p,
        sym,
        state,
        close,
        pos,
        float(bars.high.last()),
        float(bars.low.last()),
        float(ctx.ta.atr(sym, _ATR_PERIOD).last()),
        z,
    )


def _process(
    ctx: StrategyContext,
    p: Params,
    sym: str,
    snap: object,
    pending: list[tuple[str, _State, int, float, float | None, float]],
) -> None:
    """One symbol, one bar: refresh distance/z, arm, exit-or-enter."""
    poc = getattr(snap, "poc", None)
    if poc is None or not np.isfinite(float(poc)) or float(poc) <= 0:
        return
    assert getattr(snap, "ready", False)
    states: dict[str, _State] = ctx.shared.setdefault(_STATE_KEY, {})
    state = states.get(sym) or _State()
    close = ctx.ohlcv(sym).close.last()
    assert np.isfinite(close)
    dist = (close - float(poc)) / float(poc)
    z_raw = _distance_z(state.dists, dist, p.z_window)
    # A missing raw z breaks the smoothing window (fail closed, no stale mean).
    zs = (state.zs + (z_raw,))[-p.z_smooth :] if z_raw is not None else ()
    z = _smooth_z(zs, p.z_smooth)
    state = replace(state, dists=(state.dists + (dist,))[-p.z_window :], zs=zs)
    if ctx.phase == "warmup":
        states[sym] = state
        return
    vix_rank = _vix_rank(ctx)
    in_band = vix_rank is not None and bool(p.vix_rank_min <= vix_rank < p.vix_rank_max)
    pos = ctx.position(sym)
    if pos is not None:
        # Arm only when flat: an open position suppresses arm triggers so no
        # setup is carried over the hold.
        states[sym] = _position_state(ctx, p, sym, state, float(close), pos, z)
        return
    # Stale entry markers are a bracket (SL/TP) close the engine made without
    # the strategy seeing it; scan the trade log only on that flat path.
    if p.rearm_after_stop and state.entry_px > 0.0:
        state = _rearm_after_stop(ctx, sym, state)
    next_state, entry = _entry_bar(
        ctx, p, sym, state, float(close), z, vix_rank, in_band
    )
    states[sym] = next_state
    if entry is not None:
        direction, atr = entry
        pending.append((sym, next_state, direction, atr, vix_rank, float(close)))


@strategy(stateful=True)
def on_candle(ctx: StrategyContext) -> None:
    """Per-bar loop: advance each symbol's profile, then arm/exit/enter."""
    p: Params = ctx.params
    _check_params(p)
    profs: dict[str, OnlineVP] = ctx.shared.setdefault(_VP_KEY, {})
    pending: list[tuple[str, _State, int, float, float | None, float]] = []
    for sym in ctx.symbols:
        if sym.startswith("GATE_"):
            continue  # synthetic macro series: fed for gates, never traded
        prof = profs.get(sym)
        if prof is None:
            prof = OnlineVP(
                num_bins=_VP_BINS, window=p.vp_window, warmup_bars=p.vp_window
            )
            profs[sym] = prof
        snap = prof.observe(ctx.state, sym, ctx.interval)
        if not getattr(snap, "ready", False):
            continue
        _process(ctx, p, sym, snap, pending)
    _emit_cohort(ctx, p, pending)


def _replay_profiles(df: pd.DataFrame, p: Params) -> list[VolumeProfileSnapshot]:
    """Per-bar snapshots exactly as ``OnlineVP.observe`` fed them live.

    Fed only the prior bar before each snap, so bar T's profile is the
    prior-bars-only profile ``_process`` armed/entered from -- no lookahead.
    """
    prof = OnlineVolumeProfile(
        num_bins=_VP_BINS, window=p.vp_window, warmup_bars=p.vp_window
    )
    lows = df["low"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    vols = df["volume"].to_numpy(dtype=float)
    snaps: list[VolumeProfileSnapshot] = []
    for i in range(len(df)):
        snaps.append(
            prof.snapshot()
            if i == 0
            else prof.observe(
                float(lows[i - 1]), float(highs[i - 1]), float(vols[i - 1])
            )
        )
    assert len(snaps) == len(df)
    return snaps


def _sparse_ts(
    df: pd.DataFrame, values: list[float | None]
) -> tuple[tuple[int, float], ...]:
    """Bar values -> ``((ms_epoch, value), ...)`` with ``None`` rows dropped."""
    index = df.index
    assert len(index) == len(values)
    out: list[tuple[int, float]] = []
    for ts, val in zip(index, values):
        if val is not None and np.isfinite(val):
            out.append((ms(ts), float(val)))
    return tuple(out)


def _z_series(
    df: pd.DataFrame, snaps: list[VolumeProfileSnapshot], p: Params
) -> tuple[tuple[int, float], ...]:
    """Smoothed distance z per bar, mirroring ``_process`` exactly."""
    closes = df["close"].to_numpy(dtype=float)
    dists: list[float] = []
    raw: tuple[float, ...] = ()
    zs: list[float | None] = []
    for i, snap in enumerate(snaps):
        if not snap.ready or snap.poc is None or snap.poc <= 0:
            zs.append(None)
            continue
        dist = (float(closes[i]) - float(snap.poc)) / float(snap.poc)
        z_raw = _distance_z(tuple(dists), dist, p.z_window)
        raw = (raw + (z_raw,))[-p.z_smooth :] if z_raw is not None else ()
        zs.append(_smooth_z(raw, p.z_smooth))
        dists = (dists + [dist])[-p.z_window :]
    return _sparse_ts(df, zs)


def _entry_profiles(
    ctx: StrategyContext, df: pd.DataFrame, snaps: list[VolumeProfileSnapshot], sym: str
) -> tuple[tuple[Profile, ...], tuple[Marker, ...]]:
    """Anchored profile + POC marker at each entry bar for ``sym``."""
    by_ts = {ms(ts): snap for ts, snap in zip(df.index, snaps)}
    profiles: list[Profile] = []
    markers: list[Marker] = []
    for trade in ctx.state.portfolio.trades:
        if trade.symbol != sym or trade.position not in (
            ActionType.long,
            ActionType.short,
        ):
            continue
        ts = ms(trade.entry_time)
        snap = by_ts.get(ts)
        if snap is None or not snap.ready or snap.poc is None:
            continue
        kind = "long" if trade.position == ActionType.long else "short"
        bins = tuple(
            (float(price), float(vol))
            for price, vol in zip(snap.bin_price, snap.volume)
            if np.isfinite(price) and np.isfinite(vol) and vol > 0
        )
        assert bins
        profiles.append(Profile(ts=ts, bins=bins, poc=float(snap.poc), kind=kind))
        markers.append(Marker(ts=ts, price=float(snap.poc), kind="signal"))
    return tuple(profiles), tuple(markers)


def plot(ctx: StrategyContext, params: Params) -> PlotSpec:
    """Post-run chart spec: POC/VA levels, arming z, per-entry profiles."""
    _check_params(params)
    sym = ctx.candle.symbol
    df = ctx.state.candles.get((sym, ctx.interval))
    if df is None or len(df) <= params.vp_window:
        return PlotSpec()
    snaps = _replay_profiles(df, params)
    profiles, markers = _entry_profiles(ctx, df, snaps, sym)
    levels: list[Overlay] = []
    for name, attr in (("poc", "poc"), ("vah", "vah"), ("val", "val")):
        vals = [
            float(getattr(s, attr)) if getattr(s, attr) is not None else None
            for s in snaps
        ]
        levels.append(
            Overlay(
                _sparse_ts(df, vals), f"{name} vp{params.vp_window}", "line", "price"
            )
        )
    panel = Panel(
        _z_series(df, snaps, params),
        "poc dist z (smoothed)",
        (0.0, -float(params.arm_z), float(params.arm_z)),
    )
    return PlotSpec(
        overlays=tuple(levels), panels=(panel,), markers=markers, profiles=profiles
    )
