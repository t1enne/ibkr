"""VIX-gated POC-stretch arming with EMA confirmation -- long and short.

VIX is read through ``ctx.macro.vix``, cursor-safe and lagged one session
intraday. Per bar and per symbol:
1. ARMING. POC from the prior-bars profile; distance ``(close - POC) / POC``
   is z-scored against its trailing prior window and smoothed. Smoothed
   z <= ``-arm_z`` arms long, >= ``+arm_z`` short.
2. VOL BAND. Arming and entry require the VIX rank inside
   ``[vix_rank_min, vix_rank_max)``; leaving the band defers entry.
3. ENTRY. An armed bar with EMA alignment opens with ATR-multiple absolute
   SL/TP legs; arming only happens flat.
4. INVALIDATION. An arm dies when z crosses back past zero, on the opposite
   trigger, or after ``arm_timeout_bars`` bars (zero disables).
Exits, per bar in order: SL/TP bracket, pure time-stop, then EMA flip. Frozen
per-symbol state lives in ``ctx.shared``, minted per run.

PORT (downsample): ONE venue-agnostic module -- an intraday base runs the SAME
daily rules with the base bar only timing the fill. Daily rules are gated by
``_new_daily_bucket`` to once per completed daily bucket; the bracket legs
are absolute prices and keep firing intrabar on the base grid. A daily base
venue reads the base feed directly (``_state_interval`` is None). Archetype:
Mean Reversion.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import pandas as pd

from src.bt.state import ActionType, Position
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
# Signal read interval. ``_state_interval`` returns ``None`` (the base feed)
# when ``bars[0]`` is itself daily, else this completed-bucket feed.
_SIGNAL_INTERVAL = "1d"
_BASE_INTERVAL_1D = "1d"

_VP_KEY = "vix_poc_profiles"
_STATE_KEY = "vix_poc_state"
# Structural constants (not fitted degrees of freedom worth sweeping).
_VP_BINS = 50
_ATR_PERIOD = 14
_VIX_RANK_WINDOW = 250  # calendar-grid rows behind the rank (see _vix_rank)
_VIX_MIN_PRINTS = 60  # minimum grid rows before the rank gates anything
_VIX_HI_SPLIT = 0.75  # hi-VIX regime = rank >= split, for the bracket mults
_CASH_CAP = 0.95  # structural cohort headroom vs signal-bar free cash
_H1_SIZE_FLOOR = 0.25  # lowest hourly damping factor (keeps the arm consumable)


@dataclass(frozen=True)
class Params(StrategyParams):
    vp_window: int = 100  # POC lookback in base bars
    z_window: int = 100  # prior distances behind the z-score mean/std
    z_smooth: int = 5  # rolling-mean window over raw z (current bar included)
    arm_z: float = 1.0  # symmetric arming threshold, z units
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
    flip_confirm: int = 3  # opposing-EMA bars needed to flip-exit
    arm_timeout_bars: int = 48  # zero disables arm expiry
    # Pure time-stop, off at 0: exit when hold_bars exceeds this AND the
    # position is underwater vs entry_px.
    time_stop_bars: int = 0
    # Realised-accruals quality tilt strength (0 = off, neutral), applied by
    # ``fund_score`` (inverted sign, conserved-mean normalised).
    accruals_tilt: float = 0.0
    # Entry-base-bar range -> size damping, off at 0, on either venue:
    # grades the entry instead of vetoing it.
    h1_size_k: float = 0.0
    # Short-side regime TP and SL bracket mults (1.0 = centre); hi = rank >=
    # _VIX_HI_SPLIT, long brackets always use 1.0.
    tp_short_lo_mult: float = 1.0
    tp_short_hi_mult: float = 1.0
    sl_short_hi_mult: float = 1.0


@dataclass(frozen=True)
class _State:
    """Per-symbol cross-call state: armed direction, age, distance history."""

    armed: int = 0  # +1 long-armed, -1 short-armed, 0 flat
    age: int = 0  # bars since armed (valid while armed != 0)
    dists: tuple[float, ...] = ()  # trailing relative POC distances, capped
    zs: tuple[float, ...] = ()  # trailing raw z values, capped at z_smooth
    flip_streak: int = 0  # consecutive opposing-alignment bars in position
    entry_px: float = 0.0  # signal close at entry (time-stop origin)
    hold_bars: int = 0  # bars since entry (entry bar excluded)
    #: Visible signal-feed count at the last base bar -- the once-per-bucket
    #: guard baseline. Only consulted when the read is an HTF feed.
    daily_count: int | None = None


def _state_interval(ctx: StrategyContext) -> str | None:
    """Signal read interval; ``None`` is the daily venue's base feed."""
    return None if ctx.interval == _BASE_INTERVAL_1D else _SIGNAL_INTERVAL


def _is_htf(ctx: StrategyContext) -> bool:
    """True when the SIGNAL reads a higher-timeframe feed (base bar = fill only)."""
    return _state_interval(ctx) is not None


def _new_daily_bucket(
    ctx: StrategyContext, holder: dict[str, _State], sym: str, n_signal: int
) -> bool:
    """True on the first base bar of a newly COMPLETED daily bucket.

    Always True on the daily venue; on an intraday base the visible daily
    count increments by one per closed daily bucket.
    """
    if not _is_htf(ctx):
        return True
    state = holder.get(sym) or _State()
    last = state.daily_count
    if last is None:  # first base bar this run processed for ``sym``
        holder[sym] = replace(state, daily_count=n_signal)
        return False
    holder[sym] = replace(state, daily_count=max(last, n_signal))
    return n_signal > last


def _check_params(p: Params) -> None:
    """Fail fast on a mis-authored config rather than trading nonsense."""
    assert p.vp_window > 0 and p.z_window > 1 and p.z_smooth >= 1
    assert p.arm_z > 0 and p.ema_fast >= 1 and p.ema_slow > p.ema_fast
    assert p.flip_confirm >= 1 and p.arm_timeout_bars >= 0 and p.time_stop_bars >= 0
    assert p.h1_size_k >= 0.0
    assert 0.0 <= p.vix_rank_min < p.vix_rank_max <= 1.0
    assert 0.0 <= p.risk_pct <= 1.0
    # ``size`` matters only on the fixed-size path; risk_pct replaces it.
    if p.risk_pct == 0.0:
        assert 0.0 < p.size <= 1.0
    assert p.sl_atr > 0 and p.tp_atr > 0
    assert (
        p.tp_short_lo_mult > 0.0
        and p.tp_short_hi_mult > 0.0
        and p.sl_short_hi_mult > 0.0
    )


def _vix_rank(ctx: StrategyContext) -> float | None:
    """Trailing VIX rank; None on thin/missing history (fail closed)."""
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


def _aligned(ctx: StrategyContext, sym: str, p: Params, si: str | None) -> int:
    """+1 fast above slow, -1 fast below slow, 0 equal -- EMA confirmation."""
    fast = ctx.ta.ema(sym, p.ema_fast, interval=si).last()
    slow = ctx.ta.ema(sym, p.ema_slow, interval=si).last()
    assert np.isfinite(fast) and np.isfinite(slow)
    return 1 if fast > slow else (-1 if fast < slow else 0)


def _h1_size_mult(ctx: StrategyContext, p: Params, sym: str, atr: float) -> float:
    """Entry-base-bar size damping; 1.0 when off. Damps by the base bar's
    range over ``atr`` (the signal-interval ATR); applies on either venue.
    """
    if p.h1_size_k <= 0.0:
        return 1.0
    assert np.isfinite(atr) and atr > 0.0
    bars = ctx.ohlcv(sym, None)
    rng = float(bars.high.last()) - float(bars.low.last())
    assert np.isfinite(rng) and rng >= 0.0
    raw = rng / atr
    return min(1.0, max(_H1_SIZE_FLOOR, 1.0 - raw / p.h1_size_k))


def _bracket_mult(
    p: Params, direction: int, vix_rank: float | None, leg: Literal["sl", "tp"]
) -> float:
    """SL/TP multiplier by direction x entry-time VIX regime; 1.0 if neutral.

    Shorts only, split at ``_VIX_HI_SPLIT``; long brackets and a missing rank
    stay at 1.0.
    """
    assert direction in (-1, 1)
    if direction > 0 or vix_rank is None or not np.isfinite(vix_rank):
        return 1.0
    hi = vix_rank >= _VIX_HI_SPLIT
    if leg == "tp":
        return float(p.tp_short_hi_mult if hi else p.tp_short_lo_mult)
    return float(p.sl_short_hi_mult if hi else 1.0)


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
        size = min(1.0, size * fund_score(ctx, "accruals", p.accruals_tilt, sym))
    size = min(1.0, size * _h1_size_mult(ctx, p, sym, atr))
    assert np.isfinite(px) and px > 0.0 and 0.0 < size <= 1.0
    return size


def _enter(
    ctx: StrategyContext,
    sym: str,
    p: Params,
    direction: int,
    atr: float,
    vix_rank: float | None,
    size: float,
    px: float,
) -> None:
    """Open in ``direction`` with ATR-multiple absolute SL/TP legs.

    ``px`` is the signal-bar close the bracket is anchored on; the fill is
    timed by the engine on the next base bar's open.
    """
    sl_mult = _bracket_mult(p, direction, vix_rank, "sl")
    assert sl_mult > 0.0 and px > 0 and atr > 0
    assert 0.0 < size <= 1.0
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
        reason=f"vix_poc {side}: armed + EMA aligned",
    )


def _clear_entry(state: _State) -> _State:
    """Drop every per-entry marker, keeping the arming fields untouched."""
    return replace(state, flip_streak=0, entry_px=0.0, hold_bars=0)


def _flip_fallback(
    ctx: StrategyContext,
    sym: str,
    p: Params,
    state: _State,
    is_long: bool,
    si: str | None,
) -> _State:
    """EMA flip exit after ``flip_confirm`` opposing bars, else advance streak."""
    aligned = _aligned(ctx, sym, p, si)
    opposing = (is_long and aligned < 0) or (not is_long and aligned > 0)
    streak = state.flip_streak + 1 if opposing else 0
    if opposing and streak >= p.flip_confirm:
        ctx.close(sym, reason="vix_poc: EMA alignment flipped")
        return _clear_entry(state)
    return replace(state, flip_streak=streak)


def _position_bar(
    ctx: StrategyContext,
    p: Params,
    sym: str,
    state: _State,
    close: float,
    pos: Position,
    si: str | None,
) -> _State:
    """One in-position bar: time-stop, then the EMA flip fallback."""
    assert state.armed == 0
    is_long = pos.type == ActionType.long
    state = replace(state, hold_bars=state.hold_bars + 1)
    if p.time_stop_bars > 0 and state.hold_bars > p.time_stop_bars:
        assert state.entry_px > 0.0
        underwater = close < state.entry_px if is_long else close > state.entry_px
        if underwater:
            ctx.close(sym, reason="vix_poc: time_stop")
            return _clear_entry(state)
    return _flip_fallback(ctx, sym, p, state, is_long, si)


def _entry_bar(
    ctx: StrategyContext,
    p: Params,
    sym: str,
    state: _State,
    z: float | None,
    in_band: bool,
    si: str | None,
) -> tuple[_State, tuple[int, float] | None]:
    """Arm update plus gated entry signal; every gate defers, none cancels.

    Returns ``(post_arm_state, (direction, atr) | None)``.
    """
    state = _advance_arm(state, z, in_band, p)
    aligned = _aligned(ctx, sym, p, si)
    atr = float(ctx.ta.atr(sym, _ATR_PERIOD, interval=si).last())
    if (
        state.armed == 0
        or not in_band
        or aligned != state.armed
        or not (np.isfinite(atr) and atr > 0.0)
    ):
        return state, None
    return state, (state.armed, atr)


Pending = tuple[str, _State, int, float, float | None, float]


def _emit_cohort(
    ctx: StrategyContext,
    p: Params,
    pending: list[Pending],
) -> None:
    """Emit every same-bar entry, scaled to the structural cash-budget cap.

    One factor scales the whole cohort when its planned notional exceeds
    ``_CASH_CAP`` times free cash, so cohort ordering cannot decide funding.
    Entries with zero funded size keep their arm unconsumed.
    """
    if not pending:
        return
    states: dict[str, _State] = ctx.shared.setdefault(_STATE_KEY, {})
    equity = ctx.current_equity()
    if not (np.isfinite(equity) and equity > 0.0):
        return
    plans: list[tuple[str, _State, int, float, float | None, float, float]] = []
    for sym, state, direction, atr, vix_rank, close in pending:
        # Signal-feed close: the anchor the original brackets off. Never the
        # base bar's close, which on an intraday grid is a partly-formed day.
        px = float(close)
        if not (np.isfinite(px) and px > 0.0):
            continue
        size = _base_size(ctx, p, sym, direction, atr, vix_rank, px)
        plans.append((sym, state, direction, atr, vix_rank, px, size))
    if not plans:
        return
    total = sum(plan[6] for plan in plans) * equity
    budget = max(0.0, float(ctx.state.portfolio.cash)) * _CASH_CAP
    scale = budget / total if total > 0.0 and total > budget else 1.0
    if scale <= 0.0:
        return
    for sym, state, direction, atr, vix_rank, px, size in plans:
        eff = size * scale
        if eff <= 0.0 or round(eff * equity / px, 4) <= 0.0:
            continue
        _enter(ctx, sym, p, direction, atr, vix_rank, size=eff, px=px)
        states[sym] = _seed_entry_state(state, px)


def _seed_entry_state(state: _State, close: float) -> _State:
    """Entry-bar state: consume the arm and seed the time-stop origin."""
    assert state.armed in (-1, 1)
    return replace(
        state,
        armed=0,
        age=0,
        flip_streak=0,
        hold_bars=0,
        entry_px=float(close),
    )


def _process(
    ctx: StrategyContext,
    p: Params,
    sym: str,
    snap: VolumeProfileSnapshot,
    pending: list[Pending],
    si: str | None,
) -> None:
    """One symbol, one bar: refresh distance/z, arm, exit-or-enter."""
    poc = snap.poc
    if poc is None or not np.isfinite(float(poc)) or float(poc) <= 0:
        return
    assert snap.ready
    states: dict[str, _State] = ctx.shared.setdefault(_STATE_KEY, {})
    state = states.get(sym) or _State()
    close = ctx.ohlcv(sym, si).close.last()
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
        states[sym] = _position_bar(ctx, p, sym, state, float(close), pos, si)
        return
    next_state, entry = _entry_bar(ctx, p, sym, state, z, in_band, si)
    states[sym] = next_state
    if entry is not None:
        direction, atr = entry
        pending.append((sym, next_state, direction, atr, vix_rank, float(close)))


@strategy(stateful=True)
def on_candle(ctx: StrategyContext) -> None:
    """Per-bar loop: one DAILY bucket at a time; the base bar times the fill.

    Daily rules run only on the first base bar of a newly COMPLETED daily
    bucket (``_new_daily_bucket``); between buckets only the engine's absolute
    bracket SL/TP legs fire intrabar.
    """
    p: Params = ctx.params
    _check_params(p)
    si = _state_interval(ctx)
    feed = si or ctx.interval
    profs: dict[str, OnlineVP] = ctx.shared.setdefault(_VP_KEY, {})
    holders: dict[str, _State] = ctx.shared.setdefault(_STATE_KEY, {})
    pending: list[Pending] = []
    for sym in ctx.symbols:
        if sym.startswith("GATE_"):
            continue  # macro gauge series: fed for gates, never traded
        n_sig = len(ctx.ohlcv(sym, si).close)
        new_bucket = _new_daily_bucket(ctx, holders, sym, n_sig)
        if _is_htf(ctx) and not new_bucket:
            # Daily rules wait for the closed bucket; between buckets only
            # the engine's absolute SL/TP legs run.
            continue
        if n_sig == 0:
            continue
        prof = profs.get(sym)
        if prof is None:
            prof = OnlineVP(
                num_bins=_VP_BINS, window=p.vp_window, warmup_bars=p.vp_window
            )
            profs[sym] = prof
        snap = prof.observe(ctx.state, sym, feed)
        if not snap.ready:
            continue
        _process(ctx, p, sym, snap, pending, si)
    _emit_cohort(ctx, p, pending)


def _replay_profiles(df: pd.DataFrame, p: Params) -> list[VolumeProfileSnapshot]:
    """Per-bar snapshots exactly as ``OnlineVP.observe`` fed them live.

    Fed only the prior bar before each snap -- no lookahead.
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
    sig_iv = _state_interval(ctx) or ctx.interval
    df = ctx.state.candles.get((sym, sig_iv))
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
