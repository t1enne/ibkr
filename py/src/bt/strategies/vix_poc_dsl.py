"""VIX-gated POC-stretch arming with EMA confirmation -- long and short, hourly.

Replacement for the deleted entropy-breakdown strategy: the entropy regime
gate is gone, the VIX percentile band takes its place. No candle symbol carries
the VIX in this repo (the candle DB has none), so the FRED VIX print series is
read through ``ctx.macro.vix`` -- cursor-safe, lagged one session on intraday
bars -- exactly as the other macro-gated strategies read it.

Signal pipeline, per bar and per symbol:

1. ARMING. The point of control (POC) comes from the rolling volume profile
   over the prior bars only (``OnlineVP`` never sees the current bar). The
   relative distance ``(close - POC) / POC`` is z-scored against its own
   trailing prior window, and that raw z is smoothed as the rolling mean
   over the last ``z_smooth`` bars (current bar included; no arm until
   ``z_smooth`` raw z values exist). A smoothed z at or below ``-arm_z``
   arms a long (price stretched below the profile's fair price); a
   smoothed z at or above
   ``+arm_z`` arms a short. Symmetric by construction -- no fitted
   asymmetry.
2. VIX BAND. Arming is only honoured while the VIX trailing rank sits inside
   ``[vix_rank_min, vix_rank_max)``: an elevated-volatility regime, refusing
   both dead-calm tape and the crash tail. The band edges are the dynamic
   params, in the style of the vwatr family (a percentile band over a
   structural window, level-free across decades); the window and the
   minimum-history guard are structural constants. The same band check also
   gates entry (point 3): an arm formed inside the band but whose rank has
   since left it does not enter until the rank is back inside the band. The
   arm itself persists while the band is out of range -- it still dies by
   the invalidation rules in point 4 -- so the entry may simply be deferred
   to a later bar, not cancelled.
3. ENTRY (``entry_mode``). ``"ema"`` (default): the first bar, while armed,
   on which the fast EMA is aligned with the armed direction (fast above
   slow for a long, below for a short -- alignment subsumes the crossover
   bar) and the VIX rank is inside the band. ``"mr"`` (pure mean
   reversion): no EMA confirmation -- the confirmation predicate is True,
   so entry fires on the first bar the arm machine is armed, flat, and the
   VIX rank is inside the band (usually the arm bar itself). Everything
   else about arming is unchanged in MR mode: an arm formed in-band whose
   VIX rank has left the band defers entry (arm persists, dies by the
   point-4 invalidation/timeout as usual), it is not cancelled. Entry
   carries ATR-multiple SL/TP as absolute prices. Arming only
   happens while flat: a position being open suppresses new arm triggers
   entirely (they create no carried-over arm), arming resumes from the
   bars after the position closes, and the arm that produced the current
   position is consumed at entry.
4. INVALIDATION. An armed state dies when the smoothed distance z crosses
   back past zero (the stretch has already mean-reverted), on the opposite
   arm trigger,
   or after ``arm_timeout_bars`` bars (zero disables expiry). Checked
   before entry on the bar.

Exits, per bar in order: engine SL/TP bracket (always live), then the
MFE giveback trail when enabled (``mfe_trail_pct``, zero off), then the
ATR chandelier trailing exit (when its multiplier is > 0), then the
pure time-stop (``time_stop_bars``, zero off: hold exceeds it and
underwater vs entry; ``time_stop_mfe_atr`` > 0 further requires peak
MFE (high/low vs entry, entry-ATR units) below it), then the mode fallback. EMA mode fallback: only for a direction whose
chandelier multiplier is zero -- the EMA flip exit (``flip_confirm``
consecutive opposing-alignment bars). MR mode fallback (replaces the
flip exit entirely; flip streak stays inactive/reset): MR
normalization -- the smoothed z crosses back through 0 (long: z >= 0;
short: z <= 0), closing at that bar's close. The entry-time SL/TP legs
stay live throughout as hard engine brackets in both modes. The chandelier tracks the extreme bar high (long)
or low (short) since entry, including the current bar, and exits at
the bar close when price has retraced ``chand_long_mult`` (long) or
``chand_short_mult`` (short) current-bar ATRs from that extreme.
The multipliers are separate params so the two directions trail
independently; a zero multiplier disables the chandelier for that
direction and retains the flip exit as its fallback. A direction
with the chandelier enabled ignores the flip streak entirely.

State lives in ``ctx.shared`` as frozen per-symbol records minted per run, so
sweep/split windows cannot bleed into each other. Warmup bars feed the
profile and the distance history but never arm or trade.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal, cast

import numpy as np
import pandas as pd

from src.bt.state import ActionType, Position
from src.bt.strategies._fund_amp import FundMetric, fund_score
from src.bt.strategies.dsl import StrategyContext, strategy
from src.bt.strategies.series import SeriesView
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
#: Structural constants (SKILL stage 0: constants, not params, where the value
#: is not a fitted degree of freedom worth sweeping per strategy).
_VP_BINS = 50
_ATR_PERIOD = 14
_MFE_TRAIL_ARM_ATR = 1.5  # favourable excursion (ATR units) arming the trail
_VIX_RANK_WINDOW = 250  # calendar-grid rows behind the rank (see _vix_in_band)
_VIX_MIN_PRINTS = 60  # minimum grid rows before the rank gates anything
_SELECT_KEY = "vix_poc_selection"
_SELECT_LOOK = 60  # trailing bars for selection $vol (structural, vwatr-like)
_VIX_HI_SPLIT = 0.75  # r25: hi-VIX regime = rank >= split (band midpoint-ish)
# Realized-vol sensor (structural constants, not fitted degrees of freedom):
# the trailing daily-return window, its annualisation, the short rank window,
# and the retained history cap.
_RV_KEY = "vix_poc_rv_sensor"
_RV_WINDOW = 20  # daily returns behind the per-symbol realized vol
_RV_TAIL = _RV_WINDOW + 1  # closes needed for those returns (current included)
_RV_ANN = 15.874507866387544  # sqrt(252): daily -> annualised vol
_RV_SHORT_RANK_WINDOW = 60  # short percentile window behind rv_sensor
_RV_HIST_CAP = 2000  # bound on the retained universe-rv history
_DYN_STR_MAX = 3.0  # widening past 1 just saturates more of the rank range


@dataclass(frozen=True)
class Params(StrategyParams):
    # POC lookback in base bars: the profile the distance is measured from.
    vp_window: int = 100
    # Prior distances behind the z-score mean/std (current bar excluded).
    z_window: int = 100
    # Rolling-mean window over raw z (current bar included) for the smoothed
    # z used to arm/invalidate. Five hourly bars damps one-bar z spikes
    # without lagging a genuine stretch by more than a few bars.
    z_smooth: int = 5
    # Symmetric arming threshold in z units (see module docstring).
    arm_z: float = 1.0
    # Entry/exit mode: "ema" = armed + EMA-aligned entry, flip fallback
    # exit (default, behaviour unchanged); "mr" = pure mean reversion:
    # enter at arm (confirmation predicate always True), exit when the
    # smoothed z normalizes through 0. The EMA pair params and
    # flip_confirm are unused in MR mode.
    entry_mode: Literal["ema", "mr"] = "ema"
    ema_fast: int = 9  # confirmation EMA, fast leg
    ema_slow: int = 21  # confirmation EMA, slow leg
    # VIX percentile band: arm and enter only while the rank is in [min, max).
    vix_rank_min: float = 0.5
    vix_rank_max: float = 0.95
    size: float = 0.10  # fraction of capital per entry (ctx.long/short size)
    sl_atr: float = 2.0  # stop distance in ATRs from the signal close
    tp_atr: float = 3.0  # target distance in ATRs from the signal close
    # ATR chandelier trailing exit, per direction: exit at the close
    # when price retraces this many current-bar ATRs from the extreme
    # bar high (long) or low (short) since entry, current bar included.
    # Zero disables the chandelier for that direction only and retains
    # the flip exit below as that direction's fallback.
    chand_long_mult: float = 3.0
    chand_short_mult: float = 3.0
    # Consecutive bars of opposing EMA alignment required to flip-exit.
    # Fallback only: honoured solely for a direction whose chandelier
    # multiplier is zero (SL/TP stay live meanwhile; counter resets when
    # alignment is back). Filtering one-bar EMA flicker matters here
    # because this is the sole trend exit on the fallback path.
    flip_confirm: int = 3
    # Bars an armed setup may wait for EMA confirmation before expiring;
    # zero disables expiry. The default preserves the prior structural
    # timeout exactly on every timeframe.
    arm_timeout_bars: int = 48
    # MFE giveback trail, off at zero: once the favourable excursion from
    # the entry close reaches _MFE_TRAIL_ARM_ATR, exit when the giveback
    # from the peak excursion reaches this fraction of the peak. Additive
    # only -- SL/TP/flip exits stay live.
    mfe_trail_pct: float = 0.0
    # Pure time-stop, off at 0: exit at bar close when hold_bars
    # (bars since entry, entry bar excluded) exceeds this AND the
    # position is underwater vs entry_px (direction-adjusted).
    time_stop_bars: int = 0
    # MFE gate on the time-stop, off at 0: when > 0 the stale exit fires
    # only if peak MFE since entry (entry-ATR units, bar high/low) is
    # below this -- i.e. the position never progressed. Zero/absent
    # leaves the pure time-stop byte-identical.
    time_stop_mfe_atr: float = 0.0
    # Dynamic sizing (off by default): cross-sectional rank of the name's
    # FCF-margin YoY change ("fcfmarg_roc" -- the closest existing cursor-safe
    # PIT metric to fcfyoy; no fcfyoy field exists) mapped through the
    # conserved-in-expectation multiplier of _fund_amp.fund_score, the repo's
    # rank->size pattern (see vwatr_div_dsl): top ranks amplify up to
    # (1+str)/mean, bottom ranks damp toward (1-str)/mean, unreadable names
    # stay neutral 1.0. Strength 0 is a no-op even with the flag on;
    # negative strength flips rank direction (top ranks damp, bottom amplify).
    dyn_size: bool = False
    # Score source for dynamic sizing (r4): "fund" = existing cross-sectional
    # fundamentals rank (dyn_fund_kind); "dist" = own-symbol |smoothed z|
    # excess over arm_z, pseudo-ranked via dyn_score_band (no cross-section
    # needed -- _process only has own-symbol z cheaply at entry); "vix" =
    # VIX trailing rank(250) pseudo-ranked inside its [min,max) gate band;
    # "rv" = realized-vol sensor's trailing percentile (rv_sensor selector,
    # already in [0,1]). dyn_fund_str is reused as the strength for all kinds
    # (|str|<=_DYN_STR_MAX, sign flips direction); larger strength saturates
    # the multiplier clamp [0.05,2.0] over more of the rank range.
    # unreadable/neutral score -> multiplier 1.0.
    dyn_score_kind: str = "fund"
    # dist pseudo-rank scale: r=clamp((|z|-arm_z)/dyn_score_band, 0, 1); at
    # |z|=arm_z r=0 (mult 1-str), at |z|>=arm_z+band r=1 (mult 1+str).
    dyn_score_band: float = 1.0
    dyn_fund_str: float = 0.0
    # _fund_amp metric to rank on. Default fcfmarg_roc (FCF-margin YoY change);
    # note the derived free_cash_flow rows go stale in the store, so at most
    # cursors that metric reads None for the whole cohort (neutral 1.0) --
    # revyoy is the closest growth metric that actually reads at cursor.
    dyn_fund_kind: str = "fcfmarg_roc"
    # --- Round17 vwatr transfers (all default OFF = gated baseline) ---
    # Cross-sectional |z_smooth| rank at entry-candidate bars only:
    # cs_floor in [0,1] skips entry (arm persists, rechecked next bar)
    # when rank < floor; dyn_cs_str amps size via clamp(1+str*(2r-1)).
    cs_floor: float = 0.0
    dyn_cs_str: float = 0.0
    # Rolling selection: OFF sentinel is select_n == 0 (static universe
    # trades as-is). When >0, every select_refresh bars keep the
    # select_n names ranked by select_input over trailing 60 bars
    # (cursor-safe, ctx.shared); entries only for in-set names.
    # select_input: "low_dollar_vol" (default, lowest median $vol) or
    # "high_dollar_vol". select_refresh<=0 treated as 1 (no hold).
    select_n: int = 0
    select_refresh: int = 126
    select_input: str = "low_dollar_vol"
    # Risk-% sizing, off at 0: fraction sized so an SL-distance loss
    # ~= risk_pct * live equity (ctx.current_equity(); fallback initial
    # capital). Dyn/CS multipliers apply AFTER this base sizing.
    risk_pct: float = 0.0
    # EMA-gap entry gate (r25), off at 0: at entry require
    # |ema_fast-ema_slow|/ATR14 >= ema_gap_min on top of alignment.
    # Failing defers entry (arm persists, rechecked next bar).
    ema_gap_min: float = 0.0
    # Regime/dir TP brackets (r25 arm2), all default 1.0 = centre.
    # VIX-lo = rank < _VIX_HI_SPLIT, hi = >= split (entry-time rank).
    tp_long_lo_mult: float = 1.0
    tp_long_hi_mult: float = 1.0
    tp_short_lo_mult: float = 1.0
    tp_short_hi_mult: float = 1.0
    # Regime/dir SL brackets (r28), mirror of TP mults, all default 1.0.
    sl_long_lo_mult: float = 1.0
    sl_long_hi_mult: float = 1.0
    sl_short_lo_mult: float = 1.0
    sl_short_hi_mult: float = 1.0
    # --- Realized-vol state sensor (feeds the "rv" dyn kind) ---
    # The sensor ranks the universe's realized vol (mean across the traded
    # symbols of each symbol's own trailing realized vol) inside its own
    # trailing history -- causal at the entry bar, ctx.shared state.
    # Which percentile forms rv_rank: the long trailing window, the short
    # one, or the higher of the two.
    rv_sensor: Literal["rank250", "rank60", "dual"] = "rank250"
    rv_rank_window: int = 250


@dataclass(frozen=True)
class _State:
    """Per-symbol cross-call state: armed direction, its age, distance history."""

    armed: int = 0  # +1 long-armed, -1 short-armed, 0 flat
    age: int = 0  # bars since armed (valid while armed != 0)
    dists: tuple[float, ...] = ()  # trailing relative POC distances, capped
    zs: tuple[float, ...] = ()  # trailing raw z values, capped at z_smooth
    flip_streak: int = 0  # consecutive opposing-alignment bars while in a position
    entry_px: float = 0.0  # signal close at entry (MFE origin; valid in position)
    entry_atr: float = 0.0  # ATR at entry, the MFE unit (valid in position)
    peak_mfe_atr: float = 0.0  # running peak favourable excursion, ATR units
    extreme_high: float = 0.0  # highest bar high since entry (chandelier)
    extreme_low: float = 0.0  # lowest bar low since entry (chandelier)
    hold_bars: int = 0  # bars since entry (entry bar excluded; valid in position)


@dataclass(frozen=True)
class _RvSym:
    """One symbol's sensor cursor: visible bar count, last close, return tail."""

    n: int = 0  # visible bars at the last sensor pass
    last: float = 0.0  # newest close seen (0.0: none yet)
    rets: tuple[float, ...] = ()  # trailing daily returns, capped at _RV_WINDOW
    rv: float = float("nan")  # realized vol from those returns (NaN until full)


@dataclass(frozen=True)
class _RvSensor:
    """Per-run sensor state: per-symbol cursors, universe vol history, ranks."""

    ts: object = None  # timestamp of the last bar the sensor consumed
    syms: tuple[_RvSym, ...] = ()  # per-symbol cursors, ctx.symbols order
    u_hist: tuple[float, ...] = ()  # trailing universe realized vol, newest last
    rank_long: float | None = None  # long-window percentile at ts (None: thin)
    rank_short: float | None = None  # short-window percentile at ts (None: thin)


def _check_params(p: Params) -> None:
    """Fail fast on a mis-authored config rather than trading nonsense."""
    assert p.vp_window > 0
    assert p.z_window > 1
    assert p.z_smooth >= 1
    assert p.flip_confirm >= 1
    assert p.chand_long_mult >= 0.0
    assert p.chand_short_mult >= 0.0
    assert p.arm_timeout_bars >= 0
    assert 0.0 <= p.mfe_trail_pct <= 1.0
    assert p.time_stop_bars >= 0
    assert p.time_stop_mfe_atr >= 0.0
    assert p.entry_mode in ("ema", "mr")
    assert abs(p.dyn_fund_str) <= _DYN_STR_MAX
    assert p.dyn_score_kind in ("fund", "dist", "vix", "rv")
    assert 0.0 <= p.cs_floor <= 1.0
    assert abs(p.dyn_cs_str) <= 2.0
    assert p.select_n >= 0
    assert p.select_refresh >= 0
    assert p.select_input in ("low_dollar_vol", "high_dollar_vol")
    assert 0.0 <= p.risk_pct <= 1.0
    assert p.dyn_score_band > 0
    assert p.ema_gap_min >= 0.0
    assert p.rv_sensor in ("rank250", "rank60", "dual")
    assert 1 < p.rv_rank_window <= _RV_HIST_CAP
    assert p.tp_long_lo_mult > 0.0
    assert p.tp_long_hi_mult > 0.0
    assert p.tp_short_lo_mult > 0.0
    assert p.tp_short_hi_mult > 0.0
    assert p.sl_long_lo_mult > 0.0
    assert p.sl_long_hi_mult > 0.0
    assert p.sl_short_lo_mult > 0.0
    assert p.sl_short_hi_mult > 0.0
    assert p.dyn_fund_kind in (
        "off",
        "revyoy",
        "opmarg",
        "netmargin",
        "revaccel",
        "opmargd",
        "roa",
        "accruals",
        "fcfmargin",
        "netmarg_roc",
        "fcfmarg_roc",
        "roa_roc",
    )
    assert p.arm_z > 0
    assert p.ema_fast >= 1
    assert p.ema_slow > p.ema_fast
    assert 0.0 <= p.vix_rank_min < p.vix_rank_max <= 1.0
    assert 0.0 < p.size <= 1.0
    assert p.sl_atr > 0
    assert p.tp_atr > 0


def _vix_in_band(ctx: StrategyContext, p: Params) -> bool:
    """True when the VIX rank is inside the band; False on thin history.

    A missing/thin VIX read must not silently open the gate (an absent print
    is not a vol regime), so it refuses -- the same stance as the other
    ``ctx.macro``-gated strategies. Note the rank counts rows of the
    forward-filled calendar grid behind ``ctx.macro.vix`` (roughly 172
    trading prints over 250 grid rows), not 250 prints; the minimum-history
    guard likewise counts grid rows. Semantics are as built here -- the
    guard binds on grid-row count, whatever the print count.
    """
    rank = _vix_rank(ctx)
    return rank is not None and bool(p.vix_rank_min <= rank < p.vix_rank_max)


def _vix_rank(ctx: StrategyContext) -> float | None:
    """Trailing VIX rank(250); None on thin/missing history (fail closed)."""
    vix = ctx.macro.vix
    if len(vix) < _VIX_MIN_PRINTS:
        return None
    rank = vix.rank(_VIX_RANK_WINDOW)
    assert 0.0 <= rank <= 1.0
    return float(rank)


def _rv_sensor(ctx: StrategyContext, p: Params) -> _RvSensor:
    """Advance the realized-vol sensor to the current bar, once per bar.

    Cached by timestamp in ``ctx.shared`` so the per-symbol ``on_candle``
    passes share one pass. Reads cursor-truncated closes only: the tail is
    extended by the bar the cursor has just exposed, never beyond it.
    """
    cur: _RvSensor | None = ctx.shared.get(_RV_KEY)
    ts = ctx.timestamp
    if cur is not None and cur.ts == ts:
        return cur
    base = cur if cur is not None else _RvSensor()
    nxt = _rv_step(ctx, p, base, ts)
    ctx.shared[_RV_KEY] = nxt
    assert nxt.ts == ts
    return nxt


def _rv_step(ctx: StrategyContext, p: Params, prev: _RvSensor, ts: object) -> _RvSensor:
    """One bar of the sensor (pure): per-symbol vol, universe mean, ranks."""
    syms = tuple(s for s in ctx.symbols if not s.startswith("GATE_"))
    assert len(syms) > 0
    # A changed symbol list means stale shared state (another run's shape).
    prior = prev.syms if len(prev.syms) == len(syms) else ()
    rows = tuple(
        _rv_sym_step(ctx, sym, prior[i] if prior else _RvSym())
        for i, sym in enumerate(syms)
    )
    cap = max(p.rv_rank_window, _RV_SHORT_RANK_WINDOW)
    assert 1 < cap <= _RV_HIST_CAP
    hist = (prev.u_hist + (_u_rv(rows),))[-cap:]
    assert len(hist) <= cap
    return _RvSensor(
        ts=ts,
        syms=rows,
        u_hist=hist,
        rank_long=_rv_percentile(hist, p.rv_rank_window),
        rank_short=_rv_percentile(hist, _RV_SHORT_RANK_WINDOW),
    )


def _rv_sym_step(ctx: StrategyContext, sym: str, prev: _RvSym) -> _RvSym:
    """Extend one symbol's return tail by the bars the cursor newly exposed."""
    view = ctx.ta.close(sym)
    n = len(view)
    if n == prev.n:
        return prev  # nothing new visible for this symbol
    if n == 0:
        return _RvSym(n=0)
    if n != prev.n + 1 or prev.last <= 0.0:  # first sight, or a data gap
        return _rv_sym_rebuild(view, n)
    px = float(view[n - 1])
    assert math.isfinite(px) and px > 0.0
    rets = (prev.rets + (px / prev.last - 1.0,))[-_RV_WINDOW:]
    return _RvSym(n=n, last=px, rets=rets, rv=_rv_std(rets))


def _rv_sym_rebuild(view: SeriesView, n: int) -> _RvSym:
    """Tail rebuilt from the visible closes only (first sight, or a data gap)."""
    lo = max(0, n - _RV_TAIL)
    closes = tuple(float(view[i]) for i in range(lo, n))
    assert len(closes) == min(n, _RV_TAIL)
    assert all(math.isfinite(c) and c > 0.0 for c in closes)
    rets = tuple(closes[i] / closes[i - 1] - 1.0 for i in range(1, len(closes)))
    assert len(rets) <= _RV_WINDOW
    return _RvSym(n=n, last=closes[-1], rets=rets, rv=_rv_std(rets))


def _rv_std(rets: tuple[float, ...]) -> float:
    """Annualised sample stdev of the trailing returns; NaN until the tail fills."""
    if len(rets) < _RV_WINDOW:
        return float("nan")
    tail = rets[-_RV_WINDOW:]
    assert len(tail) == _RV_WINDOW
    mean = sum(tail) / _RV_WINDOW
    var = sum((r - mean) ** 2 for r in tail) / (_RV_WINDOW - 1)
    assert var >= 0.0
    rv = math.sqrt(var) * _RV_ANN
    assert math.isfinite(rv) and rv >= 0.0
    return rv


def _u_rv(rows: tuple[_RvSym, ...]) -> float:
    """Universe realized vol: mean of the readable symbol vols; NaN if none."""
    vals = [row.rv for row in rows if math.isfinite(row.rv)]
    if not vals:
        return float("nan")
    assert len(vals) <= len(rows)
    return sum(vals) / len(vals)


def _rv_percentile(hist: tuple[float, ...], window: int) -> float | None:
    """Share of the prior trailing values strictly below the newest; None if thin.

    Reads the newest value against the ``window``-1 values behind it, so the
    current bar is the read point and nothing past it is touched.
    """
    assert window >= 2
    if len(hist) < window:
        return None
    tail = np.asarray(hist[-window:], dtype=float)
    assert tail.size == window
    if not np.all(np.isfinite(tail)):
        return None
    rank = float(np.count_nonzero(tail[:-1] < float(tail[-1])) / (window - 1))
    assert 0.0 <= rank <= 1.0
    return rank


def _rv_active(p: Params) -> bool:
    """True when the rv sensor feeds the dynamic-size multiplier."""
    return p.dyn_size and p.dyn_score_kind == "rv" and p.dyn_fund_str != 0.0


def _rv_rank(ctx: StrategyContext, p: Params) -> float | None:
    """Current-bar rv rank (sensor selector); None when the sensor is off.

    Only the "rv" dyn-size kind reads it; inactive means no read, so the
    default run never pays for the sensor. A thin/unreadable history returns
    None and the consumer stays neutral (see _dyn_mult).
    """
    if not _rv_active(p):
        return None
    sensor = ctx.shared.get(_RV_KEY)
    assert isinstance(sensor, _RvSensor), "sensor must run before any read"
    assert sensor.ts == ctx.timestamp
    if p.rv_sensor == "rank250":
        return sensor.rank_long
    if p.rv_sensor == "rank60":
        return sensor.rank_short
    assert p.rv_sensor == "dual"
    pick = [r for r in (sensor.rank_long, sensor.rank_short) if r is not None]
    return float(max(pick)) if pick else None


def _distance_z(prior: tuple[float, ...], current: float, window: int) -> float | None:
    """Z of ``current`` against the trailing prior distances; None if thin."""
    if len(prior) < window:
        return None
    hist = np.asarray(prior[-window:], dtype=float)
    assert hist.size == window
    assert np.all(np.isfinite(hist))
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
    assert len(tail) == window
    assert all(np.isfinite(v) for v in tail)
    return float(sum(tail) / window)


def _advance_arm(state: _State, z: float | None, in_band: bool, p: Params) -> _State:
    """One bar of the arming state machine on smoothed z (pure)."""
    armed, age = state.armed, state.age
    if z is not None and in_band:
        if z <= -p.arm_z and armed <= 0:
            armed, age = 1, 0
        elif z >= p.arm_z and armed >= 0:
            armed, age = -1, 0
    if (
        armed > 0
        and z is not None
        and z >= 0.0
        or armed < 0
        and z is not None
        and z <= 0.0
    ):
        armed, age = 0, 0
    if armed != 0:
        age += 1
        if p.arm_timeout_bars > 0 and age > p.arm_timeout_bars:
            armed, age = 0, 0
    assert armed in (-1, 0, 1)
    if armed == 0:
        assert age == 0
    return replace(state, armed=armed, age=age)


def _aligned(ctx: StrategyContext, sym: str, p: Params) -> int:
    """+1 fast above slow, -1 fast below slow, 0 equal -- the EMA confirmation."""
    fast = ctx.ta.ema(sym, p.ema_fast).last()
    slow = ctx.ta.ema(sym, p.ema_slow).last()
    assert np.isfinite(fast)
    assert np.isfinite(slow)
    if fast > slow:
        return 1
    if fast < slow:
        return -1
    return 0


def _ema_gap_atr(fast: float, slow: float, atr: float) -> float:
    """|fast-slow|/ATR (pure); entry-bar values only, no lookahead."""
    assert np.isfinite(fast) and np.isfinite(slow)
    assert np.isfinite(atr) and atr > 0.0
    gap = abs(fast - slow) / atr
    assert np.isfinite(gap) and gap >= 0.0
    return float(gap)


def _gap_passes(p: Params, gap_atr: float) -> bool:
    """True when EMA gap clears ema_gap_min; always True when off (0)."""
    assert np.isfinite(gap_atr) and gap_atr >= 0.0
    assert p.ema_gap_min >= 0.0
    return p.ema_gap_min <= 0.0 or gap_atr >= p.ema_gap_min


def _dyn_mult(
    ctx: StrategyContext,
    p: Params,
    sym: str,
    z: float | None,
    vix_rank: float | None,
    rv_rank: float | None,
) -> float:
    """Dynamic-size multiplier in [~0, 1+|str|]; 1.0 neutral/unreadable.

    fund: existing cross-sectional fund_score (unchanged path).
    dist: r=clamp((|z_smooth|-arm_z)/dyn_score_band,0,1) -- own-symbol only,
      the only z available cheaply at entry (_process state); cross-sectional
      z would need every symbol's POC/z at that timestamp.
    vix: r=clamp((vix_rank-vix_rank_min)/(vix_rank_max-vix_rank_min),0,1)
      inside the gated band.
    rv: r=rv_rank, the realized-vol sensor's trailing percentile [0,1].
    All: mult=clamp(1+str*(2r-1), 0.05, 2.0); negative str flips (damp
    extremes/high-VIX/high-vol, amplify marginal/low-VIX/low-vol).
    """
    if not p.dyn_size or p.dyn_fund_str == 0.0:
        return 1.0
    if p.dyn_score_kind == "fund":
        return fund_score(ctx, cast(FundMetric, p.dyn_fund_kind), p.dyn_fund_str, sym)
    if p.dyn_score_kind == "dist":
        if z is None or not np.isfinite(z):
            return 1.0
        r = min(1.0, max(0.0, (abs(z) - p.arm_z) / p.dyn_score_band))
    elif p.dyn_score_kind == "rv":
        if rv_rank is None or not np.isfinite(rv_rank):
            return 1.0
        assert 0.0 <= rv_rank <= 1.0
        r = rv_rank
    else:  # vix
        if vix_rank is None or not np.isfinite(vix_rank):
            return 1.0
        span = p.vix_rank_max - p.vix_rank_min
        r = min(1.0, max(0.0, (vix_rank - p.vix_rank_min) / span))
    return min(2.0, max(0.05, 1.0 + p.dyn_fund_str * (2.0 * r - 1.0)))


def _pct_rank(values: dict[str, float], sym: str) -> float | None:
    """Cross-sectional percentile rank in [0,1] (ties averaged); None if absent."""
    if sym not in values or len(values) == 0:
        return None
    if len(values) == 1:
        return 0.5
    v = values[sym]
    below = sum(1 for u in values.values() if u < v)
    ties = sum(1 for u in values.values() if u == v) - 1
    r = (below + 0.5 * ties) / (len(values) - 1)
    assert 0.0 <= r <= 1.0
    return float(r)


def _cs_abs_z(states: dict[str, _State], p: Params) -> dict[str, float]:
    """|z_smooth| per symbol from stored state (entry-time only, no lookahead).

    Already-processed symbols carry this bar's z; the rest carry last bar's
    (sequential per-bar processing) -- never a future bar.
    """
    out: dict[str, float] = {}
    for s, st in states.items():
        z = _smooth_z(st.zs, p.z_smooth)
        if z is not None and np.isfinite(z):
            out[s] = abs(z)
    return out


def _cs_mult(p: Params, r: float | None) -> float:
    """Amp from CS rank via the existing clamp; 1.0 neutral/off/missing."""
    if p.dyn_cs_str == 0.0 or r is None:
        return 1.0
    return min(2.0, max(0.05, 1.0 + p.dyn_cs_str * (2.0 * r - 1.0)))


def _select_picks(scores: dict[str, float], n: int, kind: str) -> frozenset[str]:
    """Keep n names: lowest scores for low_dollar_vol, highest otherwise."""
    assert n > 0
    assert kind in ("low_dollar_vol", "high_dollar_vol")
    if kind == "low_dollar_vol":
        ranked = sorted(scores, key=lambda s: (scores[s], s))
    else:
        ranked = sorted(scores, key=lambda s: (-scores[s], s))
    return frozenset(ranked[:n])


def _selection(ctx: StrategyContext, p: Params) -> frozenset[str] | None:
    """Rolling tradable set, or None when select_n==0 (OFF sentinel).

    Recomputed every select_refresh bars of the reference symbol
    (cursor-truncated candles only, trailing _SELECT_LOOK bars); held in
    ctx.shared between refreshes. Deselected names are not force-closed.
    """
    if p.select_n == 0:
        return None
    holder: dict[str, object] = ctx.shared.setdefault(_SELECT_KEY, {})
    ref = next((s for s in ctx.symbols if not s.startswith("GATE_")), None)
    frame = ctx.ohlcv(ref) if ref is not None else None
    bars = 0 if frame is None else len(frame.close.to_array())
    last = holder.get("bars")
    refresh = max(1, p.select_refresh)
    if isinstance(last, int) and bars - last < refresh and "picks" in holder:
        return cast("frozenset[str]", holder["picks"])
    scores: dict[str, float] = {}
    for sym in ctx.symbols:
        if sym.startswith("GATE_"):
            continue
        o = ctx.ohlcv(sym)
        close = o.close.to_array()
        volume = o.volume.to_array()
        if close.size < _SELECT_LOOK or volume.size < _SELECT_LOOK:
            continue
        d = float(np.median(close[-_SELECT_LOOK:] * volume[-_SELECT_LOOK:]))
        if np.isfinite(d) and d > 0:
            scores[sym] = d
    picks = _select_picks(scores, p.select_n, p.select_input) if scores else frozenset()
    holder["bars"] = bars
    holder["picks"] = picks
    return picks


def _risk_fraction(p: Params, px: float, atr: float, sl_mult: float = 1.0) -> float:
    """Equity fraction whose SL-distance loss ~= risk_pct * equity.

    loss = frac*equity/px * (sl_atr*atr) = risk_pct*equity
    => frac = risk_pct*px/(sl_atr*atr), capped at 1 (engine cap).
    Symmetric in direction (stop distance identical).
    """
    assert p.risk_pct > 0.0 and px > 0.0 and atr > 0.0
    assert sl_mult > 0.0
    return min(1.0, p.risk_pct * px / (p.sl_atr * sl_mult * atr))


def _can_enter(p: Params, armed: int, aligned: int, in_band: bool) -> bool:
    """Entry predicate (pure): armed, VIX in-band, and confirmed.

    EMA mode confirms on alignment with the armed direction. MR mode
    drops the EMA requirement -- confirmation is always True, so the
    arm-bar itself enters (when flat, which ``_process`` guarantees
    here, and the VIX band holds at the entry bar; an arm persisting
    out-of-band defers entry, it does not cancel -- see _advance_arm).
    """
    assert armed in (-1, 0, 1)
    assert aligned in (-1, 0, 1)
    if armed == 0 or not in_band:
        return False
    return True if p.entry_mode == "mr" else aligned == armed


def _mr_normalized(z: float | None, is_long: bool) -> bool:
    """True when smoothed z has crossed back through 0 (MR exit)."""
    if z is None:
        return False
    assert np.isfinite(z)
    return z >= 0.0 if is_long else z <= 0.0


def _tp_mult(p: Params, direction: int, vix_rank: float | None) -> float:
    """TP bracket multiplier by direction x entry-time VIX regime (r25).

    Regime: lo = rank < _VIX_HI_SPLIT, hi = rank >= split -- entry-time
    rank only (already in-band since entry requires it), no lookahead.
    Missing rank -> 1.0 (centre bracket). Defaults all 1.0 = centre.
    """
    assert direction in (-1, 1)
    if vix_rank is None or not np.isfinite(vix_rank):
        return 1.0
    hi = vix_rank >= _VIX_HI_SPLIT
    if direction > 0:
        return float(p.tp_long_hi_mult if hi else p.tp_long_lo_mult)
    return float(p.tp_short_hi_mult if hi else p.tp_short_lo_mult)


def _sl_mult(p: Params, direction: int, vix_rank: float | None) -> float:
    """SL bracket multiplier by direction x entry-time VIX regime (r28).

    Mirror of _tp_mult: lo = rank < _VIX_HI_SPLIT, hi = rank >= split,
    missing/nonfinite rank -> 1.0. Defaults all 1.0 = centre (sl_atr
    unchanged). All four params asserted > 0.0 in _check_params, same
    as TP (0 has no special meaning).
    """
    assert direction in (-1, 1)
    if vix_rank is None or not np.isfinite(vix_rank):
        return 1.0
    hi = vix_rank >= _VIX_HI_SPLIT
    if direction > 0:
        return float(p.sl_long_hi_mult if hi else p.sl_long_lo_mult)
    return float(p.sl_short_hi_mult if hi else p.sl_short_lo_mult)


def _enter(
    ctx: StrategyContext,
    sym: str,
    p: Params,
    direction: int,
    atr: float,
    z: float | None = None,
    vix_rank: float | None = None,
    cs_mult: float = 1.0,
    rv_rank: float | None = None,
) -> None:
    """Open in ``direction`` with ATR-multiple absolute SL/TP legs.

    Sizing order: risk-% base (if on, live-equity fraction) else p.size,
    then CS amp, then the dynamic-size multiplier; capped at 1 throughout.
    The TP bracket is the regime/dir multiplier only.
    """
    px = ctx.price(sym)
    sl_mult = _sl_mult(p, direction, vix_rank)
    assert sl_mult > 0.0
    assert px > 0
    assert atr > 0
    assert cs_mult > 0.0
    size_mode: Literal["capital", "equity"] = "capital"
    if p.risk_pct > 0.0:
        equity = ctx.current_equity()
        if not (np.isfinite(equity) and equity > 0.0):
            equity = float(ctx.state.portfolio.initial_capital)  # fallback base
        assert equity > 0.0
        size = _risk_fraction(p, px, atr, sl_mult)
        size_mode = "equity"
    else:
        size = p.size
    size = min(1.0, size * cs_mult)
    if p.dyn_size and p.dyn_fund_str != 0.0:
        size = min(1.0, size * _dyn_mult(ctx, p, sym, z, vix_rank, rv_rank))
    assert 0.0 < size <= 1.0
    suffix = "armed + EMA aligned" if p.entry_mode == "ema" else "armed (MR)"
    tp_mult = _tp_mult(p, direction, vix_rank)
    assert tp_mult > 0.0
    if direction > 0:
        ctx.long(
            sym,
            size=size,
            size_mode=size_mode,
            sl=px - p.sl_atr * sl_mult * atr,
            tp=px + p.tp_atr * tp_mult * atr,
            reason=f"vix_poc long: {suffix}",
        )
    else:
        ctx.short(
            sym,
            size=size,
            size_mode=size_mode,
            sl=px + p.sl_atr * sl_mult * atr,
            tp=px - p.tp_atr * tp_mult * atr,
            reason=f"vix_poc short: {suffix}",
        )


def _mfe_trail(
    state: _State, p: Params, close: float, is_long: bool
) -> tuple[_State, bool]:
    """Advance peak MFE in ATR units; True when the giveback trail fires.

    Favourable excursion is measured from the entry signal close on
    bar closes (strategy level, like the flip exit). Disabled at zero.
    """
    if p.mfe_trail_pct <= 0.0:
        return state, False
    assert state.entry_px > 0.0
    assert state.entry_atr > 0.0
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
    """Advance peak MFE (ATR units) from this bar's high/low vs entry.

    Long: (high-entry_px)/entry_atr; short: (entry_px-low)/entry_atr.
    Called only when ``time_stop_mfe_atr`` > 0, so the close-based
    trail peak and the param-off path stay untouched.
    """
    assert state.entry_px > 0.0
    assert state.entry_atr > 0.0
    assert np.isfinite(bar_high) and np.isfinite(bar_low)
    assert bar_high >= bar_low > 0.0
    fav = (
        (bar_high - state.entry_px) if is_long else (state.entry_px - bar_low)
    ) / state.entry_atr
    assert np.isfinite(fav)
    return replace(state, peak_mfe_atr=max(state.peak_mfe_atr, float(fav)))


def _time_stop_fires(p: Params, state: _State, close: float, is_long: bool) -> bool:
    """True when the stale exit fires: hold exceeded, underwater, MFE<gate.

    The MFE clause is inert at ``time_stop_mfe_atr`` <= 0, reproducing
    the pure time-stop exactly.
    """
    if p.time_stop_bars <= 0 or state.hold_bars <= p.time_stop_bars:
        return False
    assert state.entry_px > 0.0
    underwater = close < state.entry_px if is_long else close > state.entry_px
    if not underwater:
        return False
    return p.time_stop_mfe_atr <= 0.0 or state.peak_mfe_atr < p.time_stop_mfe_atr


def _chand_mult(p: Params, is_long: bool) -> float:
    """Chandelier ATR multiplier for this direction; zero means disabled."""
    return p.chand_long_mult if is_long else p.chand_short_mult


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

    The extreme includes the current bar (already closed at signal
    time, so its high/low carry no lookahead) and the distance is
    measured in current-bar ATRs against that bar's close. A zero
    multiplier for this direction disables the exit entirely -- the
    state is returned untouched and the flip exit remains the
    fallback for that direction.
    """
    mult = _chand_mult(p, is_long)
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


def _reset_exit(state: _State) -> _State:
    """Clear every per-position exit field (flip, MFE, chandelier extremes)."""
    return replace(
        state,
        flip_streak=0,
        entry_px=0.0,
        entry_atr=0.0,
        peak_mfe_atr=0.0,
        extreme_high=0.0,
        extreme_low=0.0,
        hold_bars=0,
    )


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
    """One in-position bar: MFE trail, chandelier, then the mode fallback.

    Order is fixed; the first exit to fire closes. EMA mode: the flip
    streak is only advanced when the chandelier is disabled for this
    direction (multiplier zero) -- an enabled direction ignores it.
    MR mode: the fallback is z-normalization through 0 and the flip
    streak is inactive (held at 0). SL/TP legs are unchanged and stay
    live either way. Exit fields reset only when this bar closes.
    """
    assert state.armed == 0
    is_long = pos.type == ActionType.long
    state = replace(state, hold_bars=state.hold_bars + 1)
    state, trail_hit = _mfe_trail(state, p, close, is_long)
    if trail_hit:
        ctx.close(sym, reason="vix_poc: MFE giveback trail")
        return _reset_exit(state)
    state, chand_hit = _chandelier(state, p, close, bar_high, bar_low, atr, is_long)
    if chand_hit:
        ctx.close(sym, reason="vix_poc: ATR chandelier exit")
        return _reset_exit(state)
    # Time-stop: after engine SL/TP and trail/chandelier, before the
    # flip-confirm fallback (EMA) / z-normalize (MR). MFE gate inert
    # at time_stop_mfe_atr=0 (pure stale+underwater, as before).
    if p.time_stop_mfe_atr > 0.0:
        state = _advance_peak_mfe(state, bar_high, bar_low, is_long)
    if _time_stop_fires(p, state, close, is_long):
        ctx.close(sym, reason="vix_poc: time_stop")
        return _reset_exit(state)
    if p.entry_mode == "mr":
        if _mr_normalized(z, is_long):
            ctx.close(sym, reason="vix_poc: MR z normalize")
            return _reset_exit(state)
        return replace(state, flip_streak=0)
    if _chand_mult(p, is_long) > 0.0:
        return replace(state, flip_streak=0)
    aligned = _aligned(ctx, sym, p)
    opposing = (is_long and aligned < 0) or (not is_long and aligned > 0)
    streak = state.flip_streak + 1 if opposing else 0
    closing = opposing and streak >= p.flip_confirm
    if closing:
        ctx.close(sym, reason="vix_poc: EMA alignment flipped")
        streak = 0
    updated = replace(state, flip_streak=streak)
    if closing:
        updated = _reset_exit(updated)
    return updated


def _process(ctx: StrategyContext, p: Params, sym: str, snap: object) -> None:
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
        # Arm only when flat: suppress arm triggers while a position is
        # open so no setup is carried over the hold. The arm that opened
        # this position was consumed at entry, so state stays unarmed.
        bars = ctx.ohlcv(sym)
        states[sym] = _position_bar(
            ctx,
            p,
            sym,
            state,
            float(close),
            pos,
            float(bars.high.last()),
            float(bars.low.last()),
            float(ctx.ta.atr(sym, _ATR_PERIOD).last()),
            z,
        )
        return
    state = _advance_arm(state, z, in_band, p)
    # MR mode needs no EMA read: _can_enter ignores alignment there.
    aligned = _aligned(ctx, sym, p) if p.entry_mode == "ema" else 0
    atr = ctx.ta.atr(sym, _ATR_PERIOD).last()
    # Band at entry too: out-of-band defers entry, arm persists (point 2).
    if _can_enter(p, state.armed, aligned, in_band) and np.isfinite(atr) and atr > 0:
        # EMA-gap gate (r25, off at 0): thin EMA separation defers entry.
        if p.ema_gap_min > 0.0:
            gap = _ema_gap_atr(
                float(ctx.ta.ema(sym, p.ema_fast).last()),
                float(ctx.ta.ema(sym, p.ema_slow).last()),
                float(atr),
            )
            if not _gap_passes(p, gap):
                states[sym] = state  # arm persists; recheck next bar
                return
        # Rolling selection (OFF when select_n==0): non-set names never enter;
        # arm persists / rechecked next bar, same deferred-entry stance.
        picks = _selection(ctx, p)
        if picks is not None and sym not in picks:
            states[sym] = state
            return
        # Cross-sectional |z| rank at this entry-candidate bar only.
        cs_mult = 1.0
        if p.cs_floor > 0.0 or p.dyn_cs_str != 0.0:
            states[sym] = state
            r_cs = _pct_rank(_cs_abs_z(states, p), sym)
            if p.cs_floor > 0.0 and (r_cs is None or r_cs < p.cs_floor):
                states[sym] = state  # arm persists; recheck next bar
                return
            cs_mult = _cs_mult(p, r_cs)
        _enter(
            ctx, sym, p, state.armed, float(atr), z, vix_rank, cs_mult, _rv_rank(ctx, p)
        )
        bars = ctx.ohlcv(sym)
        # Seed chandelier extremes with the entry bar itself (closed at
        # signal time); later bars extend them in _chandelier.
        state = replace(
            state,
            armed=0,
            age=0,
            flip_streak=0,
            hold_bars=0,
            entry_px=float(close),
            entry_atr=float(atr),
            peak_mfe_atr=0.0,
            extreme_high=float(bars.high.last()),
            extreme_low=float(bars.low.last()),
        )
    states[sym] = state


@strategy(stateful=True)
def on_candle(ctx: StrategyContext) -> None:
    p: Params = ctx.params
    _check_params(p)
    # Realized-vol sensor: one pass per bar (timestamp-cached), before any
    # symbol work, so its history sees every bar whether or not one enters.
    # Inactive -> never read, never computed.
    if _rv_active(p):
        _rv_sensor(ctx, p)
    profs: dict[str, OnlineVP] = ctx.shared.setdefault(_VP_KEY, {})
    for sym in ctx.symbols:
        if sym.startswith("GATE_"):
            continue  # synthetic macro series: fed for gates, never traded
        prof = profs.get(sym)
        if prof is None:
            prof = OnlineVP(
                num_bins=_VP_BINS,
                window=p.vp_window,
                warmup_bars=p.vp_window,
            )
            profs[sym] = prof
        snap = prof.observe(ctx.state, sym, ctx.interval)
        if not getattr(snap, "ready", False):
            continue
        _process(ctx, p, sym, snap)


def _replay_profiles(df: pd.DataFrame, p: Params) -> list[VolumeProfileSnapshot]:
    """Per-bar snapshots exactly as ``OnlineVP.observe`` fed them live.

    One ``OnlineVolumeProfile`` with the strategy's construction, fed only
    the prior bar before each bar's snapshot, so bar ``T``'s profile is the
    prior-bars-only profile ``_process`` armed/entered from -- no lookahead
    and no divergent recomputation.
    """
    prof = OnlineVolumeProfile(
        num_bins=_VP_BINS, window=p.vp_window, warmup_bars=p.vp_window
    )
    lows = df["low"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    vols = df["volume"].to_numpy(dtype=float)
    snaps: list[VolumeProfileSnapshot] = []
    for i in range(len(df)):
        if i:
            snaps.append(
                prof.observe(
                    float(lows[i - 1]), float(highs[i - 1]), float(vols[i - 1])
                )
            )
        else:
            snaps.append(prof.snapshot())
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
    """Post-run chart spec: POC/VA levels, arming z, per-entry profiles.

    The price pane carries the replayed POC/VAH/VAL lines (the same profiles
    ``on_candle`` armed from), one anchored volume profile per entry at its
    entry bar, and a POC marker there; the sub-panel is the smoothed
    distance z that arms the strategy, with its arm thresholds as hlines.
    """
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
