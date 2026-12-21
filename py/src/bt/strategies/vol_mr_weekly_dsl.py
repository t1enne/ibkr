"""Volatility mean-reversion, long-only, weekly or daily cadence.

Archetype: mean reversion of volatility. A name whose realized volatility sits
in the top tail of its own trailing window is armed; the position exits once
volatility normalizes back to its median. Hysteresis (enter ``>= enter_pct``,
exit ``<= 0.5``) is intentional.

Signal (per symbol, on completed bars; daily cadence ranks ``vol_win`` /
``base_win`` in days):

* log returns ``r_i = ln(C_i / C_{i-1})``;
* realized vol ``v_t = std(r`` over ``vol_win`` returns, ``ddof=1)``;
* percentile ``p_t`` = rank of ``v_t`` within its own trailing ``base_win``
  readings including itself, using the repo's ``pct_rank`` tie rule;
* ENTRY (flat): ``p_t >= enter_pct`` and the fundamental rank agrees;
* EXIT (holding): ``p_t <= _EXIT_PCT`` (0.5, vol normalized).

Fundamental rank gate -- ``fund_rank_q`` is a quantile cutoff over the readable
``ctx.symbols`` cohort at the cursor. The ranked quantity is the composite mean
of the ``fcfmargin`` / ``revyoy`` / ``eps_yoy`` cross-sectional percentiles
plus any enabled opt-in kinds (``fund_turnover``, ``fund_revaccel``,
``entry_ret``). A long entry needs the top tail ``r >= 1 - fund_rank_q``.
``fund_rank_tilt=True`` replaces the cutoff with a continuous size multiplier
``mult = r`` (an unreadable composite never enters). The gate replaces the
``fund_amp`` multiplier, so ``fund_str`` is unused when the gate is on.

Sizing:

    size = (_MAX_GROSS / (_VOL_SCORE_MAX * N)) * vol_score * fund_amp * mult
           * size_mult

with ``vol_score = clamp(1 + (p - enter_pct) / (1 - enter_pct), 1, 2)``.

Optional params (all default-off no-ops):

* ``exit_on_rank_loss`` exits while holding when composite ``r < 0.5``.
* ``stop_pct`` hands a hard entry stop to the engine.
* ``max_hold_weeks`` closes after N weekly evaluations held.
* ``size_mult`` scales per-position size.
* ``be_k`` is a break-even stop scaled by realized vol: once the peak close
  cleared ``entry * (1 + be_k * vol_w)`` (``be_k == 0``: any green print),
  exit when the close falls back to ``entry``.
* ``cadence`` selects ``"weekly"`` (ISO-week rollover) or ``"daily"`` bars.
* ``fund_turnover`` / ``fund_revaccel`` / ``entry_ret`` add opt-in composite
  kinds as described above.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from src.bt.strategies._fund_amp import (
    FundMetric,
    FundTilt,
    _fund_pit,
    _ttm,
    fund_cross_section,
    fund_mult,
    pct_rank,
)
from src.bt.strategies.dsl import StrategyContext, strategy
from src.bt.strategies.types import CloseSpec, OrderSpec, StrategyParams

STRATEGY_TYPE = "vol_mr_weekly_dsl"
_STATE_KEY = "vol_mr_weekly_state"
_FUND_XS_KEY = "vol_mr_weekly_fund_xs"
_FUND_PCT_KEY = "vol_mr_weekly_fund_pct"
_TURNOVER_PCT_KEY = "vol_mr_weekly_turnover_pct"
_ENTRY_RET_PCT_KEY = "vol_mr_weekly_entry_ret_pct"
_HELD_KEY = "vol_mr_weekly_held_weeks"
#: Running max of the completed weekly closes since entry, per symbol. Only
#: allocated when the break-even stop (``be_k``) is on.
_HOLD_HIGH_KEY = "vol_mr_weekly_hold_high"
#: Visible daily-bar count at the last processed cursor, per symbol, for the
#: opt-in daily cadence (no ISO-week bookkeeping needed).
_DAILY_SEEN_KEY = "vol_mr_weekly_daily_seen"

# -- structural sizing / exit constants (not params) --------------------------
#: Gross deployment budget: every universe name at top vol percentile with
#: neutral fundamentals deploys this fraction of equity in total.
_MAX_GROSS: float = 0.6
#: Exit at the median vol percentile ("vol normalized"). Hysteresis against
#: ``enter_pct`` is the point: one threshold would whipsaw the boundary.
_EXIT_PCT: float = 0.5
#: Vol-score ceiling: at the arming threshold the multiplier is 1.0, at the top
#: percentile 2.0.
_VOL_SCORE_MAX: float = 2.0
#: The three fundamental kinds composited into the conserved amplifier.
_FUND_KINDS: tuple[FundMetric, ...] = ("fcfmargin", "revyoy", "eps_yoy")
#: Daily bars in the turnover proxy average (one month).
_TURNOVER_WIN: int = 20


@dataclass(frozen=True)
class Params(StrategyParams):
    # -- signal: realized vol vs its own trailing year -----------------------
    vol_win: int = 4  # weekly returns in the realized-sigma window (one month)
    base_win: int = (
        52  # weekly vol readings in the own-history percentile window (one year)
    )
    enter_pct: float = 0.80  # arm the entry when vol pct >= this (top quintile)
    # -- sizing: composite fundamental amplifier ------------------------------
    fund_str: float = 1.0  # composite fundamental multiplier strength; 0 disables
    # -- regime: cross-sectional fundamental rank gate (long top tail only) ---
    fund_rank_q: float = 0.0  # 0 = OFF; >0 = gate (LONG r >= 1-q)
    # -- regime: rank->size tilt in place of the hard gate (needs q > 0) -------
    fund_rank_tilt: bool = False  # True = continuous mult instead of admit/reject
    # -- PF levers (all default-off; no-op when unset) ------------------------
    exit_on_rank_loss: bool = False  # exit while holding when composite r < 0.5
    stop_pct: float = 0.0  # 0 = off; hard stop distance as fraction of price
    max_hold_weeks: int = 0  # 0 = off; close after N weekly evaluations held
    # -- opt-in composite factor (adv20$/TTM revenue percentile) --------------
    fund_turnover: bool = False  # True = add turnover percentile to composite
    # -- capital utilisation (default off/no-op) ------------------------------
    size_mult: float = 1.0  # per-position size multiplier (1.0 = base 0.6/(2N))
    # -- feature-test composite extensions (default off = no-op) --------------
    fund_revaccel: bool = False  # True = add revaccel pct to composite
    entry_ret: bool = False  # True = add 1-day entry log-return pct to composite
    # "weekly" = ISO-week rollover path; "daily" = evaluate on every daily bar.
    cadence: str = "weekly"
    # -1.0 = OFF; >= 0.0 = break-even stop: once the peak close cleared
    # entry*(1 + be_k*vol_w) (be_k == 0.0: any green print), exit at close <= entry.
    be_k: float = -1.0

    def __post_init__(self) -> None:
        if self.vol_win < 2:
            raise ValueError(f"vol_win must be >= 2, got {self.vol_win}")
        if self.base_win < 2:
            raise ValueError(f"base_win must be >= 2, got {self.base_win}")
        if not 0.0 < self.enter_pct < 1.0:
            raise ValueError(f"enter_pct must be in (0, 1), got {self.enter_pct}")
        if self.fund_str < 0.0:
            raise ValueError(f"fund_str must be >= 0, got {self.fund_str}")
        # 0.5 is allowed: the long side admits the upper half (r >= 0.5).
        if self.fund_rank_q < 0.0 or self.fund_rank_q > 0.5:
            raise ValueError(
                f"fund_rank_q (quantile cutoff) must be in [0, 0.5]; 0 disables, "
                f"got {self.fund_rank_q}"
            )
        if not 0.0 <= self.stop_pct < 1.0:
            raise ValueError(
                f"stop_pct (fraction of price) must be in [0, 1), got {self.stop_pct}"
            )
        if self.max_hold_weeks < 0:
            raise ValueError(f"max_hold_weeks must be >= 0, got {self.max_hold_weeks}")
        # 1.0 is the neutral size; 0 or negative would silently drop entries.
        if self.size_mult <= 0.0:
            raise ValueError(f"size_mult must be > 0, got {self.size_mult}")
        # -1.0 is the only off sentinel; any other negative is a typo, not a lever.
        if self.be_k != -1.0 and self.be_k < 0.0:
            raise ValueError(f"be_k must be -1.0 (off) or >= 0, got {self.be_k}")
        if self.cadence not in ("weekly", "daily"):
            raise ValueError(
                f"cadence must be 'weekly' or 'daily', got {self.cadence!r}"
            )


@dataclass
class _SymState:
    """Per-symbol weekly bookkeeping held in ``ctx.shared`` (mutable by design).

    ``seen_n`` is the visible daily-bar count at the last processed cursor, so a
    symbol advances only when its own feed gains a bar. ``week_key`` is the
    current (ISO year, ISO week), ``week_close`` its running last close, and
    ``closes`` the completed weekly closes (trimmed to the signal's window).
    """

    seen_n: int
    week_key: tuple[int, int]
    week_close: float
    closes: list[float] = field(default_factory=list)


@dataclass(frozen=True)
class _VolSignal:
    """One evaluated symbol bar: its percentile, close and realized vol."""

    sym: str
    pct: float
    close_t: float
    vol_w: float | None


@strategy(stateful=True)
def on_candle(ctx: StrategyContext) -> None:
    params: Params = ctx.params
    if params.cadence == "daily":
        _on_candle_daily(ctx, params)
        return
    state: dict[str, _SymState] = ctx.shared.setdefault(_STATE_KEY, {})
    ts = ctx.candle.timestamp
    ic = ts.isocalendar()
    wk = (int(ic[0]), int(ic[1]))  # ISO (year, week)
    for sym in ctx.symbols:
        try:
            view = ctx.ta.close(sym)
        except KeyError:
            continue
        n = len(view)
        if n == 0:
            continue
        close = float(view[-1])
        if not np.isfinite(close) or close <= 0:
            continue
        st = state.get(sym)
        if st is None:
            state[sym] = _SymState(seen_n=n, week_key=wk, week_close=close)
            continue
        if n <= st.seen_n:
            continue  # this symbol has no new bar at this cursor
        st.seen_n = n
        if wk == st.week_key:
            # running close of the current (forming) week
            st.week_close = close
            continue
        # New ISO week -> finalise the prior week and evaluate.
        st.closes.append(st.week_close)
        keep = params.base_win + params.vol_win + 1
        if len(st.closes) > keep:
            del st.closes[:-keep]
        st.week_key = wk
        st.week_close = close
        pct = _vol_percentile(st.closes, params.vol_win, params.base_win)
        if pct is None or ctx.phase != "trade":
            continue  # warmup: accumulate only, never emit
        # vol_w is only needed by the break-even stop.
        vol_w = _vol_now(st.closes, params.vol_win) if params.be_k > 0.0 else None
        close_t = float(st.closes[-1])  # the just-completed week's close
        _evaluate(ctx, _VolSignal(sym, pct, close_t, vol_w))


def _on_candle_daily(ctx: StrategyContext, p: Params) -> None:
    """Daily-cadence path: evaluate every symbol on each NEW daily bar.

    No ISO-week aggregation -- ``ctx.ta.close(sym)`` is the cursor-truncated
    daily close series, ``vol_win`` / ``base_win`` count DAYS, and
    ``_vol_percentile`` ranks the newest daily realized vol against its own
    trailing ``base_win`` daily readings. ``seen`` tracks each symbol's
    visible bar count so the signal fires once per new bar.
    """
    seen: dict[str, int] = ctx.shared.setdefault(_DAILY_SEEN_KEY, {})
    for sym in ctx.symbols:
        try:
            view = ctx.ta.close(sym)
        except KeyError:
            continue
        n = len(view)
        if n == 0:
            continue
        if n <= seen.get(sym, 0):
            continue  # this symbol has no new bar at this cursor
        seen[sym] = n
        arr = view.to_array()  # cursor-truncated visible daily closes
        pct = _vol_percentile(arr, p.vol_win, p.base_win)
        if pct is None or ctx.phase != "trade":
            continue  # warmup: accumulate only, never emit
        close_t = float(arr[-1])  # completed signal-bar close
        vol_w = _vol_now(arr, p.vol_win) if p.be_k > 0.0 else None
        _evaluate(ctx, _VolSignal(sym, pct, close_t, vol_w))


def _vol_now(closes: Sequence[float] | np.ndarray, vol_win: int) -> float | None:
    """Sample std (``ddof=1``) of the last ``vol_win`` weekly log returns.

    ``closes`` are completed weekly closes in ascending time order. ``None``
    until ``vol_win + 1`` closes exist or when a close in the window is
    non-finite/non-positive; a positive float otherwise. A zero std would make
    ``close_t <= hi * (1 - k * 0)`` trigger an instant exit, so a degenerate
    flat window is treated as unreadable (``None``) rather than as a reading.
    """
    assert vol_win >= 2, f"vol_win must be >= 2, got {vol_win}"
    if len(closes) < vol_win + 1:
        return None
    arr = np.asarray(closes[-(vol_win + 1) :], dtype=float)
    if not np.all(np.isfinite(arr)) or not np.all(arr > 0.0):
        return None
    rets = np.diff(np.log(arr))
    assert rets.size == vol_win, f"expected {vol_win} returns, got {rets.size}"
    if not np.all(np.isfinite(rets)):
        return None
    vol = float(np.std(rets, ddof=1))
    assert np.isfinite(vol) and vol >= 0.0, f"vol_w must be finite, got {vol}"
    return vol if vol > 0.0 else None


def _vol_percentile(
    closes: Sequence[float] | np.ndarray,
    vol_win: int,
    base_win: int,
) -> float | None:
    """Own-history percentile of the newest realized vol, or ``None``.

    ``closes`` are completed closes in ascending time order. Taken over the last
    ``base_win + vol_win`` closes (so exactly ``base_win`` vol readings exist,
    each from ``vol_win`` log returns), the newest reading is ranked against its
    own trailing window -- INCLUDING itself -- with the repo's ``pct_rank`` tie
    rule. ``None`` until enough closes exist.
    """
    assert vol_win >= 2, f"vol_win must be >= 2, got {vol_win}"
    assert base_win >= 2, f"base_win must be >= 2, got {base_win}"
    if len(closes) < base_win + vol_win:
        return None
    arr = np.asarray(closes[-(base_win + vol_win) :], dtype=float)
    if not np.all(np.isfinite(arr)):
        return None
    rets = np.diff(np.log(arr))
    if not np.all(np.isfinite(rets)):
        return None
    vols = sliding_window_view(rets, vol_win).std(axis=1, ddof=1)
    assert vols.size == base_win, f"expected {base_win} vol readings, got {vols.size}"
    hist = vols[-base_win:]
    now = float(hist[-1])
    below = int(np.sum(hist < now))
    ties = int(np.sum(hist == now)) - 1
    pct = float((below + 0.5 * ties) / (base_win - 1))
    assert 0.0 <= pct <= 1.0, f"percentile out of range: {pct}"
    return pct


def _evaluate(ctx: StrategyContext, sig: _VolSignal) -> None:
    """Emit the exit (holding) or the score-sized long entry (flat) for ``sig``.

    ``sig.close_t`` is the completed signal close that produced ``sig.pct``, and
    ``sig.vol_w`` its realized vol (``None`` when unreadable/skipped).
    """
    p: Params = ctx.params
    sym, pct, close_t, vol_w = sig.sym, sig.pct, sig.close_t, sig.vol_w
    holding = ctx.position(sym) is not None
    # The running peak close (``hi``) backs the break-even stop; no stop -> no
    # map.
    track_hi = p.be_k >= 0.0
    if holding:
        # Held-week counter is only touched when the time stop is active.
        held: dict[str, int] | None = None
        if p.max_hold_weeks > 0:
            held = ctx.shared.setdefault(_HELD_KEY, {})
        # Break-even stop state, allocated only when the stop is on.
        hold_hi: dict[str, float] | None = (
            ctx.shared.setdefault(_HOLD_HIGH_KEY, {}) if track_hi else None
        )
        entry = ctx.avg_entry(sym)
        hi: float | None = None
        if hold_hi is not None:
            prev = hold_hi.get(sym)
            hi = close_t if prev is None else max(prev, close_t)
            hold_hi[sym] = hi
        # Break-even stop: arms once the peak close cleared
        # entry*(1 + be_k*vol_w) (be_k == 0.0: any green print) and exits when
        # the close falls back to entry.
        be_exit = (
            entry is not None
            and hi is not None
            and hi > entry
            and p.be_k >= 0.0
            and (
                p.be_k == 0.0
                or (vol_w is not None and hi >= entry * (1.0 + p.be_k * vol_w))
            )
            and close_t <= entry
        )
        if be_exit:
            assert entry is not None, "break-even exit requires an entry price"
            assert hold_hi is not None, "break-even exit needs the high-close map"
            hold_hi.pop(sym, None)
            if held is not None:
                held.pop(sym, None)
            ctx.close(
                sym,
                CloseSpec(
                    reason=f"[vol-mr] breakeven c={close_t:.2f} entry={entry:.2f}"
                ),
            )
            return
        if pct <= _EXIT_PCT:
            if hold_hi is not None:
                hold_hi.pop(sym, None)
            if held is not None:
                held.pop(sym, None)
            ctx.close(sym, CloseSpec(reason=f"[vol-mr] vol normalized p={pct:.2f}"))
            return
        if p.exit_on_rank_loss:
            r = _fund_pct(ctx).get(sym)
            if r is not None and r < 0.5:
                if hold_hi is not None:
                    hold_hi.pop(sym, None)
                if held is not None:
                    held.pop(sym, None)
                ctx.close(sym, CloseSpec(reason=f"[vol-mr] rank lost r={r:.2f}"))
                return
        if held is not None:
            weeks = held.get(sym, 0) + 1
            if weeks >= p.max_hold_weeks:
                held.pop(sym, None)
                if hold_hi is not None:
                    hold_hi.pop(sym, None)
                ctx.close(sym, CloseSpec(reason=f"[vol-mr] time stop {weeks}w"))
            else:
                held[sym] = weeks
        return
    # Flat: drop the symbol's running high (``get`` -- never create the dict).
    if track_hi:
        ctx.shared.get(_HOLD_HIGH_KEY, {}).pop(sym, None)
    if p.max_hold_weeks > 0:
        ctx.shared.setdefault(_HELD_KEY, {}).pop(sym, None)
    if pct < p.enter_pct:
        return
    vol_score = min(
        _VOL_SCORE_MAX,
        max(1.0, 1.0 + (pct - p.enter_pct) / (1.0 - p.enter_pct)),
    )
    fund_amp = 1.0
    r: float | None = None
    mult = 1.0
    if p.fund_rank_q > 0.0:
        # Rank gate REPLACES fund_amp: both read the same composite, so
        # multiplying would double-count it.
        r = _fund_pct(ctx).get(sym)
        if r is None:
            return  # unreadable composite cannot be ranked -> no entry
        if p.fund_rank_tilt:
            mult = _rank_tilt(r)
            if mult <= 0.0:
                return  # zero tilt (r == 0) -> no entry
        elif r < 1.0 - p.fund_rank_q:
            return
    else:
        fund_amp = _fund_composite(ctx, p.fund_str).get(sym, 1.0)
    n = max(1, len(ctx.symbols))
    size = (
        (_MAX_GROSS / (_VOL_SCORE_MAX * n)) * vol_score * fund_amp * mult * p.size_mult
    )
    if size <= 0:
        return
    reason = f"[vol-mr] vol stretched p={pct:.2f}"
    if r is not None:  # rank gate active -> surface the composite percentile
        reason = f"{reason} r={r:.2f}"
    sl: float | None = None
    if p.stop_pct > 0.0:
        sl = ctx.price(sym) * (1.0 - p.stop_pct)
    ctx.long(
        sym,
        OrderSpec(
            size=size,
            sl=sl,
            tag="vol-mr",
            reason=reason,
            size_mode="equity",
        ),
    )


def _rank_tilt(r: float) -> float:
    """Continuous rank->size multiplier -- long-only, ``mult = r`` in ``[0, 1]``.

    No cutoff: only the extreme (``r == 0``) drops out; mid ranks trade at
    reduced size.
    """
    assert 0.0 <= r <= 1.0, f"composite percentile out of range: {r}"
    return r


def _turnover_pct(ctx: StrategyContext) -> dict[str, float]:
    """Cross-sectional percentile of the turnover proxy keyed by symbol.

    ``turnover = mean(close * volume over the last _TURNOVER_WIN daily bars) /
    TTM revenue`` -- split-invariant (as-filed shares are NOT split-adjusted vs
    the split-adjusted candles, so market cap is unusable) and point-in-time:
    candles are cursor-truncated, revenue via ``_ttm`` over the visible spans.
    A symbol missing either leg is ABSENT from the cross-section.

    Cached per cursor in ``ctx.shared`` under its own bounded key.
    """
    cache: dict[object, dict[str, float]] = ctx.shared.setdefault(_TURNOVER_PCT_KEY, {})
    stamp = ctx.candle.timestamp
    if stamp in cache:
        return cache[stamp]
    vals: dict[str, float] = {}
    for sym in ctx.symbols:
        if sym.startswith("GATE_"):
            continue
        try:
            o = ctx.ohlcv(sym)
        except KeyError:
            continue
        close = o.close.to_array()
        volume = o.volume.to_array()
        if close.size < _TURNOVER_WIN or volume.size < _TURNOVER_WIN:
            continue
        adv = float(np.mean(close[-_TURNOVER_WIN:] * volume[-_TURNOVER_WIN:]))
        win = _ttm(_fund_pit(ctx, sym).revenue)
        if win is None or win.value <= 0.0 or not np.isfinite(adv):
            continue
        vals[sym] = adv / win.value
    out = {sym: pct_rank(vals, sym) for sym in vals}
    assert all(np.isfinite(r) for r in out.values()), "turnover pct non-finite"
    if len(cache) > 8:  # keep the per-run cache bounded
        cache.clear()
    cache[stamp] = out
    return out


def _entry_ret_pct(ctx: StrategyContext) -> dict[str, float]:
    """Cross-sectional percentile of the signal bar's 1-day log return.

    ``entry_ret = ln(close[-1] / close[-2])`` on the cursor-truncated daily
    closes, ranked over the readable ``ctx.symbols`` with the repo's
    ``pct_rank`` rule. A symbol with fewer than two closes or a non-positive /
    non-finite print is ABSENT from the cross-section.

    Cached per cursor in ``ctx.shared`` under its own bounded key.
    """
    cache: dict[object, dict[str, float]] = ctx.shared.setdefault(
        _ENTRY_RET_PCT_KEY, {}
    )
    stamp = ctx.candle.timestamp
    if stamp in cache:
        return cache[stamp]
    vals: dict[str, float] = {}
    for sym in ctx.symbols:
        if sym.startswith("GATE_"):
            continue
        try:
            close = ctx.ohlcv(sym).close.to_array()
        except KeyError:
            continue
        if close.size < 2:
            continue
        a = float(close[-2])
        b = float(close[-1])
        if np.isfinite(a) and np.isfinite(b) and a > 0.0 and b > 0.0:
            vals[sym] = float(np.log(b / a))
    out = {sym: pct_rank(vals, sym) for sym in vals}
    assert all(np.isfinite(r) for r in out.values()), "entry_ret pct non-finite"
    if len(cache) > 8:  # keep the per-run cache bounded
        cache.clear()
    cache[stamp] = out
    return out


def _fund_pct(ctx: StrategyContext) -> dict[str, float]:
    """Raw composite fundamental percentile keyed by symbol, per cursor.

    Each kind in ``_FUND_KINDS`` contributes its cross-section percentile over
    the readable names in ``ctx.symbols`` (``fund_cross_section`` -- itself
    cached per cursor inside ``_fund_amp``). When ``turnover`` is True the
    ``_turnover_pct`` cross-section joins the same mean as one more kind, when
    ``revaccel`` is True the ``revaccel`` cross-section does too, and when
    ``entry_ret`` is True the ``_entry_ret_pct`` cross-section does too. A
    symbol's composite ``r`` is the plain mean of the percentiles it is
    readable in, and ABSENT when readable in none -- so ``0 <= r <= 1``
    cross-sectionally. The rank gate reads the tails off the very same number
    ``_fund_composite`` maps through ``fund_mult``.

    Cached per cursor AND all flags in ``ctx.shared`` under its own bounded key.
    """
    cache: dict[object, dict[str, float]] = ctx.shared.setdefault(_FUND_PCT_KEY, {})
    p: Params = ctx.params
    turnover, revaccel, entry_ret = p.fund_turnover, p.fund_revaccel, p.entry_ret
    stamp: object = (ctx.candle.timestamp, turnover, revaccel, entry_ret)
    if stamp in cache:
        return cache[stamp]
    per_kind: dict[str, list[float]] = {}
    kinds: tuple[FundMetric, ...] = (
        (*_FUND_KINDS, "revaccel") if revaccel else _FUND_KINDS
    )
    # Percentiles do not depend on the multiplier strength (only mean_mult does),
    # so one fixed strength serves every config; the key carries the flags.
    for kind in kinds:
        for sym, r in fund_cross_section(ctx, FundTilt(kind, 1.0)).pct.items():
            per_kind.setdefault(sym, []).append(r)
    if turnover:
        for sym, r in _turnover_pct(ctx).items():
            per_kind.setdefault(sym, []).append(r)
    if entry_ret:
        er = _entry_ret_pct(ctx)
        if er:
            for sym, rs in per_kind.items():
                e = er.get(sym)
                if e is not None:
                    rs.append(e)
    out = {sym: float(np.mean(rs)) for sym, rs in per_kind.items()}
    assert all(np.isfinite(r) for r in out.values()), "composite percentile non-finite"
    if len(cache) > 8:  # keep the per-run cache bounded
        cache.clear()
    cache[stamp] = out
    return out


def _fund_composite(ctx: StrategyContext, strength: float) -> dict[str, float]:
    """Conserved composite fundamental multiplier keyed by symbol.

    Reads the per-kind percentile means from ``_fund_pct`` (all flags
    included), maps each through ``fund_mult``, and divides by the readable
    composite cohort's mean -- the same conservation as
    ``_fund_amp.fund_score``: re-rank, never systematically lever. Absent when
    readable in no kind. ``strength == 0`` disables it.

    Cached per cursor AND all flags in ``ctx.shared`` under its own key
    (bounded like ``_fund_amp``'s cross-section cache).
    """
    if strength == 0.0:
        return {}
    cache: dict[object, dict[str, float]] = ctx.shared.setdefault(_FUND_XS_KEY, {})
    p: Params = ctx.params
    turnover, revaccel, entry_ret = p.fund_turnover, p.fund_revaccel, p.entry_ret
    stamp: object = (ctx.candle.timestamp, turnover, revaccel, entry_ret)
    if stamp in cache:
        return cache[stamp]
    pct = _fund_pct(ctx)
    if not pct:
        out: dict[str, float] = {}
    else:
        mults = {sym: fund_mult(strength, r) for sym, r in pct.items()}
        mean = float(np.mean(list(mults.values())))
        out = {sym: m / mean for sym, m in mults.items()} if mean > 0.0 else {}
    if len(cache) > 8:  # keep the per-run cache bounded
        cache.clear()
    cache[stamp] = out
    return out
