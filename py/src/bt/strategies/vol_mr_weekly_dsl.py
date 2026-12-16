"""Volatility mean-reversion, weekly cadence on daily bars, long+short.

Archetype: **Mean Reversion (of volatility), long+short.** The traded state is
a volatility extreme, not a price level: a name whose realized weekly volatility
sits in the top quintile of its own trailing year is armed, and the position
exits once volatility has normalized back to its median. Hysteresis
(enter ``>= enter_pct``, exit ``<= 0.5``) is intentional -- a single threshold
would whipsaw on the boundary.

The price-derived vol percentile CONFIRMS and TIMES the extreme state; it is
not claimed to lead a move. The direction call belongs to the term structure
(below).

VIX/VIX3M term-structure direction band -- doctrine: VIX is the only leading
indicator in this strategy; the price-derived vol percentile only confirms and
times the entry, while the term-structure picks the SIDE. The band is a
CONTINUOUS signed score in ``[-1, +1]``, never a binary gate, so the direction
fades through zero instead of snapping:

    ratio = vix / vix3m
    mid   = (lo + hi) / 2
    half  = (hi - lo) / 2
    score = clamp((mid - ratio) / half, -1.0, +1.0)

* ``+1.0`` at/below ``lo`` -- calm contango = full LONG.
* linear ramp through ``0.0`` at ``mid`` -- ``|score| ~ 0`` = no entry.
* ``-1.0`` at/above ``hi`` -- backwardation = full SHORT.

``size *= abs(score)`` and the sign picks the leg: ``score > 0 -> ctx.long``,
``score < 0 -> ctx.short``. The exit (``p <= _EXIT_PCT``) is unchanged and
closes whichever side's lot(s) are open -- the term structure never forces an
exit.

Thresholds are fixed from the ratio distribution, not from P&L. Over the 4y
daily window 2021-01-01..2024-12-31 (n=1461) the VIX/VIX3M ratio has median
``0.880`` (p25 0.840, p75 0.930, p90 0.967, p99 1.011, max 1.144); over full
history 2007-2026 p50 0.889, p90 0.999, p99 1.183, with 9.9% of prints at or
above parity. Hence the anchors ``vix_ts_lo = 0.84`` (25th pct) and
``vix_ts_hi = 0.93`` (75th pct): the lower quartile is calm -> long, the upper
quartile is stress -> short, and the interquartile ramp crosses zero at
``mid = 0.885``.

The short leg mirrors the long in the engine's notional-cash model: a short
consumes notional cash like a long, its PnL is ``(entry - exit) * qty``, and
``ctx.close`` returns the notional basis plus that PnL -- no separate
short-side sizing or exit logic exists here.

Neutral ``+1.0`` (long at full size) whenever the ratio cannot be read
(missing/empty series, non-finite print, ``vix3m <= 0``). Band OFF when both
params are ``0.0``, which is the default -- existing configs reproduce the
long-only baseline byte-identically and the macro surface is never touched.

VIX level STAND-ASIDE gate (``vix_level_min > 0``) -- long-only, no shorts;
this SUPERSEDES the old section-16 direction-with-level configs, where the
level picked a SHORT out of a stress-side band. The joint predicate is a stress
REGIME reading, not a directional call, so the mode stands aside instead of
picking a side. Rule: when ``signed < 0`` (ratio above ``mid`` of the band) AND
``vix > vix_level_min`` (band edges ``0.84/0.93``, level ``25``) the entry is
BLOCKED -- no new risk, nothing emitted. An unreadable VIX never blocks
(neutral allow), and ``signed == 0`` (ratio exactly at ``mid``, the rare corner)
is allowed as LONG -- the legacy ``signed == 0 -> no entry`` early-out applies
only to the band-only direction mode (``vix_level_min == 0``), which stays
exactly as it is today (signed long/short leg, ``abs(signed)`` size). Otherwise
the entry is LONG at band factor ``1.0``: the band only GATES here, it never
picks a side and never scales size, so an allowed entry sizes byte-identically
to the band-off tilt baseline for the same ``vol_score``/rank tilt. Held
positions are UNCHANGED -- a position open when the predicate turns on stays
open and exits on the normal ``p <= 0.5`` (plus any enabled PF lever); stand
aside means no NEW risk only. ``vix_level_min > 0`` requires the band edges
(``0 < vix_ts_lo < vix_ts_hi``). Threshold 25.0 is a round market stress level
sitting at the 84.6th percentile of the 4y daily VIX grid (p75 22.3, p90 27.5)
-- chosen from the distribution, not P&L; it is also what makes the predicate
discriminating (2022, the one sustained-high-VIX year of 2021-2024, has it on
51.2% of days vs 1.1-7.9% elsewhere, while ratio-stress alone does not
discriminate).

Fundamental rank gate -- cross-sectional tail filter, not a fitted count:
``fund_rank_q`` is a QUANTILE cutoff over the readable ``ctx.symbols`` cohort
at the cursor, so ``0.25`` means the top/bottom quartile of the ~20 readable
names per side (about 4-5 names), never a hand-picked symbol count. The
ranked quantity is the SAME composite the ``fund_amp`` multiplier already
uses: the mean of the ``fcfmargin`` / ``revyoy`` / ``eps_yoy`` cross-sectional
percentiles, as-first-stated point-in-time, over the readable symbols. A LONG
needs the top tail ``r >= 1 - fund_rank_q``; a SHORT needs the bottom tail
``r <= fund_rank_q``; anything in the middle -- or a symbol with no readable
composite, which cannot be ranked -- emits no entry.

The gate REPLACES the ``fund_amp`` size multiplier rather than multiplying on
top of it: both read one composite, so keeping both would double-count the
same signal, and the bottom-ranked short would be crushed by the very factor
that selected it (the ``fund_mult`` floor). With the gate on ``fund_amp`` is
plain ``1.0`` and ``fund_str`` is therefore unused (entry size is
``base * vol_score * band_factor``). ``0.0`` disables the gate, which is the
default and reproduces the pre-gate behaviour byte-identically.

Tilt mode (``fund_rank_tilt=True``) replaces the hard admit/reject cutoff with
a CONTINUOUS rank->size multiplier over the FULL percentile range, derived
from the same composite percentile ``r`` (unreadable -> no entry, as before).
LONG: ``mult_long = r`` -- 0 at ``r == 0``, 0.5 at the mid rank (half size),
1.0 at ``r == 1``. SHORT: ``mult_short = 1 - r`` (symmetric mirror) -- 1.0 at
``r == 0``, 0 at ``r == 1``. No cutoff: every entry signal with ``r > 0``
trades on the long side (and ``r < 1`` on the short side), mid ranks simply
trade at reduced size; ``r == 0`` long / ``r == 1`` short give ``mult <= 0``
and emit no entry. ``fund_rank_q`` is NOT part of the tilt value here -- it is
only the enabling switch for the rank mechanism (must be in ``(0, 0.5]``), so
``fund_rank_tilt`` is meaningful only when ``fund_rank_q > 0``. Tilt also
REPLACES ``fund_amp`` (plain ``1.0``, no double-count): entry size is
``base * vol_score * band_factor * mult``.

Params (20): ``vol_win``, ``base_win``, ``enter_pct``, ``fund_str``,
``vix_ts_lo``, ``vix_ts_hi``, ``vix_level_min``, ``fund_rank_q``,
``fund_rank_tilt``, ``exit_on_rank_loss``, ``stop_pct``, ``max_hold_weeks``,
``fund_turnover``, ``fund_revaccel``, ``fund_ratio``, ``size_mult``, ``ride_k``,
``cut_k``, ``vol_halflife``, ``vol_range_win``
(band edges unchanged 0.84/0.93; band off = long-only
control; level gate 0 = band-only direction; rank gate 0 = off; size_mult 1.0
and ride_k/cut_k 0 = off).

PF levers (default off) -- three optional exit/stop mechanisms, each a no-op
at its default so every existing config reproduces byte-identically:

* ``exit_on_rank_loss`` (default ``False``): while holding, exit when the
  symbol's composite fundamental percentile ``r`` falls below ``0.5`` (the
  structural median, same median-exit spirit as ``_EXIT_PCT``). No numeric
  degree of freedom; an unreadable composite (``r is None``) never exits.
* ``stop_pct`` (default ``0.0``): hard entry stop as a fraction of the signal
  bar price -- ``price * (1 - stop_pct)`` long, ``price * (1 + stop_pct)``
  short -- handed to the engine as an absolute ``sl`` price; the engine owns
  the intrabar/gap-adjusted fill. One param; ``0.0`` disables (no
  ``ctx.price`` call).
* ``max_hold_weeks`` (default ``0``): time stop after ``N`` weekly evaluations
  held, counted per symbol in ``ctx.shared``; closes at the ``N``-th weekly
  evaluation while held. One param; ``0`` disables.

Turnover profile factor (opt-in) -- ``fund_turnover=True`` adds a fourth
per-symbol percentile to the composite mean: ``turnover = mean(close *
volume over the last 20 daily bars) / TTM revenue``, i.e. 20-day average
dollar volume over trailing revenue. Both legs are point-in-time and
cursor-safe (candles via the cursor-truncated base feed, revenue via ``_ttm``
over the visible spans), and the ratio is split-invariant so no market-cap
read is needed -- ``fundamental.shares_outstanding`` is as-filed (NOT
split-adjusted against the split-adjusted candles, e.g. NVDA's 2024-05-29
2.46B vs 2024-08-28 24.53B, a 10:1 split) and META/MSTR carry no shares rows,
so shares x close is unusable. The percentile is computed across the readable
``ctx.symbols`` (``pct_rank``), included in the composite mean alongside
``_FUND_KINDS`` when the flag is on, and absent when either leg is
unreadable. Cost: 0 numeric params (``_TURNOVER_WIN = 20`` is a structural
constant) + 1 bool switch. Default off -> every existing config is
byte-identical.

NAMED COMPROMISE -- why ``bars[0]`` is ``"1d"`` and not ``"1w"``:

* ``1w`` is not a supported engine base interval: ``bars_per_trading_day("1w")``
  raises ``ValueError: unrecognised bar size '1w'``, so ``bars: ["1w"]`` cannot
  even parse warmup.
* An HTF ``"1w"`` feed is resampled with pandas W-SU (buckets labelled by
  week-END), and the CandleStore one-bucket HTF completion lag would hide a
  completed week for one extra week.

So the base bar is ``"1d"`` and the module implements the weekly cadence itself:
per symbol, once per ISO week -- on that symbol's FIRST daily bar of a new ISO
week -- it finalises the prior week's close and evaluates the vol percentile
using only weekly closes completed before that bar. Orders fill at the next
daily open (``TradeSignal.fill_at_next_open`` default True), so the prior
Friday's close sets the signal and Monday's open (or the next session's open)
pays for it.

Signal formula (per symbol, on completed weekly closes ``C_0 < C_1 < ...``,
each the last trading day's close of its ISO week):

* weekly log returns ``r_i = ln(C_i / C_{i-1})``;
* realized weekly vol ``v_t = std(r`` over the last ``vol_win`` weekly returns,
  ``ddof=1)``;
* percentile ``p_t`` = rank of ``v_t`` within its own trailing ``base_win``-long
  window of weekly ``v`` readings INCLUDING the current one:
  ``p = (below + 0.5 * ties) / (base_win - 1)`` with ``below = count(hist < now)``
  and ``ties = count(hist == now) - 1`` (the repo's ``pct_rank`` rule, so it
  ranks exactly like every other cross-sectional factor);
* ENTRY (flat): ``p_t >= enter_pct`` and a non-zero band score, then the
  fundamental rank tail agrees (gate on; or the rank tilt scales the size) ->
  open the leg the score signs (``ctx.long`` / ``ctx.short``);
* EXIT (holding): ``p_t <= _EXIT_PCT`` (median = "vol normalized") ->
  ``ctx.close`` (closes either side). No stops, no take-profit: the MR exit on
  normalization is the only exit.

At least ``base_win + vol_win`` completed weekly closes are needed before the
percentile exists, so ``warmup`` must cover that many weeks.

EWMA volatility estimator (opt-in) -- ``vol_halflife > 0`` replaces the
equal-weight ``vol_win`` std with ``var_t = (1-lambda)*r_t^2 + lambda*var_(t-1)``,
``lambda = 0.5^(1/vol_halflife)``, seeded ``var_0 = r_0^2`` at the first retained
weekly return and recursed over all retained weekly returns; retention is
extended to ``base_win + _EWMA_SEED_WEEKS`` (= base_win + 52) closes for seed
convergence (oldest-seed weight at the oldest percentile reading is then at
most ``2^(-52/vol_halflife)``). The percentile-over-``base_win``-readings,
``enter_pct=0.80`` and ``p <= 0.5`` exit machinery is unchanged;
``vol_halflife = 0.0`` = the equal-weight path (byte-identical).

Parkinson range-based estimator (opt-in) -- ``vol_range_win > 0`` replaces the
close-to-close sigma with a high/low (range) estimator. Weekly H/L is the max
high / min low over the daily bars of each COMPLETED ISO week (finalised at the
same weekly rollover as the closes, so the forming week never enters history);
per-week ``sq = (ln(H/L))^2``; pooled over ``vol_range_win`` weeks:
``sigma_P = sqrt(mean(sq) / (4 * ln 2))``. The percentile ranks the newest
``sigma_P`` within its trailing ``base_win`` weekly readings (same tie rule),
``enter_pct = 0.80`` and the ``p <= 0.5`` exit are unchanged. ``vol_range_win = 0``
= the existing path; precedence is range > EWMA > equal-weight; retention is
``base_win + vol_range_win`` completed weeks; declared param count 20.

Daily cadence (opt-in) -- ``cadence="daily"`` evaluates on every daily bar from
the cursor-truncated daily close series (``ctx.ta.close``, no ISO-week
aggregation); the same ``_vol_percentile`` machinery runs with ``vol_win`` /
``base_win`` in DAYS (the weekly 4w/52w translation is 20d/252d, supplied by the
config, not converted in code); same ``enter_pct=0.80`` / exit ``p<=0.5``, same
rank tilt/turnover/revaccel/size_mult, fills next daily open; daily mode uses
the equal-weight estimator only (EWMA/Parkinson switches are weekly-path-only
and ignored); ``cadence="weekly"`` default byte-identical; declared param count
21.

Sizing -- dynamic score, never binary fixed-size:

    size = (_MAX_GROSS / (_VOL_SCORE_MAX * N)) * vol_score * fund_amp * band_factor

with ``N = max(1, len(ctx.symbols))`` and ``size_mode="equity"``. ``band_factor``
is ``abs(ts_score)`` in the band-only direction mode and plain ``1.0`` in the
stand-aside mode (the band gates there, it never sizes).

* ``vol_score = 1.0 + (p - enter_pct) / (1.0 - enter_pct)`` clamped to
  ``[1.0, _VOL_SCORE_MAX]``: 1.0 at the arming threshold, 2.0 at the top
  percentile. Structural -- the signal's own strength IS the sizing input.
* ``fund_amp`` -- CONSERVED composite fundamental multiplier (mean of per-kind
  percentiles over ``_FUND_KINDS``, mapped through ``fund_mult`` and divided by
  the readable cohort's mean multiplier, so the factor re-ranks instead of
  levering). ``1.0`` when unreadable, and ``fund_str == 0`` disables it. With
  the fundamental rank gate (or its tilt mode) active this multiplier is
  replaced by plain ``1.0`` (see the rank gate paragraph above).
* ``ts_score`` -- signed VIX/VIX3M term-structure band in ``[-1, +1]``:
  ``+1.0`` when off or unreadable (long-only control), ``> 0`` long leg,
  ``< 0`` short leg (see the section above).
* ``_MAX_GROSS = 0.6``: gross deployment budget -- if every name in the universe
  fired at top vol percentile with neutral fundamentals, gross would be 60% of
  equity. ``_VOL_SCORE_MAX = 2.0``, ``_EXIT_PCT = 0.5``, and ``_FUND_KINDS`` are
  structural constants, not params.

Capital utilisation & volatility-scaled exits (default off) -- three params, all
no-ops at their defaults so every existing config is byte-identical:

* ``size_mult`` (default ``1.0``) multiplies the per-position size. The
  ``_MAX_GROSS = 0.6`` budget is a CAP, not a target: realised gross sits near
  6.6% of equity with roughly 6 names concurrent, so the budget is far from
  binding and there is room to lever the same signal.
* ``ride_k`` (default ``0.0``, off): while IN profit, a trailing giveback from
  the highest weekly close since entry ``hi`` -- exit when
  ``close_t <= hi * (1 - ride_k * vol_w)``. This REPLACES the ``p <= 0.5`` exit
  while the position is in profit (the winner is ridden instead of being closed
  on vol normalization). ``hi`` keeps updating while the position is not in
  profit, so a position that turns profitable trails its true peak since entry.
* ``cut_k`` (default ``0.0``, off): while NOT in profit, exit when
  ``close_t <= entry * (1 - cut_k * vol_w)``. A UNION with the ``p <= 0.5``
  exit; never applied to winners (``cut_k`` only cuts, it never trails).

``vol_w = std(last vol_win weekly log returns, ddof=1)`` over the completed
weekly closes. All three are evaluated on the completed weekly close at the
weekly rollover, so the fill lands on the next daily open like every other
signal. ``0`` / ``1.0`` defaults are no-ops; declared param count is now 18.

Feature-test composite extensions (opt-in) -- two bool switches, 0 numeric
params, both default off (no-op, so every existing config is byte-identical):

* ``fund_revaccel`` (default ``False``): adds the ``_fund_amp`` ``revaccel``
  (revenue-acceleration) cross-section percentile to the composite mean, as
  one more kind alongside ``_FUND_KINDS``.
* ``fund_ratio`` (default ``False``): adds the VIX/VIX3M ratio's trailing
  ``_RATIO_RANK_WIN = 250`` daily-print percentile to the composite mean. This
  is a date-level scalar, so the same reading is appended to EVERY symbol's
  per-kind list -- through ``mult = r`` it acts as a time-series size tilt
  rather than a cross-sectional rank. Requires the macro assets; unreadable
  macro leaves the composite as the plain fundamental mean.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from src.bt.strategies._fund_amp import (
    FundMetric,
    _fund_pit,
    _ttm,
    fund_cross_section,
    fund_mult,
    pct_rank,
)
from src.bt.strategies.dsl import StrategyContext, strategy
from src.bt.strategies.types import StrategyParams
from src.indicators.macro._shared import load_daily

STRATEGY_TYPE = "vol_mr_weekly_dsl"
_STATE_KEY = "vol_mr_weekly_state"
_FUND_XS_KEY = "vol_mr_weekly_fund_xs"
_FUND_PCT_KEY = "vol_mr_weekly_fund_pct"
_TURNOVER_PCT_KEY = "vol_mr_weekly_turnover_pct"
_RATIO_SERIES_KEY = "vol_mr_weekly_ratio_series"
_RATIO_RANK_KEY = "vol_mr_weekly_ratio_rank"
_TS_CACHE_KEY = "vol_mr_weekly_ts_cache"
_HELD_KEY = "vol_mr_weekly_held_weeks"
#: Running max of the completed weekly closes since entry, per symbol. Only
#: allocated when ``ride_k > 0`` (the ride lever's trailing high).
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
#: Daily ratio prints in the VIX/VIX3M own-history percentile window (~1 year).
_RATIO_RANK_WIN: int = 250
#: Extra weekly closes retained as EWMA seed returns: one year of seeding caps
#: the oldest seed's weight at 2^(-52/halflife) when it enters a percentile
#: reading, so a 2y warmup still yields a percentile at trading start.
_EWMA_SEED_WEEKS: int = 52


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
    # -- regime: VIX/VIX3M term-structure direction band (LONG <-> SHORT) ------
    vix_ts_lo: float = 0.0  # 0/0 = band OFF (neutral, byte-identical baseline)
    vix_ts_hi: float = 0.0  # active when 0 < vix_ts_lo < vix_ts_hi
    vix_level_min: float = 0.0  # 0 = off; >0 = stand-aside gate (long-only)
    # -- regime: cross-sectional fundamental rank gate (tail only) ------------
    fund_rank_q: float = 0.0  # 0 = OFF; >0 = gate (LONG r >= 1-q, SHORT r <= q)
    # -- regime: rank->size tilt in place of the hard gate (needs q > 0) -------
    fund_rank_tilt: bool = False  # True = continuous mult instead of admit/reject
    # -- PF levers (all default-off; no-op when unset) ------------------------
    exit_on_rank_loss: bool = False  # exit while holding when composite r < 0.5
    stop_pct: float = 0.0  # 0 = off; hard stop distance as fraction of price
    max_hold_weeks: int = 0  # 0 = off; close after N weekly evaluations held
    # -- opt-in 4th composite factor (adv20$/TTM revenue percentile) ---------
    fund_turnover: bool = False  # True = add turnover percentile to composite
    # -- capital utilisation & volatility-scaled exits (default off/no-op) ----
    size_mult: float = 1.0  # per-position size multiplier (1.0 = base 0.6/(2N))
    # >0 = winner ride: exit on a >= k*vol_w giveback from the high close,
    # replacing the p<=0.5 exit while the position is in profit.
    ride_k: float = 0.0
    # >0 = loser cut: exit when close <= entry*(1 - k*vol_w) while not in profit.
    cut_k: float = 0.0
    # -- feature-test composite extensions (both default off = no-op) ---------
    fund_revaccel: bool = False  # True = add revaccel pct to composite
    fund_ratio: bool = False  # True = add VIX/VIX3M ratio rank to composite
    # 0.0 = OFF (equal-weight vol_win std path); >0 = EWMA half-life in weeks.
    vol_halflife: float = 0.0
    # 0 = OFF (vol_halflife / vol_win path); >0 = pooled Parkinson over this
    # many completed weekly H/L ranges. Takes precedence over vol_halflife.
    vol_range_win: int = 0
    # "weekly" = existing ISO-week rollover path; "daily" = evaluate on every
    # daily bar (vol_win / base_win then count DAYS; EWMA/Parkinson ignored).
    cadence: str = "weekly"

    def __post_init__(self) -> None:
        if self.vol_win < 2:
            raise ValueError(f"vol_win must be >= 2, got {self.vol_win}")
        if self.base_win < 2:
            raise ValueError(f"base_win must be >= 2, got {self.base_win}")
        if not 0.0 < self.enter_pct < 1.0:
            raise ValueError(f"enter_pct must be in (0, 1), got {self.enter_pct}")
        if self.fund_str < 0.0:
            raise ValueError(f"fund_str must be >= 0, got {self.fund_str}")
        if self.vix_level_min < 0.0:
            raise ValueError(f"vix_level_min must be >= 0, got {self.vix_level_min}")
        # 0.5 is allowed: the tails meet in the middle, so the long side admits
        # the upper half (r >= 0.5) and the short side the lower half.
        if self.fund_rank_q < 0.0 or self.fund_rank_q > 0.5:
            raise ValueError(
                f"fund_rank_q (quantile cutoff) must be in [0, 0.5]; 0 disables, "
                f"got {self.fund_rank_q}"
            )
        if self.vix_ts_lo < 0.0 or self.vix_ts_hi < 0.0:
            raise ValueError(
                f"vix_ts_lo and vix_ts_hi must be >= 0, got "
                f"{self.vix_ts_lo}, {self.vix_ts_hi}"
            )
        # 0/0 is the only off form; any positive bound requires lo < hi.
        if (self.vix_ts_lo > 0.0 or self.vix_ts_hi > 0.0) and not (
            0.0 < self.vix_ts_lo < self.vix_ts_hi
        ):
            raise ValueError(
                f"vix_ts thresholds need 0 < lo < hi (or both 0 to disable), "
                f"got lo={self.vix_ts_lo}, hi={self.vix_ts_hi}"
            )
        # Stand-aside mode reads the band's stress side (ratio > mid), so it has
        # no meaning without the band edges.
        if self.vix_level_min > 0.0 and not (0.0 < self.vix_ts_lo < self.vix_ts_hi):
            raise ValueError(
                "stand-aside mode needs the band edges 0 < vix_ts_lo < vix_ts_hi, "
                f"got lo={self.vix_ts_lo}, hi={self.vix_ts_hi}"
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
        if self.ride_k < 0.0:
            raise ValueError(f"ride_k must be >= 0, got {self.ride_k}")
        if self.cut_k < 0.0:
            raise ValueError(f"cut_k must be >= 0, got {self.cut_k}")
        if self.vol_halflife < 0.0:
            raise ValueError(f"vol_halflife must be >= 0, got {self.vol_halflife}")
        if self.vol_range_win < 0:
            raise ValueError(f"vol_range_win must be >= 0, got {self.vol_range_win}")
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
    ``week_high`` / ``week_low`` are the running max high / min low of the
    FORMING week; ``highs`` / ``lows`` hold the completed weekly ranges, kept in
    lockstep with ``closes`` (appended and trimmed together).
    """

    seen_n: int
    week_key: tuple[int, int]
    week_close: float
    closes: list[float] = field(default_factory=list)
    week_high: float = 0.0
    week_low: float = 0.0
    highs: list[float] = field(default_factory=list)
    lows: list[float] = field(default_factory=list)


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
        hi = float(ctx.ta.field(sym, "high")[-1])
        lo = float(ctx.ta.field(sym, "low")[-1])
        if not (np.isfinite(hi) and np.isfinite(lo) and lo > 0.0 and hi >= lo):
            hi = lo = close  # a bad bar never corrupts the week's range
        st = state.get(sym)
        if st is None:
            state[sym] = _SymState(
                seen_n=n,
                week_key=wk,
                week_close=close,
                week_high=hi,
                week_low=lo,
            )
            continue
        if n <= st.seen_n:
            continue  # this symbol has no new bar at this cursor
        st.seen_n = n
        if wk == st.week_key:
            # running close and H/L envelope of the current (forming) week
            st.week_close = close
            st.week_high = max(st.week_high, hi)
            st.week_low = min(st.week_low, lo)
            continue
        # New ISO week -> finalise the prior week and evaluate.
        st.closes.append(st.week_close)
        st.highs.append(st.week_high)
        st.lows.append(st.week_low)
        keep = params.base_win + params.vol_win + 1
        if params.vol_halflife > 0.0:
            # EWMA seeds at the first retained return, so it keeps extra history.
            keep = max(keep, params.base_win + _EWMA_SEED_WEEKS)
        if params.vol_range_win > 0:
            keep = max(keep, params.base_win + params.vol_range_win)
        if len(st.closes) > keep:
            # Appended in lockstep, so the three lists stay index-aligned.
            del st.closes[:-keep]
            del st.highs[:-keep]
            del st.lows[:-keep]
        st.week_key = wk
        st.week_close = close
        st.week_high = hi
        st.week_low = lo
        if params.vol_range_win > 0:
            pct = _parkinson_percentile(
                st.highs, st.lows, params.vol_range_win, params.base_win
            )
        else:
            pct = _vol_percentile(
                st.closes, params.vol_win, params.base_win, params.vol_halflife
            )
        if pct is None or ctx.phase != "trade":
            continue  # warmup: accumulate only, never emit
        # vol_w is only needed by the vol-scaled exits, so a default config
        # never pays for the extra std.
        vol_w = (
            _vol_now(st.closes, params.vol_win)
            if params.ride_k > 0.0 or params.cut_k > 0.0
            else None
        )
        close_t = float(st.closes[-1])  # the just-completed week's close
        _evaluate(ctx, params, sym, pct, close_t, vol_w)


def _on_candle_daily(ctx: StrategyContext, p: Params) -> None:
    """Daily-cadence path: evaluate every symbol on each NEW daily bar.

    No ISO-week aggregation -- ``ctx.ta.close(sym)`` is the cursor-truncated
    daily close series, ``vol_win`` / ``base_win`` count DAYS, and the
    equal-weight ``_vol_percentile`` branch ranks the newest daily realized
    vol against its own trailing ``base_win`` daily readings. ``seen`` tracks
    each symbol's visible bar count so the signal fires once per new bar.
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
        vol_w = _vol_now(arr, p.vol_win)  # exit-lever vol measure
        _evaluate(ctx, p, sym, pct, close_t, vol_w)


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
    vol_halflife: float = 0.0,
) -> float | None:
    """Own-history percentile of the newest realized weekly vol, or ``None``.

    ``closes`` are completed weekly closes in ascending time order. Equal-weight
    path (``vol_halflife <= 0``): taken over the last ``base_win + vol_win``
    closes (so exactly ``base_win`` vol readings exist, each from ``vol_win``
    log returns), the newest reading is ranked against its own trailing window
    -- INCLUDING itself -- with the repo's ``pct_rank`` tie rule. EWMA path
    (``vol_halflife > 0``): the sigma series is recursed over ALL of ``closes``
    (seeded at the first retained return, so the caller must retain enough
    history), and the percentile ranks the last ``base_win`` readings. ``None``
    until enough closes exist.
    """
    assert vol_win >= 2, f"vol_win must be >= 2, got {vol_win}"
    assert base_win >= 2, f"base_win must be >= 2, got {base_win}"
    assert vol_halflife >= 0.0, f"vol_halflife must be >= 0, got {vol_halflife}"
    if vol_halflife > 0.0:
        arr = np.asarray(closes, dtype=float)
        if not np.all(np.isfinite(arr)) or not np.all(arr > 0.0):
            return None
        rets = np.diff(np.log(arr))
        if rets.size < base_win:
            return None
        if not np.all(np.isfinite(rets)):
            return None
        lam = 0.5 ** (1.0 / vol_halflife)
        # Seed var_0 = r_0**2 at the first retained return; the recursion below
        # leaves sig[0] = |r_0| on that seed.
        var = float(rets[0]) ** 2
        sig = np.empty(rets.size, dtype=float)
        for i, r in enumerate(rets):
            var = (1.0 - lam) * float(r) * float(r) + lam * var
            sig[i] = math.sqrt(var)
        hist = sig[-base_win:]
    else:
        if len(closes) < base_win + vol_win:
            return None
        arr = np.asarray(closes[-(base_win + vol_win) :], dtype=float)
        if not np.all(np.isfinite(arr)):
            return None
        rets = np.diff(np.log(arr))
        if not np.all(np.isfinite(rets)):
            return None
        vols = sliding_window_view(rets, vol_win).std(axis=1, ddof=1)
        assert vols.size == base_win, (
            f"expected {base_win} vol readings, got {vols.size}"
        )
        hist = vols[-base_win:]
    now = float(hist[-1])
    below = int(np.sum(hist < now))
    ties = int(np.sum(hist == now)) - 1
    pct = float((below + 0.5 * ties) / (base_win - 1))
    assert 0.0 <= pct <= 1.0, f"percentile out of range: {pct}"
    return pct


def _parkinson_percentile(
    highs: list[float],
    lows: list[float],
    range_win: int,
    base_win: int,
) -> float | None:
    """Own-history percentile of the newest pooled Parkinson sigma, or ``None``.

    ``highs`` / ``lows`` are the COMPLETED weekly ranges in ascending time
    order (index-aligned). Per week ``sq_i = (ln(H_i/L_i))^2``; pooled over the
    last ``range_win`` weeks ``sigma_P = sqrt(mean(sq) / (4 * ln 2))`` -- the
    single-bar Parkinson estimator with the mean inside the square root.
    ``base_win`` pooled readings are ranked against each other with the repo's
    ``pct_rank`` tie rule. ``None`` until ``base_win + range_win - 1`` weeks
    exist or any input range is non-finite/non-positive/inverted.
    """
    assert range_win >= 1, f"range_win must be >= 1, got {range_win}"
    assert base_win >= 2, f"base_win must be >= 2, got {base_win}"
    n = len(highs)
    if len(lows) != n:
        return None
    if n < base_win + range_win - 1:
        return None
    m = base_win + range_win - 1
    h = np.asarray(highs[-m:], dtype=float)
    l = np.asarray(lows[-m:], dtype=float)
    if not np.all(np.isfinite(h)) or not np.all(np.isfinite(l)):
        return None
    if not np.all(h > 0.0) or not np.all(l > 0.0):
        return None
    if not np.all(h >= l):
        return None
    sq = np.log(h / l) ** 2
    pooled = sliding_window_view(sq, range_win).mean(axis=1) / (4.0 * np.log(2.0))
    assert pooled.size == base_win, (
        f"expected {base_win} pooled readings, got {pooled.size}"
    )
    sig = np.sqrt(pooled)
    hist = sig[-base_win:]
    now = float(hist[-1])
    below = int(np.sum(hist < now))
    ties = int(np.sum(hist == now)) - 1
    pct = float((below + 0.5 * ties) / (base_win - 1))
    assert 0.0 <= pct <= 1.0, f"percentile out of range: {pct}"
    return pct


def _evaluate(
    ctx: StrategyContext,
    p: Params,
    sym: str,
    pct: float,
    close_t: float,
    vol_w: float | None,
) -> None:
    """Emit the exit (holding) or the score-sized entry (flat) for ``sym``.

    ``close_t`` is the completed weekly close that produced ``pct``, and
    ``vol_w`` its realized weekly vol (``None`` when unreadable/skipped).
    """
    holding = ctx.position(sym) is not None
    if holding:
        # Held-week counter is only touched when the time stop is active.
        held: dict[str, int] | None = None
        if p.max_hold_weeks > 0:
            held = ctx.shared.setdefault(_HELD_KEY, {})
        # Vol-scaled exit state, allocated only when the ride lever is on.
        hold_hi: dict[str, float] | None = (
            ctx.shared.setdefault(_HOLD_HIGH_KEY, {}) if p.ride_k > 0.0 else None
        )
        entry = ctx.avg_entry(sym)
        in_profit = entry is not None and close_t > entry
        ride_exit = False
        hi: float | None = None
        if hold_hi is not None:
            prev = hold_hi.get(sym)
            hi = close_t if prev is None else max(prev, close_t)
            hold_hi[sym] = hi
            # The high updates even while NOT in profit (so a position turning
            # profitable trails its true peak since entry), but it only EXITS
            # in profit -- a loser is ``cut_k``'s job, never the ride's.
            if (
                in_profit
                and vol_w is not None
                and close_t <= hi * (1.0 - p.ride_k * vol_w)
            ):
                ride_exit = True
        # ``cut_k`` only ever acts while NOT in profit: it cuts losers, it never
        # trails a winner -- that is ``ride_k``'s job.
        cut_exit = (
            p.cut_k > 0.0
            and not in_profit
            and entry is not None
            and vol_w is not None
            and close_t <= entry * (1.0 - p.cut_k * vol_w)
        )
        if ride_exit:
            assert hold_hi is not None, "ride exit requires the high-close map"
            assert hi is not None, "ride exit requires the running high"
            assert vol_w is not None, "ride exit requires a vol reading"
            hold_hi.pop(sym, None)
            if held is not None:
                held.pop(sym, None)
            ctx.close(
                sym,
                reason=(
                    f"[vol-mr] ride stop c={close_t:.2f} hi={hi:.2f} vol={vol_w:.3f}"
                ),
            )
            return
        if cut_exit:
            assert entry is not None, "cut exit requires an entry price"
            assert vol_w is not None, "cut exit requires a vol reading"
            if hold_hi is not None:
                hold_hi.pop(sym, None)
            if held is not None:
                held.pop(sym, None)
            ctx.close(
                sym,
                reason=(
                    f"[vol-mr] cut stop c={close_t:.2f} entry={entry:.2f} "
                    f"vol={vol_w:.3f}"
                ),
            )
            return
        # The ride REPLACES the normalization exit while in profit; with
        # ``ride_k == 0`` this is exactly the old condition.
        if pct <= _EXIT_PCT and not (p.ride_k > 0.0 and in_profit):
            if hold_hi is not None:
                hold_hi.pop(sym, None)
            if held is not None:
                held.pop(sym, None)
            ctx.close(sym, reason=f"[vol-mr] vol normalized p={pct:.2f}")
            return
        if p.exit_on_rank_loss:
            r = _fund_pct(ctx, p.fund_turnover, p.fund_revaccel, p.fund_ratio).get(sym)
            if r is not None and r < 0.5:
                if hold_hi is not None:
                    hold_hi.pop(sym, None)
                if held is not None:
                    held.pop(sym, None)
                ctx.close(sym, reason=f"[vol-mr] rank lost r={r:.2f}")
                return
        if held is not None:
            weeks = held.get(sym, 0) + 1
            if weeks >= p.max_hold_weeks:
                held.pop(sym, None)
                if hold_hi is not None:
                    hold_hi.pop(sym, None)
                ctx.close(sym, reason=f"[vol-mr] time stop {weeks}w")
            else:
                held[sym] = weeks
        return
    # Flat: drop the symbol's running high (``get`` -- never create the dict).
    if p.ride_k > 0.0:
        ctx.shared.get(_HOLD_HIGH_KEY, {}).pop(sym, None)
    if p.max_hold_weeks > 0:
        ctx.shared.setdefault(_HELD_KEY, {}).pop(sym, None)
    if pct < p.enter_pct:
        return
    vol_score = min(
        _VOL_SCORE_MAX,
        max(1.0, 1.0 + (pct - p.enter_pct) / (1.0 - p.enter_pct)),
    )
    signed = _vix_ts_score(ctx, p)
    stand_aside = p.vix_level_min > 0.0
    if not stand_aside and signed == 0.0:
        return  # exactly neutral on the band -> no side to take (direction mode)
    # Stand-aside mode is long-only: the band GATES new risk, it never picks a
    # side and never scales size (band factor 1.0 = band-off tilt baseline).
    short_side = False if stand_aside else signed < 0.0
    band_factor = 1.0 if stand_aside else abs(signed)
    assert 0.0 <= band_factor <= 1.0, f"band factor out of range: {band_factor}"
    assert not (stand_aside and short_side), "stand-aside mode must be long-only"
    level: float | None = None
    if stand_aside:
        level = _vix_last(ctx)
        # Stress side AND high VIX -> stand aside: no NEW entry. An unreadable
        # level never blocks (neutral allow). Held positions are untouched.
        if signed < 0.0 and level is not None and level > p.vix_level_min:
            return
    fund_amp = 1.0
    r: float | None = None
    mult = 1.0
    if p.fund_rank_q > 0.0:
        # Rank gate REPLACES fund_amp: both read the same composite, so
        # multiplying would double-count it, and the bottom-ranked short would
        # be crushed by the very factor that selected it (fund_mult's floor).
        r = _fund_pct(ctx, p.fund_turnover, p.fund_revaccel, p.fund_ratio).get(sym)
        if r is None:
            return  # unreadable composite cannot be ranked -> no entry
        if p.fund_rank_tilt:
            mult = _rank_tilt(r, short_side)
            if mult <= 0.0:
                return  # zero tilt (r == 0 long / r == 1 short) -> no entry
        elif short_side:
            if r > p.fund_rank_q:
                return
        elif r < 1.0 - p.fund_rank_q:
            return
    else:
        fund_amp = _fund_composite(
            ctx, p.fund_str, p.fund_turnover, p.fund_revaccel, p.fund_ratio
        ).get(sym, 1.0)
    n = max(1, len(ctx.symbols))
    size = (
        (_MAX_GROSS / (_VOL_SCORE_MAX * n))
        * vol_score
        * fund_amp
        * band_factor
        * mult
        * p.size_mult
    )
    if size <= 0:
        return
    reason = f"[vol-mr] vol stretched p={pct:.2f}"
    if p.vix_ts_lo > 0.0 or p.vix_ts_hi > 0.0:  # band active -> surface the score
        reason = f"{reason} ts={signed:+.2f}"
    if stand_aside and level is not None:
        reason = f"{reason} vix={level:.1f}"
    if r is not None:  # rank gate active -> surface the composite percentile
        reason = f"{reason} r={r:.2f}"
    sl: float | None = None
    if p.stop_pct > 0.0:
        px = ctx.price(sym)
        sl = px * (1.0 + p.stop_pct) if short_side else px * (1.0 - p.stop_pct)
    if not short_side:
        ctx.long(
            sym,
            size=size,
            sl=sl,
            tag="vol-mr",
            reason=reason,
            size_mode="equity",
        )
        return
    ctx.short(
        sym,
        size=size,
        sl=sl,
        tag="vol-mr",
        reason=reason,
        size_mode="equity",
    )


def _rank_tilt(r: float, short_side: bool) -> float:
    """Full-range continuous rank->size multiplier in ``[0, 1]`` from ``r``.

    LONG: ``mult = r`` -- 0 at ``r == 0``, 0.5 at the mid rank, 1.0 at ``r == 1``.
    SHORT: ``mult = 1 - r`` (symmetric mirror). No cutoff anywhere: the ramp
    spans the whole percentile range, so only the extreme (``r == 0`` long /
    ``r == 1`` short) drops out. ``q`` is the enabling switch only, never part
    of the value.
    """
    assert 0.0 <= r <= 1.0, f"composite percentile out of range: {r}"
    mult = (1.0 - r) if short_side else r
    assert 0.0 <= mult <= 1.0, f"tilt multiplier out of range: {mult}"
    return mult


def _ts_score_from_ratio(ratio: float, lo: float, hi: float) -> float:
    """Clamp ``(mid - ratio) / half`` into ``[-1, 1]`` (signed direction band).

    ``+1.0`` at/below ``lo`` (calm contango = full long), a linear ramp through
    ``0.0`` at ``mid = (lo + hi) / 2``, and ``-1.0`` at/above ``hi``
    (backwardation = full short).
    """
    assert 0.0 < lo < hi, f"need 0 < lo < hi, got lo={lo}, hi={hi}"
    assert np.isfinite(ratio), f"ratio must be finite, got {ratio}"
    mid = (lo + hi) / 2.0
    half = (hi - lo) / 2.0
    score = min(1.0, max(-1.0, (mid - ratio) / half))
    assert -1.0 <= score <= 1.0, f"ts score out of range: {score}"
    return score


def _vix_ts_score(ctx: StrategyContext, p: Params) -> float:
    """Signed VIX/VIX3M term-structure score for the current cursor.

    ``+1.0`` when the band is off, when either macro series is unreadable, or
    on a non-finite print (neutral -> long at full size). Off is checked FIRST
    so a no-band config never touches the macro files (byte-identical baseline).
    Cached per cursor timestamp in ``ctx.shared`` under its own bounded key.
    """
    if p.vix_ts_lo <= 0.0 and p.vix_ts_hi <= 0.0:
        return 1.0  # band OFF
    if p.vix_ts_hi <= p.vix_ts_lo:  # defensive: validation should prevent this
        return 1.0
    cache: dict[object, float] = ctx.shared.setdefault(_TS_CACHE_KEY, {})
    stamp = ctx.candle.timestamp
    if stamp in cache:
        return cache[stamp]
    try:
        vix = float(ctx.macro.vix.last())
        vix3m = float(ctx.macro.vix3m.last())
    except IndexError:
        score = 1.0  # no visible print yet -> neutral
    else:
        if not (np.isfinite(vix) and np.isfinite(vix3m)) or vix3m <= 0.0:
            score = 1.0
        else:
            score = _ts_score_from_ratio(vix / vix3m, p.vix_ts_lo, p.vix_ts_hi)
    if len(cache) > 8:  # keep the per-run cache bounded
        cache.clear()
    cache[stamp] = score
    return score


def _vix_last(ctx: StrategyContext) -> float | None:
    """Latest VIX print, or ``None`` when unreadable/non-finite.

    No cache: ``.last()`` is a cheap bisect and ``_vix_ts_score`` keeps its own.
    """
    try:
        x = float(ctx.macro.vix.last())
    except IndexError:
        return None
    return x if np.isfinite(x) else None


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


def _ratio_series(ctx: StrategyContext) -> tuple[np.ndarray, np.ndarray] | None:
    """Aligned positive VIX/VIX3M ratio prints, loaded ONCE per run.

    Daily forward-filled grids intersected on their shared dates, keeping only
    finite positive ratios so the percentile cannot be poisoned by a bad print;
    ``None`` when either macro asset is empty. Held in ``ctx.shared`` under
    ``_RATIO_SERIES_KEY`` -- the membership test is the cache check, so a
    stored ``None`` is remembered too.
    """
    if _RATIO_SERIES_KEY not in ctx.shared:
        vix, vix3m = load_daily("vix"), load_daily("vix3m")
        if vix.empty or vix3m.empty:
            ctx.shared[_RATIO_SERIES_KEY] = None
        else:
            both = pd.concat([vix, vix3m], axis=1, join="inner")
            v = both.to_numpy(dtype=float)
            ratio = v[:, 0] / v[:, 1]
            ok = np.isfinite(ratio) & (ratio > 0.0) & (v[:, 1] > 0.0)
            dates = np.asarray(both.index.values, dtype="datetime64[ns]")[ok]
            ctx.shared[_RATIO_SERIES_KEY] = (dates, ratio[ok])
    return ctx.shared[_RATIO_SERIES_KEY]


def _ratio_rank_now(ctx: StrategyContext) -> float | None:
    """Trailing percentile of the VIX/VIX3M ratio at the cursor, or ``None``.

    The reading is the latest daily print dated <= the cursor (``side="right"``
    minus one) -- the same macro rule ``_vix_ts_score`` relies on, so nothing
    dated after the cursor is visible. It is ranked within its own trailing
    ``_RATIO_RANK_WIN`` prints INCLUDING itself, with the repo's ``pct_rank``
    tie rule: ``(below + 0.5 * ties) / (n - 1)``, and 0.5 on a single print.
    Cached per cursor timestamp in ``ctx.shared`` under its own bounded key.
    """
    cache: dict[object, float | None] = ctx.shared.setdefault(_RATIO_RANK_KEY, {})
    stamp = ctx.candle.timestamp
    if stamp in cache:
        return cache[stamp]
    series = _ratio_series(ctx)
    if series is None:
        pct: float | None = None  # no macro -> composite stays plain fundamentals
    else:
        dates, ratio = series
        j = int(np.searchsorted(dates, np.datetime64(stamp), side="right")) - 1
        if j < 0:
            pct = None  # cursor predates every print
        else:
            cur = float(ratio[j])
            hist = ratio[max(0, j - _RATIO_RANK_WIN + 1) : j + 1]
            if hist.size > 1:
                below = int(np.sum(hist < cur))
                ties = int(np.sum(hist == cur)) - 1
                pct = float((below + 0.5 * ties) / (hist.size - 1))
            else:
                pct = 0.5  # a lone print has no history to rank against
            assert 0.0 <= pct <= 1.0, f"ratio percentile out of range: {pct}"
    if len(cache) > 8:  # keep the per-run cache bounded
        cache.clear()
    cache[stamp] = pct
    return pct


def _fund_pct(
    ctx: StrategyContext,
    turnover: bool = False,
    revaccel: bool = False,
    ratio: bool = False,
) -> dict[str, float]:
    """Raw composite fundamental percentile keyed by symbol, per cursor.

    Each kind in ``_FUND_KINDS`` contributes its cross-section percentile over
    the readable names in ``ctx.symbols`` (``fund_cross_section`` -- itself
    cached per cursor inside ``_fund_amp``). When ``turnover`` is True the
    ``_turnover_pct`` cross-section joins the same mean as one more kind, when
    ``revaccel`` is True the ``revaccel`` cross-section does too, and when
    ``ratio`` is True the date-level ``_ratio_rank_now`` scalar is appended to
    every symbol ALREADY present (it never adds a symbol -- membership and the
    rank gate's readable cohort are the fundamental kinds' doing). A symbol's
    composite ``r`` is the plain mean of the percentiles it is readable in, and
    ABSENT when readable in none -- so ``0 <= r <= 1`` cross-sectionally. The
    rank gate reads the tails off the very same number ``_fund_composite`` maps
    through ``fund_mult``.

    Cached per cursor AND all three flags in ``ctx.shared`` under its own
    bounded key.
    """
    cache: dict[object, dict[str, float]] = ctx.shared.setdefault(_FUND_PCT_KEY, {})
    stamp: object = (ctx.candle.timestamp, turnover, revaccel, ratio)
    if stamp in cache:
        return cache[stamp]
    per_kind: dict[str, list[float]] = {}
    kinds: tuple[FundMetric, ...] = (
        (*_FUND_KINDS, "revaccel") if revaccel else _FUND_KINDS
    )
    # Percentiles do not depend on the multiplier strength (only mean_mult does),
    # so one fixed strength serves every config; the key carries the flags.
    for kind in kinds:
        for sym, r in fund_cross_section(ctx, kind, 1.0).pct.items():
            per_kind.setdefault(sym, []).append(r)
    if turnover:
        for sym, r in _turnover_pct(ctx).items():
            per_kind.setdefault(sym, []).append(r)
    if ratio:
        rp = _ratio_rank_now(ctx)
        if rp is not None:
            for rs in per_kind.values():
                rs.append(rp)
    out = {sym: float(np.mean(rs)) for sym, rs in per_kind.items()}
    assert all(np.isfinite(r) for r in out.values()), "composite percentile non-finite"
    if len(cache) > 8:  # keep the per-run cache bounded
        cache.clear()
    cache[stamp] = out
    return out


def _fund_composite(
    ctx: StrategyContext,
    strength: float,
    turnover: bool = False,
    revaccel: bool = False,
    ratio: bool = False,
) -> dict[str, float]:
    """Conserved composite fundamental multiplier keyed by symbol.

    Reads the per-kind percentile means from ``_fund_pct`` (all three flags
    included), maps each through ``fund_mult``, and divides by the readable
    composite cohort's mean -- the same conservation as
    ``_fund_amp.fund_score``: re-rank, never systematically lever. Absent when
    readable in no kind. ``strength == 0`` disables it.

    Cached per cursor AND all three flags in ``ctx.shared`` under its own key
    (bounded like ``_fund_amp``'s cross-section cache).
    """
    if strength == 0.0:
        return {}
    cache: dict[object, dict[str, float]] = ctx.shared.setdefault(_FUND_XS_KEY, {})
    stamp: object = (ctx.candle.timestamp, turnover, revaccel, ratio)
    if stamp in cache:
        return cache[stamp]
    pct = _fund_pct(ctx, turnover, revaccel, ratio)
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
