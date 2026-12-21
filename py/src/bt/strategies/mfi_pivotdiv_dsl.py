"""Pivot-pair MFI divergence wave (long + short), cash-funded entries.

Archetype: Mean Reversion (divergence/absorption). Trades only a divergence wave:
swing low L1 -> intervening swing high -> swing low L2 with ``L2.price < L1.price``
and ``L2.mfi > L1.mfi + gap`` (bullish); shorts mirror on swing highs. Geometric
gates live in :mod:`src.bt.strategies.divergence_geometry`; this module only
exposes the shape knobs (``pivot_bars``, ``lookback``, ``min_gap_bars``,
``min_osc_gap``) and never re-derives a gate.

Capital: no exposure cap. Candidates rank by score, at most ``rank_topk`` per side
entered, strongest first. The lot comes from cash (:func:`_affordable`), which
returns the lots this bar can fund per admitted side; the rank slice is clamped
to that count (partial entry, not a whole-bar skip) and each lot is padded so no
fill is scaled or rejected; shorts fund from cash too. Sizing is participation-modulated with no
knob: ``risk_pct`` scaled by a shrink-only multiplier in ``[_AMP_FLOOR, 1]`` from
the signal bar's volume percentile in ``_VOL_WIN`` (:func:`_size_amp`) -- dry volume is absorption, heavy volume is distribution. An opt-in VIX percentile band has TWO edges, both shrink-only by ``vix_band_factor`` and both OFF by default: the calm end (``vix_band_lo`` > 0) damps while VIX ranks below it, the elevated end (``vix_hi`` < 1) damps while VIX ranks above it.

Opt-in backdrop gate (``tape_min``) governs ENTRY ADMISSION, not size: per bar the
cross-section is read once (universe median ``r20 = close[-1]/close[-21] - 1``) and
admits new entries only while ``-med >= tape_min``; exits and management are
unaffected, shorts gate symmetrically. ``tape_min=0.0`` is OFF, a byte-identical no-op; fewer than ``_PULLBACK_MIN_SYMBOLS`` contributors fails OPEN.

Documented negatives -- do not re-probe without new evidence (all REMOVED):
- VIX level band, VIX dynamics, VIX term-structure sizing: negative/flat.
- Short-leg admission gates: short leg negative standalone; needs a new EXIT.
- Trail-arming threshold: lifts win rate but cuts Sharpe, worsens MaxDD.
- Take-profit: truncates the right tail the skew funds.
- Own-drawdown distress sizing: cuts Sharpe, blows up kurtosis.
- SPY-drawdown tape size multiplier: flat; replaced by the admission gate.
- ``risk_amp`` score->size amplification: flat/negative.
- ``select_top_n`` cross-sectional selection: fewer trades, lower Sharpe.
- ``risk_fund`` fundamental tilt: higher kurtosis, worse OOS minimum.
- ``risk_topk`` dollar-volume concentration: no gain, worse MaxDD.
- ``time_stop_bars`` time stop: negative OOS minimum.
- Continuous size ramp on the universe-median pullback: negative; no probe.
- VWATR contraction-ratio divergence oscillator: negative vs the MFI path, flat
  across its scale-free gap knob; money flow, not ratio, carries the edge.
- VWATR coil->expansion release entry: negative; a neutral release has no
  selectivity on gated pullback bars.
- ATR-scaled own-name pullback entry: negative, MaxDD worse (cohort cap binds).
- VWATR coil-release breakout entry: negative, worse with the tape gate on.
- Dry-volume admission gate (volume pct <= x): flat 1.39-1.42 vs 1.43, MaxDD worse; tilt already prices it.
- Own-name ATR/close vol-contraction admission gate (coiled names): negative, Ann annihilated, kurtosis 32-76.
- Dry-volume size amplification (ceiling > 1.0): negative, Sharpe 1.43->1.10 at 2.0, breaks affordability (Scaled>0 >1.3).
- ``spread_max`` Corwin-Schultz spread admission gate: negative (gate stripped); the dampener alone carries the read.
- ``amihud_max`` Amihud illiquidity admission gate: negative, weaker than the spread read, no Sharpe gain.
- ``amihud_amp`` Amihud dampener: same information as ``spread_amp``, worse risk shape; dropped.
- ``gap_amp`` marginal-gap convex size ramp over ``min_osc_gap``: flat-to-negative, no Sharpe gain, worse MaxDD.
- ``rank_vol`` own-name ATR/close contraction rank axis: negative; reorders into weaker names, Sharpe down.
- VIX percentile band, CALM end (``vix_band_lo``, VWATR's exact read: structural 250-bar window,
  ``lo=0.45``/``factor=0.80``): NEGATIVE and monotone. Sweep lo {0.25..0.65} x factor {0.6,0.8,0.9}:
  every cell below control 1.43 (VWATR's own setting 1.388), Sharpe falls with BOTH a deeper lo and a
  deeper factor, no hump; Ann 12.90% -> 11.32-12.73%, MaxDD flat (-7.17% -> -7.06..-7.17%), trades
  unchanged at 618-619. The calm-end bucket does not overlap the book's drawdown.
- VIX percentile band, ELEVATED end (``vix_hi``, pct > hi -> ``vix_band_factor``): OPT-IN, shipped WIP
  (``strats/wip/mfi_pivotdiv_vixband.json``, hi 0.55 / factor 0.50). All 12 non-control cells beat
  control on Sharpe (1.43 -> 1.44-1.56, plateau over hi 0.40-0.70 x factor 0.50-0.80) and cut MaxDD
  (-7.17% -> -4.00..-6.20%) at 618 -> 626-649 trades, Scaled/Rejected 0; cost is Ann 12.90% -> 8.19-11.79%.
  Sharpe delta +0.13 is inside one Sharpe SE (~0.54); the DD cut is the credible part. OOS split of the
  best cell: mean 1.56 / min 0.36 vs control 1.51 / 0.39 -- no OOS separation, so WIP, not pass.
Surface is flat; ``tape_min`` is a plateau, not a spike. See ``strats/README.md``.
- VIX-regime entry STOP geometry (lo/hi mult on ``entry_stop_atr``, entry-time pct rank split 0.75):
  FLAT/negative. 25-cell sweep lo x hi {0.7,0.85,1.0,1.2,1.5}: control 1.43 is the max, all cells
  1.33-1.43, Ann 11.82-12.90%, MaxDD -6.83..-7.96%, Scaled/Rejected 0; hi>1.0 monotone worse
  (1.38/1.36), hi<1.0 worse MaxDD (-7.96%), lo>1.0 inert. Removed.
- VIX-regime CHANDELIER TRAIL width (same lo/hi split, entry-time rank, stored per trade): no win;
  25-cell best hi=1.5/lo=1.0 -> 1.46 / Ann 15.18% / MaxDD -10.65% / Kurt 10.74 / Win 52.53% /
  573 trades, Scaled/Rejected 0 (DD blowout for +0.03 Sharpe); OOS mean 1.44 / min 0.08 fails
  min > 0.10 (control 1.51/0.39); every other cell <= 1.43. Removed.
- ``accruals_tilt`` shrink-only tilt (``min(1, fund_score(ctx,"accruals",tilt,sym))``): NEGATIVE,
  monotone; tilt 1.0/2.0/3.0 -> Sharpe 1.42/1.36/1.36, Ann 10.35/8.64/8.03% (vs 12.90%),
  MaxDD -5.75/-6.06/-5.98% (pure de-risking), Kurt 12.5 -> 13.4-14.3, 638-648 trades,
  Scaled/Rejected 0. Removed.
- ``fund_kind``/``fund_tilt`` tilt direction REVERSED: the ``accruals_tilt`` entry above tilted WITH the
  factor (high accruals -> smaller). Re-probed as ``fund_kind="accruals"`` + NEGATIVE ``fund_tilt``, since
  ``fund_score`` maps ``1 + strength*(2r-1)`` and already ranks ``accruals`` inverted, so a negative
  strength is the direction that favours low accruals; the other FundKinds are probed one at a time.
  Both directions NEGATIVE (vixband base control 1.557 / Ann 8.67% / MaxDD -4.85% / Kurt 12.05 / 649 trades /
  Scaled-Rejected 0): accruals +1.5 -> 1.43 / 5.3% / -3.8% / Kurt 10.7; -1.5 -> 1.40 / 5.5% / -3.2% / Kurt
  17.2 / Skew 1.73. ALL 12 FundKinds at tilt {+1.5, -1.5} (0.0 = control): all negatives worse (1.24-1.46);
  ``fcfmarg_roc`` +1.5 -> 1.66 / 6.6% / -3.6% / Kurt 13.7, ``revaccel`` +1.5 -> 1.61 / 6.5% / -3.7% / Kurt
  13.6, rest 1.47-1.54. No kind clears WIN (Sharpe > 2); +0.10 within a Sharpe SE, Ann 8.7->6.6% with
  MaxDD -4.8->-3.6% is pure de-risking, 649 trades; ``fcfmarg_roc`` 4-fold OOS mean 1.66 / min 0.54 (base
  1.56 / 0.36), Scaled/Rejected 0 -> WIP ``strats/wip/mfi_pivotdiv_fcfmargroc.json``. Conclusion: shrink-only tilts
  de-risk only (never beat base beyond noise); do not re-probe accruals/FundKinds without new evidence.
- SIZE/AMP sweep (``risk_pct`` {0.075..0.20} x ``vix_band_factor`` {0.5,0.65,0.8,1.0}, 24 cells on each of
  the three bases, +9-cell fcfmargroc refinement): NEGATIVE vs the SPY benchmark-relative gate. No cell
  anywhere has BOTH Sharpe >= 1.5 AND Ann > SPY's 12.20% / Total > 121.97% over 2020-01-01..2026-12-08.
  - vixband: best Ann at Sharpe >= 1.5 is 10.31% (r 0.075/f 0.65, 1.53); the 12.57% cell (r 0.10/f 0.65)
    is 1.48, and r 0.10/f 1.0 (dampener off) 12.96% is 1.29 / MaxDD -9.43%. Only control (1.56) and .65
    keep Sharpe >= 1.5.
  - fcfmargroc: best cell at Sharpe >= 1.5 is r 0.125/f 0.8 -> 12.03% Ann / Total 119.81% / MaxDD
    -8.03% / Kurt 10.6 / Skew 1.21 / 599 trades, Scaled=Rejected=0; OOS 4-fold mean 1.55 / min 0.35.
    Misses SPY total by 2.2pp. r >= 0.13 is past the affordability knee (trades 599->594, Sharpe
    1.52->1.48; at r 0.15 556 trades, 1.31).
  - revaccel: ceiling at Sharpe >= 1.5 is 10.65% (r 0.15/f 0.5, 1.50); far below SPY.
  - ``risk_pct`` is NOT a leverage dial once cohort affordability binds: r 0.075->0.10 already trims
    vixband trades 649->628 and Ann is sublinear (8.67->10.77%, not 11.56%); r 0.175/0.20 collapse to
    455/389 trades with MaxDD -11/-9% and Sharpe 1.06. Raising size to chase SPY buys DD and trades
    lost, not return. All 57 cells: Scaled=0, Rejected=0 (``_affordable`` guarantee holds grid-wide).
  - Conclusion: on this window the strategy is a low-beta (beta 0.15-0.21) risk-adjusted edge, not a
    return-beater; do not re-probe size/amp to clear the benchmark gate without a new signal.
- PARTIAL ENTRY (the ``allowance < topk`` whole-bar skip replaced by the per-side clamp
  ``slots = min(topk, allowance)``): the correct cash mechanism. Fixed-module ladder ``risk_pct``
  {.075,.10,.125,.15,.175,.20} x ``vix_band_factor`` {.5,.65,.8,1.0} (24 cells, Scaled=Rejected=0
  in all): at f=.5 Sharpe 1.56/1.55/1.46/1.33/1.27/1.22, Ann 8.67/11.48/12.75/12.75/12.83/12.89%,
  MaxDD -4.85/-5.77/-6.77/-9.18/-9.75/-9.75%. Fixes the cash-bound cells vs the old all-or-nothing
  skip (r .10/f .5: 1.48->1.55 / Ann 10.77->11.48% / 628->644 trades; r .15/f .5: 1.24->1.33 /
  10.30->12.75% / 526->586) but Sharpe still decays with r -- NO cell clears the SPY gate (needs
  Total > 121.97% / Ann > 12.20%); best Ann at Sharpe >= 1.5 is 11.48% (r .10/f .5, verified
  Total 112.37%, MaxDD -5.77%). Conclusion: partial entry is the correct cash mechanism, NOT a
  leverage dial; do not re-probe size/amp for the benchmark gate without a new signal.
- ``rank_flip`` (invert the MFI-gap rank axis, weakest gap first): NEGATIVE, REMOVED. 2x3 sweep
  ``rank_flip`` {F,T} x ``rank_topk`` {1,3,5} on the fixed module at r .075 and r .15: flip worse in
  5/6 pairs -- r.075/k3 1.45 vs 1.56, k5 1.14 vs 1.37, r.15/k3 1.31 vs 1.33, r.15/k5 1.19 vs 1.35;
  k1 1.36 vs 1.35 (noise, lower Ann). The in-sample score-vs-R Spearman -0.125 does not convert into
  a ranking edge; do not re-probe rank-axis inversion.
- WIP ``strats/wip/mfi_pivotdiv_r100.json`` (r .10, otherwise the pass config): SR 1.55 / Ann 11.48%
  / MaxDD -5.77% / 644 trades / Scaled-Rejected 0; 4-fold OOS mean 1.543 / min 0.384 (pass config
  1.562 / 0.363). Split holds but still trails SPY (Total 112.37% vs 121.97%) -- WIP, not pass.
- Structural levers on the vixband base (all NEGATIVE/FLAT; REMOVED, one variable at a time on the
  fixed module; control 1.56 / 8.67% / -4.85% / Kurt 12.05 / Win 51.62% / 649 trades /
  Scaled=Rejected=0; SPY Ann 12.20% / Total 121.97%):
  - ``max_hold_bars`` time stop {3,5,8,12,20}: monotone negative; Sharpe 0.50-1.56, Ann
    1.14-8.19%, MaxDD -3.35..-4.64%, Kurt 13.2-25.4, trades 649-674; the 20-bar cell ties base
    Sharpe at lower Ann (8.19%, Total 72.57%). Cash recycling does not decorrelate the burst;
    time truncation cuts the right tail.
  - ``max_open`` book-wide concurrent cap {4,6,8,12,16}: monotone negative; Sharpe
    1.50/1.35/1.18/1.17/0.69, Ann 7.38/6.01/3.34/4.06/1.27%, trades 583/519/317/404/218, exits
    unaffected. Capping concurrency starves episode participation, not correlation.
  - ``entry_spacing_bars`` {1,2,3,5}: monotone negative; Sharpe 1.09/1.18/1.05/0.72, Ann
    4.14/3.82/2.85/1.49%, trades 494/390/314/227, MaxDD -2.35..-4.61% (de-risking only).
  - ``breadth_amp`` cross-section candidate-count shrink {0.25,0.5,0.75,1.0} (scale 6, floor
    0.25): FLAT/de-risking only; Sharpe 1.58/1.59/1.58/1.56 (sub-SE), Ann 7.33/5.99/4.65/4.18%,
    MaxDD -4.00/-3.14/-2.45/-2.24%, trades 649 and Win 51.62% unchanged; 4-fold OOS mean
    1.537 / min 0.446 vs base 1.562 / 0.363. Uniform shrink cannot turn correlated episodes into
    breadth; crowd-amplify sign untested (would break the shrink-only cash guarantee).
  - ``giveback_frac`` {0.2,0.35,0.5,0.65} on MFE >= 1.0 ATR: NEGATIVE; Sharpe
    1.22/1.42/1.42/1.42, Ann 5.14/6.68/7.12/7.36%, MaxDD -5.12..-4.82%, Win 57.6-57.9% but Kurt
    13.1-16.7, trades 653-660. Early-protect buys win rate by truncating the skew tail.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import cast

import numpy as np

from src.bt.strategies._fund_amp import FundKind, FundTilt, fund_score
from src.bt.strategies.divergence_geometry import (
    DivergenceInputs,
    DivergenceParams,
    FractalSpec,
    PivotPair,
    PivotScanner,
    Side,
    evaluate_from_pivots,
)
from src.bt.strategies.dsl import StrategyContext, strategy
from src.bt.strategies.ta_context import OhlcvView
from src.bt.strategies.types import CloseSpec, OrderSpec, StrategyParams
from src.indicators.macro._shared import load_daily

STRATEGY_TYPE = "mfi_pivotdiv_dsl"
_STATE_KEY = "mfi_pivotdiv_state"
#: The fundamentals the opt-in tilt may select: ``"off"`` (the neutral default)
#: plus the twelve ``_fund_amp`` ``FundMetric`` literals. Pinned here so a typo in
#: a config fails at param construction instead of silently trading tilt-free.
_FUND_KINDS: frozenset[str] = frozenset(
    {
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
        "eps_yoy",
    }
)
#: Ceiling on ``|fund_tilt|``: past this the multiplier clamps against
#: ``_FUND_MULT_LO`` for most of the cross-section and stops being a tilt.
_FUND_TILT_MAX: float = 3.0


@dataclass(frozen=True)
class _State:
    best_long: float | None = None  # running best (lowest) close while long
    best_short: float | None = None  # running best (highest) close while short
    was_in_position: bool = False  # previous bar held a position
    last_exit_bar: int = -1  # bar index of the last close (-1 = never)
    lows: PivotScanner | None = None  # cached swing-low scanner (price init)
    highs: PivotScanner | None = None  # cached swing-high scanner


@dataclass(frozen=True)
class _Bar:
    """One symbol's cursor-truncated bar, shared by the decision helpers."""

    sym: str
    n: int  # bars visible (bar index of "now")
    close: float
    atr: float
    prices: np.ndarray  # close series, last element = now
    mfi: np.ndarray  # MFI series, same length as ``prices``
    volumes: np.ndarray  # volume series, same length
    spread_pct: float  # Corwin-Schultz percentile (0.5 = never read)


@dataclass(frozen=True)
class Params(StrategyParams):
    # -- divergence geometry shape knobs --
    mfi_period: int = 14
    pivot_bars: int = 3  # fractal half-width for swings
    lookback: int = 90  # bars scanned for pivots
    min_gap_bars: int = 5  # min separation between the two swings
    min_osc_gap: float = 5.0  # absolute MFI improvement required
    # -- side admission --
    allow_longs: bool = True
    allow_shorts: bool = True
    # -- risk / exits --
    atr_period: int = 14
    trail_atr_mult: float = 1.5  # chandelier trail off the running extreme
    entry_stop_atr: float = 3.0  # structural stop, ATRs beyond entry
    risk_pct: float = 0.05  # lot notional as a fraction of live equity
    warmup_bars: int = 60
    cooldown_bars: int = 0  # flat bars after an exit before re-entry
    # -- capital deployment --
    # >0 = at most this many candidates PER SIDE per bar, strongest MFI
    # divergence first, and the cohort they form must be fundable from cash
    # (0 = no cohort cap: enter the strongest candidates cash still covers).
    rank_topk: int = 0
    # -- market-backdrop confirmation gate (price-derived admission) --
    # Minimum universe pullback to admit NEW entries: 0.0 = OFF (byte-identical
    # no-op). See _tape_gate for the exact median-20-day-return rule.
    tape_min: float = 0.0
    # -- own-name liquidity read (percentile in ``_VOL_WIN``) --
    # Shrink-only size dampener on the own-name Corwin-Schultz spread
    # percentile: 0.0 = OFF (byte-identical no-op), else the lot is scaled by
    # ``1 - min(1, spread_amp) * spread_pct``. See ``_tilt_size``.
    spread_amp: float = 0.0
    # -- VIX percentile band (opt-in, TWO edges, shrink-only) --
    # Structural 250d percentile window (``_VIX_WIN``). The lot is scaled by the
    # SAME ``vix_band_factor`` while VIX's percentile rank sits below
    # ``vix_band_lo`` (calm-end edge) or above ``vix_hi`` (elevated-end edge).
    # Both edges are OFF by default (byte-identical no-op). See ``_vix_band_score``.
    vix_band_lo: float = 0.0  # 0.0 = OFF (byte-identical no-op)
    vix_band_factor: float = 0.8  # shrink-only, applied at either edge
    vix_hi: float = (
        1.0  # >0..1: damp when VIX pct > vix_hi; 1.0 = OFF (byte-identical no-op)
    )
    # -- opt-in point-in-time fundamentals tilt (shrink-only) --
    # Which fundamental to tilt on: "off" or one of the twelve ``FundMetric``
    # literals. The lot is scaled by ``min(1.0, fund_score(ctx, fund_kind,
    # fund_tilt, sym))``; the <=1 clamp is REQUIRED to preserve the
    # ``_affordable`` cash guarantee and ``_tilt_size``'s ``assert 0.0 <= size <=
    # base``. "off" is a byte-identical no-op.
    fund_kind: str = "off"
    # Tilt strength: a NEGATIVE value inverts the tilt direction, because
    # ``fund_score`` maps ``1 + strength*(2r - 1)`` and already ranks ``accruals``
    # inverted. 0.0 = OFF (byte-identical no-op); ``|fund_tilt| <= 3.0``.
    fund_tilt: float = 0.0

    def __post_init__(self) -> None:
        assert self.fund_kind in _FUND_KINDS, (
            f"fund_kind must be 'off' or a FundMetric, got {self.fund_kind!r}"
        )
        assert abs(self.fund_tilt) <= _FUND_TILT_MAX, (
            f"fund_tilt must satisfy |fund_tilt| <= {_FUND_TILT_MAX}, "
            f"got {self.fund_tilt!r}"
        )


@dataclass(frozen=True)
class _Entry:
    """A ranked entry candidate: side, ranking score, and the reference values
    ``_enter`` needs for its reason string."""

    sym: str
    side: Side
    score: float  # MFI improvement over the earlier pivot (higher = stronger)
    close: float
    atr: float
    pivot_price: float
    pivot_osc: float
    vol_pct: float  # percentile of this bar's volume in the trailing window
    spread_pct: float  # own-name Corwin-Schultz percentile (0.5 = not read)


@strategy(stateful=True)
def on_candle(ctx: StrategyContext):
    # Warmup bars fill strategy state only — no fill can happen there, so the
    # DSL raises on any entry emitted during them.
    if ctx.phase == "warmup":
        return
    p: Params = ctx.params
    # The cross-section is read at most ONCE per bar, and only while the gate
    # is on: tape_min <= 0 never touches it (byte-identical no-op).
    med = _universe_pullback(ctx) if p.tape_min > 0.0 else None
    admit = _tape_gate(med, p.tape_min)
    # The VIX band depends only on the bar timestamp, so it is read at most ONCE
    # per bar, and only while either edge is on: both-default never touches the
    # series (no disk, no array op, no extra float op on the control path).
    vix_band = _vix_band_score(ctx) if p.vix_band_lo > 0.0 or p.vix_hi < 1.0 else 1.0
    # Every symbol is scanned and managed on this bar; only the ENTRY emission
    # is deferred to the end of the cross-section, so ranking and the cash
    # affordability test see the whole cohort before the first lot is emitted.
    # A closed backdrop gate still runs the whole loop so open positions keep
    # trailing; it only drops the entry candidates.
    buckets: dict[Side, list[_Entry]] = {"long": [], "short": []}
    for sym in ctx.symbols:
        entry = _process_symbol(ctx, p, sym)
        if entry is not None and admit:
            buckets[entry.side].append(entry)
    if not admit:
        return
    cohort = buckets["long"] + buckets["short"]
    sides = int(p.allow_longs) + int(p.allow_shorts)
    pad = max((e.atr / e.close for e in cohort if e.close > 0), default=0.0)
    equity = ctx.current_equity()
    if equity <= 0 or p.risk_pct <= 0:
        return
    lot_unit = p.risk_pct * equity * (1.0 + max(pad, 0.0))
    allowance = _affordable(
        cash=float(ctx.state.portfolio.cash),
        sides=sides,
        lot_unit=lot_unit,
    )
    if allowance <= 0:
        return
    topk = p.rank_topk if p.rank_topk > 0 else allowance
    # Partial entry: clamp the ranked slice to what cash funds per side. Each
    # lot is <= risk_pct*equity*(1+pad) and per-side cash is cash/sides (split in
    # _affordable), so slots*lot <= cash/sides keeps the cash guarantee intact.
    slots = min(topk, allowance)
    cohort_entries = _rank(buckets["long"], slots) + _rank(buckets["short"], slots)
    for entry in cohort_entries:
        _enter(ctx, entry, _tilt_size(ctx, entry, vix_band))


#: Bars of history the participation percentile is measured over (structural,
#: ~6 months of sessions). Long enough to describe the name's own recent volume
#: climate rather than one event; a 20-bar window measured strictly worse.
_VOL_WIN: int = 120
#: Floor of the size modulator: a fully "wet" bar still trades at this fraction
#: of ``risk_pct``, so a mis-signed reading costs money rather than closing the
#: book.
_AMP_FLOOR: float = 0.25
#: Lookback of the universe pullback read (20 trading-day return; structural).
_PULLBACK_BARS: int = 20
#: Minimum symbols with a full lookback needed to trust the median; below
#: this the gate fails OPEN (admits) so warmup/partial data never blocks.
_PULLBACK_MIN_SYMBOLS: int = 20
#: Window the per-bar Corwin-Schultz spread series is averaged over before the
#: percentile read (structural, one trading month): one wide-bar pair must not
#: move a name's whole spread reading.
_SPREAD_WIN: int = 21
#: VIX (FRED) derisking -- OPT-IN params, STRUCTURAL 250d percentile window.
#: Calm-end dampener, one-sided and shrink-only: rising vol is not the risk on
#: this population. ``load_daily`` forward-fills VIX onto a nightly grid, so the
#: cursor lookup is one searchsorted: no per-bar disk read and no lookahead.
_VIX_ASSET: str = "vix"
_VIX_WIN: int = 250
_VIX_CACHE_KEY = "mfi_pivotdiv_vix_series"


def _vix_series(ctx: StrategyContext) -> tuple[np.ndarray, np.ndarray] | None:
    """VIX prints as ``(dates, values)``, cached in ``ctx.shared`` per run.

    Dense nightly grid, so a cursor lookup is one searchsorted: no per-bar disk
    read, and no way to see a print dated after the cursor.
    """
    cache: dict[str, tuple[np.ndarray, np.ndarray] | None] = ctx.shared.setdefault(
        _VIX_CACHE_KEY, {}
    )
    if _VIX_ASSET not in cache:
        s = load_daily(_VIX_ASSET)
        if s.empty:
            cache[_VIX_ASSET] = None
            return None
        dates = np.asarray(s.index.values, dtype="datetime64[ns]")
        cache[_VIX_ASSET] = (dates, s.to_numpy(dtype=float))
    return cache[_VIX_ASSET]


def _percentile_rank(series: np.ndarray, i: int, window: int) -> float:
    """Fraction of the trailing window (current excluded) strictly below
    ``series[i]``; 0.5 neutral on out-of-bounds / NaN / thin window."""
    if i < 0 or i >= series.size:
        return 0.5
    current = series[i]
    if not np.isfinite(current):
        return 0.5
    hist = series[max(0, i - window) : i]
    hist = hist[np.isfinite(hist)]
    if hist.size < 2:
        return 0.5
    return float(np.mean(hist < current))


def _vix_band_score(ctx: StrategyContext) -> float:
    """``factor`` at either opt-in edge of the VIX percentile band, else 1.0.

    ``vix_band_lo`` damps the calm end (pct < lo); ``vix_hi`` damps the elevated
    end (pct > hi, so hi == 1.0 can never fire -- structurally OFF). Neutral too
    when the series is missing or the cursor precedes it -- a missing print is
    not a vol signal. Lookahead-free at any cursor resolution.
    """
    p: Params = ctx.params
    series = _vix_series(ctx)
    if series is None:
        return 1.0
    dates, values = series
    j = int(np.searchsorted(dates, np.datetime64(ctx.candle.timestamp))) - 1
    if j < 0 or not np.isfinite(values[j]):
        return 1.0
    pct = _percentile_rank(values, j, _VIX_WIN)
    if p.vix_band_lo > 0.0 and pct < p.vix_band_lo:
        return p.vix_band_factor
    if p.vix_hi < 1.0 and pct > p.vix_hi:
        return p.vix_band_factor
    return 1.0


def _universe_pullback(ctx: StrategyContext) -> float | None:
    """Cross-sectional median ``_PULLBACK_BARS``-day universe return, or ``None``.

    Each symbol contributes its cursor-safe ``r = close[-1] / close[-N-1] - 1``
    when it has a full finite lookback and a positive prior close. Fewer than
    ``_PULLBACK_MIN_SYMBOLS`` contributors returns ``None`` (fail-open): warmup
    or partial data must never read as a pullback.
    """
    rets: list[float] = []
    for sym in ctx.symbols:
        try:
            closes = ctx.ta.close(sym, ctx.interval).to_array()
        except KeyError:
            continue  # Unknown symbol never contributes to the median.
        finite = closes[np.isfinite(closes)]
        if finite.size < _PULLBACK_BARS + 1:
            continue
        prev = float(finite[-_PULLBACK_BARS - 1])
        if prev <= 0.0:
            continue
        rets.append(float(finite[-1]) / prev - 1.0)
    if len(rets) < _PULLBACK_MIN_SYMBOLS:
        return None
    return float(np.median(np.asarray(rets)))


def _tape_gate(med: float | None, tape_min: float) -> bool:
    """Admission rule read off an already-computed median; ``None`` fails OPEN."""
    if tape_min <= 0.0 or med is None:
        return True
    return -med >= tape_min


def _pct_rank(values: np.ndarray) -> float:
    """Fraction of the window strictly below its last element (0..1).

    ``0.5`` for an empty/degenerate window so a missing reading is neutral.
    """
    if values.size < 2:
        return 0.5
    last = float(values[-1])
    prior = values[:-1]
    prior = prior[np.isfinite(prior)]
    if prior.size == 0 or not np.isfinite(last):
        return 0.5
    return float(np.count_nonzero(prior < last)) / float(prior.size)


def _vol_pct(volumes: np.ndarray) -> float:
    """Percentile of the signal bar's volume within the trailing ``_VOL_WIN``."""
    if volumes.size < 2:
        return 0.5
    return _pct_rank(volumes[-_VOL_WIN:])


def _cs_spread(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Corwin-Schultz two-bar high/low spread estimate, one value per bar pair.

    The same estimator as ``runtime/research/amihud/spread_probe.py:cs_spread``,
    copied rather than imported because that probe is a script (importing it
    runs a backtest). Length ``high.size - 1``: the first bar has no pair.
    """
    hl = np.log(high / low)
    beta = hl[:-1] ** 2 + hl[1:] ** 2
    gamma = np.log(np.maximum(high[1:], high[:-1]) / np.minimum(low[1:], low[:-1])) ** 2
    k = 3.0 - 2.0 * np.sqrt(2.0)
    alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
    s = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    return np.where(np.isfinite(s), np.clip(s, 0.0, 0.2), 0.0)


def _rolling_mean(values: np.ndarray, win: int) -> np.ndarray:
    """``win``-bar trailing mean, last element = current bar (``valid`` mode).

    Short input returns an EMPTY array: ``np.convolve`` would otherwise swap its
    arguments and emit a series that means nothing.
    """
    if values.size < win:
        return np.empty(0)
    return np.convolve(values, np.ones(win) / win, mode="valid")


def _spread_pct(high: np.ndarray, low: np.ndarray) -> float:
    """Own-name Corwin-Schultz spread percentile in ``_VOL_WIN`` (0.5 if short).

    Only the last ``_VOL_WIN + _SPREAD_WIN + 1`` bars are sliced -- cursor-safe
    (last element = now), so the read stays O(_VOL_WIN) per bar instead of
    re-estimating the whole history. A percentile, not a level: a name's own
    recent spread climate, so no absolute bp threshold can drift with regime.
    """
    need = _VOL_WIN + _SPREAD_WIN + 1
    h, l = high[-need:], low[-need:]
    if h.size != l.size or np.any(h <= 0.0) or np.any(l <= 0.0):
        return 0.5
    return _pct_rank(_rolling_mean(_cs_spread(h, l), _SPREAD_WIN))


def _liquidity_reads(p: Params, o: OhlcvView) -> float:
    """Own-name Corwin-Schultz spread percentile; 0.5 while the knob is OFF.

    A neutral knob must SKIP the read: the stored 0.5 is inert everywhere
    downstream, so the control path pays no array copy and adds no float op.
    """
    if p.spread_amp > 0.0:
        return _spread_pct(o.high.to_array(), o.low.to_array())
    return 0.5


def _size_amp(vol_pct: float) -> float:
    """Shrink-only size multiplier in ``[_AMP_FLOOR, 1]`` from participation.

    Thin volume on the reversal bar is the absorption the thesis actually wants
    (sellers exhausted, no distribution into the bounce), so a dry bar is sized
    at the full ``risk_pct`` and a heavy-volume bar down to ``_AMP_FLOOR``.
    Shrink-only by construction: it modulates exposure, it never re-levers, so
    the cash-affordability path and the edge-per-unit-risk reading stay honest.
    """
    dry = 1.0 - max(0.0, min(1.0, vol_pct))
    return _AMP_FLOOR + (1.0 - _AMP_FLOOR) * dry


def _rank(entries: list[_Entry], topk: int) -> list[_Entry]:
    """Order the cohort strongest MFI gap first, deterministic symbol tie-break."""
    ranked = sorted(entries, key=lambda e: (-e.score, e.sym))
    return ranked[:topk] if topk > 0 else ranked


def _fund_mult(ctx: StrategyContext, sym: str) -> float:
    """Shrink-only fundamentals multiplier for ``sym``; 1.0 while the knob is OFF.

    A neutral knob must SKIP the read entirely -- ``fund_score`` builds a whole
    cross-section -- so the control path pays nothing for the knob. The ``min``
    clamp is what makes the tilt shrink-only (``fund_score`` divides by the cohort
    mean and can therefore exceed 1.0), and that <=1 cap is REQUIRED to keep the
    cash-affordability guarantee in :func:`_affordable` and ``_tilt_size``'s
    ``assert 0.0 <= size <= base``.
    """
    p: Params = ctx.params
    if p.fund_kind == "off" or p.fund_tilt == 0.0:
        return 1.0
    kind = cast(FundKind, p.fund_kind)  # membership asserted in __post_init__
    return min(1.0, fund_score(ctx, sym, FundTilt(kind, p.fund_tilt)))


def _tilt_size(ctx: StrategyContext, entry: _Entry, vix_band: float) -> float:
    """Cash lot for one candidate: ``risk_pct`` times the shrink-only tilts.

    Every multiplier is <= 1 (capped, or convex on [0, 1]), so the
    cash-affordability guarantee in :func:`_affordable` still holds; the
    assertion catches a knob set past its shrink-only ceiling instead of letting
    it re-lever or flip the lot negative. Each tilt is skipped while neutral,
    so the control path adds no float op.
    """
    p: Params = ctx.params
    base = p.risk_pct * _size_amp(entry.vol_pct)
    size = base
    if p.spread_amp > 0.0:
        size *= 1.0 - min(1.0, p.spread_amp) * entry.spread_pct
    if vix_band != 1.0:
        size *= vix_band
    fund = _fund_mult(ctx, entry.sym)
    if fund != 1.0:
        size *= fund
    assert 0.0 <= size <= base
    return size


def _affordable(*, cash: float, sides: int, lot_unit: float) -> int:
    """How many full-size lots this bar can fund, PER ADMITTED SIDE.

    ``lot_unit`` is one lot's padded notional -- ``risk_pct * equity * (1 + pad)``,
    ``pad`` being the cohort's largest one-bar ATR/close move (a data-derived gap
    reserve, not a knob). Cash is split evenly across ``sides`` so a long-rich bar
    cannot starve the short book. Entering only what this returns keeps the bar's
    whole cohort inside cash by construction: the engine's shared cohort scale
    stays at 1 and no fill is scaled or rejected.
    """
    if cash <= 0 or sides <= 0 or lot_unit <= 0:
        return 0
    return int(cash / (sides * lot_unit))


def _geometry(p: Params) -> DivergenceParams:
    """The strategy-facing subset; every other gate keeps its module default."""
    return DivergenceParams(
        pivot_bars=p.pivot_bars,
        lookback=p.lookback,
        min_gap_bars=p.min_gap_bars,
        min_osc_gap=p.min_osc_gap,
    )


def _process_symbol(ctx: StrategyContext, p: Params, sym: str) -> _Entry | None:
    """Advance one symbol on this bar: manage an open lot, else return its entry
    candidate (``None`` when flat with no trigger)."""
    holder: dict[str, _State] = ctx.shared.setdefault(_STATE_KEY, {})
    bar = _prepare(ctx, p, sym)
    if bar is None:
        return None
    state = holder[sym]
    qty = ctx.quantity(sym)
    if qty != 0:
        _save(holder, sym, state, was_in_position=True)
        _trail(ctx, state, bar)
        return None
    if _exit_blocked(ctx, bar):
        return None
    return _divergence_entry(p, holder[sym], bar)


def _prepare(ctx: StrategyContext, p: Params, sym: str) -> _Bar | None:
    """Build this symbol's :class:`_Bar`, or ``None`` while it is still warming.

    Pivot scanners are the expensive-once, cheap-per-bar cache. They must be
    refreshed BEFORE ``_save`` closes over ``state``, else every write would
    rebuild them from scratch and undo the optimisation. Feeding them on every
    bar (even while in a position) keeps them warm across an exit.
    """
    holder: dict[str, _State] = ctx.shared.setdefault(_STATE_KEY, {})
    state = holder.get(sym) or _State()
    holder[sym] = state
    o = ctx.ohlcv(sym)
    if o is None or len(o.close) <= p.warmup_bars:
        return None
    n = len(o.close)
    if n == 0:
        return None
    mfi = ctx.ta.mfi(sym, period=p.mfi_period).to_array()
    if mfi.size != n:
        return None
    prices = o.close.to_array()
    atr = ctx.ta.atr(sym, period=p.atr_period).last()
    volumes = o.volume.to_array()
    # Each own-name read is computed ONLY while its knob is live (see
    # _liquidity_reads): a neutral param stores the 0.5 neutral percentile.
    spread_pct = _liquidity_reads(p, o)
    bar = _Bar(
        sym=sym,
        n=n,
        close=float(prices[-1]),
        atr=atr if np.isfinite(atr) else 0.0,
        prices=prices,
        mfi=mfi,
        volumes=volumes,
        spread_pct=spread_pct,
    )
    holder[sym] = _scanners(state, p, bar)
    return bar


def _save(holder: dict[str, _State], sym: str, state: _State, **kw: object) -> None:
    """Write a derived ``_State`` back to the per-run book."""
    holder[sym] = dataclasses.replace(state, **kw)


def _exit_blocked(ctx: StrategyContext, bar: _Bar) -> bool:
    """True while an exit cooldown still blocks re-entry on this symbol.

    The bar that discovers the flat book stamps ``last_exit_bar`` (the trail
    close or the stop fired on the previous bar), so the cooldown starts here.
    """
    p: Params = ctx.params
    holder: dict[str, _State] = ctx.shared.setdefault(_STATE_KEY, {})
    state = holder[bar.sym]
    last = bar.n if state.was_in_position else state.last_exit_bar
    if state.was_in_position:
        _save(holder, bar.sym, state, was_in_position=False, last_exit_bar=bar.n)
    if p.cooldown_bars <= 0 or last < 0:
        return False
    return bar.n - last < p.cooldown_bars


def _divergence_entry(p: Params, state: _State, bar: _Bar) -> _Entry | None:
    """Pivot-pair MFI divergence entry for whichever sides are admitted."""
    assert state.lows is not None and state.highs is not None
    lows, highs = state.lows.pivots, state.highs.pivots
    geo = _geometry(p)
    if p.allow_longs:
        new = evaluate_from_pivots(
            PivotPair(pivots=lows, opposite=highs, side="long"),
            DivergenceInputs(prices=bar.prices, osc=bar.mfi, atr=bar.atr),
            geo,
        )
        if new is not None:
            return _Entry(
                bar.sym,
                "long",
                new.osc - lows[-2].osc,
                bar.close,
                bar.atr,
                new.price,
                new.osc,
                _vol_pct(bar.volumes),
                bar.spread_pct,
            )
    if p.allow_shorts:
        new = evaluate_from_pivots(
            PivotPair(pivots=highs, opposite=lows, side="short"),
            DivergenceInputs(prices=bar.prices, osc=bar.mfi, atr=bar.atr),
            geo,
        )
        if new is not None:
            return _Entry(
                bar.sym,
                "short",
                highs[-2].osc - new.osc,
                bar.close,
                bar.atr,
                new.price,
                new.osc,
                _vol_pct(bar.volumes),
                bar.spread_pct,
            )
    return None


def _scanners(state: _State, p: Params, bar: _Bar) -> _State:
    """Return ``state`` with its pivot scanners created and fed up to date.

    Scanners are rebuilt whenever the pivot width changes, so a sweep that
    varies ``pivot_bars`` cannot inherit stale pivots.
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


def _trail(ctx: StrategyContext, state: _State, bar: _Bar) -> None:
    """Ratchet the chandelier trail; close the lot when it trips."""
    p: Params = ctx.params
    holder: dict[str, _State] = ctx.shared.setdefault(_STATE_KEY, {})
    side: Side = "long" if ctx.quantity(bar.sym) > 0 else "short"
    long = side == "long"
    best = state.best_long if long else state.best_short
    key = "best_long" if long else "best_short"
    if best is None or not (best > 0):
        _save(holder, bar.sym, state, **{key: bar.close})
        return
    improved = (bar.close > best + 1e-9) if long else (bar.close < best - 1e-9)
    if improved:
        _save(holder, bar.sym, state, **{key: bar.close})
        return
    if bar.atr <= 0:
        return
    hit = (
        (bar.close <= best - p.trail_atr_mult * bar.atr)
        if long
        else (bar.close >= best + p.trail_atr_mult * bar.atr)
    )
    if not hit:
        return
    _save(holder, bar.sym, state, **{key: None})
    ctx.close(
        bar.sym,
        CloseSpec(
            reason=(
                f"[pivotdiv] trail {side} {bar.sym}: close {bar.close:.2f} "
                f"{p.trail_atr_mult:.1f}ATR off best {best:.2f}"
            )
        ),
    )


def _enter(ctx: StrategyContext, entry: _Entry, size: float) -> None:
    """Emit one candidate at the bar's cash-derived lot fraction."""
    p: Params = ctx.params
    close, atr = entry.close, entry.atr
    if not (atr > 0 and close > 0 and 0 < size <= 1):
        return
    stop_dist = p.entry_stop_atr * atr
    reason = (
        f"[pivotdiv] {entry.side} {entry.sym}: MFI swing div at "
        f"{entry.pivot_price:.2f} (mfi {entry.pivot_osc:.1f}); enter {close:.2f}"
    )
    if entry.side == "long":
        ctx.long(
            entry.sym,
            OrderSpec(
                size=size,
                size_mode="equity",
                sl=close - stop_dist,
                reason=reason,
            ),
        )
    else:
        ctx.short(
            entry.sym,
            OrderSpec(
                size=size,
                size_mode="equity",
                sl=close + stop_dist,
                reason=reason,
            ),
        )
