"""Kalman-filter pairs trading — DSL adapter.

The Kalman signal is **strategy-owned**: the filter lives in ``ctx.shared``
(a per-run dict, fresh for every split/sweep window) as an
:class:`src.indicators.kalman.strategy.OnlinePairs` instance, fed once per
candle from the pair's closes in ``state.candles`` (cursor-safe). This replaces
the old engine ``model_updater`` channel that wrote ``ModelState.kalman_*``
ahead of the strategy — the DSL holds cross-candle state itself, so no
engine-level model pipeline is needed.

Sizing matching the raw strategy: ``ctx.long(size=...)`` sizes a 0..1 fraction
of *initial* capital. The migration back-solves ``size`` from
``result.z_score``/``beta`` exactly as the raw strategy did, and the per-leg
hedge ``size * abs(beta)`` for the second leg is unchanged. The pair, warmup,
stop/target params all come from ``Params`` via ``strategy_params`` (the config
no longer carries a ``model_updater`` block).

Exit behaviour (four regimes; anything else HOLDS the pair):

* ``|z| > z_exit_stop`` — divergence stop, the spread kept widening.
* ``chandelier_mult > 0`` — chandelier trail on the Kalman spread (see
  ``Params``): close when the spread retraces ``chandelier_mult`` spread-ATRs
  from its favourable extreme since entry. Additional exit, whichever of
  convergence / chandelier fires first; the divergence stop stays primary.
* ``z_exit > 0`` — convergence band: close once ``|z| < z_exit``; between the
  band and the stop the pair is held.
* ``z_exit <= 0`` — band disabled; zero-cross: hold until ``z`` flips sign
  against its value at entry (the spread reverted through zero).

Sizing: ``position_size`` flat, unless ``asym_sizing`` scales it by the entry
``|z|`` (see ``_size_mult``) — marginal entries are dampened, extreme
dislocations amplified up to a hard 1.5x multiplier cap. The hedge leg keeps
its ``size * abs(beta)`` scaling on the scaled base.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from src.bt.strategies.dsl import StrategyContext, strategy
from src.bt.strategies.types import CloseSpec, OrderSpec, StrategyParams
from src.indicators.kalman.strategy import OnlinePairs
from src.indicators.kalman.types import PairsKalmanConfig

STRATEGY_TYPE = "kalman_pairs_dsl"

# Key under which the strategy-owned OnlinePairs filter is held in ctx.shared.
_KF_SHARED_KEY = "kf"
# Key holding the sign of ``z`` at pair entry (+1/-1). The zero-cross exit
# (``z_exit <= 0``) needs it: without the entry side there is no way to tell a
# reversion through zero from a further divergence.
_ENTRY_SIGN_KEY = "kf_entry_sign"
# Chandelier state (only touched when ``chandelier_mult > 0``): the spread's
# favourable extreme since entry, and the bounded spread history its ATR is
# computed from. Seeding/clearing mirrors ``chandelier_rebound_dsl``: the
# extreme is seeded with the entry bar's spread and dropped when flat.
_FAV_KEY = "kf_chand_fav"
_SPREAD_HIST_KEY = "kf_spread_hist"


@dataclass(frozen=True)
class Params(StrategyParams):
    z_entry: float = 2.0
    z_exit: float = 0.5
    z_exit_stop: float = 3.5
    position_size: float = 0.25
    stop_loss: float = 0.0
    take_profit: float = 0.0
    regime_gate: bool = False
    warmup_bars: int = 150
    pair: tuple[str, str] | None = None
    # Kalman filter hyper-params (previously configured via the removed
    # ``model_updater.kalman_pairs`` config block).
    process_noise: float = 1e-4
    measurement_noise: float = 1e-3
    ols_warmup: int = 50
    adaptive: bool = True
    vol_window: int = 20
    z_window: int = 20
    # Chandelier trail width in spread-ATRs (mean |Δspread| over
    # ``vol_window`` bars — the spread has no high/low, so its ATR is a
    # close-only range proxy). ``0`` = OFF (canonical behaviour). Canonical
    # price chandeliers use 3.0 (``vwatr_div_dsl``, ``chandelier_rebound_dsl``
    # defaults; the rebound config runs 3.5).
    chandelier_mult: float = 0.0
    # Scale ``position_size`` by entry ``|z|`` band instead of a flat blast
    # (see ``_size_mult``). ``False`` = OFF (canonical behaviour).
    asym_sizing: bool = False


def _pair(ctx: StrategyContext, params: Params) -> tuple[str, str] | None:
    if params.pair is not None:
        return params.pair
    symbols = list(ctx.symbols)
    if len(symbols) >= 2:
        return (symbols[0], symbols[1])
    return None


def _filter(ctx: StrategyContext, params: Params) -> OnlinePairs:
    """Strategy-owned OnlinePairs held in ctx.shared (lazily minted)."""
    shared = ctx.shared
    kf = shared.get(_KF_SHARED_KEY)
    if not isinstance(kf, OnlinePairs):
        kf = OnlinePairs(
            PairsKalmanConfig(
                process_noise=params.process_noise,
                measurement_noise=params.measurement_noise,
                mean_halflife=params.ols_warmup,
                adaptive=params.adaptive,
                vol_window=params.vol_window,
            ),
            z_window=params.z_window,
            warmup_bars=params.warmup_bars,
        )
        shared[_KF_SHARED_KEY] = kf
    return kf


@strategy(stateful=True)
def on_candle(ctx: StrategyContext):
    pair = _pair(ctx, ctx.params)
    if pair is None:
        return
    s1, s2 = pair

    # The Kalman signal is strategy-owned (see docstring) — read it from the
    # OnlinePairs filter held in ctx.shared, not from any engine ModelState.
    # ``observe`` is the accumulator feed, so it must run on warmup bars too.
    kf = _filter(ctx, ctx.params)
    result = kf.observe(ctx.state, (s1, s2), ctx.interval)
    # Warmup bars fill strategy state only — no fill can happen there, so the
    # DSL raises on any entry emitted during them.
    if ctx.phase == "warmup":
        return
    if not result.ready or result.z_score is None or result.beta is None:
        return

    z = result.z_score
    beta = result.beta

    p1 = ctx.price(s1)
    p2 = ctx.price(s2)
    if p1 <= 0 or p2 <= 0:
        return

    # Kalman innovation (log-space spread) — the series ``z`` standardises,
    # exposed read-only on the filter. Only read when the trail is on, so the
    # OFF path touches no extra state.
    spread_now = float(kf.kf.spread) if ctx.params.chandelier_mult > 0 else 0.0
    spread_atr = (
        _push_spread(ctx, spread_now) if ctx.params.chandelier_mult > 0 else None
    )

    pos1 = ctx.position(s1)
    pos2 = ctx.position(s2)
    has_pos = pos1 is not None or pos2 is not None

    _exit_if_due(ctx, _ExitInput((s1, s2), z, has_pos, spread_now, spread_atr))

    # Re-check position after possible exit.
    has_pos = ctx.position(s1) is not None or ctx.position(s2) is not None
    if has_pos or abs(z) <= ctx.params.z_entry:
        return

    if abs(z) < 1e-10:
        return

    base = ctx.params.position_size * _size_mult(ctx.params, z)
    if ctx.params.chandelier_mult > 0:
        # Seed the trail channel with the entry bar's spread so the first
        # fill bar continues it instead of restarting (rebound pattern).
        ctx.shared[_FAV_KEY] = spread_now
    if z > 0:
        ctx.shared[_ENTRY_SIGN_KEY] = 1.0
        ctx.short(s1, OrderSpec(size=base, reason="kalman overpriced"))
        ctx.long(s2, OrderSpec(size=base * abs(beta), reason="kalman hedge"))
    else:
        ctx.shared[_ENTRY_SIGN_KEY] = -1.0
        ctx.long(s1, OrderSpec(size=base, reason="kalman underprice"))
        ctx.short(s2, OrderSpec(size=base * abs(beta), reason="kalman hedge"))


def _size_mult(params: Params, z: float) -> float:
    """Entry-size multiplier from dislocation ``|z|`` (1.0 when OFF).

    Bands are ratios of ``z_entry`` so the shape survives threshold changes;
    at the canonical ``z_entry=2.0`` they read:

    ============  ========
    ``|z|``       mult
    ============  ========
    < 2.25        0.5  (just over threshold — dampened, not a blind blast)
    2.25 – 2.75   1.0
    2.75 – 3.25   1.25
    >= 3.25       1.5  (hard cap)
    ============  ========

    The 1.5x cap is a cash-feasibility bound, not a fit: at the canonical
    ``position_size=0.25`` a 2x cap put one pair's gross notional at ~100% of
    capital and the engine cohort-scaled 10 fills (``Scaled=10`` in the
    first ablation pass) — a scaled fill realizes less risk than authored.
    At 1.5x the pair gross is ~75% of capital and no fill scales.

    No extra stability filter: ``OnlinePairsResult`` exposes no residual
    variance / uncertainty history, and the underlying filter's
    ``innovation_S`` has no baseline to judge against without a new window
    param. The dampened marginal band is the don't-trade-blindly mechanism —
    it hits exactly the entries with the least dislocation evidence.
    """
    if not params.asym_sizing or params.z_entry <= 0:
        return 1.0
    ratio = abs(z) / params.z_entry
    if ratio < 1.125:
        return 0.5
    if ratio < 1.375:
        return 1.0
    if ratio < 1.625:
        return 1.25
    return 1.5


def _push_spread(ctx: StrategyContext, spread_now: float) -> float | None:
    """Append the spread to the bounded history; return its ATR proxy.

    Spread-ATR = mean absolute per-bar spread change over ``vol_window``
    bars (the spread is close-only, so this is its true-range analogue).
    ``None`` until at least 2 diffs exist — the trail then cannot fire.
    """
    hist = ctx.shared.get(_SPREAD_HIST_KEY)
    if not isinstance(hist, deque):
        hist = deque(maxlen=ctx.params.vol_window + 1)
        ctx.shared[_SPREAD_HIST_KEY] = hist
    hist.append(spread_now)
    if len(hist) < 3:
        return None
    diffs = [abs(b - a) for a, b in zip(hist, list(hist)[1:])]
    atr = sum(diffs) / len(diffs)
    return atr if atr > 0 else None


@dataclass(frozen=True)
class _ExitInput:
    """Per-bar inputs the pair exit regimes read."""

    pair: tuple[str, str]
    z: float
    has_pos: bool
    spread_now: float = 0.0
    spread_atr: float | None = None


def _chandelier_due(ctx: StrategyContext, req: _ExitInput) -> str | None:
    """Update the favourable extreme; return an exit reason if retraced.

    Favourable direction follows the entry side: a ``z > 0`` entry (short
    s1 / long s2) profits as the spread *falls*, so the extreme is the
    minimum spread since entry and a retrace is an upward bounce; mirrored
    for ``z < 0`` entries. The current bar widens the channel first, then
    tests its own retrace (``chandelier_rebound_dsl`` lookahead rule).
    """
    sign = ctx.shared.get(_ENTRY_SIGN_KEY)
    if sign is None or req.spread_atr is None:
        return None
    fav = ctx.shared.get(_FAV_KEY)
    if fav is None:
        # Position predates this run: seed from the current spread, never
        # fire on a stale/none channel this bar.
        ctx.shared[_FAV_KEY] = req.spread_now
        return None
    if sign > 0:
        fav = min(fav, req.spread_now)
        ctx.shared[_FAV_KEY] = fav
        retrace = req.spread_now - fav
    else:
        fav = max(fav, req.spread_now)
        ctx.shared[_FAV_KEY] = fav
        retrace = fav - req.spread_now
    if retrace >= ctx.params.chandelier_mult * req.spread_atr:
        return f"kalman chandelier retrace z={req.z:.2f}"
    return None


def _exit_if_due(ctx: StrategyContext, req: _ExitInput) -> None:
    """Apply the pair's exit regimes; **hold** when none of them fires.

    Four regimes, in order:

    1. Divergence stop — ``|z| > z_exit_stop``: the spread kept widening, the
       relationship is broken; close.
    2. Chandelier trail — ``chandelier_mult > 0`` and the spread retraced
       that many spread-ATRs from its favourable extreme since entry; close.
       Checked before convergence so a bounce off a near-converged spread
       locks in instead of re-diverging (whichever fires first wins; the
       stop above stays primary).
    3. Convergence band — ``z_exit > 0`` and ``|z| < z_exit``: the spread
       returned inside the exit band; close. Inside the stop band but outside
       the exit band the pair holds.
    4. Zero-cross — ``z_exit <= 0`` (band exit disabled): hold until ``z`` flips
       sign relative to its value at entry, i.e. the spread has reverted
       through zero; then close. The entry-side sign lives in ``ctx.shared``.

    Every path that is not an exit returns explicitly: there is no
    fall-through close (B1 — the unconditional close made every pair a one-bar
    round trip).
    """
    if not req.has_pos:
        return
    if abs(req.z) > ctx.params.z_exit_stop:
        _close_pair(ctx, req.pair, f"kalman divergence stop z={req.z:.2f}")
        return
    if ctx.params.chandelier_mult > 0:
        reason = _chandelier_due(ctx, req)
        if reason is not None:
            _close_pair(ctx, req.pair, reason)
            return
    if ctx.params.z_exit > 0:
        if abs(req.z) < ctx.params.z_exit:
            _close_pair(ctx, req.pair, f"kalman convergence z={req.z:.2f}")
            return
        return  # between the exit band and the stop: hold

    entry_sign = ctx.shared.get(_ENTRY_SIGN_KEY)
    if entry_sign is None:
        return  # entry side unknown (position predates this run): hold, never blind-close
    if req.z * entry_sign < 0.0:
        _close_pair(ctx, req.pair, f"kalman zero-cross z={req.z:.2f}")
        return
    return  # same side of zero as entry: hold


def _close_pair(ctx: StrategyContext, pair: tuple[str, str], reason: str) -> None:
    for sym in pair:
        ctx.close(sym, CloseSpec(reason=reason))
    # The pair is flat again: the next entry re-records its own z sign and
    # re-seeds its trail channel (a surviving extreme would restart the
    # next position's channel on the previous pair's low/high).
    ctx.shared.pop(_ENTRY_SIGN_KEY, None)
    ctx.shared.pop(_FAV_KEY, None)
