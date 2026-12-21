"""Log-ratio z-score pairs (SOXX/SMH style) — DSL strategy.

Archetype: **Arbitrage** (relative value) — the two legs are traded as a unit
on the mispricing of their spread, with a mean-reversion exit on
normalization.

Spread is the **log-price ratio** ``log(close[s1]) - log(close[s2])`` (beta=1
in log space). Its rolling z-score over ``window`` bars (sample std, ddof=1 —
the same convention ``OnlinePairs`` uses for its Kalman spread) drives a
minimal three-param rule, mirroring ``kalman_pairs_dsl``'s entry/exit shape so
the two variants are directly comparable:

* ``z > entry_z`` — spread stretched high: **short s1 / long s2**.
* ``z < -entry_z`` — spread stretched low: **long s1 / short s2**.
* Exit both legs when ``z`` crosses ``exit_z`` back toward zero (the held
  side's sign decides which crossing closes it).

Legs are equal-dollar and symmetric: each leg is ``position_size`` (a fraction
of initial capital), same size long or short. No filters, no stops, no extra
params — sizing is a config convention shared with the Kalman variant, not a
signal degree of freedom.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.bt.state import ActionType
from src.bt.strategies.dsl import StrategyContext, strategy
from src.bt.strategies.types import CloseSpec, OrderSpec, StrategyParams

STRATEGY_TYPE = "pairs_zratio_dsl"


@dataclass(frozen=True)
class Params(StrategyParams):
    window: int = 20
    entry_z: float = 2.0
    exit_z: float = 0.0
    position_size: float = 0.25
    pair: tuple[str, str] | None = None


def _pair(ctx: StrategyContext, params: Params) -> tuple[str, str] | None:
    """The traded pair: explicit ``pair`` param, else the config's first two symbols."""
    if params.pair is not None:
        return params.pair
    symbols = list(ctx.symbols)
    return (symbols[0], symbols[1]) if len(symbols) >= 2 else None


def _spread_z(ctx: StrategyContext, s1: str, s2: str) -> float | None:
    """Z-score of the latest log-ratio spread within the last ``window`` bars.

    Both close series are cursor-truncated, so only bars up to the current
    candle enter — no lookahead. ``None`` until ``window`` aligned bars exist
    or the window's spread is degenerate (zero/non-finite variance).
    """
    params = ctx.params
    window = params.window
    assert window >= 2, "window must span at least 2 bars for a sample std"
    c1 = ctx.ta.close(s1).to_array()
    c2 = ctx.ta.close(s2).to_array()
    n = min(len(c1), len(c2), window)
    if n < window:
        return None
    tail1 = c1[-window:]
    tail2 = c2[-window:]
    if not (np.all(np.isfinite(tail1)) and np.all(np.isfinite(tail2))):
        return None
    if np.any(tail1 <= 0) or np.any(tail2 <= 0):
        return None
    spread = np.log(tail1) - np.log(tail2)
    std = float(np.std(spread, ddof=1))
    if std <= 0.0:
        return None
    return float((spread[-1] - float(np.mean(spread))) / std)


def _close_pair(ctx: StrategyContext, pair: tuple[str, str], reason: str) -> None:
    for sym in pair:
        ctx.close(sym, CloseSpec(reason=reason))


@strategy()
def on_candle(ctx: StrategyContext):
    """Fade log-ratio extremes; exit both legs at the ``exit_z`` cross."""
    params = ctx.params
    assert params.window >= 2, "window must be >= 2"
    assert params.entry_z > 0.0, "entry_z must be positive"
    assert 0.0 < params.position_size <= 1.0, "position_size must be in (0, 1]"
    if ctx.phase == "warmup":
        return
    pair = _pair(ctx, params)
    if pair is None:
        return
    s1, s2 = pair
    z = _spread_z(ctx, s1, s2)
    if z is None:
        return

    pos1 = ctx.position(s1)
    pos2 = ctx.position(s2)
    if pos1 is not None or pos2 is not None:
        # Held side is read off s1's direction: long s1 = long spread,
        # short s1 = short spread. Exit at the exit_z cross back to zero.
        # Direction is ``type``, not qty sign: Position.qty is unsigned.
        assert pos1 is not None and pos2 is not None, "pair legs must be held together"
        if pos1.type == ActionType.long and z >= params.exit_z:
            _close_pair(ctx, pair, f"zratio exit long-spread z={z:.2f}")
        elif pos1.type == ActionType.short and z <= params.exit_z:
            _close_pair(ctx, pair, f"zratio exit short-spread z={z:.2f}")
        return

    if z > params.entry_z:
        ctx.short(s1, OrderSpec(size=params.position_size, reason="zratio overpriced"))
        ctx.long(s2, OrderSpec(size=params.position_size, reason="zratio hedge"))
    elif z < -params.entry_z:
        ctx.long(s1, OrderSpec(size=params.position_size, reason="zratio underpriced"))
        ctx.short(s2, OrderSpec(size=params.position_size, reason="zratio hedge"))
