"""Half-open two-leg surface repair — shared by the paired-breadth strategies.

A two-leg surface (pair or book) is HALF-OPEN when exactly one leg holds: the
open emitted both legs, one failed (a short-gate rejection, a transport error,
an unresolved disposition, ...), and the next run's seeded book shows only the
survivor. Treating the survivor as a whole book holds forever and never
re-emits the missing leg, so the surface is healed instead: the missing leg is
sized off the survivor's notional and tagged ``repair:<held>`` so the live
bridge sizes it from the CURRENT book, not a stale setup bar.

Pure over ``ctx``: reads quantity / price / equity and emits one order. Any
unusable input (non-finite, non-positive, non-finite fraction) skips the
emission — never a blind order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.bt.strategies.dsl import StrategyContext
from src.bt.strategies.types import REPAIR_TAG_PREFIX, OrderSpec


@dataclass(frozen=True)
class RepairRequest:
    """One half-open surface heal: its legs, held symbol and label."""

    legs: tuple[str, ...]
    held_sym: str
    label: str


def half_open_held(ctx: StrategyContext, legs: tuple[str, ...]) -> str | None:
    """The held symbol when EXACTLY one leg holds (half-open), else ``None``.

    Both held is a whole surface; neither is flat. Only the in-between state is
    half-open and needs a heal emission.
    """
    assert len(legs) == 2, f"a surface trades exactly two legs, got {legs!r}"
    assert legs[0] != legs[1], f"surface legs must differ, got {legs!r}"
    a_held = ctx.position(legs[0]) is not None
    b_held = ctx.position(legs[1]) is not None
    if a_held == b_held:
        return None
    return legs[0] if a_held else legs[1]


def repair_fraction(ctx: StrategyContext, held_sym: str) -> float | None:
    """Equity fraction matching the held leg's notional, or ``None`` if unusable.

    ``abs(qty) * price / equity`` keeps the repaired surface dollar-neutral. Any
    non-finite or non-positive input (or fraction) fails closed: no order is
    ever sized off a bad number. Clamped to at most the whole book.
    """
    equity = ctx.current_equity()
    price = ctx.price(held_sym)
    qty = abs(ctx.quantity(held_sym))
    if not (math.isfinite(equity) and math.isfinite(price) and math.isfinite(qty)):
        return None
    if equity <= 0.0 or price <= 0.0 or qty <= 0.0:
        return None
    frac = qty * price / equity
    if not math.isfinite(frac) or frac <= 0.0:
        return None
    return min(frac, 1.0)


def emit_repair(ctx: StrategyContext, request: RepairRequest) -> bool:
    """Emit ONLY the missing leg of a half-open surface; ``True`` when emitted.

    ``request.legs`` is the surface's (long, short) order, so the missing leg's
    side needs no flag: ``legs[0]`` is long, ``legs[1]`` is short. The order
    carries ``repair:<held>`` as its tag and names the half-open book in its reason.
    """
    legs = request.legs
    held_sym = request.held_sym
    assert len(legs) == 2, f"a surface trades exactly two legs, got {legs!r}"
    assert held_sym in legs, f"held leg {held_sym!r} is not one of {legs!r}"
    missing = legs[1] if held_sym == legs[0] else legs[0]
    assert missing != held_sym, f"both legs are {held_sym!r}"
    frac = repair_fraction(ctx, held_sym)
    if frac is None:
        return False
    spec = OrderSpec(
        size=frac,
        size_mode="equity",
        tag=f"{REPAIR_TAG_PREFIX}{held_sym}",
        reason=f"{request.label} repair {missing} (half-open book)",
    )
    if missing == legs[0]:
        ctx.long(missing, spec)
    else:
        ctx.short(missing, spec)
    return True


__all__ = ["RepairRequest", "emit_repair", "half_open_held", "repair_fraction"]
