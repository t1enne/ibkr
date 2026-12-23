"""Direction, scaling and commission tests for the shared friction helpers."""

from __future__ import annotations

import pytest

from src.exec.friction import apply_friction, commission_for_fill, resolve_commission
from src.exec.types import (
    IBKR_FIXED_COMMISSION,
    CommissionModel,
    FixedCommission,
    FrictionRequest,
    FrictionResult,
    PerShareCommission,
)


def _friction(
    is_buy: bool, qty: float, adverse_multiplier: float = 1.0
) -> FrictionResult:
    """Apply the shared test friction: $100 mid, 10bp spread, 4bp slippage."""
    return apply_friction(
        FrictionRequest(
            base_price=100.0,
            qty=qty,
            is_buy=is_buy,
            spread_bps=10.0,
            slippage_bps=4.0,
            adverse_multiplier=adverse_multiplier,
        )
    )


def test_friction_leans_against_the_fill_and_scales_with_qty() -> None:
    buy = _friction(is_buy=True, qty=1.0)
    sell = _friction(is_buy=False, qty=1.0)
    assert buy.executed_price > 100.0 > sell.executed_price
    assert buy.executed_price - 100.0 == 100.0 - sell.executed_price
    ten = _friction(is_buy=True, qty=10.0)
    assert ten.spread_cost == 10.0 * buy.spread_cost
    assert ten.slippage_cost == 10.0 * buy.slippage_cost


def test_adverse_multiplier_widens_slippage_only() -> None:
    plain = _friction(is_buy=True, qty=1.0)
    adverse = _friction(is_buy=True, qty=1.0, adverse_multiplier=1.5)
    assert adverse.spread_cost == plain.spread_cost
    assert adverse.slippage_cost == 1.5 * plain.slippage_cost


@pytest.mark.parametrize(
    ("model", "fill", "expected"),
    [
        # Flat models ignore size.
        (FixedCommission(0.5), (1000.0, 999.0), 0.5),
        # Per-share: floor, then cap (0.1% of $100 = $0.10).
        (PerShareCommission(per_share=0.005, min_per_fill=1.0), (100.0, 10.0), 1.0),
        (
            PerShareCommission(per_share=0.01, min_per_fill=0.0, max_pct_of_value=0.1),
            (10.0, 10.0),
            0.1,
        ),
        # IBKR Fixed: $1 floor, per-share band, 1% cap, zero-qty free.
        (IBKR_FIXED_COMMISSION, (50.0, 5.0), 1.0),
        (IBKR_FIXED_COMMISSION, (500.0, 20.0), 2.5),
        (IBKR_FIXED_COMMISSION, (1000.0, 0.25), 2.5),
        (IBKR_FIXED_COMMISSION, (0.0, 100.0), 0.0),
    ],
)
def test_commission_for_fill_table(
    model: CommissionModel, fill: tuple[float, float], expected: float
) -> None:
    qty, price = fill
    assert commission_for_fill(model, qty, price) == expected


def test_resolve_commission_defaults_to_ibkr_fixed() -> None:
    assert resolve_commission(None) == IBKR_FIXED_COMMISSION
    override = resolve_commission(0.05)
    assert isinstance(override, FixedCommission)
    assert override.amount == 0.05
