"""Direction and scaling tests for the shared friction helpers."""

from __future__ import annotations

from src.exec.friction import apply_friction, commission_for_fill, resolve_commission
from src.exec.types import (
    IBKR_FIXED_COMMISSION,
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


def test_buy_pays_above_the_mid() -> None:
    result = _friction(is_buy=True, qty=0.0)
    assert result.executed_price > 100.0


def test_sell_receives_below_the_mid() -> None:
    result = _friction(is_buy=False, qty=0.0)
    assert result.executed_price < 100.0


def test_friction_is_symmetric_around_the_mid() -> None:
    buy = _friction(is_buy=True, qty=0.0)
    sell = _friction(is_buy=False, qty=0.0)
    assert buy.executed_price - 100.0 == 100.0 - sell.executed_price


def test_costs_scale_with_qty() -> None:
    one = _friction(is_buy=True, qty=1.0)
    ten = _friction(is_buy=True, qty=10.0)
    assert ten.spread_cost == 10.0 * one.spread_cost
    assert ten.slippage_cost == 10.0 * one.slippage_cost


def test_adverse_multiplier_widens_slippage_only() -> None:
    plain = _friction(is_buy=True, qty=1.0)
    adverse = _friction(is_buy=True, qty=1.0, adverse_multiplier=1.5)
    assert adverse.spread_cost == plain.spread_cost
    assert adverse.slippage_cost == 1.5 * plain.slippage_cost


def test_flat_commission_ignores_size() -> None:
    model = FixedCommission(0.5)
    assert commission_for_fill(model, 1000.0, 999.0) == 0.5


def test_per_share_commission_applies_floor_then_cap() -> None:
    model = PerShareCommission(per_share=0.005, min_per_fill=1.0)
    assert commission_for_fill(model, 100.0, 10.0) == 1.0  # floor
    capped = PerShareCommission(per_share=0.01, min_per_fill=0.0, max_pct_of_value=0.1)
    # 0.1 % of 10 shares * $10 = $0.10 cap.
    assert commission_for_fill(capped, 10.0, 10.0) == 0.1


def test_ibkr_fixed_small_lot_hits_one_dollar_minimum() -> None:
    # 50 shares * $5 = $250: per-share %0.25 < $1 floor, cap $2.50.
    assert commission_for_fill(IBKR_FIXED_COMMISSION, 50.0, 5.0) == 1.0


def test_ibkr_fixed_middle_band_charges_per_share_rate() -> None:
    # 500 shares * $20 = $10,000: per-share $2.50, cap $100.
    assert commission_for_fill(IBKR_FIXED_COMMISSION, 500.0, 20.0) == 2.5


def test_ibkr_fixed_cap_wins_on_cheap_high_share_count() -> None:
    # 1000 shares * $0.25 = $250: per-share $5, cap 1% = $2.50.
    assert commission_for_fill(IBKR_FIXED_COMMISSION, 1000.0, 0.25) == 2.5


def test_ibkr_fixed_zero_shares_charges_nothing() -> None:
    # A zero-qty fill must never incur the $1 minimum.
    assert commission_for_fill(IBKR_FIXED_COMMISSION, 0.0, 100.0) == 0.0


def test_legacy_flat_commission_stays_exact() -> None:
    # Back-compat: the old $0.05 flat fill charge is qty/price independent.
    model = FixedCommission(0.05)
    assert commission_for_fill(model, 0.0, 1.0) == 0.05
    assert commission_for_fill(model, 1.0, 1.0) == 0.05
    assert commission_for_fill(model, 10_000.0, 500.0) == 0.05


def test_resolve_commission_defaults_to_ibkr_fixed() -> None:
    assert resolve_commission(None) == IBKR_FIXED_COMMISSION
    override = resolve_commission(0.05)
    assert isinstance(override, FixedCommission)
    assert override.amount == 0.05
