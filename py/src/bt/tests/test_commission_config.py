"""Default commission resolution tests for the engine config.

Goal: prove a strategy config with no commission fields resolves to the engine
default IBKR Fixed schedule ($0.005/share, $1.00 min, 1% cap), while a declared
legacy flat ``commission`` stays an exact flat override. Pure config/params
tests, no engine run over data.
"""

from __future__ import annotations

from src.bt.engine.backtest import Backtest
from src.bt.state.factories import create_execution_params
from src.bt.types import StrategyConfig
from src.exec.friction import resolve_commission
from src.exec.types import (
    IBKR_FIXED_COMMISSION,
    FixedCommission,
    PerShareCommission,
)
from src.live.types import LiveConfig, exec_params_of


def _cfg(*, commission: float | None = None) -> StrategyConfig:
    return StrategyConfig(
        name="t",
        strategy_type="t",
        symbols=["SPY"],
        initial_capital=1000.0,
        warmup="10d",
        trading_start="2024-01-01",
        trading_end="2024-02-01",
        bars=["1d"],
        strategy_params={},
        commission=commission,
    )


def test_config_without_commission_resolves_to_ibkr_fixed() -> None:
    params = Backtest(_cfg()).execution_params
    model = params.commission_model
    assert isinstance(model, PerShareCommission)
    assert model.per_share == 0.005
    assert model.min_per_fill == 1.0
    assert model.max_pct_of_value == 1.0
    assert model == IBKR_FIXED_COMMISSION


def test_config_with_legacy_commission_keeps_flat_override() -> None:
    params = Backtest(_cfg(commission=0.05)).execution_params
    assert params.commission_model == FixedCommission(0.05)


def test_create_execution_params_default_is_ibkr_fixed() -> None:
    assert create_execution_params().commission_model == IBKR_FIXED_COMMISSION


def test_resolve_commission_none_is_ibkr_fixed() -> None:
    assert resolve_commission(None) == IBKR_FIXED_COMMISSION


def test_resolve_commission_override_is_exact_flat() -> None:
    model = resolve_commission(0.05)
    assert isinstance(model, FixedCommission)
    assert model.amount == 0.05


def _live_cfg(*, commission: float | None = None) -> LiveConfig:
    return LiveConfig(
        strategy_type="t",
        symbols=("SPY",),
        initial_capital=1000.0,
        strategy_params={},
        bars=("1d",),
        warmup="10d",
        commission=commission,
    )


def test_live_and_backtest_defaults_agree_on_ibkr_fixed() -> None:
    live = exec_params_of(_live_cfg()).commission_model
    backtest = Backtest(_cfg()).execution_params.commission_model
    assert live == backtest == IBKR_FIXED_COMMISSION
    assert exec_params_of(
        _live_cfg(commission=0.05)
    ).commission_model == FixedCommission(0.05)
