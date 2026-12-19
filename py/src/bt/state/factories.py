"""Factory functions for creating initial states."""

import pandas as pd

from src.bt.engine.candle_store import CandleStore
from src.bt.state.types import (
    BacktestState,
    CommissionModel,
    EquityPoint,
    ExecutionParams,
    PortfolioState,
    RiskConfig,
)
from src.exec.friction import resolve_commission


def create_initial_portfolio(
    initial_capital: float, start_timestamp: pd.Timestamp
) -> PortfolioState:
    """Create initial empty portfolio state."""
    return PortfolioState(
        cash=initial_capital,
        positions={},
        trades=(),
        equity_curve=(
            EquityPoint(
                timestamp=start_timestamp,
                equity=initial_capital,
                cash=initial_capital,
                positions_value=0.0,
            ),
        ),
        initial_capital=initial_capital,
    )


def create_initial_backtest_state(
    symbols: list[str],
    initial_capital: float,
    start_timestamp: pd.Timestamp,
    rolling_window_size: int | None = None,
) -> BacktestState:
    """Create initial backtest state."""
    return BacktestState(
        portfolio=create_initial_portfolio(initial_capital, start_timestamp),
        timestamp=None,
        pending_signals={},
        risk_events=(),
        candles=CandleStore({}),
    )


def create_execution_params(
    spread_bps: float = 5.0,
    slippage_bps: float = 2.0,
    fixed_commission: float | None = None,
    commission_model: CommissionModel | None = None,
) -> ExecutionParams:
    """Create execution parameters.

    ``commission_model`` wins when given; otherwise an optional legacy flat
    ``fixed_commission`` override is honoured, and ``None`` resolves to the
    engine default (IBKR Fixed).
    """
    model = (
        commission_model
        if commission_model is not None
        else resolve_commission(fixed_commission)
    )
    return ExecutionParams(
        spread_bps=spread_bps,
        slippage_bps=slippage_bps,
        commission_model=model,
    )


def create_risk_config(
    stop_loss_pct: float, take_profit_pct: float, trailing_stop: bool = False
) -> RiskConfig:
    """Create risk configuration."""
    return RiskConfig(
        stop_loss_pct=stop_loss_pct,
        take_profit_pct=take_profit_pct,
        trailing_stop=trailing_stop,
    )
