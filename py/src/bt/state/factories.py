"""Factory functions for creating initial states."""

import pandas as pd

from src.bt.engine.candle_store import CandleStore
from src.bt.state.types import (
    BacktestState,
    EquityPoint,
    ExecutionParams,
    ExecutionParamsConfig,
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
    config: ExecutionParamsConfig | None = None,
) -> ExecutionParams:
    """Create execution parameters.

    ``commission_model`` wins when given; otherwise an optional legacy flat
    ``fixed_commission`` override is honoured, and ``None`` resolves to the
    engine default (IBKR Fixed).
    """
    if config is None:
        config = ExecutionParamsConfig()
    model = (
        config.commission_model
        if config.commission_model is not None
        else resolve_commission(config.fixed_commission)
    )
    return ExecutionParams(
        spread_bps=config.spread_bps,
        slippage_bps=config.slippage_bps,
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
