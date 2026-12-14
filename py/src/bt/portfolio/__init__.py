"""Portfolio module - functional implementation.

This module provides pure functions for portfolio state management.
All functions are immutable - they return new state rather than mutating input.
"""

# State types
# Pure functions
from src.bt.portfolio.pure import (
    apply_fill,
    calculate_equity,
    calculate_positions_value,
    count_positions,
    get_symbol_positions,
    iter_positions,
    mark_to_market_list,
    next_position_id,
    update_prices,
)
from src.bt.state import (
    ActionType,
    EquityPoint,
    PortfolioState,
    Position,
    Trade,
    TradeExitReason,
    TradeStatus,
    create_initial_portfolio,
)

# For backward compatibility - these are deprecated
# Use the functional versions above instead
Portfolio = None  # Removed - use PortfolioState with pure functions
PortfolioProps = None  # Removed - use factory functions

__all__ = [  # noqa: RUF022  # grouped by kind, comments mark sections
    # State types
    "PortfolioState",
    "Position",
    "Trade",
    "EquityPoint",
    "ActionType",
    "TradeStatus",
    "TradeExitReason",
    # Factories
    "create_initial_portfolio",
    # Pure functions
    "apply_fill",
    "next_position_id",
    "update_prices",
    "mark_to_market_list",
    "calculate_equity",
    "calculate_positions_value",
    "iter_positions",
    "count_positions",
    "get_symbol_positions",
    # Deprecated (for migration only)
    "Portfolio",
    "PortfolioProps",
]
