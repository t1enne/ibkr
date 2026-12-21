"""State dataclasses for functional backtesting engine.

All state is immutable (frozen dataclasses) to enable:
- Easy testing and debugging
- State snapshots and replay
- Time travel debugging
- Deterministic behavior
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

import pandas as pd

from src.bt.engine.candle_store import CandleStore

# Commission models and the friction result are part of the shared order core:
# they are defined there so ``src/exec`` never imports the bt package. Re-exported
# here (identity preserved) because the state/portfolio layer speaks these shapes.
from src.exec.types import (  # noqa: F401
    DEFAULT_COMMISSION,
    IBKR_FIXED_COMMISSION,
    CommissionModel,
    FixedCommission,
    FrictionResult,
    PerShareCommission,
)


class ActionType(Enum):
    long = "long"
    short = "short"
    close = "close"
    rebalance = "rebalance"  # net delta adjustment to existing position
    stop_update = (
        "stop_update"  # lifecycle/level action (arm/adjust SL/TP), never a fill
    )


class TradeStatus(Enum):
    open = "open"
    closed = "closed"
    stopped = "stopped"


class TradeExitReason(Enum):
    sl = "sl"
    tp = "tp"
    end = "end"
    regression = "regression"
    none = "none"
    signal = "signal"


@dataclass(frozen=True)
class Candle:
    """A single OHLCV bar."""

    timestamp: pd.Timestamp
    symbol: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    interval: str | None = None  # e.g., "1h", "4h"


@dataclass(frozen=True)
class Position:
    """An open position."""

    symbol: str
    qty: float
    entry_price: float
    entry_time: pd.Timestamp
    stop_loss: float | None
    take_profit: float | None
    last_price: float
    type: ActionType
    position_id: str = ""  # unique identifier, e.g. "SPY_1714003200.0"
    tag: str = ""  # optional strategy-facing label for lot targeting, e.g. "spy-r1"


@dataclass
class Trade:
    """A completed trade record.

    ``pnl`` is NET of every friction the round trip paid: it already reflects
    the spread/slippage embedded in the fill prices AND the commission charged
    on each fill, so ``sum(trade.pnl)`` is the realized equity change. The
    ``commission``/``spread``/``slippage`` fields accumulate the qty-scaled
    dollar costs so a report can split the gross P&L back out.
    """

    entry_time: pd.Timestamp
    entry_price: float
    exit_time: pd.Timestamp | None
    exit_price: float | None
    last_price: float
    symbol: str
    position: ActionType
    qty: float
    stop_loss: float
    take_profit: float
    #: The bar the ENTRY fill landed on (the open of the bar after the signal),
    #: i.e. the bar ``entry_price`` came from. ``entry_time`` remains the signal
    #: bar by the engine's convention, so a report that prints ``entry_time``
    #: beside a fill price is naming two different bars in one row; this field
    #: is what such a report should print instead. None on trades built without
    #: a fill (e.g. direct construction in tests).
    entry_fill_time: pd.Timestamp | None = None
    pnl: float = 0.0
    commission: float = 0.0
    slippage: float = 0.0
    spread: float = 0.0
    reason: str | None = ""
    status: TradeStatus = TradeStatus.open
    close_reason: Any | None = None
    position_id: str = ""  # links back to the Position that generated this trade


@dataclass(frozen=True)
class EquityPoint:
    """Single point in equity curve."""

    timestamp: pd.Timestamp
    equity: float
    cash: float
    positions_value: float


@dataclass(frozen=True)
class PortfolioState:
    """Immutable portfolio state."""

    cash: float
    positions: dict[str, tuple[Position, ...]]  # Symbol -> tuple of Positions
    trades: tuple[Trade, ...]
    equity_curve: tuple[EquityPoint, ...]
    initial_capital: float


class PortfolioView(Protocol):
    """Read-only portfolio surface shared by backtest and live.

    ``PortfolioState`` satisfies this **structurally**, so the SAME ``reconcile``
    and sizing code runs on a backtest book and a broker snapshot alike. Keep
    this surface minimal: every field here is a contract both sides must keep.
    Read-only by design — mutation goes through ``apply_fill``.
    """

    @property
    def cash(self) -> float: ...

    @property
    def positions(self) -> dict[str, tuple[Position, ...]]: ...  # symbol -> LOTs

    @property
    def initial_capital(self) -> float: ...


@dataclass(frozen=True)
class TradeSignal:
    """Signal to enter/exit a position."""

    action: ActionType
    symbol: str
    timestamp: pd.Timestamp
    price: float
    qty: float = 0.0
    reason: Any | None = None
    z_score: float | None = None
    hedge_beta: float | None = None
    fill_at_next_open: bool = True
    position_id: str | None = (
        None  # target specific position; None = open new or close by symbol
    )
    stop_loss: float | None = None  # explicit SL for new positions
    take_profit: float | None = None  # explicit TP for new positions
    tag: str = ""  # optional strategy-facing lot label (stored on the Position)
    # For next-open **close** signals that model an intra-bar stop trigger: the
    # level the stop fired at. When it and ``position_side`` are both set,
    # ``execute_signal`` fills at the adverse worse-of the stop level and the
    # next open (mirroring ``execute_risk_event`` gap-through math) instead of
    # naively at next open — so a gap through the stop is not understated and a
    # delayed fill never improves on the intended intra-bar stop exit.
    fill_guard_price: float | None = None
    # Side of the LOT the fill acts on — the ONE side fact a signal carries. It
    # resolves friction direction for a close (a long closes by selling, a short
    # by buying to cover) AND the guard's gap direction, so there is no second
    # ``is_long`` flag to drift out of sync with it.
    position_side: ActionType | None = None


@dataclass(frozen=True)
class FillEvent:
    """Result of executing a signal."""

    signal: TradeSignal
    filled_qty: float
    executed_price: float
    commission: float
    slippage: float  # qty-scaled $, not a per-share fraction
    timestamp: pd.Timestamp
    spread: float = 0.0  # qty-scaled $ half-spread cost


@dataclass(frozen=True)
class StopLossEvent:
    """Risk event for stop loss."""

    symbol: str
    timestamp: pd.Timestamp
    trigger_price: float
    reason: str = "sl"
    position_id: str = ""  # links to the Position that triggered
    position_qty: float = 0.0  # absolute qty of the triggering position
    position_type: ActionType | None = None  # long/short of the triggering position


@dataclass(frozen=True)
class TakeProfitEvent:
    """Risk event for take profit."""

    symbol: str
    timestamp: pd.Timestamp
    trigger_price: float
    reason: str = "tp"
    position_id: str = ""  # links to the Position that triggered
    position_qty: float = 0.0  # absolute qty of the triggering position
    position_type: ActionType | None = None  # long/short of the triggering position


RiskEvent = tuple[StopLossEvent, TakeProfitEvent]


@dataclass(frozen=True)
class ExecutionParams:
    """Parameters for execution.

    ``commission_model`` is the tagged union of commission shapes; the default
    is the engine's IBKR Fixed schedule. Friction bps drive both exec paths
    through the single ``apply_friction`` helper.
    """

    spread_bps: float = 5.0
    slippage_bps: float = 2.0
    commission_model: CommissionModel = DEFAULT_COMMISSION


@dataclass(frozen=True)
class ExecutionParamsConfig:
    """Raw execution-friction knobs before commission resolution.

    ``commission_model`` wins when given; otherwise an optional legacy flat
    ``fixed_commission`` override is honoured, and ``None`` resolves to the
    engine default (IBKR Fixed).
    """

    spread_bps: float = 5.0
    slippage_bps: float = 2.0
    fixed_commission: float | None = None
    commission_model: CommissionModel | None = None


@dataclass(frozen=True)
class RiskConfig:
    """Parameters for risk management."""

    stop_loss_pct: float
    take_profit_pct: float
    trailing_stop: bool = False


@dataclass(frozen=True)
class BacktestState:
    """Complete state snapshot at any point in time."""

    portfolio: PortfolioState
    timestamp: pd.Timestamp | None
    pending_signals: dict[str, tuple[TradeSignal, ...]]  # symbol -> queued signals
    risk_events: tuple[Any, ...]  # RiskEvent tuple
    candles: CandleStore = field(default_factory=lambda: CandleStore({}))


@dataclass(frozen=True)
class PortfolioResult:
    """Final portfolio results."""

    total_return: float
    sharpe_ratio: float
    trades: tuple[Trade, ...]
    equity_curve: pd.Series
    annual_return: float = 0.0
    annual_volatility: float = 0.0
    calmar_ratio: float = 0.0
    sortino_ratio: float = 0.0
    max_drawdown: float = 0.0
    alpha: float = 0.0
    beta: float = 0.0
    skewness: float = 0.0
    kurtosis: float = 0.0
    stability: float = 0.0
    omega_ratio: float = 0.0
    capital_utilization: float = 0.0
    # Fills dropped for GENUINE cash exhaustion (the engine's ``rejections``
    # sink): a lone open that does not fit even after cohort scaling. Non-zero
    # means the run is advisory across symbol permutations (see AGENTS.md
    # "Fills").
    rejected_trades: int = 0
    # Opening fills whose qty was REDUCED by the shared cohort cash scale in
    # ``portfolio.pure._scale_opens`` (a multi-open cohort that over-requested).
    # Silent before — such an entry lands at ``scale × plan``. Counted apart
    # from ``rejected_trades``; together they tell the whole cash story.
    scaled_trades: int = 0


@dataclass(frozen=True)
class BacktestResults:
    """Complete backtest results."""

    pf: PortfolioResult
    data: CandleStore  # full OHLCV history (cursor at end-of-data post-backtest); also accessible via final_state.candles
    final_state: BacktestState
    z_scores: pd.DataFrame | None = None
    regimes: pd.DataFrame | None = None
    benchmark_curves: dict[str, pd.Series] = field(default_factory=dict)
    # The config the run was executed with. Loose ``Any`` to avoid a
    # state -> bt.types (StrategyConfig) import edge; consumed post-run by
    # ``output.render_plot_json`` to resolve the strategy's plot fn + params.
    config: Any = None
