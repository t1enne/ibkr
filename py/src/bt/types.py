from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol

import pandas as pd

from src.bt.state import (  # noqa: F401
    ActionType,
    BacktestResults,
    BacktestState,
    Candle,
    EquityPoint,
    ExecutionParams,
    FillEvent,
    PortfolioResult,
    PortfolioState,
    RiskConfig,
    StopLossEvent,
    TakeProfitEvent,
    Trade,
    TradeExitReason,
    TradeSignal,
    TradeStatus,
)

if TYPE_CHECKING:
    from src.bt.metrics import PerformanceMetrics
    from src.data.types import CandleWindow


class ZScoreState:
    scores: list[float]
    timestamps: list[pd.Timestamp]
    scores_synced: list[float]
    timestamps_synced: list[pd.Timestamp]


class RegimeState:
    labels: list[int | None]
    probs: list[list[float] | None]
    timestamps: list[pd.Timestamp]


@dataclass(frozen=True)
class EngineWindow:
    """The engine's evaluation window.

    ``warmup_bars`` is how many bars are walked BEFORE ``test_start`` with the
    strategy invoked but unable to trade (see ``Backtest.window``).
    """

    warmup_bars: int
    test_start: pd.Timestamp
    test_end: pd.Timestamp


#: Broker names ``StrategyConfig.broker`` accepts; a ``Literal`` so a typo is a
#: type error, with a runtime re-check for untyped JSON input.
BrokerName = Literal["sim", "ibkr"]


@dataclass
class StrategyConfig:
    name: str
    strategy_type: str
    symbols: list[str]
    initial_capital: float
    # Calendar duration string (e.g. "1y", "6m", "90d") walked before
    # ``trading_start`` with the strategy invoked but trading suppressed. The
    # engine derives ``warmup_bars`` from it at the config's base interval
    # (``src.bt.warmup``); a strategy's OWN bar-count readiness gate is what
    # actually guarantees enough accumulated state.
    warmup: str
    trading_start: str
    trading_end: str
    bars: list[str]
    # the strategy_params will be passed to the strategy raw.
    # Position sizing + stop-loss/take-profit live here (strategy-owned,
    # per-trade). They are NOT config-level fields.
    strategy_params: dict
    rolling_window_size: int | None = None
    benchmark_symbols: list[str] = field(default_factory=lambda: ["SPY"])
    # Research control: when False, a multi-open cohort that exceeds available
    # cash is NOT uniformly scaled — fills settle sequentially and the
    # over-cash tail is rejected (order-sensitive). Default True keeps the
    # order-invariant cohort scaling that shipped. See ``_scale_opens``.
    cohort_scaling: bool = True
    # Execution friction. ``spread_bps``/``slippage_bps`` are the config-visible
    # levers for the hardcoded execution defaults. ``commission`` is an OPTIONAL
    # legacy flat per-fill override: absent/``None`` resolves to the engine
    # default commission model (IBKR Fixed, see ``src.exec.friction``), while a
    # declared amount keeps the old flat charge so existing JSONs are not
    # silently repriced.
    commission: float | None = None
    spread_bps: float = 5.0
    slippage_bps: float = 2.0
    #: Stable strategy identity that survives a config edit (plan rev 4.1 §4):
    #: the per-scope book key AND the cOID prefix a strategy uses to recognise
    #: its own fills on a shared account. Defaults to ``name`` when unset.
    scope: str | None = None
    #: Fill timing for this strategy's signals: ``True`` fills at the NEXT bar's
    #: open, ``False`` fills on the signal bar at the signal's own price.
    #: ``None`` (the default) defers to ``config.toml [bt] fill_next_bar`` and
    #: then the code default, so existing JSONs are unaffected. The bt CLIs
    #: stamp the resolved value here, which is what carries it into the
    #: fan-out workers (sweep/split/optimize pickle only a ``StrategyConfig``).
    fill_next_bar: bool | None = None
    #: Execution feed for the SCREEN/LIVE path: ``bt screen`` and ``src/live``
    #: run on these bars when present, else ``bars``. ``bt run/split/sweep/``
    #: ``optimize/combo`` keep reading ``bars`` (research is untouched).
    exec_bars: list[str] | None = None

    def __post_init__(self) -> None:
        if not self.scope:
            self.scope = self.name


RiskEvent = StopLossEvent | TakeProfitEvent


class ExecutionFn(Protocol):
    """Protocol for signal execution function."""

    def __call__(
        self,
        signal: TradeSignal,
        tick: Candle,
        exec_params: ExecutionParams,
    ) -> FillEvent: ...


class PositionSizerFn(Protocol):
    """Protocol for position sizing and fill application."""

    def __call__(
        self,
        portfolio: PortfolioState,
        fill: FillEvent,
        sizing_params: dict[str, float],
    ) -> PortfolioState: ...


class RiskCheckFn(Protocol):
    """Protocol for risk checking function."""

    def __call__(
        self,
        portfolio: PortfolioState,
        tick: Candle,
        config: RiskConfig,
    ) -> tuple[tuple[RiskEvent, ...], PortfolioState]: ...


@dataclass(frozen=True)
class PortfolioResultInputs:
    """Everything ``calculate_portfolio_result`` needs from a finished run."""

    equity_curve: pd.Series
    trades: tuple[Trade, ...]
    initial_capital: float
    benchmark_curve: pd.Series | None = None
    equity_points: tuple[EquityPoint, ...] | None = None
    scaled_trades: int = 0
    rejected_trades: int = 0


@dataclass(frozen=True)
class AnalysisOptions:
    """Render knobs for ``get_backtest_results_analysis``."""

    metrics: PerformanceMetrics | None = None
    title: str = "Backtest Results"
    benchmark_curves: dict[str, pd.Series] | None = None
    include_trades: bool = True


class DataLoaderFn(Protocol):
    """Protocol for data loading function."""

    def __call__(
        self,
        symbols: list[str],
        window: CandleWindow,
    ) -> pd.DataFrame: ...
