"""BT module — backtesting engine.

Submodule re-exports (``Backtest``, ``run``, …) resolve lazily on first attribute
access: the engine pulls in scipy and every strategy module, which a ``bt``
command that never touches the engine (``bt combo``, ``bt screen``) must not pay
for at startup. Import the submodule directly inside functions that need it.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

    from src.bt.cli import bt_group
    from src.bt.engine.backtest import (
        Backtest,
        BacktestInputs,
        candle_generator,
        run,
        run_backtest,
    )
    from src.bt.exchange import (  # noqa: F401
        SimExchange,
        default_exchange,
        execute_risk_event,
        execute_signal,
    )
    from src.bt.metrics import build_symbol_attribution, get_backtest_results_analysis
    from src.bt.risk.handlers import (  # noqa: F401
        RiskHandler,
        default_risk_handler,
    )
    from src.bt.strategies import init_strat
    from src.bt.types import AnalysisOptions, PortfolioResult, StrategyConfig  # noqa: F401

#: Re-exported name -> the submodule that defines it (the attribute name is the
#: same as the public name in every case).
_LAZY: dict[str, str] = {
    "AnalysisOptions": "src.bt.types",
    "Backtest": "src.bt.engine.backtest",
    "BacktestInputs": "src.bt.engine.backtest",
    "PortfolioResult": "src.bt.types",
    "RiskHandler": "src.bt.risk.handlers",
    "SimExchange": "src.bt.exchange",
    "StrategyConfig": "src.bt.types",
    "bt_group": "src.bt.cli",
    "build_symbol_attribution": "src.bt.metrics",
    "candle_generator": "src.bt.engine.backtest",
    "default_exchange": "src.bt.exchange",
    "default_risk_handler": "src.bt.risk.handlers",
    "execute_risk_event": "src.bt.exchange",
    "execute_signal": "src.bt.exchange",
    "get_backtest_results_analysis": "src.bt.metrics",
    "init_strat": "src.bt.strategies",
    "run": "src.bt.engine.backtest",
    "run_backtest": "src.bt.engine.backtest",
}


def __getattr__(name: str) -> Any:
    """Import ``name`` from its submodule on first access, then cache it."""
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List the public names, lazy ones included."""
    return sorted(set(globals()) | set(_LAZY))


def load_strategy(path: str) -> StrategyConfig:
    from src.bt.types import StrategyConfig

    with open(path) as f:
        data = json.load(f)
    return StrategyConfig(**data)


def warmup_load_start(
    config: StrategyConfig,
    trading_start: pd.Timestamp,
) -> pd.Timestamp:
    """Feed start for a window: ``trading_start`` minus the config's warmup span.

    A calendar subtraction — the ``warmup`` duration is a span, not a bar
    count, so no per-symbol history probe is needed. Symbols whose history
    starts later simply warm with the bars they have (the engine walks
    whatever is in the feed); their own bar-count readiness gate keeps them
    out of the market until they are ready.
    """
    from src.bt.warmup import warmup_start

    return warmup_start(trading_start, config.warmup)


def run_backtest_results(
    strategy_conf: StrategyConfig,
    max_gap: pd.Timedelta | None = None,
):
    """Run a strategy backtest and return the structured BacktestResults.

    Returns the full ``BacktestResults`` (metrics, trades, equity curve,
    benchmark curves) — not a rendered string. The CLI renders text from
    this; structured output uses it directly with no text round-trip.

    ``max_gap=None`` (default) preserves the loader's 96h integrity
    check byte-for-byte; pass a ``pd.Timedelta`` to widen it, or
    ``pd.Timedelta.max`` to skip it (see ``load_candles``).
    """
    from src.bt.data_feed import DEFAULT_MAX_GAP, GapPolicy, load_candles
    from src.bt.engine.backtest import Backtest, BacktestInputs
    from src.data.types import CandleWindow

    # Resolved through the module (not imported locally) so a caller patching
    # ``src.bt.run`` / ``src.bt.init_strat`` keeps overriding the engine call.
    module = sys.modules[__name__]
    bt = Backtest(strategy_conf)
    df = load_candles(
        strategy_conf.symbols,
        CandleWindow(
            from_datetime=warmup_load_start(strategy_conf, bt.window.test_start),
            to_datetime=bt.window.test_end,
            bar=strategy_conf.bars[0],
        ),
        GapPolicy(max_gap=DEFAULT_MAX_GAP if max_gap is None else max_gap),
    )
    strat_mod = module.init_strat(strategy_conf.strategy_type)
    return module.run(bt, df, BacktestInputs(strategy_mod=strat_mod))


async def backtest_async(strategy_conf: StrategyConfig) -> str:
    """Backtest a trading strategy (async version). Returns text report."""
    from src.bt.metrics import get_backtest_results_analysis
    from src.bt.types import AnalysisOptions

    results = run_backtest_results(strategy_conf)
    return get_backtest_results_analysis(
        results.pf, AnalysisOptions(benchmark_curves=results.benchmark_curves)
    )


def backtest(strategy_conf: StrategyConfig) -> str:
    """Backtest a trading strategy (sync version)."""
    return asyncio.run(backtest_async(strategy_conf))


__all__ = [
    "Backtest",
    "BacktestInputs",
    "PortfolioResult",
    "StrategyConfig",
    "backtest",
    "backtest_async",
    "bt_group",
    "build_symbol_attribution",
    "candle_generator",
    "get_backtest_results_analysis",
    "init_strat",
    "load_strategy",
    "run",
    "run_backtest",
    "run_backtest_results",
    "warmup_load_start",
]
