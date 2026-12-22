"""Engine module for backtesting.

The re-exports resolve lazily (like :mod:`src.bt`): importing this package must
not execute the backtest module, because the engine imports ``src.bt.state``,
which imports ``src.bt.engine.candle_store`` — eager re-exports here turn that
into an import cycle.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.bt.engine.backtest import (  # noqa: F401
        Backtest,
        BacktestInputs,
        build_benchmark_curves,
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
    from src.bt.risk.handlers import (  # noqa: F401
        RiskHandler,
        default_risk_handler,
    )

#: Re-exported name -> the submodule that defines it.
_LAZY: dict[str, str] = {
    "Backtest": "src.bt.engine.backtest",
    "BacktestInputs": "src.bt.engine.backtest",
    "RiskHandler": "src.bt.risk.handlers",
    "SimExchange": "src.bt.exchange",
    "build_benchmark_curves": "src.bt.engine.backtest",
    "candle_generator": "src.bt.engine.backtest",
    "default_exchange": "src.bt.exchange",
    "default_risk_handler": "src.bt.risk.handlers",
    "execute_risk_event": "src.bt.exchange",
    "execute_signal": "src.bt.exchange",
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
