"""Shared IS/OOS window-running helpers.

`bt split` and `bt optimize` both evaluate strategies over IS/OOS windows
drawn from a shared candle feed. This module owns the per-window mechanics so
the two entry points stay in sync:

- `run_window` slices the feed to the window's tradable end (no look-ahead) and
  reuses pre-loaded benchmark candles. Strategy isolation is per-run: the engine
  mints a fresh ``ctx.shared`` for every ``run`` / window, so no cross-window
  state reset is needed.
- `window_has_data` guards against windows that fall entirely in a data gap.

Pure window math lives here (test-friendly); fold builders live in `split.py`
and optimization orchestration in `optimize.py`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import pandas as pd

from src.bt.types import PortfolioResult, StrategyConfig


@dataclass(frozen=True)
class WindowRun:
    """One window evaluation request: a config over a slice of a shared feed.

    ``cfg``/``strat_mod``/``data``/``bm_df`` are the per-run inputs; the
    ``trading_start``/``trading_end`` pair names the window being evaluated.
    """

    cfg: StrategyConfig
    strat_mod: Any
    data: pd.DataFrame
    bm_df: pd.DataFrame | None
    trading_start: pd.Timestamp
    trading_end: pd.Timestamp
    signal_observer: Callable | None = None
    htf_feeds: Mapping[str, pd.DataFrame] | None = None


def window_df(
    data: pd.DataFrame,
    trading_end: pd.Timestamp,
) -> pd.DataFrame:
    """Slice the shared feed down to one window's tradable range.

    Drops everything past `trading_end` so the engine never processes future
    data (which leaked out-of-window closes, model updates, and marks across
    the boundary). Keeps the head (`data` already starts at the warmup
    start), so the fold's warmup bars are walked before its ``trading_start``
    — the engine, not this slice, draws the warmup/trade boundary.
    """
    return data.loc[:trading_end]


def window_has_data(
    data: pd.DataFrame, trading_start: pd.Timestamp, trading_end: pd.Timestamp
) -> bool:
    """True if the tradable window region contains at least one candle.

    `window_df` keeps the warmup head, so checking the sliced frame alone
    would not catch a window that falls entirely in a data gap. Inspect the
    window's own timestamp range instead. Uses ``len(data)`` (not ``.empty``)
    because a rows-but-no-columns frame reports ``.empty == True``.
    """
    if len(data) == 0:
        return False
    return bool(((data.index >= trading_start) & (data.index <= trading_end)).any())


def run_window(request: WindowRun) -> PortfolioResult:
    """Run one IS or OOS window by overriding the config's trading window.

    Each window gets **its own warmup + its own bars**: the window's span is
    ``[trading_start - warmup, trading_end]`` and the warmup is re-derived from
    this window's ``trading_start`` (via the engine's window override), so an
    OOS fold warms on the bars immediately before it rather than starting cold.
    The caller must hand a feed that already reaches back to
    ``warmup_load_start(cfg, min window start)`` — see ``run_split`` /
    ``run_optimize`` — and this slice drops only the tail, so no look-ahead.

    Benchmark candles are loaded once and sliced per window too, avoiding a
    DB reload for every IS/OOS window.
    """
    from src.bt.engine.backtest import (
        Backtest,
        BacktestInputs,
        build_benchmark_curves,
        run,
    )

    window_cfg = replace(
        request.cfg,
        trading_start=request.trading_start.isoformat(),
        trading_end=request.trading_end.isoformat(),
    )
    bt = Backtest(window_cfg)
    bm_curves = (
        build_benchmark_curves(request.bm_df, request.cfg, bt.window)
        if request.bm_df is not None
        else None
    )
    results = run(
        bt,
        window_df(request.data, request.trading_end),
        BacktestInputs(
            strategy_mod=request.strat_mod,
            benchmark_curves=bm_curves,
            signal_observer=request.signal_observer,
            htf_feeds=request.htf_feeds,
        ),
    )
    return results.pf


__all__ = [
    "WindowRun",
    "run_window",
    "window_df",
    "window_has_data",
]
