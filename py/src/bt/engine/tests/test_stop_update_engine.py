from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pytest

from src.bt.engine.backtest import Backtest, BacktestInputs, run
from src.bt.exchange.sim import SimExchange
from src.bt.state import ActionType, Candle, ExecutionParams, FillEvent, TradeSignal
from src.bt.strategies.dsl import StrategyContext, strategy
from src.bt.strategies.types import OrderSpec, StopSpec
from src.bt.types import StrategyConfig


@dataclass
class _FixtureMod:
    on_candle: object


@strategy(stateful=True)
def _arm_only_once(ctx: StrategyContext) -> None:
    if ctx.phase == "warmup":
        return
    sym = ctx.candle.symbol
    if ctx.quantity(sym) == 0:
        ctx.long(
            sym,
            OrderSpec(size=0.9, sl=ctx.price(sym) * 0.95, reason="entry"),
        )
        return
    if ctx.shared.get("armed"):
        return
    ctx.shared["armed"] = True
    ctx.set_stops(sym, StopSpec(sl=ctx.price(sym) - 5.0, reason="arm next bar"))


def _cfg() -> StrategyConfig:
    # Zero friction so the risk fill lands EXACTLY at the level — the close
    # price then distinguishes "filled at the trigger" from "filled at the
    # next open" with no tolerance.
    # ``strategy_type`` must name a registered module — the engine resolves
    # params against the registry even when the run's strategy is this file's
    # local adapter (same pattern as test_warmup_phase).
    return StrategyConfig(
        name="t",
        strategy_type="vwatr_div_dsl",
        symbols=["AAPL"],
        initial_capital=10000.0,
        commission=0.0,
        warmup="0d",
        trading_start="2024-01-01",
        trading_end="2024-12-31",
        bars=["1d"],
        strategy_params={},
        benchmark_symbols=[],
        spread_bps=0.0,
        slippage_bps=0.0,
    )


def _data() -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    data = {
        ("AAPL", "open"): [100.0, 111.0, 110.0],
        ("AAPL", "high"): [101.0, 111.0, 118.0],
        ("AAPL", "low"): [99.0, 96.0, 104.0],  # bar2 trips the NEW level, bar3 the OLD
        ("AAPL", "close"): [100.0, 110.0, 118.0],
        ("AAPL", "volume"): [1000.0, 1000.0, 1000.0],
    }
    df = pd.DataFrame(data, index=idx)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def test_stop_update_armed_on_bar_t_fires_intrabar_on_bar_t_plus_1() -> None:
    results = run(
        Backtest(_cfg()),
        _data(),
        BacktestInputs(strategy_mod=_FixtureMod(_arm_only_once)),
    )
    trades = results.pf.trades
    assert len(trades) == 1
    trade = trades[0]
    assert trade.entry_time == pd.Timestamp("2024-01-01")
    assert trade.entry_price == pytest.approx(111.0)  # next-open fill at bar2
    assert trade.close_reason == "sl"
    assert trade.exit_time == pd.Timestamp("2024-01-03")  # not bar2, not bar4
    assert trade.exit_price == pytest.approx(105.0)  # the level, not bar3 open


def test_stop_update_never_reaches_execute_signal() -> None:

    class _SpyExchange(SimExchange):
        def __init__(self) -> None:
            super().__init__()
            self.seen_actions: list[ActionType] = []

        def execute_signal(
            self,
            signal: TradeSignal,
            tick: Candle,
            params: ExecutionParams,
        ) -> FillEvent:
            self.seen_actions.append(signal.action)
            return super().execute_signal(signal, tick, params)

    spy = _SpyExchange()
    run(
        Backtest(_cfg()),
        _data(),
        BacktestInputs(strategy_mod=_FixtureMod(_arm_only_once), exchange=spy),
    )

    assert ActionType.stop_update not in spy.seen_actions
    assert ActionType.long in spy.seen_actions  # spy really exercised the path
