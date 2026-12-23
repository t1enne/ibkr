from __future__ import annotations

import pandas as pd

from src.bt.optimize import OptimizePorts, OptimizeRequest, run_optimize
from src.bt.split import TestFold
from src.bt.state import ActionType, PortfolioResult, TradeSignal
from src.bt.types import StrategyConfig
from src.bt.window import WindowRun
from src.utils import parse_timestamp


def _cfg() -> StrategyConfig:
    return StrategyConfig(
        name="opt",
        strategy_type="dummy",
        symbols=["A"],
        initial_capital=100000.0,
        commission=0.05,
        warmup="0d",
        trading_start="2020-01-02",
        trading_end="2024-01-01",
        bars=["1d"],
        strategy_params={"position_size": 0.95, "stop_loss": 0.5, "take_profit": 0.8},
        benchmark_symbols=[],
    )


def _fake_pf(sharpe: float, ann: float) -> PortfolioResult:
    return PortfolioResult(
        total_return=ann,
        sharpe_ratio=sharpe,
        trades=(),
        equity_curve=pd.Series([100000.0, 100000.0 * (1 + ann)]),
        annual_return=ann,
    )


def _folds() -> list[TestFold]:
    return [
        TestFold(
            index=0,
            is_start=parse_timestamp("2020-01-02"),
            is_end=parse_timestamp("2021-01-01"),
            oos_start=parse_timestamp("2021-01-04"),
            oos_end=parse_timestamp("2022-01-01"),
        ),
        TestFold(
            index=1,
            is_start=parse_timestamp("2020-01-02"),
            is_end=parse_timestamp("2022-01-01"),
            oos_start=parse_timestamp("2022-01-03"),
            oos_end=parse_timestamp("2023-01-01"),
        ),
    ]


def test_run_optimize_tunes_on_oos_bounded_by_scoped_windows() -> None:
    seen_oos: list[int] = []

    def _fake_run_window(run: WindowRun) -> PortfolioResult:
        assert run.signal_observer is not None
        mid = run.trading_start + (run.trading_end - run.trading_start) / 2
        run.signal_observer(TradeSignal(ActionType.long, "A", run.trading_start, 100.0))
        run.signal_observer(TradeSignal(ActionType.short, "A", mid, 100.0))
        x = run.cfg.strategy_params["x"]
        if run.trading_start >= pd.Timestamp("2021-01-04"):
            seen_oos.append(x)
            return _fake_pf(float(x), float(x) / 10.0)
        return _fake_pf(float(x), float(x) / 100.0)

    def _load(symbols, window, policy) -> pd.DataFrame:
        idx = pd.date_range("2020-01-02", "2023-01-01", freq="D")
        frame = pd.DataFrame(
            {("A", "close"): [100.0 + i for i in range(len(idx))]}, index=idx
        )
        frame.columns = pd.MultiIndex.from_tuples(frame.columns)
        return frame

    results, agg = run_optimize(
        OptimizeRequest(
            cfg=_cfg(),
            folds=tuple(_folds()),
            merge={"strategy_params": {"x": [1, 2, 3]}},
            ports=OptimizePorts(
                load_candles=_load,
                run_window=_fake_run_window,
                init_strat=lambda _name: object(),
            ),
        )
    )

    assert len(results) == 2
    assert all(r.best_params == {"strategy_params.x": 3} for r in results)
    assert seen_oos == [3, 3]
    assert all(abs(r.oos.sharpe_ratio - 3.0) < 1e-9 for r in results)
    assert agg["folds"] == 2
    assert abs(agg["mean_oos_sharpe"] - 3.0) < 1e-9
    assert all(r.is_ic.n >= 1 and r.oos_ic.n >= 1 for r in results)
