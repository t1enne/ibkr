"""The fill counts an engine run reports must reach the canonical run JSON."""

import pandas as pd

from src.bt.metrics import calculate_portfolio_result
from src.bt.output import _metric_pairs, render_result_json
from src.bt.types import PortfolioResultInputs


def test_fill_counts_flow_into_portfolio_result_and_json() -> None:
    equity = pd.Series([1000.0, 1010.0], index=[0, 1])
    pf = calculate_portfolio_result(
        PortfolioResultInputs(
            equity_curve=equity,
            trades=(),
            initial_capital=1000.0,
            scaled_trades=16,
            rejected_trades=2,
        )
    )
    assert pf.scaled_trades == 16
    assert pf.rejected_trades == 2
    pairs = dict(_metric_pairs(pf))
    assert pairs["scaled_trades"] == 16.0
    assert pairs["rejected_trades"] == 2.0
    r = render_result_json(type("R", (), {"pf": pf, "benchmark_curves": {}})())
    assert r["metrics"]["scaled_trades"] == 16.0
    assert r["metrics"]["rejected_trades"] == 2.0
