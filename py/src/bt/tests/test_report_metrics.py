"""The fill counts an engine run reports must reach the canonical run JSON."""

import pandas as pd

from src.bt.metrics import calculate_portfolio_result
from src.bt.output import _metric_pairs, render_result_json
from src.bt.report_metrics import (
    metric_cells,
    metric_cells_from_dict,
    metric_dict,
    metric_labels,
)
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


def test_canonical_scaled_rejected_pair_column() -> None:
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
    labels = metric_labels()
    assert labels[-1] == "Scaled/Rej"
    assert "Scaled" not in labels and "Rejected" not in labels
    assert metric_cells(pf)[-1] == "16/2"
    metrics = metric_dict(pf)
    assert metrics["scaled_trades"] == 16
    assert metrics["rejected_trades"] == 2
    assert metric_cells_from_dict(metrics)[-1] == "16/2"
    missing = {
        k: v
        for k, v in metrics.items()
        if k not in {"scaled_trades", "rejected_trades"}
    }
    assert metric_cells_from_dict(missing)[-1] == "—"
