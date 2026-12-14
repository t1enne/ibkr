"""Plot capital utilization over time for one strategy config.

Utilization is ``positions_value / equity``, the same ratio
``src.bt.metrics.capital_utilization`` averages, so this script's overall mean
reconciles with the reported metric.

Why per-timestamp aggregation: the engine appends one ``EquityPoint`` per
SYMBOL-bar (every symbol that ticks on a bar adds a point), so the raw tuple
holds many near-identical points per bar. A rolling mean over that stream
would average over symbols, not over time. Points are therefore averaged
within each timestamp — one point per bar — which keeps the metric's terms
(mean of per-point ratios) and makes the rolling window count trading bars.

Why this script exists: ``render_plot_json`` carries neither ``cash`` nor
``positions_value``, so the JSON payload routes cannot answer "how much of the
book was deployed, and when". Only the raw ``EquityPoint`` tuple on
``results.final_state.portfolio.equity_curve`` can.

Three stacked panels share the x axis:
  1. utilization + rolling mean, with 0.95 and 1.0 reference lines,
  2. equity curve on a log scale,
  3. cash fraction ``cash / equity`` + rolling mean (mirror of panel 1).

Per-calendar-year mean utilization is annotated on panel 1.

Usage:
    uv run python scripts/analysis/capital_utilization.py \
        [--config strats/pass/vwatr_sel35_topk5.json] \
        [--out plots/capital_utilization.png]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.bt import load_strategy, run_backtest_results
from src.bt.metrics import capital_utilization

ROLL = 20


def build_frame(equity_curve: tuple[Any, ...]) -> pd.DataFrame:
    """One row per timestamp: utilization and cash fraction averaged over symbols.

    Rows with ``equity <= 0`` are dropped before any ratio is formed — the same
    guard the metric applies — so no ratio can blow up on a degenerate bar.
    """
    rows: list[dict[str, Any]] = []
    for point in equity_curve:
        equity = float(point.equity)
        if equity <= 0:
            continue
        cash = float(point.cash)
        rows.append(
            {
                "timestamp": point.timestamp,
                "equity": equity,
                "utilization": float(point.positions_value) / equity,
                "cash_frac": cash / equity,
            }
        )
    if not rows:
        raise SystemExit("no usable EquityPoint (all equity <= 0 or curve empty)")
    frame = pd.DataFrame(rows)
    out = frame.groupby("timestamp", sort=True).agg(
        equity=("equity", "mean"),
        utilization=("utilization", "mean"),
        cash_frac=("cash_frac", "mean"),
    )
    assert out.index.is_monotonic_increasing, "timestamp groupby not sorted"
    assert len(out) > 0, "empty aggregation"
    return out


def summarize(frame: pd.DataFrame) -> dict[str, float]:
    """Scalar summary of the utilization series."""
    util = frame["utilization"]
    return {
        "bars": float(len(util)),
        "mean": float(util.mean()),
        "median": float(util.median()),
        "p05": float(np.percentile(util, 5)),
        "p95": float(np.percentile(util, 95)),
        "pct_ge_095": float((util >= 0.95).mean() * 100.0),
        "pct_flat": float((util <= 1e-6).mean() * 100.0),
    }


def yearly_means(frame: pd.DataFrame) -> pd.Series:
    """Mean utilization per calendar year, chronological."""
    # pandas stubs omit ``Index.year``
    by_year = (
        frame["utilization"]
        .groupby(
            frame.index.year  # ty: ignore[missing-attribute]
        )
        .mean()
    )
    assert by_year.index.is_monotonic_increasing, "year groupby not sorted"
    return by_year


def plot(frame: pd.DataFrame, summary: dict[str, float], out: Path) -> None:
    """Render the three-panel figure and write it to ``out``."""
    util = frame["utilization"]
    cash_frac = frame["cash_frac"]
    fig, (ax_util, ax_eq, ax_cash) = plt.subplots(
        3, 1, figsize=(16, 11), sharex=True, gridspec_kw={"height_ratios": [2, 2, 2]}
    )

    ax_util.plot(frame.index, util, lw=0.6, alpha=0.5, label="utilization")
    ax_util.plot(
        frame.index,
        util.rolling(ROLL, min_periods=1).mean(),
        lw=2.0,
        label=f"{ROLL}-bar mean",
    )
    ax_util.axhline(0.95, color="red", ls="--", lw=1.0, label="0.95")
    ax_util.axhline(1.0, color="black", ls=":", lw=1.0, label="1.00 fully invested")
    ax_util.set_ylim(-0.05, 1.08)
    ax_util.set_ylabel("positions / equity")
    ax_util.set_title(
        "Capital utilization   "
        f"mean={summary['mean']:.3f}  median={summary['median']:.3f}  "
        f"p05={summary['p05']:.3f}  p95={summary['p95']:.3f}   "
        f">=0.95 {summary['pct_ge_095']:.1f}% of bars   "
        f"flat {summary['pct_flat']:.1f}%"
    )
    ax_util.legend(loc="upper left", fontsize=8, ncol=4)
    ax_util.grid(alpha=0.25)
    year_block = "\n".join(
        f"{cast('int', year)}  {value:.3f}"
        for year, value in yearly_means(frame).items()
    )
    ax_util.text(
        0.995,
        0.97,
        "mean util / year\n" + year_block,
        transform=ax_util.transAxes,
        ha="right",
        va="top",
        fontsize=7,
        family="monospace",
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "0.7"},
    )

    ax_eq.plot(frame.index, frame["equity"], lw=0.9, color="tab:green")
    ax_eq.set_yscale("log")
    ax_eq.set_ylabel("equity (log)")
    ax_eq.grid(alpha=0.25, which="both")

    ax_cash.plot(frame.index, cash_frac, lw=0.6, alpha=0.5, label="cash / equity")
    ax_cash.plot(
        frame.index,
        cash_frac.rolling(ROLL, min_periods=1).mean(),
        lw=2.0,
        label=f"{ROLL}-bar mean",
    )
    ax_cash.set_ylim(-0.05, 1.08)
    ax_cash.set_ylabel("cash / equity")
    ax_cash.set_xlabel("time")
    ax_cash.legend(loc="upper left", fontsize=8)
    ax_cash.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def report(frame: pd.DataFrame, summary: dict[str, float], metric: float) -> None:
    """Print the numeric summary and the per-year table."""
    print(f"bars={int(summary['bars'])}")
    print(f"metric_capital_utilization={metric:.4f}")
    for key in ("mean", "median", "p05", "p95"):
        print(f"{key}={summary[key]:.4f}")
    print(f"pct_util_ge_0.95={summary['pct_ge_095']:.2f}")
    print(f"pct_flat_util_le_1e-6={summary['pct_flat']:.2f}")
    print("year,mean_utilization")
    for year, value in yearly_means(frame).items():
        print(f"{cast('int', year)},{value:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="strats/pass/vwatr_sel35_topk5.json", type=Path
    )
    parser.add_argument("--out", default="plots/capital_utilization.png", type=Path)
    args = parser.parse_args()

    results = run_backtest_results(load_strategy(str(args.config)))
    equity_curve = results.final_state.portfolio.equity_curve
    frame = build_frame(equity_curve)
    summary = summarize(frame)
    # Reported scalar, recomputed from the same tuple: proves the plot's series
    # and the metric share one definition.
    metric = capital_utilization(equity_curve)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    plot(frame, summary, args.out)
    print(f"plot={args.out}")
    report(frame, summary, metric)


if __name__ == "__main__":
    main()
