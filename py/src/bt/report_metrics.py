"""Canonical per-run metric formatting for the sweep, split and optimize reports.

One source of truth — :data:`CANONICAL_METRICS` — drives both the text cells
(:func:`metric_cells`) and the JSON records (:func:`metric_dict`) so those
reports (and their ``-F json`` outputs) can never drift. ``bt run`` renders its
own metric table with the same Scaled/Rejected counts.
The canonical text set is Sharpe, Ann, MaxDD, Kurt, Skew, Win, Trades and
Scaled/Rej (kurtosis + skewness tell the tail story; Scaled/Rej pairs the
count of partially-scaled entries with the count dropped for genuine cash
exhaustion — see AGENTS.md "Fills"). JSON keeps the two separate integer keys
``scaled_trades`` and ``rejected_trades``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import NamedTuple

from src.bt.metrics import trade_count, win_rate
from src.bt.types import PortfolioResult


class MetricSpec(NamedTuple):
    """One canonical text column: JSON key(s), label, formatter, int-ness.

    ``pair`` names a second JSON key printed alongside ``key`` as
    ``first/second`` in the single text column.
    """

    key: str
    label: str
    fmt: Callable[[float], str]
    as_int: bool = False
    pair: str | None = None


# Order defines both the column order and the JSON dict key order.
CANONICAL_METRICS: tuple[MetricSpec, ...] = (
    MetricSpec("sharpe_ratio", "Sharpe", lambda v: f"{v:.2f}"),
    MetricSpec("annual_return", "Ann", lambda v: f"{v:.1%}"),
    MetricSpec("max_drawdown", "MaxDD", lambda v: f"{v:.1%}"),
    MetricSpec("kurtosis", "Kurt", lambda v: f"{v:.1f}"),
    MetricSpec("skewness", "Skew", lambda v: f"{v:.2f}"),
    MetricSpec("win_rate", "Win", lambda v: f"{v:.0%}"),
    MetricSpec("trade_count", "Trades", lambda v: str(int(v)), as_int=True),
    MetricSpec(
        "scaled_trades",
        "Scaled/Rej",
        lambda v: str(int(v)),
        as_int=True,
        pair="rejected_trades",
    ),
)


def metric_value(pf: PortfolioResult, key: str) -> float:
    """Raw numeric value for ``key`` — ``win_rate``/``trade_count`` derived."""
    if key == "win_rate":
        return win_rate(pf)
    if key == "trade_count":
        return float(trade_count(pf))
    return float(getattr(pf, key))


def _format_pair(spec: MetricSpec, first: float | None, second: float | None) -> str:
    """Render a paired spec's cell, using ``—`` only when both are missing."""
    if first is None and second is None:
        return "—"
    left = spec.fmt(first) if first is not None else "—"
    right = spec.fmt(second) if second is not None else "—"
    return f"{left}/{right}"


def metric_labels() -> tuple[str, ...]:
    """Text column labels in canonical order."""
    return tuple(spec.label for spec in CANONICAL_METRICS)


def metric_cells(pf: PortfolioResult) -> tuple[str, ...]:
    """Formatted text cells for one run, in canonical order."""
    cells: list[str] = []
    for spec in CANONICAL_METRICS:
        first = metric_value(pf, spec.key)
        if spec.pair is None:
            cells.append(spec.fmt(first))
        else:
            cells.append(_format_pair(spec, first, metric_value(pf, spec.pair)))
    return tuple(cells)


def metric_cells_from_dict(metrics: Mapping[str, float]) -> tuple[str, ...]:
    """Text cells from an already-serialized :func:`metric_dict` mapping.

    Used where only the dict survives (e.g. an optimize fold's IS metrics);
    missing keys render as ``—``. A paired column renders ``—`` only when both
    of its keys are missing.
    """
    cells: list[str] = []
    for spec in CANONICAL_METRICS:
        if spec.pair is None:
            cells.append(
                spec.fmt(float(metrics[spec.key])) if spec.key in metrics else "—"
            )
        else:
            first = float(metrics[spec.key]) if spec.key in metrics else None
            second = float(metrics[spec.pair]) if spec.pair in metrics else None
            cells.append(_format_pair(spec, first, second))
    return tuple(cells)


def metric_dict(pf: PortfolioResult) -> dict[str, float | int]:
    """JSON-ready per-run metric record, in canonical order.

    A paired column emits both of its keys from the one spec; ints stay ints
    for the count fields.
    """
    out: dict[str, float | int] = {}
    for spec in CANONICAL_METRICS:
        for key in (spec.key,) if spec.pair is None else (spec.key, spec.pair):
            value = metric_value(pf, key)
            out[key] = int(value) if spec.as_int else value
    return out


__all__ = [
    "CANONICAL_METRICS",
    "MetricSpec",
    "metric_cells",
    "metric_cells_from_dict",
    "metric_dict",
    "metric_labels",
    "metric_value",
]
