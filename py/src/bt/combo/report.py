"""Table builders and section renderers for the ``bt combo`` report.

Every function returns lines (no printing); styling is applied through the
``src.bt.table`` renderer from an injected ``Styler``, so PLAIN writes no escape
byte and COLOR keeps column alignment identical. Only RETURN figures are
sign-coloured (Performance ``Ann``/``MaxDD``/``Tot``, the return tail of each
per-year ``SR / return`` cell, and every monthly return column).
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from src.bt.combo.pure import (
    YEAR_SEP,
    beta,
    blend_returns,
    calendar_years,
    corr,
    equity,
    monthly,
    pct_rows,
    perf_row,
    period_rows,
    stats,
    year_row,
)
from src.bt.combo.types import Benchmark, Clamp, Leg, WeightVector
from src.bt.table import Col, Table, render
from src.shared.style import Styler

#: Monthly-table strategy header cap; the per-year table never truncates.
MONTHLY_LABEL_CHARS = 12

_PERF_COLS: tuple[Col, ...] = (
    Col("Strategy", "<"),
    Col("SR", ">"),
    Col("Ann", ">", sign=True),
    Col("Vol", ">"),
    Col("MaxDD", ">", sign=True),
    Col("Tot", ">", sign=True),
    Col("Kurt", ">"),
    Col("Skew", ">"),
    Col("Beta", ">"),
    Col("Corr", ">"),
)


def _section(
    title: str,
    columns: Sequence[Col],
    rows: Sequence[tuple[str, ...]],
    style: Styler,
) -> list[str]:
    """Blank line, *title*, then the table rendered with *style* (post-pad)."""
    table = Table(columns=tuple(columns), rows=tuple(rows))
    return ["", title, *render(table, styler=style)]


def render_inputs(frame: pd.DataFrame, legs: Sequence[Leg], clamp: Clamp) -> list[str]:
    """Common window line, the clamp note and the clip caveat. No Inputs table.

    The clamp note — printed only when the clamp actually moved a leg — is what
    says which window was run; the common window line always carries the
    effective range after loading, which can still be narrower (warmup
    shortfall, missing bars).
    """
    common = (frame.index.min().date(), frame.index.max().date())
    lines = [f"common window: {common[0]} -> {common[1]}  ({len(frame)} bars)"]
    if clamp.moved:
        lines.append(
            f"clamped window run: {clamp.start} -> {clamp.end} (intersection of the "
            "legs' windows; every leg was re-run on it)"
        )
    if any(leg.mode == "clipped" for leg in legs):
        lines.append(
            "clipped legs keep positions opened before the window: the curve "
            "is continuous, only the report window shrank."
        )
    return lines


def render_performance(
    labels: Sequence[str],
    blend_labels: Sequence[str],
    weights: Sequence[WeightVector],
    returns: pd.DataFrame,
    bench: Benchmark,
    style: Styler,
) -> list[str]:
    """One table: every leg at 100%, then each blend, then the benchmark at 100%.

    Each row is the one ``stats`` function over that row's daily returns, plus its
    beta and correlation to the benchmark on the identical aligned sample (the
    legs' return dates intersected with the benchmark's). The closing benchmark
    row runs the benchmark's own returns through the same ``stats`` function, so
    its Ann and MaxDD need no separate columns and its beta/correlation are 1.00
    against itself.
    """
    base = returns.index[0] - pd.Timedelta(days=1)
    series: list[tuple[str, pd.Series]] = [
        (f"{name} 100%", returns[name]) for name in labels
    ]
    series += [
        (label, blend_returns(returns, ws)) for label, ws in zip(blend_labels, weights)
    ]
    rows = [
        perf_row(
            label,
            stats(one),
            beta(equity(one, base), bench.closes),
            corr(one, bench.returns),
        )
        for label, one in series
    ]
    rows.append(perf_row(f"{bench.symbol} 100%", stats(bench.returns), 1.0, 1.0))
    return _section("Performance", _PERF_COLS, rows, style)


def render_corr(
    labels: Sequence[str], matrix: pd.DataFrame, style: Styler
) -> list[str]:
    """Pairwise daily-return correlation matrix, 2dp signed, diagonal blank.

    Row and column headers are the FULL leg labels (plus the benchmark), never
    abbreviated, and the stub column is headed ``strategy``. Correlation values
    are not return figures, so no cell is sign-coloured.
    """
    assert len(labels) == matrix.shape[0] == matrix.shape[1]
    assert len(labels) >= 2
    columns = (Col("strategy", "<"), *(Col(label, ">") for label in labels))
    rows = [
        (
            label,
            *(
                "" if i == j else f"{float(matrix.iloc[i, j]):+.2f}"
                for j in range(len(labels))
            ),
        )
        for i, label in enumerate(labels)
    ]
    return _section("Daily-Return Correlation", columns, rows, style)


def _period_cols(key: str, columns: Sequence[str], *, sign: bool) -> tuple[Col, ...]:
    """Period key column, then one right-aligned column per given label."""
    assert columns
    assert all(column for column in columns)
    return (Col(key, "<"), *(Col(column, ">", sign=sign) for column in columns))


def _year_cols(labels: Sequence[str]) -> tuple[Col, ...]:
    """Year column, then ONE ``SR / Return`` column per leg and the blend.

    One column per strategy keeps the table half as wide as a doubled
    ``SR``/``Ret`` header set; the header stays the FULL label, never abbreviated.
    Only the return tail of each cell is sign-coloured (``sign_after=YEAR_SEP``).
    """
    names = (*labels, "blend")
    assert len(names) == len(labels) + 1
    return (
        Col("Year", "<"),
        *(Col(name, ">", sign=True, sign_after=YEAR_SEP) for name in names),
    )


def render_per_year(
    returns: pd.DataFrame,
    labels: Sequence[str],
    first_blend: pd.Series,
    style: Styler,
) -> list[str]:
    """ONE per-year table: SR and plain return per leg and the first blend, per year."""
    assert len(labels) >= 1
    assert len(labels) == returns.shape[1]
    index = returns.index
    assert isinstance(index, pd.DatetimeIndex)
    years = sorted({int(y) for y in calendar_years(index)})
    assert years
    rows = [year_row(year, returns, labels, first_blend) for year in years]
    return _section(
        "Per-Year SR and Return (plain sums, not compounded)",
        _year_cols(labels),
        rows,
        style,
    )


def render_monthly(
    returns: pd.DataFrame,
    labels: Sequence[str],
    first_blend: pd.Series,
    bench: Benchmark,
    style: Styler,
) -> list[str]:
    """Plain monthly returns per leg, the first blend, and the benchmark.

    Each cell is the SUM of the month's daily returns (no compounding). The
    benchmark's own aligned daily returns join as one more column, so its month
    sits beside the legs' on the same additive definition. A date the benchmark
    did not trade carries NaN here and drops out of that month's sum. Leg headers
    are truncated to ``MONTHLY_LABEL_CHARS`` characters; ``blend`` and the
    benchmark symbol keep their full labels.
    """
    table = pd.concat(
        [
            returns.set_axis(labels, axis=1),
            first_blend.rename("blend"),
            bench.returns.rename(bench.symbol),
        ],
        axis=1,
    )
    assert table.shape[1] == len(labels) + 2
    short = [name[:MONTHLY_LABEL_CHARS] for name in labels]
    assert len(short) == len(labels)
    rows = pct_rows(period_rows(monthly(table)))
    columns = _period_cols("Month", (*short, "blend", bench.symbol), sign=True)
    return _section("Monthly Return (plain sums, not compounded)", columns, rows, style)
