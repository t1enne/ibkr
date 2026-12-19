"""Section renderers for the ``bt combo`` report — dumb views over built tables.

Every renderer takes ONE pre-built table (or the inputs metadata) plus the
injected ``Styler``: no returns, weights, labels, benchmark, concatenation or
column derivation happens here. Headers come from the table's own columns; the
only work done is formatting and sign-colouring, applied post-pad through
``src.bt.table`` so PLAIN writes no escape byte and alignment cannot drift.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import pandas as pd

from src.bt.combo.build import Inputs
from src.bt.combo.pure import dedupe
from src.bt.table import Col, Table, render
from src.shared.style import Styler

#: Monthly-table header cap; the per-year table never truncates.
MONTHLY_LABEL_CHARS = 12
#: Separator inside a per-year cell (``"<SR> / <return>"``).
YEAR_SEP: Final[str] = "/"
#: One performance column's number format and whether it is sign-coloured.
_PERF_FORMATS: Final[dict[str, tuple[str, bool]]] = {
    "SR": (".2f", False),
    "Ann": (".2%", True),
    "Vol": (".2%", False),
    "MaxDD": (".2%", True),
    "Tot": (".1%", True),
    "Kurt": (".1f", False),
    "Skew": (".2f", False),
    "Beta": (".2f", False),
    "Corr": ("+.2f", False),
}


def _section(
    title: str,
    columns: Sequence[Col],
    rows: Sequence[tuple[str, ...]],
    style: Styler,
) -> list[str]:
    """Blank line, *title*, then the table rendered with *style* (post-pad)."""
    table = Table(columns=tuple(columns), rows=tuple(rows))
    return ["", title, *render(table, styler=style)]


def render_inputs(inputs: Inputs, style: Styler) -> list[str]:
    """Common window line, the clamp note and the clip caveat. No Inputs table.

    The clamp note — printed only when the clamp actually moved a leg — is what
    says which window was run; the common window line always carries the
    effective range after loading, which can still be narrower (warmup
    shortfall, missing bars). No table cell is rendered here, so *style* has
    nothing to paint; it is accepted so every viewer takes the same pair.
    """
    lines = [f"common window: {inputs.first} -> {inputs.last}  ({inputs.bars} bars)"]
    if inputs.clamp.moved:
        lines.append(
            f"clamped window run: {inputs.clamp.start} -> {inputs.clamp.end} "
            "(intersection of the legs' windows; every leg was re-run on it)"
        )
    if inputs.clipped:
        lines.append(
            "clipped legs keep positions opened before the window: the curve "
            "is continuous, only the report window shrank."
        )
    return lines


def render_performance(table: pd.DataFrame, style: Styler) -> list[str]:
    """One table: every strategy at 100%, each blend, then the benchmark.

    One row per series: the numbers are SR / Ann / Vol / MaxDD / Tot / Kurt /
    Skew / Beta / Corr; only the return columns are sign-coloured. Formats and
    sign rules are the only thing this view owns.
    """
    assert len(table.index) >= 1
    assert all(name in _PERF_FORMATS for name in table.columns)
    columns = (
        Col("Strategy", "<"),
        *(Col(name, ">", sign=_PERF_FORMATS[name][1]) for name in table.columns),
    )
    rows = [
        (
            str(label),
            *(
                format(float(value), _PERF_FORMATS[name][0])
                for name, value in zip(table.columns, values)
            ),
        )
        for label, values in zip(table.index, table.to_numpy())
    ]
    return _section("Performance", columns, rows, style)


def render_corr(table: pd.DataFrame, style: Styler) -> list[str]:
    """Pairwise daily-return correlation matrix, 2dp signed, diagonal blank.

    Row and column headers are the table's own FULL labels, never abbreviated,
    and the stub column is headed ``strategy``. Correlation values are not
    return figures, so no cell is sign-coloured.
    """
    names = [str(name) for name in table.columns]
    assert len(names) >= 2
    assert len(names) == table.shape[0] == table.shape[1]
    assert [str(name) for name in table.index] == names
    columns = (Col("strategy", "<"), *(Col(name, ">") for name in names))
    rows = [
        (
            name,
            *(
                "" if i == j else format(float(value), "+.2f")
                for j, value in enumerate(values)
            ),
        )
        for i, (name, values) in enumerate(zip(names, table.to_numpy()))
    ]
    return _section("Daily-Return Correlation", columns, rows, style)


def render_per_year(table: pd.DataFrame, style: Styler) -> list[str]:
    """ONE per-year table: one ``SR / Return`` cell per strategy block, per year.

    One column per strategy keeps the table half as wide as a doubled
    ``SR``/``Ret`` header set; the header stays the FULL label, never
    abbreviated. Only the return tail of each cell is sign-coloured.
    """
    width = table.shape[1]
    assert width >= 2
    assert width % 2 == 0
    assert len(table.index) >= 1
    labels = [str(table.columns[2 * j][0]) for j in range(width // 2)]
    columns = (
        Col("Year", "<"),
        *(Col(name, ">", sign=True, sign_after=YEAR_SEP) for name in labels),
    )
    rows = [
        (
            str(year),
            *(
                f"{float(values[2 * j]):.2f}{YEAR_SEP}{float(values[2 * j + 1]):+7.2%}"
                for j in range(width // 2)
            ),
        )
        for year, values in zip(table.index, table.to_numpy())
    ]
    return _section("Per-Year SR and Return", columns, rows, style)


def render_monthly(table: pd.DataFrame, style: Styler) -> list[str]:
    """Plain monthly returns, one column per strategy, header capped for width.

    Each cell is the month's already-summed plain return (no compounding here).
    Header truncation to ``MONTHLY_LABEL_CHARS`` is PRESENTATION and lives only
    in this view: the data labels are untouched, and a truncation that makes two
    headers equal suffixes the later one rather than printing a duplicate.
    """
    assert len(table.index) >= 1
    names = dedupe([str(name)[:MONTHLY_LABEL_CHARS] for name in table.columns])
    assert len(names) == table.shape[1]
    columns = (Col("Month", "<"), *(Col(name, ">", sign=True) for name in names))
    rows = [
        (str(period), *(format(float(value), "+.2%") for value in values))
        for period, values in zip(table.index, table.to_numpy())
    ]
    return _section("Monthly Return", columns, rows, style)
