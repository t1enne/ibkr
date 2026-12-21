"""Section renderers for the ``bt combo`` report — dumb views over built tables.

Every renderer takes ONE pre-built table (or the inputs metadata) plus the
injected ``Styler``: no returns, weights, labels, benchmark, concatenation or
column derivation happens here. Headers come from the table's own columns; the
only work done is shortening strategy names via ``short_label``, deduping the
result, formatting and sign-colouring, applied post-pad through ``src.bt.table``
so PLAIN writes no escape byte and alignment cannot drift.
"""

from __future__ import annotations

from typing import Final

import pandas as pd

from src.bt.combo.build import Inputs
from src.bt.combo.pure import dedupe, short_label
from src.bt.combo.types import MONTH_SPECS, PERF_SPECS, YEAR_SPECS, PerfSpec
from src.bt.table import Col, Table, render
from src.shared.style import Styler

#: Weight suffix the performance table appends to legs and the benchmark.
_WEIGHT_SUFFIX: Final[str] = " 100%"
#: Separator inside a per-year cell (``"<SR>/<return>"``).
YEAR_SEP: Final[str] = "/"
#: Separator inside a monthly cell (``"<ret>/<dd>"``); same glyph as per-year.
MONTH_SEP: Final[str] = YEAR_SEP
#: Perf column spec by printed header, so the table's columns drive the view.
_PERF_BY_LABEL: Final[dict[str, PerfSpec]] = {spec.label: spec for spec in PERF_SPECS}


def _section(title: str, table: Table, style: Styler) -> list[str]:
    """Blank line, *title*, then the table rendered with *style* (post-pad)."""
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


def _weight_parts(label: str) -> tuple[str, str]:
    """Split a performance row label into ``(name, weight suffix)``.

    Legs and the benchmark read ``"<name> 100%"``; blends carry no weight.
    Only the name is shortened, so the ``" 100%"`` tail stays glued on.
    """
    assert label
    if label.endswith(_WEIGHT_SUFFIX):
        return label[: -len(_WEIGHT_SUFFIX)], _WEIGHT_SUFFIX
    return label, ""


def render_performance(table: pd.DataFrame, style: Styler) -> list[str]:
    """One table: every strategy at 100%, each blend, then the benchmark.

    One row per series: the numbers are SR / Ann / Vol / MaxDD / Tot / Kurt /
    Skew / Beta / Corr; only the return columns are sign-coloured. Strategy
    names are shortened by ``short_label`` (the `` 100%`` suffix survives) and
    deduped, so two names collapsing to one stub stay distinguishable.
    """
    assert len(table.index) >= 1
    assert all(name in _PERF_BY_LABEL for name in table.columns)
    columns = (
        Col("Strategy", "<"),
        *(Col(name, ">", sign=_PERF_BY_LABEL[name].sign) for name in table.columns),
    )
    parts = [_weight_parts(str(label)) for label in table.index]
    names = dedupe([short_label(name) for name, _ in parts])
    rows = [
        (
            f"{name}{suffix}",
            *(
                format(float(value), _PERF_BY_LABEL[field].fmt)
                for field, value in zip(table.columns, values)
            ),
        )
        for (name, suffix), values in zip(
            zip(names, (suffix for _, suffix in parts)), table.to_numpy()
        )
    ]
    return _section(
        "Performance", Table(columns=tuple(columns), rows=tuple(rows)), style
    )


def render_corr(table: pd.DataFrame, style: Styler) -> list[str]:
    """Pairwise daily-return correlation matrix, 2dp signed, diagonal blank.

    Row and column headers are the same shortened, deduped stubs (``short_label``
    on each label, so a truncated pair never collides); the stub column is headed
    ``strategy``. Correlation values are not return figures, so nothing is
    sign-coloured.
    """
    raw = [str(name) for name in table.columns]
    assert len(raw) >= 2
    assert len(raw) == table.shape[0] == table.shape[1]
    assert [str(name) for name in table.index] == raw
    names = dedupe([short_label(name) for name in raw])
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
    return _section(
        "Daily-Return Correlation",
        Table(columns=tuple(columns), rows=tuple(rows)),
        style,
    )


def render_per_year(table: pd.DataFrame, style: Styler) -> list[str]:
    """ONE per-year table: one ``SR / Return`` cell per strategy block, per year.

    One column per strategy keeps the table half as wide as a doubled
    ``SR``/``Ret`` header set; headers are the ``short_label`` stubs, deduped.
    Only the return tail of each cell is sign-coloured. Both the block names and
    each cell are read off the table's own ``(display, field)`` columns, with the
    field order and formats from ``YEAR_SPECS``.
    """
    assert len(table.index) >= 1
    names = [str(name) for name in table.columns.get_level_values(0).unique()]
    assert len(names) >= 1
    columns = (
        Col("Year", "<"),
        *(
            Col(stub, ">", sign=True, sign_after=YEAR_SEP)
            for stub in dedupe([short_label(name) for name in names])
        ),
    )
    rows = [
        (
            str(year),
            *(
                YEAR_SEP.join(
                    format(float(row[(name, spec.label)]), spec.fmt)
                    for spec in YEAR_SPECS
                )
                for name in names
            ),
        )
        for year, row in table.iterrows()
    ]
    return _section(
        "Per-Year SR and Return", Table(columns=tuple(columns), rows=tuple(rows)), style
    )


def render_monthly(table: pd.DataFrame, style: Styler) -> list[str]:
    """ONE monthly table: one ``Ret/DD`` cell per member, per month.

    Columns come off the table's ``(display, field)`` MultiIndex level 0 in
    member order; headers are the shortened, deduped member stubs. Each cell
    joins the member's month return then within-month drawdown with
    ``MONTH_SEP``, each formatted by its ``MONTH_SPECS`` spec. Sign colour
    narrows to the head before the separator through ``Col.sign_before``, so
    the return is coloured and the drawdown tail (always <= 0) stays raw.
    """
    assert len(table.index) >= 1
    assert isinstance(table.columns, pd.MultiIndex)
    names = [str(name) for name in table.columns.get_level_values(0).unique()]
    assert len(names) >= 1
    columns = (
        Col("Month", "<"),
        *(
            Col(stub, ">", sign=True, sign_before=MONTH_SEP)
            for stub in dedupe([short_label(name) for name in names])
        ),
    )
    rows = [
        (
            str(period),
            *(
                MONTH_SEP.join(
                    format(float(row[(name, spec.label)]), spec.fmt)
                    for spec in MONTH_SPECS
                )
                for name in names
            ),
        )
        for period, row in table.iterrows()
    ]
    return _section(
        "Monthly Return and Drawdown",
        Table(columns=tuple(columns), rows=tuple(rows)),
        style,
    )
