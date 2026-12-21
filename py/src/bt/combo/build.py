"""Pure DATA-BUILD layer for ``bt combo``: frames, numeric tables, inputs metadata.

No I/O, no printing and no number formatting — every table holds floats plus its
display labels, so ``src.bt.combo.report`` can paint it without knowing what a
blend or a benchmark is. ``resolve_labels`` makes the ONE ``dedupe`` call over
the whole label universe (legs, then blends, then the benchmark symbol); its
resolved names are the only labels downstream, and every reference below goes
through them or a column slice, never a literal symbol.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import pandas as pd

from src.bt.combo.pure import (
    beta,
    blend_returns,
    calendar_years,
    clip,
    corr,
    dedupe,
    equity,
    monthly,
    monthly_drawdowns,
    sharpe,
    stats,
    to_daily,
)
from src.bt.combo.types import (
    MONTH_SPECS,
    PERF_SPECS,
    YEAR_SPECS,
    Benchmark,
    BlendPayload,
    Clamp,
    ClampPayload,
    ComboPayload,
    CorrelationPayload,
    InputsPayload,
    Leg,
    LegPayload,
    MonthlyRow,
    PerformanceRow,
    PerYearRow,
    RowKind,
    WeightVector,
    WindowPayload,
)

#: Performance column headers, derived from the one spec tuple (``PERF_SPECS``).
PERF_FIELDS: tuple[str, ...] = tuple(spec.label for spec in PERF_SPECS)
#: Header the two period tables give the single blend column they show.
PERIOD_BLEND: str = "blend"


@dataclass(frozen=True)
class Labels:
    """The resolved label set: legs, then blends, then the benchmark."""

    legs: tuple[str, ...]
    blends: tuple[str, ...]
    bench: str


@dataclass(frozen=True)
class Inputs:
    """What ``render_inputs`` prints: the common window and the clip facts."""

    first: date
    last: date
    bars: int
    clamp: Clamp
    clipped: bool


@dataclass(frozen=True)
class ComboData:
    """Every table the report renders, already computed and labelled.

    ``row_kinds`` is each ``performance`` row's kind, in that table's own row
    order: the payload layer reads it instead of re-deriving the order from the
    labels.
    """

    returns: pd.DataFrame
    performance: pd.DataFrame
    row_kinds: tuple[RowKind, ...]
    corr: pd.DataFrame
    per_year: pd.DataFrame
    monthly: pd.DataFrame
    inputs: Inputs
    labels: Labels


def blend_label(weights: WeightVector) -> str:
    """Blend column name: ``blend 50%/50%`` — each weight in whole percent."""
    assert len(weights) >= 1
    return f"blend {'/'.join(f'{w:.0%}' for w in weights)}"


def resolve_labels(
    legs: Sequence[Leg], weights: Sequence[WeightVector], bench_symbol: str
) -> Labels:
    """The ONE ``dedupe`` call over legs, blends and the benchmark symbol.

    A single universe is what stops the same string being resolved differently
    by different tables: a leg already called ``SPY`` pushes the benchmark to
    ``SPY_2`` everywhere at once. ``weights`` is empty for a single leg, which
    leaves ``labels.blends`` empty and every blend-shaped member absent.
    """
    assert len(legs) >= 1
    assert bench_symbol
    raw = [
        *(leg.label for leg in legs),
        *(blend_label(ws) for ws in weights),
        bench_symbol,
    ]
    names = dedupe(raw)
    n_legs = len(legs)
    n_blends = len(weights)
    assert len(names) == n_legs + n_blends + 1
    return Labels(
        legs=tuple(names[:n_legs]),
        blends=tuple(names[n_legs : n_legs + n_blends]),
        bench=names[-1],
    )


def leg_frame(
    legs: Sequence[Leg], leg_labels: Sequence[str], clamp: Clamp
) -> pd.DataFrame:
    """Common daily frame: each leg's last value per day, intersected and clipped.

    The clamp is already baked into every config leg's run; this second
    intersection is the safety net for data that really begins later.
    """
    assert len(legs) == len(leg_labels) >= 1
    daily = {name: to_daily(leg.curve) for name, leg in zip(leg_labels, legs)}
    frame = clip(
        pd.concat(daily, axis=1, sort=True).dropna(),
        clamp.start.isoformat(),
        clamp.end.isoformat(),
    )
    if len(frame) < 2:
        raise SystemExit(
            f"clamped window {clamp.start} -> {clamp.end} leaves {len(frame)} common "
            "bars; need at least two to compute returns"
        )
    return frame


@dataclass(frozen=True)
class BuildInputs:
    """The aligned leg frame plus everything built from it, in one payload.

    ``frame``/``labels``/``weights``/``bench`` drive the returns frame and every
    table; ``clamp`` and ``clipped`` only travel to the inputs metadata. Both
    ``returns_frame`` and ``build_combo`` read this payload so the group crosses
    the call boundary once.
    """

    frame: pd.DataFrame
    clamp: Clamp
    labels: Labels
    weights: tuple[WeightVector, ...]
    bench: Benchmark
    clipped: bool = False


def returns_frame(inputs: BuildInputs) -> pd.DataFrame:
    """ONE normalised returns frame: legs, then blends, then the benchmark.

    Each blend is computed here, once, from the per-leg returns. The index is
    the legs' return dates UNION the benchmark's, so a benchmark return on the
    frame's first date survives (the legs have none there); every column is
    dropped per column later, never cross-column.
    """
    frame, labels, weights, bench = (
        inputs.frame,
        inputs.labels,
        inputs.weights,
        inputs.bench,
    )
    assert len(weights) == len(labels.blends)
    assert not frame.empty
    legs_returns = frame.pct_change().dropna()
    assert tuple(legs_returns.columns) == labels.legs
    blends = pd.DataFrame(
        {
            name: blend_returns(legs_returns, weights_of)
            for name, weights_of in zip(labels.blends, weights)
        },
        index=legs_returns.index,
    )
    index = legs_returns.index.union(bench.returns.index)
    out = pd.concat(
        [
            legs_returns.reindex(index),
            blends.reindex(index),
            bench.returns.reindex(index).rename(labels.bench),
        ],
        axis=1,
    )
    assert tuple(out.columns) == (*labels.legs, *labels.blends, labels.bench)
    return out


def row_stats(series: pd.Series, bench: Benchmark) -> dict[str, float]:
    """One performance row: ``stats`` plus beta and correlation to the benchmark.

    NaN days drop out of THIS column only, so the benchmark's non-trading dates
    (or the frame's first row) never poison a leg's numbers.
    """
    assert len(series) >= 2
    clean = series.dropna()
    assert len(clean) >= 2
    base = clean.index[0] - pd.Timedelta(days=1)
    return {
        **stats(clean),
        "Beta": beta(equity(clean, base), bench.closes),
        "Corr": corr(clean, bench.returns),
    }


def performance_table(
    returns: pd.DataFrame, labels: Labels, bench: Benchmark
) -> pd.DataFrame:
    """Numeric performance table: each leg at 100%, each blend, the benchmark.

    The benchmark's own row runs its returns through the same ``stats``, so its
    beta and correlation against itself are 1.0 by definition.
    """
    rows: list[tuple[str, dict[str, float]]] = [
        (f"{name} 100%", row_stats(returns[name], bench)) for name in labels.legs
    ]
    rows += [(name, row_stats(returns[name], bench)) for name in labels.blends]
    bench_row = {**stats(returns[labels.bench].dropna()), "Beta": 1.0, "Corr": 1.0}
    rows.append((f"{labels.bench} 100%", bench_row))
    table = pd.DataFrame(
        [row for _, row in rows],
        index=pd.Index([name for name, _ in rows]),
        columns=list(PERF_FIELDS),
    )
    assert tuple(table.columns) == PERF_FIELDS
    assert len(table) == len(labels.legs) + len(labels.blends) + 1
    return table


def corr_table(returns: pd.DataFrame, labels: Labels) -> pd.DataFrame:
    """Pairwise daily-return correlation of the legs and the benchmark — no blends."""
    members = (*labels.legs, labels.bench)
    assert len(members) >= 2
    table = returns.loc[:, list(members)].corr()
    assert tuple(table.index) == members == tuple(table.columns)
    return table


def period_members(labels: Labels) -> tuple[tuple[str, str], ...]:
    """``(returns column, display header)`` for the per-year and monthly tables.

    Both period tables show the legs, the FIRST blend (when the build made one)
    and the benchmark; the blend column's full label travels in
    ``labels.blends[0]`` for the section preamble, so these tables name it with
    the short header ``PERIOD_BLEND``. Membership comes from the built labels,
    never from a leg count, so a single-leg tables simply has no blend column.
    """
    assert len(labels.legs) >= 1
    return (
        *((name, name) for name in labels.legs),
        *((name, PERIOD_BLEND) for name in labels.blends[:1]),
        (labels.bench, labels.bench),
    )


def year_fields(series: pd.Series) -> tuple[float, float]:
    """One year's ``(SR, return)``: the return is the SUM of the daily returns."""
    assert len(series) >= 1
    clean = series.dropna()
    assert len(clean) >= 1
    return (sharpe(clean), float(clean.sum()))


def per_year_table(
    returns: pd.DataFrame,
    members: Sequence[tuple[str, str]],
    leg_index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Per calendar year: each member's SR and plain return, side by side.

    Years come from the LEGS' return dates, so a benchmark-only first row can
    never open a year the legs do not trade in. The year label per row is
    computed ONCE and every year is sliced from it, so the table costs one mask
    per year rather than one calendar-year pass per year per member.
    """
    assert len(members) >= 2
    index = returns.index
    assert isinstance(index, pd.DatetimeIndex)
    row_years = calendar_years(index)
    years = sorted(set(calendar_years(leg_index).tolist()))
    assert years
    by_year = {year: returns.loc[row_years == year] for year in years}
    columns = pd.MultiIndex.from_tuples(
        [(display, spec.label) for _, display in members for spec in YEAR_SPECS]
    )
    table = pd.DataFrame(
        [
            [value for name, _ in members for value in year_fields(by_year[year][name])]
            for year in years
        ],
        index=pd.Index(years, name="Year"),
        columns=columns,
    )
    assert table.shape == (len(years), len(members) * len(YEAR_SPECS))
    return table


def monthly_table(
    returns: pd.DataFrame, members: Sequence[tuple[str, str]]
) -> pd.DataFrame:
    """Month index, per member: its plain return sum and within-month drawdown.

    Both fields sit in ONE ``(display, spec.label)`` MultiIndex table, in member
    order then ``MONTH_SPECS`` order, so the renderer and the payload read the
    same cells: returns are the plain daily-return sum, drawdowns the
    within-month peak-to-trough minimum (always <= 0).
    """
    assert len(members) >= 2
    data_labels = [name for name, _ in members]
    subset = returns.loc[:, data_labels]
    fields = {"return": monthly(subset), "dd": monthly_drawdowns(subset)}
    assert tuple(fields) == tuple(spec.key for spec in MONTH_SPECS)
    assert fields["return"].index.equals(fields["dd"].index)
    columns = pd.MultiIndex.from_tuples(
        [(display, spec.label) for _, display in members for spec in MONTH_SPECS]
    )
    table = pd.DataFrame(
        {
            (display, spec.label): fields[spec.key][name]
            for name, display in members
            for spec in MONTH_SPECS
        }
    ).set_axis(columns, axis=1)
    assert list(table.columns) == list(columns)
    assert table.shape == (
        len(fields["return"].index),
        len(members) * len(MONTH_SPECS),
    )
    return table


def inputs_meta(frame: pd.DataFrame, clamp: Clamp, clipped: bool) -> Inputs:
    """The common window and clip facts ``render_inputs`` prints."""
    assert len(frame) >= 2
    return Inputs(
        first=frame.index.min().date(),
        last=frame.index.max().date(),
        bars=len(frame),
        clamp=clamp,
        clipped=clipped,
    )


def build_combo(inputs: BuildInputs) -> ComboData:
    """Every table the report renders, from the aligned leg frame and benchmark."""
    assert len(inputs.weights) == len(inputs.labels.blends)
    assert len(inputs.frame) >= 2
    returns = returns_frame(inputs)
    members = period_members(inputs.labels)
    # The legs trade every frame bar, so their return dates are frame.index[1:].
    leg_index = inputs.frame.index[1:]
    performance = performance_table(returns, inputs.labels, inputs.bench)
    kinds = row_kinds(inputs.labels)
    assert len(kinds) == len(performance)
    return ComboData(
        returns=returns,
        performance=performance,
        row_kinds=kinds,
        corr=corr_table(returns, inputs.labels),
        per_year=per_year_table(returns, members, leg_index),
        monthly=monthly_table(returns, members),
        inputs=inputs_meta(inputs.frame, inputs.clamp, inputs.clipped),
        labels=inputs.labels,
    )


def _weights_by_leg(labels: Labels, weights: WeightVector) -> dict[str, float | None]:
    """One blend's weight per resolved leg label, in leg order."""
    assert len(weights) == len(labels.legs) >= 1
    return {name: _num(float(w)) for name, w in zip(labels.legs, weights)}


def _num(value: float) -> float | None:
    """Strict-JSON float: a non-finite cell (a flat leg's NaN corr) becomes null.

    JSON has no NaN token, so a non-finite value left in the document would emit
    a bare ``NaN`` that strict parsers reject.
    """
    return value if math.isfinite(value) else None


def _inputs_payload(
    inputs: Inputs, labels: Labels, weights: Sequence[WeightVector]
) -> InputsPayload:
    """Common window, clamp facts and each blend's per-leg weights.

    A run with no blend emits no ``blends`` key at all, so the document never
    carries an empty blend stub.
    """
    assert len(weights) == len(labels.blends)
    window: WindowPayload = {
        "start": inputs.first.isoformat(),
        "end": inputs.last.isoformat(),
        "bars": inputs.bars,
    }
    clamp: ClampPayload = {
        "start": inputs.clamp.start.isoformat(),
        "end": inputs.clamp.end.isoformat(),
        "moved": inputs.clamp.moved,
    }
    legs: list[LegPayload] = [{"label": name} for name in labels.legs]
    blends: list[BlendPayload] = [
        BlendPayload(label=name, weights=_weights_by_leg(labels, ws))
        for name, ws in zip(labels.blends, weights)
    ]
    # Key order is the emitted JSON contract: ``blends`` sits between the legs
    # and the window facts, and is omitted outright when there is no blend.
    blend_block: dict[str, list[BlendPayload]] = {"blends": blends} if blends else {}
    return InputsPayload(
        benchmark=labels.bench,
        legs=legs,
        **blend_block,
        common_window=window,
        clamp=clamp,
        clipped=inputs.clipped,
    )


def row_kinds(labels: Labels) -> tuple[RowKind, ...]:
    """Row kinds in the performance table's row order: legs, blends, benchmark."""
    assert len(labels.legs) >= 1
    return (
        *("leg" for _ in labels.legs),
        *("blend" for _ in labels.blends),
        "benchmark",
    )


def _performance_payload(
    table: pd.DataFrame, kinds: Sequence[RowKind]
) -> list[PerformanceRow]:
    """Every performance row with its full stat dict, labelled as printed.

    ``kinds`` comes from the builder, so the payload reads the row order instead
    of re-deriving it from the labels.
    """
    assert tuple(table.columns) == PERF_FIELDS
    assert len(kinds) == len(table)
    return [
        PerformanceRow(
            label=str(label),
            kind=kind,
            stats={
                spec.key: _num(float(value)) for spec, value in zip(PERF_SPECS, values)
            },
        )
        for label, kind, values in zip(table.index, kinds, table.to_numpy())
    ]


def _correlation_payload(table: pd.DataFrame) -> CorrelationPayload:
    """Correlation matrix as labels plus row-major values, in table order."""
    assert len(table) >= 2
    assert table.shape[0] == table.shape[1]
    names = [str(name) for name in table.columns]
    assert [str(name) for name in table.index] == names
    return CorrelationPayload(
        labels=names,
        matrix=[[_num(float(value)) for value in row] for row in table.to_numpy()],
    )


def _per_year_payload(
    table: pd.DataFrame, members: Sequence[tuple[str, str]]
) -> list[PerYearRow]:
    """Per-year SR and plain return per resolved label, years in table order.

    Each cell is read off the built table's own ``(display, field)`` columns and
    the fields come from ``YEAR_SPECS``, so no index arithmetic or literal key can
    drift from what ``per_year_table`` built.
    """
    assert len(table.index) >= 1
    assert table.shape[1] == len(members) * len(YEAR_SPECS)
    return [
        PerYearRow(
            year=int(str(year)),
            strategies={
                name: {
                    spec.key: _num(float(row[(display, spec.label)]))
                    for spec in YEAR_SPECS
                }
                for name, display in members
            },
        )
        for year, row in table.iterrows()
    ]


def _monthly_payload(
    table: pd.DataFrame, members: Sequence[tuple[str, str]]
) -> list[MonthlyRow]:
    """Monthly plain returns and within-month drawdowns per resolved label.

    Each cell is read off the built table's own ``(display, field)`` columns
    using the ``MONTH_SPECS`` labels, so no key or order can drift.
    """
    assert len(table.index) >= 1
    assert table.shape[1] == len(members) * len(MONTH_SPECS)
    ret_spec = next(spec for spec in MONTH_SPECS if spec.key == "return")
    dd_spec = next(spec for spec in MONTH_SPECS if spec.key == "dd")
    return [
        MonthlyRow(
            month=str(period),
            returns={
                name: _num(float(row[(display, ret_spec.label)]))
                for name, display in members
            },
            drawdowns={
                name: _num(float(row[(display, dd_spec.label)]))
                for name, display in members
            },
        )
        for period, row in table.iterrows()
    ]


def combo_payload(data: ComboData, weights: Sequence[WeightVector]) -> ComboPayload:
    """ONE JSON-ready document built from the SAME tables ``build_combo`` made.

    No number is re-derived or filtered here: every value is read straight out
    of a ``ComboData`` table, in that table's own row order, with non-finite
    floats nulled at the edge.
    """
    assert len(weights) == len(data.labels.blends)
    members = period_members(data.labels)
    return ComboPayload(
        inputs=_inputs_payload(data.inputs, data.labels, weights),
        performance=_performance_payload(data.performance, data.row_kinds),
        correlation=_correlation_payload(data.corr),
        per_year=_per_year_payload(data.per_year, members),
        monthly=_monthly_payload(data.monthly, members),
    )
