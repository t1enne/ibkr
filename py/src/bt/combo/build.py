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
from typing import cast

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
    stats,
    to_daily,
)
from src.bt.combo.types import Benchmark, Clamp, Leg, WeightVector

#: Performance columns, in the order every performance row carries them.
PERF_FIELDS: tuple[str, ...] = (
    "SR",
    "Ann",
    "Vol",
    "MaxDD",
    "Tot",
    "Kurt",
    "Skew",
    "Beta",
    "Corr",
)
#: The numeric pair each strategy block of the per-year table holds, in order.
YEAR_FIELDS: tuple[str, str] = ("SR", "Ret")
#: Header the two period tables give the single blend column they show.
PERIOD_BLEND: str = "blend"
#: JSON key for each performance column, snake_case, in ``PERF_FIELDS`` order.
PERF_JSON_KEYS: tuple[tuple[str, str], ...] = (
    ("SR", "sr"),
    ("Ann", "ann"),
    ("Vol", "vol"),
    ("MaxDD", "max_dd"),
    ("Tot", "tot"),
    ("Kurt", "kurt"),
    ("Skew", "skew"),
    ("Beta", "beta"),
    ("Corr", "corr"),
)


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
    """Every table the report renders, already computed and labelled."""

    returns: pd.DataFrame
    performance: pd.DataFrame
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
    ``SPY_2`` everywhere at once.
    """
    assert len(legs) >= 1
    assert len(weights) >= 1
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


def returns_frame(
    frame: pd.DataFrame,
    labels: Labels,
    weights: Sequence[WeightVector],
    bench: Benchmark,
) -> pd.DataFrame:
    """ONE normalised returns frame: legs, then blends, then the benchmark.

    Each blend is computed here, once, from the per-leg returns. The index is
    the legs' return dates UNION the benchmark's, so a benchmark return on the
    frame's first date survives (the legs have none there); every column is
    dropped per column later, never cross-column.
    """
    assert len(weights) == len(labels.blends) >= 1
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

    Both period tables show the legs, the FIRST blend and the benchmark; the
    blend column's full label travels in ``labels.blends[0]`` for the section
    preamble, so these tables name it with the short header ``PERIOD_BLEND``.
    """
    assert len(labels.legs) >= 1
    assert len(labels.blends) >= 1
    return (
        *((name, name) for name in labels.legs),
        (labels.blends[0], PERIOD_BLEND),
        (labels.bench, labels.bench),
    )


def year_fields(series: pd.Series) -> tuple[float, float]:
    """One year's ``(SR, return)``: the return is the SUM of the daily returns."""
    assert len(series) >= 1
    clean = series.dropna()
    assert len(clean) >= 1
    return (stats(clean)["SR"], float(clean.sum()))


def per_year_table(
    returns: pd.DataFrame,
    members: Sequence[tuple[str, str]],
    leg_index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Per calendar year: each member's SR and plain return, side by side.

    Years come from the LEGS' return dates, so a benchmark-only first row can
    never open a year the legs do not trade in.
    """
    assert len(members) >= 2
    index = returns.index
    assert isinstance(index, pd.DatetimeIndex)
    years = sorted({int(year) for year in calendar_years(leg_index)})
    assert years
    rows_and_index = [
        (
            year,
            [
                value
                for name, _ in members
                for value in year_fields(returns.loc[mask, name])
            ],
        )
        for year, mask in ((year, calendar_years(index) == year) for year in years)
    ]
    columns = pd.MultiIndex.from_tuples(
        [(display, field) for _, display in members for field in YEAR_FIELDS]
    )
    table = pd.DataFrame(
        [values for _, values in rows_and_index],
        index=pd.Index([year for year, _ in rows_and_index], name="Year"),
        columns=columns,
    )
    assert table.shape == (len(years), len(members) * len(YEAR_FIELDS))
    return table


def monthly_table(
    returns: pd.DataFrame, members: Sequence[tuple[str, str]]
) -> pd.DataFrame:
    """Month index, one column per period member: plain sums of the daily returns."""
    assert len(members) >= 2
    data_labels = [name for name, _ in members]
    sums = monthly(returns.loc[:, data_labels])
    table = sums.set_axis([display for _, display in members], axis=1)
    assert table.shape[1] == len(members)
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


def build_combo(
    frame: pd.DataFrame,
    clamp: Clamp,
    weights: Sequence[WeightVector],
    bench: Benchmark,
    labels: Labels,
    *,
    clipped: bool,
) -> ComboData:
    """Every table the report renders, from the aligned leg frame and benchmark."""
    assert len(weights) == len(labels.blends) >= 1
    assert len(frame) >= 2
    returns = returns_frame(frame, labels, weights, bench)
    members = period_members(labels)
    # The legs trade every frame bar, so their return dates are frame.index[1:].
    leg_index = frame.index[1:]
    return ComboData(
        returns=returns,
        performance=performance_table(returns, labels, bench),
        corr=corr_table(returns, labels),
        per_year=per_year_table(returns, members, leg_index),
        monthly=monthly_table(returns, members),
        inputs=inputs_meta(frame, clamp, clipped),
        labels=labels,
    )


def _weights_by_leg(labels: Labels, weights: WeightVector) -> dict[str, float]:
    """One blend's weight per resolved leg label, in leg order."""
    assert len(weights) == len(labels.legs) >= 1
    return {name: float(w) for name, w in zip(labels.legs, weights)}


def _inputs_payload(
    inputs: Inputs, labels: Labels, weights: Sequence[WeightVector]
) -> dict[str, object]:
    """Common window, clamp facts and each blend's per-leg weights."""
    assert len(weights) == len(labels.blends) >= 1
    return {
        "benchmark": labels.bench,
        "legs": [{"label": name} for name in labels.legs],
        "blends": [
            {"label": name, "weights": _weights_by_leg(labels, ws)}
            for name, ws in zip(labels.blends, weights)
        ],
        "common_window": {
            "start": inputs.first.isoformat(),
            "end": inputs.last.isoformat(),
            "bars": inputs.bars,
        },
        "clamp": {
            "start": inputs.clamp.start.isoformat(),
            "end": inputs.clamp.end.isoformat(),
            "moved": inputs.clamp.moved,
        },
        "clipped": inputs.clipped,
    }


def _row_kinds(labels: Labels) -> tuple[str, ...]:
    """Row kinds in the performance table's row order: legs, blends, benchmark."""
    assert len(labels.legs) >= 1
    assert len(labels.blends) >= 1
    return (
        *("leg" for _ in labels.legs),
        *("blend" for _ in labels.blends),
        "benchmark",
    )


def _performance_payload(
    table: pd.DataFrame, labels: Labels
) -> list[dict[str, object]]:
    """Every performance row with its full stat dict, labelled as printed."""
    assert tuple(table.columns) == PERF_FIELDS
    assert tuple(field for field, _ in PERF_JSON_KEYS) == PERF_FIELDS
    kinds = _row_kinds(labels)
    assert len(kinds) == len(table)
    return [
        {
            "label": str(label),
            "kind": kind,
            "stats": {
                key: float(value) for (_, key), value in zip(PERF_JSON_KEYS, values)
            },
        }
        for label, kind, values in zip(table.index, kinds, table.to_numpy())
    ]


def _correlation_payload(table: pd.DataFrame) -> dict[str, object]:
    """Correlation matrix as labels plus row-major values, in table order."""
    assert len(table) >= 2
    assert table.shape[0] == table.shape[1]
    names = [str(name) for name in table.columns]
    assert [str(name) for name in table.index] == names
    return {
        "labels": names,
        "matrix": [[float(value) for value in row] for row in table.to_numpy()],
    }


def _per_year_payload(
    table: pd.DataFrame, members: Sequence[tuple[str, str]]
) -> list[dict[str, object]]:
    """Per-year SR and plain return per resolved label, years in table order."""
    assert len(table.index) >= 1
    assert table.shape[1] == len(members) * len(YEAR_FIELDS)
    names = [name for name, _ in members]
    return [
        {
            "year": int(year),
            "strategies": {
                name: {
                    "sr": float(values[2 * j]),
                    "return": float(values[2 * j + 1]),
                }
                for j, name in enumerate(names)
            },
        }
        for year, values in zip(table.index, table.to_numpy())
    ]


def _monthly_payload(
    table: pd.DataFrame, members: Sequence[tuple[str, str]]
) -> list[dict[str, object]]:
    """Monthly plain-return sums per resolved label, months in table order."""
    assert len(table.index) >= 1
    names = [name for name, _ in members]
    assert table.shape[1] == len(names)
    return [
        {
            "month": str(period),
            "returns": {name: float(value) for name, value in zip(names, values)},
        }
        for period, values in zip(table.index, table.to_numpy())
    ]


def sanitize_payload(value: object) -> object:
    """Recursively replace every non-finite float with None for strict JSON.

    A flat leg has an undefined correlation (``pure.corr`` returns NaN), and JSON
    has no NaN token: leaving it would emit a bare ``NaN`` that strict parsers
    reject, so the payload edge nulls it out.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): sanitize_payload(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_payload(item) for item in value]
    return value


def combo_payload(
    data: ComboData, weights: Sequence[WeightVector]
) -> dict[str, object]:
    """ONE JSON-ready document built from the SAME tables ``build_combo`` made.

    No number is re-derived or filtered here: every value is read straight out
    of a ``ComboData`` table, in that table's own row order, with non-finite
    floats nulled at the edge by ``sanitize_payload``.
    """
    assert len(weights) == len(data.labels.blends) >= 1
    members = period_members(data.labels)
    document: dict[str, object] = {
        "inputs": _inputs_payload(data.inputs, data.labels, weights),
        "performance": _performance_payload(data.performance, data.labels),
        "correlation": _correlation_payload(data.corr),
        "per_year": _per_year_payload(data.per_year, members),
        "monthly": _monthly_payload(data.monthly, members),
    }
    sanitized = sanitize_payload(document)
    assert isinstance(sanitized, dict)
    return cast(dict[str, object], sanitized)
