"""JSON payload tests for ``src.bt.combo.build.combo_payload``.

Goal: prove every number in the JSON document is the SAME table number the text
report renders (no re-derivation or filtering) and pin the payload key shape and
ordering.
Methodology: fixed synthetic legs, benchmark and weights served straight into
``build_combo`` and ``combo_payload``; the text report is re-rendered from the
same built tables with PLAIN style. No I/O, no DB, no subprocess.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import pandas as pd

from src.bt.combo.build import (
    BuildInputs,
    ComboData,
    build_combo,
    combo_payload,
    leg_frame,
    period_members,
    resolve_labels,
)
from src.bt.combo.report import (
    MONTH_SEP,
    YEAR_SEP,
    render_corr,
    render_inputs,
    render_monthly,
    render_per_year,
    render_performance,
)
from src.bt.combo.types import (
    MONTH_SPECS,
    PERF_SPECS,
    YEAR_SPECS,
    Benchmark,
    Clamp,
    ComboPayload,
    Leg,
    WeightVector,
)
from src.shared.style import PLAIN

type LegFn = Callable[[str, list[float]], Leg]
type BenchFn = Callable[[str, pd.DataFrame], Benchmark]


@dataclass(frozen=True)
class _Fixture:
    data: ComboData
    weights: tuple[WeightVector, ...]


def _num(value: object) -> float:
    """JSON null maps back to NaN when comparing against a built table cell."""
    if value is None:
        return math.nan
    assert isinstance(value, (int, float))
    return float(value)


def _same(actual: Sequence[object], expected: Sequence[float]) -> bool:
    """Null/NaN-aware exact equality: JSON null corresponds to a table NaN."""
    if len(actual) != len(expected):
        return False
    return all(
        x == y or (math.isnan(x) and math.isnan(y))
        for x, y in zip((_num(a) for a in actual), expected, strict=True)
    )


def _fixture(make_leg: LegFn, make_bench: BenchFn, clamp: Clamp) -> _Fixture:
    legs = [
        make_leg("A", [100.0, 110.0, 121.0, 121.0, 133.1]),
        make_leg("B", [100.0, 100.0, 100.0, 110.0, 110.0]),
    ]
    weights: tuple[WeightVector, ...] = ((0.6, 0.4),)
    labels = resolve_labels(legs, weights, "SPY")
    frame = leg_frame(legs, labels.legs, clamp)
    data = build_combo(
        BuildInputs(
            frame=frame,
            clamp=clamp,
            labels=labels,
            weights=weights,
            bench=make_bench("SPY", frame),
        )
    )
    return _Fixture(data=data, weights=weights)


def _strict_loads(text: str) -> object:
    """Parse JSON rejecting bare NaN/Infinity tokens the way strict parsers do."""

    def reject(token: str) -> object:
        raise AssertionError(f"non-finite JSON constant serialised: {token}")

    return json.loads(text, parse_constant=reject)


def _assert_performance_rows(payload: ComboPayload, data: ComboData) -> None:
    """Every ``performance`` row is its built row: label, kind and float values."""
    perf = payload["performance"]
    assert len(perf) == len(data.performance)
    rows = zip(perf, data.row_kinds, data.performance.iterrows())
    for row, kind, (label, values) in rows:
        assert row["label"] == str(label)
        assert row["kind"] == kind
        assert list(row["stats"]) == [spec.key for spec in PERF_SPECS]
        assert _same(list(row["stats"].values()), [float(v) for v in values.to_numpy()])


def _assert_period_rows(
    payload: ComboPayload, data: ComboData, members: list[tuple[str, str]]
) -> None:
    """``per_year`` and ``monthly`` hold each member's built cell, in table order."""
    names = [name for name, _ in members]
    for row, (year, year_row) in zip(payload["per_year"], data.per_year.iterrows()):
        assert row["year"] == int(str(year))
        assert list(row["strategies"]) == names
        for name, display in members:
            cell = row["strategies"][name]
            assert _same(
                [cell["sr"], cell["return"]],
                [float(year_row[(display, spec.label)]) for spec in YEAR_SPECS],
            )
    for row, (period, table_row) in zip(payload["monthly"], data.monthly.iterrows()):
        assert row["month"] == str(period)
        assert list(row["returns"]) == names
        assert list(row["drawdowns"]) == names
        for spec in MONTH_SPECS:
            assert _same(
                list(row["returns" if spec.key == "return" else "drawdowns"].values()),
                [float(table_row[(display, spec.label)]) for _, display in members],
            )


def test_json_payload_numbers_match_the_built_tables(
    make_leg: LegFn, make_bench: BenchFn, clamp: Clamp
) -> None:
    """Regression: every JSON number is the exact float from one built table."""
    fixture = _fixture(make_leg, make_bench, clamp)
    payload = combo_payload(fixture.data, fixture.weights)
    assert list(payload) == [
        "inputs",
        "performance",
        "correlation",
        "per_year",
        "monthly",
    ]
    _assert_performance_rows(payload, fixture.data)
    corr = payload["correlation"]
    assert corr["labels"] == [str(name) for name in fixture.data.corr.columns]
    for json_row, table_row in zip(corr["matrix"], fixture.data.corr.to_numpy()):
        assert _same(list(json_row), [float(v) for v in table_row])
    _assert_period_rows(
        payload, fixture.data, list(period_members(fixture.data.labels))
    )


def test_flat_leg_json_serialises_non_finite_cells_as_null(
    make_leg: LegFn, make_bench: BenchFn, clamp: Clamp
) -> None:
    """Regression: a flat leg's NaN cells become JSON null and the output is strict."""
    legs = [
        make_leg("FLAT", [100.0, 100.0, 100.0, 100.0, 100.0]),
        make_leg("B", [100.0, 100.0, 100.0, 110.0, 110.0]),
    ]
    weights: tuple[WeightVector, ...] = ((0.5, 0.5),)
    labels = resolve_labels(legs, weights, "SPY")
    frame = leg_frame(legs, labels.legs, clamp)
    data = build_combo(
        BuildInputs(
            frame=frame,
            clamp=clamp,
            labels=labels,
            weights=weights,
            bench=make_bench("SPY", frame),
        )
    )
    document = _strict_loads(json.dumps(combo_payload(data, weights), allow_nan=False))
    assert isinstance(document, dict)
    corr = document["correlation"]
    assert isinstance(corr, dict)
    assert corr["labels"] == ["FLAT", "B", "SPY"]
    matrix = corr["matrix"]
    assert isinstance(matrix, list)
    flat_index = corr["labels"].index("FLAT")
    assert len(matrix) == 3
    for row in matrix:
        assert isinstance(row, list)
        assert row[flat_index] is None
        assert all(
            value is None or (isinstance(value, float) and math.isfinite(value))
            for value in row
        )
    assert all(value is None for value in matrix[flat_index])
    perf = document["performance"]
    assert isinstance(perf, list)
    flat_row = next(
        row for row in perf if isinstance(row, dict) and row["label"] == "FLAT 100%"
    )
    assert flat_row["stats"]["corr"] is None


def test_json_payload_inputs_and_correlation_metadata(
    make_leg: LegFn, make_bench: BenchFn, clamp: Clamp
) -> None:
    """Characterisation: inputs carry the legs/weights/window/clamp facts."""
    fixture = _fixture(make_leg, make_bench, clamp)
    payload = combo_payload(fixture.data, fixture.weights)
    assert payload["inputs"] == {
        "benchmark": "SPY",
        "legs": [{"label": "A"}, {"label": "B"}],
        "blends": [{"label": "blend 60%/40%", "weights": {"A": 0.6, "B": 0.4}}],
        "common_window": {
            "start": "2023-12-28",
            "end": "2024-01-04",
            "bars": 5,
        },
        "clamp": {
            "start": "2023-12-28",
            "end": "2024-01-04",
            "moved": False,
        },
        "clipped": False,
    }
    corr = payload["correlation"]
    assert corr["labels"] == ["A", "B", "SPY"]
    assert len(corr["matrix"]) == 3


def test_single_leg_payload_omits_blends_and_blend_columns(
    make_leg: LegFn, make_bench: BenchFn, clamp: Clamp
) -> None:
    """One leg: no blends key, no blend row, no blend column in tables or payload."""
    legs = [make_leg("A", [100.0, 110.0, 121.0, 121.0, 133.1])]
    weights: tuple[WeightVector, ...] = ()
    labels = resolve_labels(legs, weights, "SPY")
    frame = leg_frame(legs, labels.legs, clamp)
    data = build_combo(
        BuildInputs(
            frame=frame,
            clamp=clamp,
            labels=labels,
            weights=weights,
            bench=make_bench("SPY", frame),
        )
    )
    payload = combo_payload(data, weights)
    assert list(payload["inputs"]) == [
        "benchmark",
        "legs",
        "common_window",
        "clamp",
        "clipped",
    ]
    assert [row["kind"] for row in payload["performance"]] == ["leg", "benchmark"]
    assert all(list(row["strategies"]) == ["A", "SPY"] for row in payload["per_year"])
    assert all(list(row["returns"]) == ["A", "SPY"] for row in payload["monthly"])
    assert all(list(row["drawdowns"]) == ["A", "SPY"] for row in payload["monthly"])
    rendered = [
        *render_performance(data.performance, PLAIN),
        *render_per_year(data.per_year, PLAIN),
        *render_monthly(data.monthly, PLAIN),
    ]
    assert not any("blend" in line for line in rendered)


def _text_cells(lines: list[str], label: str) -> list[str]:
    """The whitespace-split cells of the one line that starts with *label*."""
    line = next(line for line in lines if line.startswith(f"{label} "))
    return line.removeprefix(label).split()


def test_json_payload_numbers_match_the_rendered_text_tables(
    make_leg: LegFn, make_bench: BenchFn, clamp: Clamp
) -> None:
    """Regression: the text report and the JSON document show the same numbers."""
    fixture = _fixture(make_leg, make_bench, clamp)
    payload = combo_payload(fixture.data, fixture.weights)
    perf_lines = render_performance(fixture.data.performance, PLAIN)
    for row in payload["performance"]:
        expected = [
            format(_num(row["stats"][spec.key]), spec.fmt) for spec in PERF_SPECS
        ]
        assert _text_cells(perf_lines, row["label"]) == expected

    corr_lines = render_corr(fixture.data.corr, PLAIN)
    corr = payload["correlation"]
    for i, (name, values) in enumerate(zip(corr["labels"], corr["matrix"])):
        # The diagonal is blank in the text table, a number in the JSON matrix.
        shown = [float(cell) for cell in _text_cells(corr_lines, str(name))]
        assert _same(shown, [_num(v) for j, v in enumerate(values) if j != i])

    month_lines = render_monthly(fixture.data.monthly, PLAIN)
    for row in payload["monthly"]:
        expected = [
            MONTH_SEP.join(
                format(
                    _num(
                        row["returns"][name]
                        if spec.key == "return"
                        else row["drawdowns"][name]
                    ),
                    spec.fmt,
                )
                for spec in MONTH_SPECS
            )
            for name in row["returns"]
        ]
        assert _text_cells(month_lines, row["month"]) == expected

    year_lines = render_per_year(fixture.data.per_year, PLAIN)
    for row in payload["per_year"]:
        line = next(line for line in year_lines if line.startswith(f"{row['year']} "))
        # Cells can hold a single space before a narrow return (``+7.2%`` pad).
        shown = re.split(r" {2,}", line.strip())[1:]
        expected = [
            YEAR_SEP.join(format(_num(cell[spec.key]), spec.fmt) for spec in YEAR_SPECS)
            for cell in row["strategies"].values()
        ]
        assert shown == expected

    assert render_inputs(fixture.data.inputs, PLAIN)[0].startswith("common window")
