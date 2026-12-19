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
from dataclasses import dataclass
from datetime import date

import pandas as pd

from src.bt.combo.build import (
    PERF_FIELDS,
    PERF_JSON_KEYS,
    ComboData,
    build_combo,
    combo_payload,
    leg_frame,
    period_members,
    resolve_labels,
)
from src.bt.combo.pure import to_daily
from src.bt.combo.report import (
    _PERF_FORMATS,
    render_corr,
    render_inputs,
    render_monthly,
    render_per_year,
    render_performance,
)
from src.bt.combo.types import Benchmark, Clamp, Leg, WeightVector
from src.shared.style import PLAIN

_DATES = pd.to_datetime(
    ["2023-12-28", "2023-12-29", "2024-01-02", "2024-01-03", "2024-01-04"]
)
_CLAMP = Clamp(start=date(2023, 12, 28), end=date(2024, 1, 4), moved=False)


@dataclass(frozen=True)
class _Fixture:
    data: ComboData
    weights: tuple[WeightVector, ...]


def _leg(label: str, values: list[float]) -> Leg:
    curve = pd.Series(values, index=_DATES, dtype=float)
    return Leg(label, curve, "as-reported", (_CLAMP.start, _CLAMP.end))


def _bench(symbol: str, frame: pd.DataFrame) -> Benchmark:
    """Benchmark with one non-trading date, mirroring ``load_benchmark``."""
    raw = to_daily(
        pd.Series(
            [100.0, 110.0, 121.0, 133.1],
            index=pd.to_datetime(
                ["2023-12-27", "2023-12-28", "2023-12-29", "2024-01-04"]
            ),
            dtype=float,
        )
    )
    closes = raw.reindex(frame.index)
    returns = raw.pct_change().reindex(frame.index).dropna()
    return Benchmark(symbol, closes, returns)


def _num(value: object) -> float:
    """JSON null maps back to NaN when comparing against a built table cell."""
    if value is None:
        return math.nan
    assert isinstance(value, (int, float))
    return float(value)


def _same(actual: list[object], expected: list[float]) -> bool:
    """Null/NaN-aware exact equality: JSON null corresponds to a table NaN."""
    if len(actual) != len(expected):
        return False
    return all(
        x == y or (math.isnan(x) and math.isnan(y))
        for x, y in zip((_num(a) for a in actual), expected, strict=True)
    )


def _fixture() -> _Fixture:
    legs = [
        _leg("A", [100.0, 110.0, 121.0, 121.0, 133.1]),
        _leg("B", [100.0, 100.0, 100.0, 110.0, 110.0]),
    ]
    weights: tuple[WeightVector, ...] = ((0.6, 0.4),)
    labels = resolve_labels(legs, weights, "SPY")
    frame = leg_frame(legs, labels.legs, _CLAMP)
    data = build_combo(
        frame, _CLAMP, weights, _bench("SPY", frame), labels, clipped=False
    )
    return _Fixture(data=data, weights=weights)


def test_json_payload_numbers_match_the_built_tables() -> None:
    """Regression: every JSON number is the exact float from one built table."""
    fixture = _fixture()
    payload = combo_payload(fixture.data, fixture.weights)
    assert list(payload) == [
        "inputs",
        "performance",
        "correlation",
        "per_year",
        "monthly",
    ]

    perf = payload["performance"]
    assert isinstance(perf, list)
    assert len(perf) == len(fixture.data.performance)
    for row, (label, values) in zip(perf, fixture.data.performance.iterrows()):
        assert isinstance(row, dict)
        assert row["label"] == str(label)
        stats = row["stats"]
        assert isinstance(stats, dict)
        assert list(stats) == [key for _, key in PERF_JSON_KEYS]
        assert _same(
            list(stats.values()),
            [float(v) for v in values.to_numpy()],
        )

    corr = payload["correlation"]
    assert isinstance(corr, dict)
    assert corr["labels"] == [str(n) for n in fixture.data.corr.columns]
    matrix = corr["matrix"]
    assert isinstance(matrix, list)
    for json_row, table_row in zip(matrix, fixture.data.corr.to_numpy()):
        assert isinstance(json_row, list)
        assert _same(list(json_row), [float(v) for v in table_row])

    members = [name for name, _ in period_members(fixture.data.labels)]
    per_year = payload["per_year"]
    assert isinstance(per_year, list)
    for row, (year, values) in zip(per_year, fixture.data.per_year.iterrows()):
        assert isinstance(row, dict)
        assert row["year"] == int(str(year))
        strategies = row["strategies"]
        assert isinstance(strategies, dict)
        assert list(strategies) == members
        for j, name in enumerate(members):
            cell = strategies[name]
            assert isinstance(cell, dict)
            assert _same(
                [cell["sr"], cell["return"]],
                [float(values.iloc[2 * j]), float(values.iloc[2 * j + 1])],
            )

    monthly = payload["monthly"]
    assert isinstance(monthly, list)
    assert len(monthly) == len(fixture.data.monthly)
    for row, (period, values) in zip(monthly, fixture.data.monthly.iterrows()):
        assert isinstance(row, dict)
        assert row["month"] == str(period)
        returns = row["returns"]
        assert isinstance(returns, dict)
        assert list(returns) == members
        assert _same(
            list(returns.values()),
            [float(v) for v in values.to_numpy()],
        )


def _strict_loads(text: str) -> object:
    """Parse JSON rejecting bare NaN/Infinity tokens the way strict parsers do."""

    def reject(token: str) -> object:
        raise AssertionError(f"non-finite JSON constant serialised: {token}")

    return json.loads(text, parse_constant=reject)


def test_flat_leg_json_serialises_non_finite_cells_as_null() -> None:
    """Regression: a flat leg's NaN cells become JSON null and the output is strict."""
    legs = [
        _leg("FLAT", [100.0, 100.0, 100.0, 100.0, 100.0]),
        _leg("B", [100.0, 100.0, 100.0, 110.0, 110.0]),
    ]
    weights: tuple[WeightVector, ...] = ((0.5, 0.5),)
    labels = resolve_labels(legs, weights, "SPY")
    frame = leg_frame(legs, labels.legs, _CLAMP)
    data = build_combo(
        frame, _CLAMP, weights, _bench("SPY", frame), labels, clipped=False
    )
    payload = combo_payload(data, weights)

    text = json.dumps(payload, indent=2, allow_nan=False)
    document = _strict_loads(text)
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
    flat_stats = flat_row["stats"]
    assert isinstance(flat_stats, dict)
    assert flat_stats["corr"] is None


def test_json_payload_inputs_and_correlation_metadata() -> None:
    """Characterisation: inputs carry the legs/weights/window/clamp facts."""
    fixture = _fixture()
    payload = combo_payload(fixture.data, fixture.weights)
    inputs = payload["inputs"]
    assert isinstance(inputs, dict)
    assert inputs == {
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
    assert isinstance(corr, dict)
    assert corr["labels"] == ["A", "B", "SPY"]
    assert len(corr["matrix"]) == 3


def test_json_payload_numbers_match_the_rendered_text_tables() -> None:
    """Regression: the text report and the JSON document show the same numbers."""
    fixture = _fixture()
    payload = combo_payload(fixture.data, fixture.weights)

    perf = payload["performance"]
    assert isinstance(perf, list)
    lines = render_performance(fixture.data.performance, PLAIN)
    for row in perf:
        assert isinstance(row, dict)
        stats = row["stats"]
        assert isinstance(stats, dict)
        label = str(row["label"])
        line = next(line for line in lines if line.startswith(f"{label} "))
        cells = line.removeprefix(label).split()
        expected = [
            format(_num(stats[key]), _PERF_FORMATS[field][0])
            for field, key in PERF_JSON_KEYS
        ]
        assert cells == expected
    assert len([line for line in lines if line.startswith("A ")]) == 1

    corr = payload["correlation"]
    assert isinstance(corr, dict)
    matrix = corr["matrix"]
    assert isinstance(matrix, list)
    corr_lines = render_corr(fixture.data.corr, PLAIN)
    for i, (name, values) in enumerate(zip(corr["labels"], matrix)):
        assert isinstance(values, list)
        line = next(line for line in corr_lines if line.startswith(f"{name} "))
        shown = line.removeprefix(str(name)).split()
        # The diagonal is blank in the text table, a number in the JSON matrix.
        expected = [_num(v) for j, v in enumerate(values) if j != i]
        assert _same([float(cell) for cell in shown], expected)

    monthly = payload["monthly"]
    assert isinstance(monthly, list)
    month_lines = render_monthly(fixture.data.monthly, PLAIN)
    for row in monthly:
        assert isinstance(row, dict)
        returns = row["returns"]
        assert isinstance(returns, dict)
        month = str(row["month"])
        line = next(line for line in month_lines if line.startswith(f"{month} "))
        cells = line.removeprefix(month).split()
        assert cells == [format(_num(v), "+.2%") for v in returns.values()]

    per_year = payload["per_year"]
    assert isinstance(per_year, list)
    year_lines = render_per_year(fixture.data.per_year, PLAIN)
    for row in per_year:
        assert isinstance(row, dict)
        strategies = row["strategies"]
        assert isinstance(strategies, dict)
        year = str(row["year"])
        line = next(line for line in year_lines if line.startswith(f"{year} "))
        # Cells can hold a single space before a narrow return (``+7.2%`` pad).
        shown = re.split(r" {2,}", line.strip())[1:]
        expected = [
            f"{_num(cell['sr']):.2f}/{_num(cell['return']):+7.2%}"
            for cell in strategies.values()
            if isinstance(cell, dict)
        ]
        assert len(expected) == len(strategies)
        assert shown == expected

    assert render_inputs(fixture.data.inputs, PLAIN)[0].startswith("common window")
    assert PERF_FIELDS == tuple(field for field, _ in PERF_JSON_KEYS)
