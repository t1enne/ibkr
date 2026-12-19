"""Shared value types and the column schema for the ``bt combo`` report.

One ``PerfSpec`` tuple (:data:`PERF_SPECS`) drives the performance table's header
order, its JSON keys, its number formats and its sign-colouring; one
``YearSpec`` tuple (:data:`YEAR_SPECS`) does the same for the per-year blocks and
one ``MonthSpec`` tuple (:data:`MONTH_SPECS`) for the monthly table.
Pure data, no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal, NamedTuple, NotRequired, TypedDict

import pandas as pd

type WeightVector = tuple[float, ...]
# An inclusive date range; both bounds are dates, never timestamps, so the ISO
# comparison of two windows is plain ``max``/``min``.
type Window = tuple[date, date]


class Leg(NamedTuple):
    """One combiner input as produced by ``load_runs``.

    ``window`` is the range the leg ASKED for (a payload's own curve range, or a
    config's dates with CLI overrides applied) — kept pre-clamp so the report
    shows what the clamp changed.
    """

    label: str
    curve: pd.Series
    mode: str
    window: Window


class Clamp(NamedTuple):
    """The window every leg actually covers: the intersection of its own windows."""

    start: date
    end: date
    moved: bool


class Benchmark(NamedTuple):
    """The benchmark over the common window: daily closes and their daily returns.

    ``closes`` is reindexed to the legs' daily dates (NaN where the benchmark did
    not trade) so ``returns`` is the return sample the legs also have.
    """

    symbol: str
    closes: pd.Series
    returns: pd.Series


@dataclass(frozen=True)
class ComboRequest:
    """Everything one ``bt combo`` run was asked for, before any leg is loaded.

    ``paths`` holds one payload or strategy-config path per leg; ``weights_spec``
    is the raw ``--weights`` string (``None`` = equal weights); ``start``/``end``
    are inclusive ISO date bounds or ``None``; ``workers`` is ``None`` when the
    pool size should default from the config-leg count.
    """

    paths: tuple[Path, ...]
    weights_spec: str | None
    start: str | None
    end: str | None
    benchmark: str
    workers: int | None


class PerfSpec(NamedTuple):
    """One performance column: printed header, JSON key, view format, sign colour."""

    label: str
    key: str
    fmt: str
    sign: bool = False


#: Performance columns, in the order every row carries them (text and JSON).
PERF_SPECS: tuple[PerfSpec, ...] = (
    PerfSpec("SR", "sr", ".2f"),
    PerfSpec("Ann", "ann", ".2%", True),
    PerfSpec("Vol", "vol", ".2%"),
    PerfSpec("MaxDD", "max_dd", ".2%", True),
    PerfSpec("Tot", "tot", ".1%", True),
    PerfSpec("Kurt", "kurt", ".1f"),
    PerfSpec("Skew", "skew", ".2f"),
    PerfSpec("Beta", "beta", ".2f"),
    PerfSpec("Corr", "corr", "+.2f"),
)


class YearSpec(NamedTuple):
    """One per-year cell field: column label, JSON key, view format."""

    label: str
    key: str
    fmt: str


#: The numeric pair each strategy block of the per-year table holds, in order.
YEAR_SPECS: tuple[YearSpec, ...] = (
    YearSpec("SR", "sr", ".2f"),
    YearSpec("Ret", "return", "+7.2%"),
)


class MonthSpec(NamedTuple):
    """One monthly cell field: column label, JSON key, view format, sign colour."""

    label: str
    key: str
    fmt: str
    sign: bool = False


#: The numeric pair each member block of the monthly table holds, in order.
MONTH_SPECS: tuple[MonthSpec, ...] = (
    MonthSpec("Ret", "return", "+.2%", True),
    MonthSpec("DD", "dd", ".2%", True),
)


#: The performance row kinds, in the row order ``build.row_kinds`` emits.
type RowKind = Literal["leg", "blend", "benchmark"]


class LegPayload(TypedDict):
    label: str


class BlendPayload(TypedDict):
    label: str
    weights: dict[str, float | None]


class WindowPayload(TypedDict):
    start: str
    end: str
    bars: int


class ClampPayload(TypedDict):
    start: str
    end: str
    moved: bool


class InputsPayload(TypedDict):
    """The ``inputs`` block: legs, common window and the clamp facts.

    ``blends`` is absent when the build produced no blend (a single leg), so the
    document never carries an empty blend stub.
    """

    benchmark: str
    legs: list[LegPayload]
    blends: NotRequired[list[BlendPayload]]
    common_window: WindowPayload
    clamp: ClampPayload
    clipped: bool


class PerformanceRow(TypedDict):
    """One ``performance`` row: label, its kind, and every metric by JSON key."""

    label: str
    kind: RowKind
    stats: dict[str, float | None]


class CorrelationPayload(TypedDict):
    labels: list[str]
    matrix: list[list[float | None]]


class PerYearRow(TypedDict):
    year: int
    strategies: dict[str, dict[str, float | None]]


class MonthlyRow(TypedDict):
    month: str
    returns: dict[str, float | None]
    drawdowns: dict[str, float | None]


class ComboPayload(TypedDict):
    """The whole ``-F json`` document, in the emitted key order."""

    inputs: InputsPayload
    performance: list[PerformanceRow]
    correlation: CorrelationPayload
    per_year: list[PerYearRow]
    monthly: list[MonthlyRow]
