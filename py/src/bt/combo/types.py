"""Shared value types for the ``bt combo`` report. Pure data, no I/O."""

from __future__ import annotations

from datetime import date
from typing import NamedTuple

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
