"""Frozen payload type for signal information-coefficient summaries."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class IcSummary:
    """Aggregated per-bar rank IC for one run or grid combination.

    ``t_stat``, ``ir`` and ``hit_rate`` are NaN when fewer than two valid
    bars exist (or the IC series has zero variance), never a crash.
    """

    mean: float
    t_stat: float
    ir: float
    hit_rate: float
    n: int


__all__ = ["IcSummary"]
