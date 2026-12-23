"""Formatting/JSON helpers for ``IcSummary`` shared by sweep/optimize reports."""

from __future__ import annotations

import math

from src.bt.ic.types import IcSummary


def _num(value: float, spec: str) -> str:
    """Format a float, printing ``n/a`` for non-finite values."""
    return format(value, spec) if math.isfinite(value) else "n/a"


def _json_num(value: float) -> float | None:
    """JSON-safe float: non-finite becomes None."""
    return float(value) if math.isfinite(value) else None


def ic_cells(summary: IcSummary) -> tuple[str, str]:
    """Text cells ``(IC, t)`` for one summary."""
    return (_num(summary.mean, ".4f"), _num(summary.t_stat, ".2f"))


def ic_dict(summary: IcSummary) -> dict[str, float | int | None]:
    """JSON-ready record for one IC summary."""
    return {
        "mean": _json_num(summary.mean),
        "t_stat": _json_num(summary.t_stat),
        "ir": _json_num(summary.ir),
        "hit_rate": _json_num(summary.hit_rate),
        "n": int(summary.n),
    }


__all__ = ["ic_cells", "ic_dict"]
