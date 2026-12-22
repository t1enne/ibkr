"""Display rounding for live figures.

One helper for every human-facing figure in ``src/live``: values are rounded to
2 decimals before rendering, so the existing ``:g``/``:.2f`` output prints the
rounded number (``13.1595`` -> ``13.16``, ``238.02``, ``13``). Internal math,
stored data and ``-F json`` payloads keep their raw numbers.
"""

from __future__ import annotations


def round2(value: float) -> float:
    """Round a display figure to 2 decimals."""
    return round(value, 2)
