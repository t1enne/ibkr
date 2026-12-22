"""VIX low-vol derisk band — the one shared rule behind sizing and the chart.

The band is a trailing-window percentile rank of the VIX level: while the
current print sits below :data:`VIX_BAND_LO` of its own trailing window (the
current print excluded) the bucket is "cheap vol" and size is multiplied by
:data:`VIX_BAND_FACTOR`. A thin or non-finite history is NEUTRAL (rank 0.5),
never active — a missing print is not a vol signal.

Pure numpy, no I/O: the strategy reads the series, the dashboard reads the
payload, and both call :func:`percentile_rank` / :func:`band_active` here.
"""

from __future__ import annotations

import numpy as np

#: FRED asset stem the band reads (``assets/vix.csv``).
VIX_ASSET: str = "vix"
#: Trailing prints the percentile rank looks back over (current excluded).
VIX_BAND_WINDOW: int = 250
#: Rank below which the low-vol derisk band is ACTIVE.
VIX_BAND_LO: float = 0.45
#: Low-vol size factor (structural). Lower is the Sharpe end of the frontier.
VIX_BAND_FACTOR: float = 0.80
#: Rank of a missing / thin history: neutral, never active.
VIX_NEUTRAL_RANK: float = 0.5


def percentile_rank(values: np.ndarray, i: int, window: int) -> float:
    """Fraction of the trailing window (current excluded) strictly below ``values[i]``.

    ``VIX_NEUTRAL_RANK`` on an out-of-bounds index, a non-finite current print,
    or a finite trailing window holding fewer than two prints.
    """
    if i < 0 or i >= values.size:
        return VIX_NEUTRAL_RANK
    current = values[i]
    if not np.isfinite(current):
        return VIX_NEUTRAL_RANK
    hist = values[max(0, i - window) : i]
    hist = hist[np.isfinite(hist)]
    if hist.size < 2:
        return VIX_NEUTRAL_RANK
    return float(np.mean(hist < current))


def band_active(values: np.ndarray, window: int = VIX_BAND_WINDOW) -> np.ndarray:
    """Per-print boolean mask: True where the low-vol derisk band is active.

    Same per-index :func:`percentile_rank` the strategy reads, so the shaded
    chart periods and the de-risked bars are one rule, not two implementations.
    """
    if values.size == 0:
        return np.zeros(0, dtype=bool)
    ranks = np.array(
        [percentile_rank(values, i, window) for i in range(values.size)],
        dtype=float,
    )
    return ranks < VIX_BAND_LO
