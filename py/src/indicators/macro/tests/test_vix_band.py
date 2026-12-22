"""Edges of the shared VIX low-vol band rule.

Methodology: the rank is asserted at the boundaries that decide an ACTIVE bar —
thin/NaN history is neutral, the trailing window excludes the current print, and
the exact ``VIX_BAND_LO`` rank is NOT active (the comparison is strict).
"""

from __future__ import annotations

import numpy as np

from src.indicators.macro.vix_band import VIX_BAND_LO, band_active, percentile_rank

# One hand-built series covering the three neutral cases and both extremes.
_VALUES = np.array([1.0, 2.0, 3.0, np.nan, 2.0, 0.5])


def test_percentile_rank_neutral_on_thin_nan_or_out_of_bounds() -> None:
    assert percentile_rank(_VALUES, 0, 250) == 0.5  # no trailing history
    assert percentile_rank(_VALUES, 1, 250) == 0.5  # one print only
    assert percentile_rank(_VALUES, 3, 250) == 0.5  # NaN current print
    assert percentile_rank(_VALUES, 99, 250) == 0.5  # past the end
    assert percentile_rank(_VALUES, -1, 250) == 0.5  # before the start


def test_percentile_rank_counts_the_window_below_and_drops_nans() -> None:
    assert percentile_rank(_VALUES, 2, 250) == 1.0  # current excluded: 2 below
    assert percentile_rank(_VALUES, 4, 250) == 1.0 / 3.0  # NaN dropped from hist
    assert percentile_rank(_VALUES, 5, 250) == 0.0  # nothing below the low


def test_band_active_is_strict_at_the_threshold() -> None:
    at_lo = np.concatenate([np.zeros(45), np.ones(55), [0.5]])
    below = np.concatenate([np.zeros(44), np.ones(56), [0.5]])
    assert percentile_rank(at_lo, 100, 100) >= VIX_BAND_LO
    assert not band_active(at_lo, 100)[-1]  # exactly VIX_BAND_LO -> neutral
    assert band_active(below, 100)[-1]  # one notch below -> active


def test_band_mask_is_false_before_the_window_fills() -> None:
    values = np.array([np.nan, 30.0, 40.0, 20.0, 10.0])
    mask = band_active(values)
    assert not mask[:3].any()  # NaN + one-print history stay neutral
    assert mask[3] and mask[4]  # 20 below 30/40, 10 below all three
