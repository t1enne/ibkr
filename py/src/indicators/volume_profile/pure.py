"""Pure, stateless computation for the Volume Profile indicator.

``volume_profile`` aggregates the trade volume of a range of candles onto a set
of equal-width price bins, then derives the classic market-structure levels
(Point of Control, Value Area High/Low) from that distribution. It has no side
effects and holds no state — the whole range is profiled in one vectorized call.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.indicators.types import OhlcvBars
from src.indicators.volume_profile.types import VolumeProfile, VolumeProfileConfig


@dataclass(frozen=True)
class _BinFrame:
    """Equal-width price bins shared by the batch and online accumulators."""

    bin_lo: np.ndarray
    bin_hi: np.ndarray
    mids: np.ndarray


@dataclass(frozen=True)
class _CandleBatch:
    """Valid candle arrays aggregated onto a bin frame."""

    lows: np.ndarray
    highs: np.ndarray
    volumes: np.ndarray


def volume_profile(
    bars: OhlcvBars, config: VolumeProfileConfig | None = None
) -> VolumeProfile:
    """Compute a fixed-range Volume Profile over the given candles.

    Prices between the range's ``low`` minimum and ``high`` maximum are split
    into ``num_bins`` equal-width bins. Each candle's volume is distributed
    across the bins its ``[low, high]`` bar overlaps, weighted by overlap
    length, so a wide candle contributes to every level it passed through.

    Args:
        bars: High, low, close and volume price series.
        config: Bin count and Value Area fraction.

    Returns:
        A :class:`VolumeProfile` with the per-bin distribution and the POC /
        Value Area levels.

    Raises:
        ValueError: If ``num_bins < 1``, value_area_pct is not in ``(0, 1]``,
            or the candles span a non-positive (empty / NaN) price range.
    """
    cfg = config if config is not None else VolumeProfileConfig()
    num_bins = cfg.num_bins
    _high = pd.to_numeric(bars.high, errors="coerce")
    _low = pd.to_numeric(bars.low, errors="coerce")
    _vol = pd.to_numeric(bars.volume, errors="coerce")

    # Drop invalid rows (NaN or high < low); keep them out of the distribution.
    valid = _high.notna() & _low.notna() & _vol.notna() & (_high >= _low)
    valid_high = _high[valid]
    valid_low = _low[valid]
    valid_vol = _vol[valid]

    lo = float(np.min(valid_low)) if len(valid_low) else float("nan")
    hi = float(np.max(valid_high)) if len(valid_high) else float("nan")
    if not (hi > lo):
        # Empty range or a single flat price level -> nothing to profile.
        raise ValueError(
            "no valid candles to profile: need at least one non-empty "
            "price range (finite high >= low) and NaN-free volume"
        )

    edges = np.linspace(lo, hi, num_bins + 1)
    bin_lo = edges[:-1]
    bin_hi = edges[1:]
    mids = (bin_lo + bin_hi) / 2.0
    frame = _BinFrame(bin_lo=bin_lo, bin_hi=bin_hi, mids=mids)

    batch = _CandleBatch(
        lows=valid_low.values,
        highs=valid_high.values,
        volumes=valid_vol.values,
    )
    bin_volume = _aggregate_overlap(batch, frame)

    return _levels_to_profile(frame, bin_volume, cfg.value_area_pct)


def _aggregate_overlap(candles: _CandleBatch, frame: _BinFrame) -> np.ndarray:
    """Distribute each candle's volume across fixed price bins (overlap-weighted).

    For every candle ``[low, high]`` and bin ``[bin_lo, bin_hi]`` the overlap
    length is computed; each candle's volume is then split across its spanned
    bins proportionally to overlap length, so a wide candle contributes to
    every level it passed through. Returns the per-bin volume histogram.
    """
    lows, highs, volumes = candles.lows, candles.highs, candles.volumes
    bin_lo, bin_hi = frame.bin_lo, frame.bin_hi
    left = np.maximum(lows[:, None], bin_lo[None, :])
    right = np.minimum(highs[:, None], bin_hi[None, :])
    overlap = np.maximum(0.0, right - left)
    bar_range = (highs - lows).clip(min=1e-12)
    weights = overlap / bar_range[:, None]  # rows sum to 1 for each candle
    # Zero-width (point) candles get zero interval overlap; snap them to their
    # nearest bin so a flat level keeps its volume instead of vanishing.
    point = (highs - lows) <= np.finfo(np.float64).eps
    if np.any(point):
        mids = frame.mids
        idxs = np.flatnonzero(point)
        for i in idxs:
            center = float(lows[i] + highs[i]) / 2.0
            bin_i = int(np.argmin(np.abs(mids - center)))
            weights[i, :] = 0.0
            weights[i, bin_i] = 1.0
    return (weights * volumes[:, None]).sum(axis=0)


def _candle_overlap(low: float, high: float, frame: _BinFrame) -> np.ndarray:
    """Overlap weights for a single candle against a fixed bin frame.

    Row sums to 1 when the candle sits fully inside the frame; a candle that
    straddles the frame edge yields a sub-unity (partial-fill) row. Used by the
    online accumulator to add/evict one candle in O(num_bins).
    """
    if high - low <= np.finfo(np.float64).eps:
        # Zero-width (flat) candle: snap its full volume to the nearest bin so
        # it is not silently dropped (interval overlap at a point is ~0).
        mids = frame.mids
        idx = int(np.argmin(np.abs(mids - (low + high) / 2.0)))
        out = np.zeros(mids.shape[0], dtype=float)
        out[idx] = 1.0
        return out
    left = np.maximum(low, frame.bin_lo)
    right = np.minimum(high, frame.bin_hi)
    overlap = np.maximum(0.0, right - left)
    return overlap / max(high - low, 1e-12)


def _levels_to_profile(
    frame: _BinFrame,
    bin_volume: np.ndarray,
    value_area_pct: float,
) -> VolumeProfile:
    """Derive POC and Value Area levels from a completed bin histogram."""
    bin_lo, bin_hi, mids = frame.bin_lo, frame.bin_hi, frame.mids
    total = float(bin_volume.sum())
    poc_idx = int(np.argmax(bin_volume))
    poc = float(mids[poc_idx])

    # Expand the Value Area outward from the POC, one bin at a time, choosing
    # the adjacent bin with the most volume, until we cover value_area_pct.
    included = np.zeros(mids.shape[0], dtype=bool)
    included[poc_idx] = True
    covered = bin_volume[poc_idx]
    left_i = poc_idx
    right_i = poc_idx
    while covered < value_area_pct * total - 1e-9:
        can_left = left_i > 0 and not included[left_i - 1]
        can_right = right_i < mids.shape[0] - 1 and not included[right_i + 1]
        if not can_left and not can_right:
            break  # whole range already included
        if can_left and can_right:
            advance_left = bin_volume[left_i - 1] >= bin_volume[right_i + 1]
        else:
            advance_left = can_left
        if advance_left:
            left_i -= 1
            included[left_i] = True
            covered += bin_volume[left_i]
        else:
            right_i += 1
            included[right_i] = True
            covered += bin_volume[right_i]

    val = float(bin_lo[left_i])
    vah = float(bin_hi[right_i])
    value_volume = float(bin_volume[included].sum())

    return VolumeProfile(
        bin_price=mids,
        volume=bin_volume,
        total_volume=total,
        poc=poc,
        poc_volume=float(bin_volume[poc_idx]),
        vah=vah,
        val=val,
        value_volume=value_volume,
    )
