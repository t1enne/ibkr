"""Incremental fractal scanning: ``PivotScanner`` equals a full-series rescan.

Methodology: feed deterministic price/oscillator series to the scanner one bar
at a time and compare its accumulated pivots against ``find_pivots`` recomputed
over each same-length prefix. Cases cover both fractal sides, NaN windows,
non-finite oscillator values, repeat extension, and fresh-run resets.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.bt.strategies.divergence_geometry import (
    DivergenceInputs,
    FractalSpec,
    PivotScanner,
    _is_fractal,
    find_pivots,
)

_PRICES = np.array(
    [
        10.0,
        11.0,
        12.0,
        13.0,
        12.0,
        11.0,
        10.0,
        9.0,
        11.0,
        14.0,
        13.0,
        12.0,
        9.0,
        8.0,
        10.0,
    ],
    dtype=float,
)
_FULL_OSC = np.linspace(20.0, 80.0, _PRICES.size)


def _osc(n: int) -> np.ndarray:
    """A deterministic oscillator aligned to ``_PRICES[:n]``; stable as n grows."""
    return _FULL_OSC[:n]


def _full_scan(prices: np.ndarray, osc: np.ndarray, spec: FractalSpec) -> list:
    """The oracle: pivots found by rescanning the whole prefix."""
    return find_pivots(DivergenceInputs(prices=prices, osc=osc), spec)


@pytest.mark.parametrize("high", [False, True])
def test_scanner_matches_full_rescan_at_every_prefix(high: bool) -> None:
    spec = FractalSpec(pivot_bars=2, high=high)
    scanner = PivotScanner(spec)
    for n in range(_PRICES.size + 1):
        prices = _PRICES[:n]
        osc = _osc(n)
        scanner.extend(prices, osc)
        assert scanner.pivots == _full_scan(prices, osc, spec)


def test_nan_in_window_blocks_confirmation() -> None:
    spec = FractalSpec(pivot_bars=1, high=True)
    prices = np.array([1.0, 5.0, 1.0, 2.0], dtype=float)
    prices[0] = np.nan
    scanner = PivotScanner(spec)
    osc = np.ones(prices.size)
    scanner.extend(prices, osc)
    assert scanner.pivots == _full_scan(prices, osc, spec)
    assert scanner.pivots == []


def test_nan_oscillator_value_skips_pivot() -> None:
    spec = FractalSpec(pivot_bars=1, high=True)
    prices = np.array([1.0, 5.0, 1.0], dtype=float)
    osc = np.array([1.0, np.nan, 1.0])
    scanner = PivotScanner(spec)
    scanner.extend(prices, osc)
    assert scanner.pivots == _full_scan(prices, osc, spec)
    assert scanner.pivots == []


def test_repeat_extend_does_not_duplicate_pivots() -> None:
    spec = FractalSpec(pivot_bars=1, high=False)
    scanner = PivotScanner(spec)
    osc = _osc(_PRICES.size)
    scanner.extend(_PRICES, osc)
    first = list(scanner.pivots)
    scanner.extend(_PRICES, osc)
    assert scanner.pivots == first
    assert first == _full_scan(_PRICES, osc, spec)


def test_shorter_series_resets_the_scan() -> None:
    spec = FractalSpec(pivot_bars=1, high=True)
    scanner = PivotScanner(spec)
    scanner.extend(_PRICES, _osc(_PRICES.size))
    short = _PRICES[:5]
    osc = _osc(short.size)
    scanner.extend(short, osc)
    assert scanner.pivots == _full_scan(short, osc, spec)


def test_is_fractal_rejects_zero_width() -> None:
    assert _is_fractal([5.0], 0, FractalSpec(pivot_bars=0, high=True)) is False


def test_is_fractal_rejects_left_oob() -> None:
    prices = [0.0, 5.0, 9.0]
    assert _is_fractal(prices, 0, FractalSpec(pivot_bars=1, high=False)) is False


def test_is_fractal_rejects_right_oob() -> None:
    prices = [1.0, 2.0, 3.0, 9.0]
    assert _is_fractal(prices, 3, FractalSpec(pivot_bars=1, high=True)) is False


def test_is_fractal_rejects_tie_and_nan_neighbour() -> None:
    spec = FractalSpec(pivot_bars=1, high=True)
    assert _is_fractal([5.0, 5.0, 5.0], 1, spec) is False
    assert _is_fractal([float("nan"), 5.0, 3.0], 1, spec) is False
