"""Tests for the cursor-bounded SeriesView.tail helper."""

from __future__ import annotations

import numpy as np
import pytest

from src.bt.strategies.series import SeriesView

_VALUES = np.arange(1.0, 11.0)


def _view(visible: int) -> SeriesView:
    return SeriesView(_VALUES, lambda: visible)


def test_tail_is_cursor_bounded_and_clamped() -> None:
    assert list(_view(6).tail(3)) == [4.0, 5.0, 6.0]
    assert list(_view(2).tail(5)) == [1.0, 2.0]
    assert list(_view(5).tail(50)) == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert _view(0).tail(4).size == 0


@pytest.mark.parametrize("k", [0, -1, -5])
def test_tail_rejects_non_positive_k(k: int) -> None:
    with pytest.raises(ValueError):
        _view(4).tail(k)


@pytest.mark.parametrize("visible", [1, 3, 7, 10])
@pytest.mark.parametrize("k", [1, 2, 4, 9, 10, 25])
def test_tail_equals_the_manual_slice(visible: int, k: int) -> None:
    view = _view(visible)
    assert np.array_equal(view.tail(k), view.to_array()[-k:])


def test_tail_returns_a_view_over_the_same_buffer() -> None:
    values = np.arange(1.0, 6.0)
    window = SeriesView(values, lambda: 5).tail(2)
    assert window.size == 2
    values[4] = 99.0
    assert window[-1] == 99.0
