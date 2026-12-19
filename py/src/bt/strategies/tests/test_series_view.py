"""``SeriesView.tail`` — the cursor-safe trailing window contract.

Methodology: build a bare ``SeriesView`` over a fixed numpy array with a
hand-called lengther, so each case can move the cursor (or leave it at zero)
and assert the exact values ``tail`` exposes. The reference is always
``to_array()[-k:]``, i.e. what the callers used to do inline: ``tail`` must be
the same slice, and it must never see a bar past the cursor.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.bt.strategies.series import SeriesView

_VALUES = np.arange(1.0, 11.0)  # 10 bars: 1 .. 10


def _view(visible: int) -> SeriesView:
    """A 10-bar view whose cursor exposes ``visible`` bars."""
    return SeriesView(_VALUES, lambda: visible)


def test_tail_is_the_last_k_visible_values() -> None:
    view = _view(6)
    assert list(view.tail(3)) == [4.0, 5.0, 6.0]


def test_tail_clamps_when_k_exceeds_the_visible_length() -> None:
    view = _view(2)
    assert list(view.tail(5)) == [1.0, 2.0]


def test_tail_never_reads_past_the_cursor() -> None:
    # The cursor hides 10.0..6.0: tail must resolve inside the visible region.
    view = _view(5)
    assert list(view.tail(5)) == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert list(view.tail(50)) == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_tail_of_an_empty_view_is_empty() -> None:
    view = _view(0)
    assert view.tail(4).size == 0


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
    view = SeriesView(values, lambda: 5)
    window = view.tail(2)
    assert window.size == 2
    # A view, not a copy: rewriting the source array shows through the window.
    values[4] = 99.0
    assert window[-1] == 99.0
