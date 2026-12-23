"""Unit tests for pure rank-IC statistics in ``src.bt.ic``.

Covers forward-return shifting, Spearman orientation/ties, sparse and
zero-variance row drops, the pooled fallback, IC summary math/small-sample
safety, and intent-panel explicit-window scoping. No engine, no I/O, no mocks.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.bt.ic import IntentScope, intent_panels
from src.bt.ic.stats import forward_returns, ic_summary, rank_ic
from src.bt.state import ActionType, TradeSignal


def test_forward_returns_shift_and_tail() -> None:
    close = pd.DataFrame({"A": [10.0, 11.0, 12.0, 13.0], "B": [20.0, 22.0, 24.0, 26.0]})
    fwd = forward_returns(close, 2)
    assert fwd.loc[0, "A"] == pytest.approx(0.2)
    assert fwd.loc[1, "B"] == pytest.approx(26.0 / 22.0 - 1.0)
    assert bool(fwd.iloc[-2:].isna().all().all())


def test_rank_ic_orientation_and_scale_invariance() -> None:
    cols = list("ABCD")
    score = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]] * 4, columns=cols)
    fwd = pd.DataFrame([[10.0, 20.0, 30.0, 40.0]] * 4, columns=cols)
    assert rank_ic(score, fwd).tolist() == pytest.approx([1.0] * 4)
    rev = pd.DataFrame([[40.0, 30.0, 20.0, 10.0]] * 4, columns=cols)
    assert rank_ic(score, rev).tolist() == pytest.approx([-1.0] * 4)


def test_rank_ic_ties_use_average_ranks() -> None:
    score = pd.DataFrame([[1.0, 2.0, 2.0, 4.0]], columns=list("ABCD"))
    fwd = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], columns=list("ABCD"))
    assert rank_ic(score, fwd).iloc[0] == pytest.approx(0.948683, abs=1e-5)


def test_rank_ic_drops_sparse_and_zero_variance_rows() -> None:
    score = pd.DataFrame(
        [
            [1.0, 2.0, np.nan, np.nan],
            [1.0, 2.0, 3.0, np.nan],
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 2.0, np.inf, 4.0],
        ],
        columns=list("ABCD"),
    )
    fwd = pd.DataFrame(
        [
            [4.0, 3.0, 2.0, 1.0],
            [4.0, 3.0, 2.0, 1.0],
            [1.0, 2.0, 3.0, 4.0],
            [1.0, 2.0, 3.0, 4.0],
        ],
        columns=list("ABCD"),
    )
    ic = rank_ic(score, fwd)
    assert math.isnan(ic.iloc[0])  # only two symbols finite
    assert ic.iloc[1] == pytest.approx(-1.0)  # three finite symbols
    assert math.isnan(ic.iloc[2])  # zero-variance score row
    assert ic.iloc[3] == pytest.approx(1.0)  # inf treated as missing


def test_rank_ic_single_symbol_pooled_fallback() -> None:
    score = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0]})
    fwd = pd.DataFrame({"A": [10.0, 20.0, 30.0, 40.0]})
    ic = rank_ic(score, fwd)
    assert len(ic) == 1
    assert ic.iloc[0] == pytest.approx(1.0)
    rev = pd.DataFrame({"A": [40.0, 30.0, 20.0, 10.0]})
    assert rank_ic(score, rev).iloc[0] == pytest.approx(-1.0)


def test_rank_ic_two_symbol_panel_pools() -> None:
    score = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [1.0, 2.0, 3.0]})
    assert len(rank_ic(score, score)) == 1
    assert rank_ic(score, score).iloc[0] == pytest.approx(1.0)


def test_ic_summary_math() -> None:
    vals = np.array([0.1, -0.05, 0.2])
    s = ic_summary(pd.Series(vals))
    mean = float(vals.mean())
    std = float(vals.std(ddof=1))
    assert s.n == 3
    assert s.mean == pytest.approx(mean)
    assert s.ir == pytest.approx(mean / std)
    assert s.t_stat == pytest.approx(mean / (std / np.sqrt(3)))
    assert s.hit_rate == pytest.approx(2.0 / 3.0)


def test_ic_summary_small_sample_and_degenerate_safety() -> None:
    one = ic_summary(pd.Series([0.5]))
    assert one.n == 1 and one.mean == pytest.approx(0.5)
    assert math.isnan(one.t_stat) and math.isnan(one.ir) and math.isnan(one.hit_rate)
    empty = ic_summary(pd.Series([np.nan]))
    assert empty.n == 0 and math.isnan(empty.mean)
    flat = ic_summary(pd.Series([0.2, 0.2, 0.2]))
    assert math.isnan(flat.t_stat) and math.isnan(flat.ir)
    assert flat.hit_rate == pytest.approx(1.0)


def test_intent_panels_respects_explicit_window() -> None:
    stamps = pd.date_range("2020-01-01", periods=6, freq="D")
    data = pd.DataFrame(
        [[10.0 + i] * 2 for i in range(len(stamps))],
        index=stamps,
        columns=pd.MultiIndex.from_product([("A", "B"), ["close"]]),
    )
    signals = tuple(
        TradeSignal(ActionType.long, sym, stamps[0], 10.0) for sym in ("A", "B")
    )
    score, close = intent_panels(
        data, IntentScope(("A", "B"), stamps[3], stamps[5]), signals
    )
    assert score.index.min() == stamps[3]
    assert close.index.min() == stamps[3]
    one_score, one_close = intent_panels(
        data, IntentScope(("A",), stamps[3], stamps[5]), signals
    )
    assert one_score.index.min() == stamps[3]
    assert one_close.index.min() == stamps[3]
