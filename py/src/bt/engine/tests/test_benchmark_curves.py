"""Regression test for ``build_benchmark_curves`` NaN poisoning.

Goal: a benchmark symbol that is missing a bar gets a NaN row in the union
index built by ``load_candles`` over ALL benchmark symbols. Before the fix,
nothing dropped those NaNs, so a single missing bar — especially one at the
final row — made ``bm_eq.iloc[-1]`` NaN and every return metric render ``nan``.

Method: feed a 2-symbol wide frame indexed by a union timestamp index where
symbol ``B`` is NaN both mid-window and on the final row. Assert the resulting
curve has no NaN, that its total return equals ``last_real/first_real - 1``
(normalisation anchored on the symbol's first REAL bar), and that the 50/50
composite is still produced from both symbols.
"""

import math

import numpy as np
import pandas as pd

from src.bt.engine.backtest import build_benchmark_curves
from src.bt.types import EngineWindow, StrategyConfig


def _wide_frame(
    a_close: list[float], b_close: list[float], idx: pd.DatetimeIndex
) -> pd.DataFrame:
    """Two symbols, ``close`` only, in the ``(symbol, field)`` column layout
    that ``load_candles`` returns."""
    return pd.DataFrame(
        {
            ("A", "close"): a_close,
            ("B", "close"): b_close,
        },
        index=idx,
    )


def _config() -> StrategyConfig:
    return StrategyConfig(
        name="bm-nan-regression",
        strategy_type="none",
        symbols=["A", "B"],
        initial_capital=100_000.0,
        commission=0.0,
        warmup="0d",
        trading_start="2025-01-01",
        trading_end="2025-01-02",
        bars=["1h"],
        strategy_params={},
        benchmark_symbols=["A", "B"],
    )


def test_benchmark_curve_drops_missing_bars_before_normalising() -> None:
    idx = pd.date_range("2025-01-01", periods=6, freq="h")
    # A is complete. B misses the bar at index 3 (mid) and the final bar (5),
    # which is exactly the shape that poisoned .iloc[-1] and .iloc[0].
    a_close = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]
    b_close = [50.0, 51.0, np.nan, 52.0, 53.0, np.nan]
    df = _wide_frame(a_close, b_close, idx)

    start, end = idx[0], idx[-1]
    window = EngineWindow(warmup_bars=0, test_start=start, test_end=end)
    curves = build_benchmark_curves(df, _config(), window)

    assert "A" in curves
    assert "B" in curves
    b = curves["B"]

    assert not b.isna().any(), f"B curve still has NaN: {b.tolist()}"

    # Anchored on B's first REAL bar (50.0), and ending on its last REAL bar
    # (53.0) — not on the NaN tail row.
    total_return = (b.iloc[-1] / b.iloc[0]) - 1.0
    expected = (53.0 / 50.0) - 1.0
    assert math.isfinite(total_return)
    assert total_return == expected

    # The composite still renders (both symbols present, >1 aligned row).
    assert "50/50" in curves
    assert not curves["50/50"].isna().any()
    assert len(curves["50/50"]) > 1
