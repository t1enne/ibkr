from __future__ import annotations

import pandas as pd

from src.bt.dashboard.render import build_chart, drawdown_series, equity_frame


def test_equity_frame_and_drawdown_series() -> None:
    ts = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
    eq = (100.0, 120.0, 90.0, 130.0)
    spy = (100.0, 110.0, 105.0, 120.0)
    payload = {
        "equity_curve": [{"ts": t, "equity": v} for t, v in zip(ts, eq)],
        "benchmark_curves": {"SPY": [{"ts": t, "equity": v} for t, v in zip(ts, spy)]},
    }
    frame = equity_frame(payload)
    assert list(frame.columns) == ["Strategy", "SPY"] and len(frame.index) == 4
    assert frame["Strategy"].iloc[-1] == 130.0 and frame["SPY"].iloc[-1] == 120.0
    dd = [round(v, 6) for v in drawdown_series(frame["Strategy"])]
    assert dd == [0.0, 0.0, -0.25, 0.0]


def test_open_marker_lands_on_entry_fill_bar() -> None:
    price = pd.DataFrame(
        {
            "open": [10.0, 11.0],
            "high": [10.5, 11.5],
            "low": [9.5, 10.5],
            "close": [10.2, 11.2],
            "volume": [100.0, 100.0],
        },
        index=pd.to_datetime(["2024-01-02", "2024-01-03"]),
    )
    trades = pd.DataFrame(
        {
            "position": ["long"],
            "entry_time": ["2024-01-02"],
            "entry_fill_time": ["2024-01-03"],
            "entry_price": [11.0],
            "exit_time": [None],
            "exit_price": [None],
        }
    )
    fig = build_chart(price, trades)
    trace = next(t for t in fig.data if t.name == "open long")
    assert pd.Timestamp(trace.x[0]) == pd.Timestamp("2024-01-03")
