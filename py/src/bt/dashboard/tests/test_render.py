from __future__ import annotations

from src.bt.dashboard.render import drawdown_series, equity_frame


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
