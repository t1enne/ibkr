"""Tests for the pure dashboard render helpers.

Every helper here is data-driven from a payload shaped like
``output.render_plot_json``: metrics scalars, per-symbol candle frames,
trades, equity curve and benchmark curves. The tests pin the display contract
(format per metric kind, closed-trade semantics for win rate / attribution,
graceful degradation on payloads without trades or curves).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.bt.dashboard.render import (
    all_metrics,
    build_chart,
    curve_stats_frame,
    derived_metrics,
    drawdown_series,
    equity_chart,
    equity_frame,
    filter_trades,
    fmt_metric,
    header_summary,
    metric_rows_frame,
    metrics_frame,
    plot_spec_frame,
    price_frame,
    symbol_stats_frame,
    trade_group_frame,
    trade_summary_rows,
    trades_for_frame,
    trades_table,
)

_TS = ("2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04")

_PLOT: dict[str, Any] = {
    "overlays": [
        {
            "name": "ema20",
            "style": "line",
            "panel": "price",
            "series": [[1_704_067_200_000, 100.0], [1_704_153_600_000, 101.0]],
        }
    ],
    "panels": [
        {
            "name": "mfi",
            "series": [[1_704_067_200_000, 30.0], [1_704_153_600_000, 55.0]],
            "hlines": [20.0, 80.0],
        }
    ],
    "markers": [
        {"ts": 1_704_067_200_000, "price": 100.0, "kind": "pivot_low"},
        {"ts": 1_704_153_600_000, "price": 99.0, "kind": "pivot_low"},
        {"ts": 1_704_240_000_000, "price": 103.0, "kind": "signal"},
    ],
    "legs": [
        {
            "a_ts": 1_704_067_200_000,
            "a_price": 100.0,
            "b_ts": 1_704_240_000_000,
            "b_price": 103.0,
            "kind": "div_long",
        }
    ],
    "profiles": [
        {
            "ts": 1_704_153_600_000,
            "bins": [[100.0, 10.0], [101.0, 20.0]],
            "poc": 101.0,
            "kind": "long",
        }
    ],
}

_BARS: list[list[Any]] = [
    ["2024-01-01 00:00:00", 100.0, 102.0, 99.0, 101.0, 1_000.0],
    ["2024-01-02 00:00:00", 101.0, 104.0, 100.0, 103.0, 1_200.0],
    ["2024-01-03 00:00:00", 103.0, 103.0, 98.0, 99.0, 900.0],
    ["2024-01-04 00:00:00", 99.0, 106.0, 99.0, 105.0, 1_500.0],
]


def _trade(
    symbol: str,
    position: str,
    pnl: float,
    status: str,
    close_reason: str | None,
    commission: float = 0.0,
    slippage: float = 0.0,
) -> dict[str, Any]:
    """One trade_json-shaped row."""
    closed = status == "closed"
    return {
        "position_id": f"{symbol}-{position}-{status}",
        "symbol": symbol,
        "position": position,
        "qty": 10.0,
        "entry_time": "2024-01-01 00:00:00",
        "entry_fill_time": "2024-01-01 00:00:00",
        "entry_price": 100.0,
        "stop_loss": 95.0,
        "take_profit": 110.0,
        "exit_time": "2024-01-03 00:00:00" if closed else None,
        "exit_price": 110.0 if closed else None,
        "last_price": 101.0,
        "pnl": pnl,
        "commission": commission,
        "slippage": slippage,
        "status": status,
        "close_reason": close_reason,
        "reason": "test",
        "interval": "1d",
    }


def _payload() -> dict[str, Any]:
    """Minimal but complete payload covering every render helper."""
    return {
        "metrics": {
            "total_return": 0.25,
            "annual_return": 0.12,
            "sharpe_ratio": 1.2345,
            "sortino_ratio": 1.5,
            "max_drawdown": -0.08,
            "rejected_trades": 0,
            "custom_metric": 7,
        },
        "total_trades": 3,
        "symbols": {
            "AAPL": [{"interval": "1d", "bars": _BARS, "plot": _PLOT}],
            "MSFT": [{"interval": "1d", "bars": _BARS}],
        },
        "trades": [
            _trade("AAPL", "long", 100.0, "closed", "take_profit", 2.0, 1.0),
            _trade("MSFT", "short", -50.0, "closed", "stop_loss", 1.0, 0.5),
            _trade("AAPL", "long", 0.0, "open", None),
        ],
        "equity_curve": [
            {"ts": ts, "equity": value}
            for ts, value in zip(_TS, (100.0, 120.0, 90.0, 130.0), strict=True)
        ],
        "benchmark_curves": {
            "SPY": [
                {"ts": ts, "equity": value}
                for ts, value in zip(_TS, (100.0, 110.0, 105.0, 120.0), strict=True)
            ]
        },
    }


def test_fmt_metric_formats_by_kind() -> None:
    assert fmt_metric("total_return", 0.1234) == "12.34%"
    assert fmt_metric("sharpe_ratio", 1.2345) == "1.234"
    assert fmt_metric("rejected_trades", 3) == "3"
    assert fmt_metric("net_pnl", -1234.5) == "-$1,234.50"
    assert fmt_metric("net_pnl", 500.0) == "$500.00"
    assert fmt_metric("some_unknown", 2.0) == "2.000"
    assert fmt_metric("total_return", None) == "\u2014"
    assert fmt_metric("total_return", "n/a") == "n/a"


def test_all_metrics_keeps_payload_order_appends_derived_and_unknown() -> None:
    rows = all_metrics(_payload())
    keys = [row.key for row in rows]
    assert keys[:5] == [
        "total_return",
        "annual_return",
        "sharpe_ratio",
        "sortino_ratio",
        "max_drawdown",
    ]
    assert "win_rate" in keys
    assert "custom_metric" in keys
    assert keys.index("win_rate") < keys.index("custom_metric")
    assert all("_" not in row.label for row in rows)
    by_key = {row.key: row for row in rows}
    assert by_key["custom_metric"].label == "Custom metric"
    assert by_key["rejected_trades"].display == "0"
    # One win, one loss, one open: the open trade must not dilute the win rate.
    assert by_key["win_rate"].display == "50.00%"
    assert by_key["net_pnl"].display == "$50.00"
    assert by_key["closed_trades"].display == "2"


def test_all_metrics_prefers_payload_over_derived_collisions() -> None:
    payload = _payload()
    payload["metrics"] = {
        "win_rate": 0.75,
        "net_pnl": -12.5,
        "closed_trades": 9,
    }
    rows = all_metrics(payload)
    by_key = {row.key: row for row in rows}
    assert len(rows) == len(by_key)
    assert by_key["win_rate"].display == "75.00%"
    assert by_key["net_pnl"].display == "-$12.50"
    assert by_key["closed_trades"].display == "9"


def test_trade_summary_rows_open_only_has_no_net_pnl() -> None:
    frame = pd.DataFrame(
        [
            {
                "symbol": "AAPL",
                "position": "long",
                "pnl": 5.0,
                "status": "open",
            }
        ]
    )
    rows = {row.key: row for row in trade_summary_rows(frame)}
    assert rows["net_pnl"].display == "\u2014"
    assert rows["trade_count"].display == "1"
    assert rows["closed_trades"].display == "0"


def test_figures_use_dark_theme() -> None:
    payload = _payload()
    frame = payload["symbols"]["AAPL"][0]
    price = price_frame(frame)
    trades = trades_for_frame(payload, "AAPL", "1d")
    figs = (
        equity_chart(payload),
        build_chart(price, trades),
        build_chart(price, trades, plot=frame["plot"], show_volume=True),
    )
    for fig in figs:
        layout = fig.layout
        assert layout.paper_bgcolor == "#0e1117"
        assert layout.plot_bgcolor == "#0e1117"
        assert layout.font.color == "#e6e8eb"
        assert layout.hoverlabel.bgcolor == "#262730"
        assert layout.hoverlabel.bordercolor == "#3b4252"
        assert layout.legend.font.color == "#e6e8eb"
        assert layout.xaxis.gridcolor == "#2a2f3a"
        assert layout.yaxis.gridcolor == "#2a2f3a"


def test_derived_metrics_without_trades() -> None:
    rows = {row.key: row for row in derived_metrics({"metrics": {}})}
    assert rows["win_rate"].display == "\u2014"
    assert rows["net_pnl"].display == "\u2014"
    assert rows["closed_trades"].display == "0"


def test_metrics_frame_columns() -> None:
    frame = metrics_frame(_payload())
    assert list(frame.columns) == ["Metric", "Value"]
    assert "Total return" in list(frame["Metric"])


def test_metric_rows_frame_preserves_order_and_fallbacks() -> None:
    rows = trade_summary_rows(
        pd.DataFrame(
            [{"symbol": "AAPL", "position": "long", "pnl": 5.0, "status": "open"}]
        )
    )
    frame = metric_rows_frame(rows)
    assert list(frame.columns) == ["Metric", "Value"]
    assert list(frame["Metric"]) == [row.label for row in rows]
    values = dict(zip(frame["Metric"], frame["Value"], strict=True))
    assert values["Net P&L"] == "\u2014"
    assert values["Trades"] == "1"
    assert values["Closed"] == "0"


def test_metric_rows_frame_empty_keeps_columns() -> None:
    frame = metric_rows_frame(())
    assert frame.empty
    assert list(frame.columns) == ["Metric", "Value"]


def test_drawdown_series_from_running_peak() -> None:
    equity = pd.Series(
        [100.0, 120.0, 90.0, 130.0], index=pd.date_range("2024-01-01", periods=4)
    )
    dd = drawdown_series(equity)
    assert [round(v, 6) for v in dd] == [0.0, 0.0, -0.25, 0.0]
    assert dd.empty or dd.iloc[0] == 0.0
    assert drawdown_series(pd.Series(dtype="float64")).empty


def test_equity_frame_aligns_strategy_and_benchmarks() -> None:
    frame = equity_frame(_payload())
    assert list(frame.columns) == ["Strategy", "SPY"]
    assert len(frame.index) == 4
    assert frame["Strategy"].iloc[-1] == 130.0
    assert frame["SPY"].iloc[-1] == 120.0


def test_curve_stats_frame_values() -> None:
    frame = curve_stats_frame(_payload())
    assert list(frame.columns) == [
        "Series",
        "Total return",
        "Max drawdown",
        "Final equity",
    ]
    rows = {row["Series"]: row for row in frame.to_dict("records")}
    assert rows["Strategy"]["Total return"] == "30.00%"
    assert rows["Strategy"]["Max drawdown"] == "-25.00%"
    assert rows["Strategy"]["Final equity"] == "$130.00"
    assert rows["SPY"]["Total return"] == "20.00%"
    assert rows["SPY"]["Max drawdown"] == "-4.55%"


def test_equity_chart_traces_and_empty_payload() -> None:
    fig = equity_chart(_payload())
    assert [trace.name for trace in fig.data] == ["Strategy", "SPY", "Drawdown"]
    assert fig.data[-1].yaxis == "y2"  # no vix key -> drawdown stays in row 2
    empty = equity_chart({})
    assert len(empty.data) == 0
    assert any("No equity curve" in a.text for a in empty.layout.annotations)


def test_equity_chart_inserts_vix_band_row_between_equity_and_drawdown() -> None:
    payload = _payload()
    payload["vix"] = [
        {"ts": ts, "vix": value}
        for ts, value in zip(_TS, (30.0, 20.0, 15.0, 10.0), strict=True)
    ]
    fig = equity_chart(payload)
    names = [trace.name for trace in fig.data]
    assert names == ["Strategy", "SPY", "VIX", "VIX band (pct<0.45)", "Drawdown"]
    assert fig.data[2].yaxis == "y2"  # vix in the new row 2
    assert fig.data[-1].yaxis == "y3"  # drawdown pushed to row 3
    shaded = fig.data[3].y
    assert list(pd.isna(shaded[:2])) == [True, True]  # no rank yet -> unshaded
    assert list(shaded[2:]) == [15.0, 10.0]  # band active from the 3rd print


def test_header_summary_digest() -> None:
    summary = header_summary(_payload())
    assert "AAPL" in summary
    assert "MSFT" in summary
    assert "3 trades" in summary
    assert "2024-01-01" in summary
    assert "benchmarks: SPY" in summary
    assert header_summary({}) == "No payload data."


def test_trades_table_keeps_extra_display_columns() -> None:
    frame = trades_table(_payload())
    for col in ("entry_fill_time", "stop_loss", "take_profit", "interval"):
        assert col in frame.columns
    assert len(frame) == 3


def test_symbol_stats_frame_uses_closed_trades_only() -> None:
    frame = symbol_stats_frame(_payload())
    rows = frame.to_dict("records")
    assert [row["Symbol"] for row in rows] == ["AAPL", "MSFT"]
    aapl, msft = rows
    assert aapl["Trades"] == 2
    assert aapl["Closed"] == 1
    assert aapl["Win rate"] == "100.00%"
    assert aapl["Net P&L"] == "$100.00"
    assert aapl["Avg P&L"] == "$100.00"
    assert msft["Net P&L"] == "-$50.00"
    assert msft["Win rate"] == "0.00%"


def test_trade_group_frame_by_position_and_close_reason() -> None:
    by_position = trade_group_frame(_payload(), by="position").to_dict("records")
    assert [row["Position"] for row in by_position] == ["long", "short"]
    assert by_position[0]["Closed"] == 1
    assert by_position[0]["Trades"] == 2
    by_reason = trade_group_frame(_payload(), by="close_reason").to_dict("records")
    assert {row["Close reason"] for row in by_reason} == {"take_profit", "stop_loss"}


def test_trade_summary_rows_closed_semantics() -> None:
    rows = {row.key: row for row in trade_summary_rows(trades_table(_payload()))}
    assert rows["net_pnl"].display == "$50.00"
    assert rows["trade_count"].display == "3"
    assert rows["closed_trades"].display == "2"
    assert rows["win_rate"].display == "50.00%"
    assert rows["avg_win"].display == "$100.00"
    assert rows["avg_loss"].display == "-$50.00"
    assert rows["profit_factor"].display == "2.000"
    assert rows["commission"].display == "$3.00"
    assert rows["slippage"].display == "$1.50"


def test_filter_trades_subsets_and_missing_columns() -> None:
    frame = trades_table(_payload())
    assert len(filter_trades(frame)) == 3
    assert len(filter_trades(frame, symbols=("AAPL",))) == 2
    assert len(filter_trades(frame, symbols=("AAPL",), statuses=("closed",))) == 1
    assert len(filter_trades(frame, symbols=("AAPL",), intervals=("1d",))) == 2
    assert filter_trades(frame, symbols=("NOPE",)).empty
    assert (
        filter_trades(frame, positions=("short",), close_reasons=("stop_loss",)).shape[
            0
        ]
        == 1
    )
    # A payload without closes carries no close_reason column at all.
    blank = filter_trades(trades_table({}), symbols=("AAPL",))
    assert blank.empty


def test_price_frame_and_trades_for_frame() -> None:
    payload = _payload()
    frame = payload["symbols"]["AAPL"][0]
    price = price_frame(frame)
    assert list(price.columns) == ["open", "high", "low", "close", "volume"]
    assert price.index.is_monotonic_increasing
    assert len(trades_for_frame(payload, "AAPL", "1d")) == 2
    assert trades_for_frame(payload, "AAPL", "1h").empty


def test_plot_spec_frame_summarizes_every_section() -> None:
    frame = plot_spec_frame(_payload()["symbols"]["AAPL"][0])
    records = frame.to_dict("records")
    assert [row["Section"] for row in records] == [
        "Overlay",
        "Panel",
        "Marker",
        "Marker",
        "Leg",
        "Profile",
    ]
    assert records[0]["Name"] == "ema20"
    assert records[0]["Points"] == 2
    assert records[1]["Details"] == "hlines: 20, 80"
    assert [row["Points"] for row in records[2:4]] == [2, 1]
    assert records[5]["Details"] == "poc: 101"
    assert plot_spec_frame({}).empty


def test_build_chart_bare_volume_and_panels() -> None:
    payload = _payload()
    frame = payload["symbols"]["AAPL"][0]
    price = price_frame(frame)
    trades = trades_for_frame(payload, "AAPL", "1d")
    bare = build_chart(price, trades)
    with_volume = build_chart(price, trades, show_volume=True)
    with_panels = build_chart(price, trades, plot=frame["plot"])
    both = build_chart(price, trades, plot=frame["plot"], show_volume=True)
    assert [trace.name for trace in bare.data] == ["OHLC", "open long", "close long"]
    assert len(with_volume.data) == len(bare.data) + 1
    assert with_volume.data[-1].name == "Volume"
    assert with_volume.layout.height > bare.layout.height
    # One sub-row per panel (plus one for volume when asked).
    assert "yaxis2" in with_panels.layout.to_plotly_json()
    assert "yaxis3" not in with_panels.layout.to_plotly_json()
    assert "yaxis3" in both.layout.to_plotly_json()


def test_empty_payload_helpers_do_not_raise() -> None:
    for payload in ({}, {"metrics": {}, "trades": []}):
        assert header_summary(payload)
        assert all_metrics(payload)
        assert metrics_frame(payload) is not None
        assert curve_stats_frame(payload).empty
        assert symbol_stats_frame(payload).empty
        assert trade_group_frame(payload, by="position").empty
        assert plot_spec_frame({}).empty
        assert equity_chart(payload) is not None
        rows = {row.key: row for row in trade_summary_rows(trades_table(payload))}
        assert rows["win_rate"].display == "\u2014"
        assert rows["profit_factor"].display == "\u2014"
        assert rows["net_pnl"].display == "\u2014"
