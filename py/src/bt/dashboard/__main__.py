"""Streamlit app over ``ibkr bt run --plot`` payloads.

Launched by ``src.bt.dashboard.launch_dashboard`` via
``python -m streamlit run <this file> -- <payload.json>``. Streamlit needs a
real module path, so the render logic lives in ``render.py`` and the payload
path arrives as ``sys.argv[1]``.
"""

from __future__ import annotations

import json
import sys
from typing import Any, cast

import pandas as pd
import streamlit as st

from src.bt.dashboard.render import (
    ChartOptions,
    TradeFilter,
    build_chart,
    curve_stats_frame,
    equity_chart,
    filter_trades,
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

_MONEY_COLS: tuple[str, ...] = ("pnl", "commission", "slippage")
_PRICE_COLS: tuple[str, ...] = (
    "qty",
    "entry_price",
    "exit_price",
    "stop_loss",
    "take_profit",
    "last_price",
)


def load_payload(path: str) -> dict[str, Any]:
    """Read a dashboard payload JSON file."""
    with open(path, encoding="utf-8") as fh:
        # Any: json.load is untyped; the payload shape is render.py's contract.
        return cast(dict[str, Any], json.load(fh))


def show_table(frame: pd.DataFrame, empty_msg: str = "Nothing to show.") -> None:
    """Render a frame, or an info line when it carries no rows."""
    if frame.empty:
        st.info(empty_msg)
        return
    st.dataframe(frame, width="stretch", hide_index=True)


def render_overview(payload: dict[str, Any]) -> None:
    """Equity/drawdown chart, all-metrics table, curve stats, per-symbol P&L."""
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Equity & drawdown")
        st.plotly_chart(equity_chart(payload), width="stretch")
    with right:
        st.subheader("All metrics")
        show_table(metrics_frame(payload), "No metrics recorded.")
    st.subheader("Benchmark comparison")
    show_table(curve_stats_frame(payload), "No curves recorded.")
    st.subheader("Per-symbol attribution")
    show_table(symbol_stats_frame(payload), "No trades recorded.")


def _pick_frame(payload: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """Symbol + interval selectors; default to the first frame carrying a plot spec."""
    frames_by_symbol: dict[str, list[dict[str, Any]]] = payload.get("symbols") or {}
    symbols = list(frames_by_symbol)
    if not symbols:
        st.warning("Payload carries no symbol candles.")
        return None
    default_symbol = next(
        (s for s in symbols if any(f.get("plot") for f in frames_by_symbol[s])),
        symbols[0],
    )
    symbol = st.selectbox("Symbol", symbols, index=symbols.index(default_symbol))
    frames = frames_by_symbol.get(symbol) or []
    if not frames:
        st.warning(f"No candle frames recorded for {symbol}.")
        return None
    intervals = [str(f.get("interval", "?")) for f in frames]
    default_idx = next((i for i, f in enumerate(frames) if f.get("plot")), 0)
    interval = st.selectbox("Interval", intervals, index=default_idx)
    return symbol, frames[intervals.index(interval)]


def render_chart_tab(payload: dict[str, Any]) -> None:
    """Price/volume chart for the chosen frame plus plot-spec and trade summaries."""
    picked = _pick_frame(payload)
    if picked is None:
        return
    symbol, frame = picked
    interval = str(frame.get("interval", "?"))
    st.subheader(f"{symbol} — {interval}")
    price = price_frame(frame)
    if price.empty:
        st.info("No candles for this symbol.")
    else:
        chart_trades = trades_for_frame(payload, symbol, interval)
        st.plotly_chart(
            build_chart(
                price,
                chart_trades,
                ChartOptions(plot=frame.get("plot"), show_volume=True),
            ),
            width="stretch",
        )
    spec = plot_spec_frame(frame)
    if spec.empty:
        st.info("No plot spec attached to this frame.")
    else:
        st.subheader("Plot spec")
        st.dataframe(spec, width="stretch", hide_index=True)
    frame_trades = filter_trades(
        trades_table(payload), TradeFilter(symbols=(symbol,), intervals=(interval,))
    )
    st.subheader(f"{symbol} trade summary")
    show_table(metric_rows_frame(trade_summary_rows(frame_trades)))


def _unique_values(frame: pd.DataFrame, col: str) -> list[str]:
    """Sorted unique non-null values of one trade column (empty when absent)."""
    if col not in frame.columns:
        return []
    return sorted({str(v) for v in frame[col].dropna().unique()})


def _trade_column_config(frame: pd.DataFrame) -> dict[str, Any]:
    """Money/price formats for the blotter; columns stay numeric so sorting works.

    Any: Streamlit's ``column_config`` mapping is loosely typed in its own API.
    """
    cfg: dict[str, Any] = {}
    for col in _MONEY_COLS:
        if col in frame.columns:
            cfg[col] = st.column_config.NumberColumn(format="$%.2f")
    for col in _PRICE_COLS:
        if col in frame.columns:
            cfg[col] = st.column_config.NumberColumn(format="%.2f")
    return cfg


def render_trades_tab(payload: dict[str, Any]) -> None:
    """Summary metrics, breakdown tables and the filtered trade blotter."""
    trades = trades_table(payload)
    if trades.empty:
        st.info("No trades recorded.")
        return
    show_table(metric_rows_frame(trade_summary_rows(trades)))
    filters = st.columns(4)
    symbols = filters[0].multiselect("Symbol", _unique_values(trades, "symbol"))
    positions = filters[1].multiselect("Position", _unique_values(trades, "position"))
    statuses = filters[2].multiselect("Status", _unique_values(trades, "status"))
    reasons = filters[3].multiselect(
        "Close reason", _unique_values(trades, "close_reason")
    )
    left, right = st.columns(2)
    with left:
        st.subheader("By close reason")
        show_table(trade_group_frame(payload, by="close_reason"), "No trades.")
    with right:
        st.subheader("By position")
        show_table(trade_group_frame(payload, by="position"), "No trades.")
    filtered = filter_trades(
        trades,
        TradeFilter(
            symbols=tuple(symbols),
            positions=tuple(positions),
            statuses=tuple(statuses),
            close_reasons=tuple(reasons),
        ),
    )
    st.subheader(f"Trades ({len(filtered)})")
    if filtered.empty:
        st.info("No trades match the filters.")
        return
    st.dataframe(
        filtered,
        width="stretch",
        hide_index=True,
        column_config=_trade_column_config(filtered),
    )


def main(argv: list[str]) -> None:
    """Entry point: header, then the Overview/Chart/Trades tabs."""
    st.set_page_config(page_title="Backtest results", layout="wide")
    if not argv:
        st.error("No payload path given. Launch with:\n\n  ibkr bt run <cfg> --plot")
        st.stop()
    payload = load_payload(argv[0])
    st.title("Backtest results")
    st.caption(header_summary(payload))
    overview, chart, trades = st.tabs(["Overview", "Chart", "Trades"])
    with overview:
        render_overview(payload)
    with chart:
        render_chart_tab(payload)
    with trades:
        render_trades_tab(payload)


if __name__ == "__main__":
    main(sys.argv[1:])
