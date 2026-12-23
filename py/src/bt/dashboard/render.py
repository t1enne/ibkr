"""Pure rendering helpers for the backtest dashboard.

Kept free of Streamlit so the chart/table builders stay testable in isolation.
Every helper takes the JSON payload produced by ``output.render_plot_json`` (or
a frame derived from it) and returns a plain DataFrame, figure or string.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, cast

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.indicators.macro.vix_band import VIX_BAND_LO, band_active

# Any: the payload is raw JSON from ``output.render_plot_json`` — its values
# stay untyped until a helper narrows them (scalars, lists, nested dicts).
Payload = dict[str, Any]

# Marker glyphs:
#   open long  -> green up-triangle   (▲)     close long  -> red flag   (⚑)
#   open short -> red down-triangle   (▼)     close short -> green flag (⚑)
# Candle up/down theme is grey (light vs dark); markers stay colored.
_GREEN = "#22c55e"
_RED = "#f85149"
_GREY_LIGHT = "#cfd3d5"  # rising candles
_GREY_DARK = "#6b7280"  # falling candles (kept readable on dark)
_ACCENT = "#58a6ff"  # strategy equity line
_VIX_LINE = "#94a3b8"  # muted VIX level line (band row)
_VIX_BAND_FILL = "rgba(245, 158, 11, 0.22)"  # amber shade over derisked bars
_BENCH_COLORS = ("#a78bfa", "#f59e0b", "#38bdf8", "#94a3b8")
_GRID = "#2a2f3a"  # dark gridlines
_INK = "#e6e8eb"  # primary text on dark
_BG = "#0e1117"  # Streamlit dark page background
_HOVER_BG = "#262730"  # Streamlit dark secondary background
_HOVER_BORDER = "#3b4252"
_FONT_FAMILY = "Inter, -apple-system, Segoe UI, sans-serif"
_EM_DASH = "\u2014"  # "undefined value" in every display table

type MetricKind = Literal["pct", "ratio", "int", "money"]


@dataclass(frozen=True)
class MetricFmt:
    """Display spec for one metric: payload/derived key, label, value kind."""

    key: str
    label: str
    kind: MetricKind


@dataclass(frozen=True)
class MetricRow:
    """One formatted metric ready for a card or a table row."""

    key: str
    label: str
    display: str
    raw: float | None


# Curated order/labels for the scalar ``metrics`` block; unknown payload keys
# are appended by ``all_metrics`` so new engine metrics show up automatically.
_METRIC_SPECS: tuple[MetricFmt, ...] = (
    MetricFmt("total_return", "Total return", "pct"),
    MetricFmt("annual_return", "Annual return", "pct"),
    MetricFmt("annual_volatility", "Annual volatility", "pct"),
    MetricFmt("sharpe_ratio", "Sharpe ratio", "ratio"),
    MetricFmt("sortino_ratio", "Sortino ratio", "ratio"),
    MetricFmt("calmar_ratio", "Calmar ratio", "ratio"),
    MetricFmt("max_drawdown", "Max drawdown", "pct"),
    MetricFmt("alpha", "Alpha", "ratio"),
    MetricFmt("beta", "Beta", "ratio"),
    MetricFmt("skewness", "Skewness", "ratio"),
    MetricFmt("kurtosis", "Kurtosis", "ratio"),
    MetricFmt("stability", "Stability", "ratio"),
    MetricFmt("omega_ratio", "Omega ratio", "ratio"),
    MetricFmt("capital_utilization", "Capital utilization", "pct"),
    MetricFmt("rejected_trades", "Rejected trades", "int"),
    MetricFmt("scaled_trades", "Scaled trades", "int"),
)

# Keys derived from ``trades`` (closed-trade semantics, matching metrics.py).
_DERIVED_SPECS: tuple[MetricFmt, ...] = (
    MetricFmt("win_rate", "Win rate", "pct"),
    MetricFmt("closed_trades", "Closed trades", "int"),
    MetricFmt("net_pnl", "Net P&L", "money"),
)

# Trade-blotter summary; shares win_rate/closed_trades/net_pnl kinds above.
_TRADE_SUMMARY_SPECS: tuple[MetricFmt, ...] = (
    MetricFmt("net_pnl", "Net P&L", "money"),
    MetricFmt("trade_count", "Trades", "int"),
    MetricFmt("closed_trades", "Closed", "int"),
    MetricFmt("win_rate", "Win rate", "pct"),
    MetricFmt("avg_win", "Avg win", "money"),
    MetricFmt("avg_loss", "Avg loss", "money"),
    MetricFmt("profit_factor", "Profit factor", "ratio"),
    MetricFmt("commission", "Commission", "money"),
    MetricFmt("slippage", "Slippage", "money"),
)

_SPEC_BY_KEY: dict[str, MetricFmt] = {
    spec.key: spec for spec in (*_METRIC_SPECS, *_DERIVED_SPECS, *_TRADE_SUMMARY_SPECS)
}

_STRATEGY_COL = "Strategy"
_CURVE_STAT_COLS: tuple[str, ...] = (
    "Series",
    "Total return",
    "Max drawdown",
    "Final equity",
)
_PLOT_SPEC_COLS: tuple[str, ...] = ("Section", "Name", "Style", "Points", "Details")

_TRADE_COLS: tuple[str, ...] = (
    "symbol",
    "position",
    "qty",
    "entry_time",
    "entry_fill_time",
    "entry_price",
    "stop_loss",
    "take_profit",
    "exit_time",
    "exit_price",
    "pnl",
    "commission",
    "slippage",
    "close_reason",
    "status",
    "reason",
    "interval",
)


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def _fmt_pct(value: float | None) -> str:
    """Percent with two decimals, em dash when undefined."""
    return _EM_DASH if value is None else f"{value:.2%}"


def _fmt_ratio(value: float | None) -> str:
    """Plain ratio with three decimals, em dash when undefined."""
    return _EM_DASH if value is None else f"{value:.3f}"


def _fmt_int(value: float | None) -> str:
    """Thousands-separated integer, em dash when undefined."""
    return _EM_DASH if value is None else f"{round(value):,}"


def _fmt_money(value: float | None) -> str:
    """Signed dollars with two decimals, em dash when undefined."""
    if value is None:
        return _EM_DASH
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.2f}"


_FORMATTERS: dict[MetricKind, Callable[[float | None], str]] = {
    "pct": _fmt_pct,
    "ratio": _fmt_ratio,
    "int": _fmt_int,
    "money": _fmt_money,
}


def _raw_float(value: Any) -> float | None:
    """Payload scalar as a float, or None when it is not numeric."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def fmt_metric(key: str, value: Any) -> str:
    """Format a metric value for display; unknown keys fall back to a 3-decimal ratio."""
    if value is None:
        return _EM_DASH
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    spec = _SPEC_BY_KEY.get(key)
    kind: MetricKind = spec.kind if spec else "ratio"
    return _FORMATTERS[kind](float(value))


def _label(key: str) -> str:
    """Human label for a key that has no display spec (`foo_bar` -> `Foo bar`)."""
    return key.replace("_", " ").capitalize()


def _row(spec: MetricFmt, value: Any) -> MetricRow:
    """One MetricRow: ``display`` via fmt_metric, ``raw`` when numeric."""
    return MetricRow(
        spec.key, spec.label, fmt_metric(spec.key, value), _raw_float(value)
    )


# ---------------------------------------------------------------------------
# Metric tables
# ---------------------------------------------------------------------------


def _closed(frame: pd.DataFrame) -> pd.DataFrame:
    """Closed trades only — the win-rate / P&L denominator used by metrics.py."""
    if frame.empty or "status" not in frame.columns:
        return frame.iloc[0:0]
    return frame[frame["status"] == "closed"]


def _pnl(frame: pd.DataFrame) -> pd.Series:
    """Numeric P&L column, or an empty float Series when the payload has none."""
    if frame.empty or "pnl" not in frame.columns:
        return pd.Series(dtype="float64")
    return pd.to_numeric(frame["pnl"], errors="coerce").fillna(0.0)


def trades_table(payload: Payload) -> pd.DataFrame:
    """All trades as a DataFrame, keeping the display columns the payload carries."""
    rows = payload.get("trades") or []
    if not rows:
        return pd.DataFrame(columns=list(_TRADE_COLS))
    keys = set().union(*(row.keys() for row in rows))
    return pd.DataFrame(rows, columns=[c for c in _TRADE_COLS if c in keys])


def derived_metrics(payload: Payload) -> tuple[MetricRow, ...]:
    """Win rate, closed count and net P&L derived from ``trades`` (closed only)."""
    closed = _closed(trades_table(payload))
    pnl = _pnl(closed)
    n = len(closed)
    values: dict[str, float | None] = {
        "win_rate": int((pnl > 0).sum()) / n if n else None,
        "closed_trades": float(n),
        "net_pnl": float(pnl.sum()) if n else None,
    }
    return tuple(_row(spec, values[spec.key]) for spec in _DERIVED_SPECS)


def all_metrics(payload: Payload) -> tuple[MetricRow, ...]:
    """Curated payload metrics, then derived (payload fallback), then unknown keys."""
    metrics: dict[str, Any] = payload.get("metrics") or {}
    rows = [
        _row(spec, metrics[spec.key]) for spec in _METRIC_SPECS if spec.key in metrics
    ]
    derived = {row.key: row for row in derived_metrics(payload)}
    rows += [
        _row(spec, metrics[spec.key]) if spec.key in metrics else derived[spec.key]
        for spec in _DERIVED_SPECS
    ]
    seen = {row.key for row in rows}
    for key, value in metrics.items():
        if key not in seen:
            rows.append(
                MetricRow(key, _label(key), fmt_metric(key, value), _raw_float(value))
            )
    return tuple(rows)


def metric_rows_frame(rows: tuple[MetricRow, ...]) -> pd.DataFrame:
    """Two-column Metric/Value table over any metric row tuple, order preserved."""
    return pd.DataFrame(
        [(row.label, row.display) for row in rows],
        columns=["Metric", "Value"],
    )


def metrics_frame(payload: Payload) -> pd.DataFrame:
    """Two-column Metric/Value table over every metric row."""
    return metric_rows_frame(all_metrics(payload))


# ---------------------------------------------------------------------------
# Equity / benchmarks
# ---------------------------------------------------------------------------


def _curve_series(points: list[dict[str, Any]], key: str = "equity") -> pd.Series:
    """``[{"ts", key}]`` points -> float Series indexed by timestamp."""
    if not points:
        return pd.Series(dtype="float64", index=pd.DatetimeIndex([], name="ts"))
    ts = pd.to_datetime([p["ts"] for p in points])
    return pd.Series([float(p[key]) for p in points], index=ts).sort_index()


def vix_series(payload: Payload) -> pd.Series:
    """VIX level series from the payload's optional ``vix`` points (may be empty)."""
    return _curve_series(payload.get("vix") or [], "vix")


def equity_frame(payload: Payload) -> pd.DataFrame:
    """Strategy equity plus every benchmark curve, aligned on one timestamp index."""
    curves: dict[str, pd.Series] = {
        _STRATEGY_COL: _curve_series(payload.get("equity_curve") or [])
    }
    for symbol, points in (payload.get("benchmark_curves") or {}).items():
        curves[str(symbol)] = _curve_series(points or [])
    return pd.DataFrame(curves).dropna(how="all").sort_index()


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Fractional drawdown from the running peak (0 at a new high)."""
    series = equity.astype("float64")
    if series.empty:
        return series
    return (series / series.cummax() - 1.0).rename(equity.name)


def header_summary(payload: Payload) -> str:
    """One-line payload digest: symbols, trade count, date range, benchmarks."""
    symbols = tuple((payload.get("symbols") or {}).keys())
    trades = payload.get("trades")
    n_trades = len(trades) if trades is not None else payload.get("total_trades")
    frame = equity_frame(payload)
    parts: list[str] = []
    if symbols:
        head = ", ".join(symbols[:4])
        parts.append(head + (f" +{len(symbols) - 4}" if len(symbols) > 4 else ""))
    if n_trades is not None:
        parts.append(f"{int(n_trades)} trades")
    if not frame.empty:
        parts.append(f"{frame.index[0]:%Y-%m-%d} \u2192 {frame.index[-1]:%Y-%m-%d}")
    benchmarks = [str(c) for c in frame.columns if c != _STRATEGY_COL]
    if benchmarks:
        parts.append("benchmarks: " + ", ".join(benchmarks))
    return " \u00b7 ".join(parts) if parts else "No payload data."


def curve_stats_frame(payload: Payload) -> pd.DataFrame:
    """Per-curve total return, max drawdown and final equity (display strings)."""
    frame = equity_frame(payload)
    rows: list[dict[str, str]] = []
    for col in frame.columns:
        series = frame[col].dropna()
        if series.empty:
            continue
        first, last = float(series.iloc[0]), float(series.iloc[-1])
        rows.append(
            {
                "Series": str(col),
                "Total return": _fmt_pct(last / first - 1.0 if first else None),
                "Max drawdown": _fmt_pct(float(drawdown_series(series).min())),
                "Final equity": _fmt_money(last),
            }
        )
    return pd.DataFrame(rows, columns=list(_CURVE_STAT_COLS))


def _add_equity_traces(fig: go.Figure, frame: pd.DataFrame) -> None:
    """Strategy (accent) plus one coloured line per benchmark, in row 1."""
    colors = (_ACCENT, *_BENCH_COLORS)
    for i, col in enumerate(frame.columns):
        series = frame[col].dropna()
        if series.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=series.index,
                y=series,
                mode="lines",
                name=str(col),
                line={
                    "color": colors[i % len(colors)],
                    "width": 2.6 if i == 0 else 1.6,
                },
            ),
            row=1,
            col=1,
        )


def _add_drawdown(fig: go.Figure, frame: pd.DataFrame, row: int = 2) -> None:
    """Strategy drawdown area in ``row``."""
    if _STRATEGY_COL not in frame.columns:
        return
    dd = drawdown_series(frame[_STRATEGY_COL].dropna())
    if dd.empty:
        return
    fig.add_trace(
        go.Scatter(
            x=dd.index,
            y=dd,
            mode="lines",
            name="Drawdown",
            line={"color": _RED, "width": 1.2},
            fill="tozeroy",
            fillcolor="rgba(230, 69, 69, 0.18)",
            showlegend=False,
        ),
        row=row,
        col=1,
    )


def _add_vix_band(fig: go.Figure, vix: pd.Series) -> None:
    """VIX level line in row 2 with the low-vol derisk periods shaded.

    The shade is a second trace of the same series masked to band-active bars, so
    the marked periods are the ones sizing de-risked (``band_active``).
    """
    active = band_active(vix.to_numpy(dtype=float))
    shaded = vix.where(pd.Series(active, index=vix.index))
    fig.add_trace(
        go.Scatter(
            x=vix.index,
            y=vix,
            mode="lines",
            name="VIX",
            line={"color": _VIX_LINE, "width": 1.4},
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=shaded.index,
            y=shaded,
            mode="lines",
            name=f"VIX band (pct<{VIX_BAND_LO:g})",
            line={"color": _VIX_LINE, "width": 1.2},
            fill="tozeroy",
            fillcolor=_VIX_BAND_FILL,
        ),
        row=2,
        col=1,
    )


def equity_chart(payload: Payload) -> go.Figure:
    """Equity curves above the VIX band row (when the payload carries VIX) and drawdown."""
    frame = equity_frame(payload)
    vix = vix_series(payload)
    has_vix = not vix.empty
    rows = 3 if has_vix else 2
    fig = make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[3, 1, 1] if has_vix else [3, 1],
    )
    if frame.empty:
        fig.add_annotation(text="No equity curve recorded.", showarrow=False)
        return _apply_theme(fig, height=520)
    dd_row = rows
    _add_equity_traces(fig, frame)
    if has_vix:
        _add_vix_band(fig, vix)
        fig.update_yaxes(tickformat=".0f", row=2, col=1)
    _add_drawdown(fig, frame, dd_row)
    fig.update_yaxes(tickformat=",.0f", row=1, col=1)
    fig.update_yaxes(tickformat=".0%", row=dd_row, col=1)
    return _apply_theme(fig, height=560 if has_vix else 520)


# ---------------------------------------------------------------------------
# Trade tables
# ---------------------------------------------------------------------------


def _col_sum(frame: pd.DataFrame, col: str) -> float:
    """Sum of a numeric trade column, 0.0 when absent."""
    if frame.empty or col not in frame.columns:
        return 0.0
    return float(pd.to_numeric(frame[col], errors="coerce").fillna(0.0).sum())


def trade_summary_rows(frame: pd.DataFrame) -> tuple[MetricRow, ...]:
    """P&L, win-rate and cost summary over a trades frame (closed-trade semantics)."""
    closed = _closed(frame)
    pnl = _pnl(closed)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    gross_win, gross_loss = float(wins.sum()), float(-losses.sum())
    values: dict[str, float | None] = {
        "net_pnl": float(pnl.sum()) if len(closed) else None,
        "trade_count": float(len(frame)),
        "closed_trades": float(len(closed)),
        "win_rate": float((pnl > 0).sum()) / len(closed) if len(closed) else None,
        "avg_win": float(wins.mean()) if not wins.empty else None,
        "avg_loss": float(losses.mean()) if not losses.empty else None,
        "profit_factor": gross_win / gross_loss if gross_loss > 0 else None,
        "commission": _col_sum(frame, "commission"),
        "slippage": _col_sum(frame, "slippage"),
    }
    return tuple(_row(spec, values[spec.key]) for spec in _TRADE_SUMMARY_SPECS)


@dataclass(frozen=True)
class _GroupTotals:
    """One group's count/closed/net/wins aggregate for a formatted row."""

    trades: int
    closed: int
    net: float
    wins: float


def _group_row(
    label_col: str, label: str, totals: _GroupTotals
) -> dict[str, str | int]:
    """One formatted group row: counts, closed win rate, net and average P&L."""
    return {
        label_col: label,
        "Trades": totals.trades,
        "Closed": totals.closed,
        "Win rate": _fmt_pct(totals.wins / totals.closed if totals.closed else None),
        "Net P&L": _fmt_money(totals.net),
        "Avg P&L": _fmt_money(totals.net / totals.closed if totals.closed else None),
    }


def _group_stats(frame: pd.DataFrame, by: str, label_col: str) -> pd.DataFrame:
    """Group trades by ``by``: totals, closed win rate and P&L per group."""
    cols = [label_col, "Trades", "Closed", "Win rate", "Net P&L", "Avg P&L"]
    if frame.empty or by not in frame.columns:
        return pd.DataFrame(columns=cols)
    closed = _closed(frame)
    grouped = closed.assign(_pnl=_pnl(closed))
    closed_n = grouped[by].value_counts()
    net_pnl = grouped.groupby(by)["_pnl"].sum()
    wins = (grouped["_pnl"] > 0).groupby(grouped[by]).sum()
    stats = [
        (
            str(key),
            int(total),
            int(closed_n.get(key, 0)),
            float(net_pnl.get(key, 0.0)),
            float(wins.get(key, 0.0)),
        )
        for key, total in frame[by].value_counts().items()
    ]
    stats.sort(key=lambda row: abs(row[3]), reverse=True)
    rows = [
        _group_row(label_col, label, _GroupTotals(trades, n, net, win))
        for label, trades, n, net, win in stats
    ]
    return pd.DataFrame(rows, columns=cols)


def symbol_stats_frame(payload: Payload) -> pd.DataFrame:
    """Per-symbol attribution from closed trades, biggest P&L move first."""
    return _group_stats(trades_table(payload), "symbol", "Symbol")


def trade_group_frame(
    payload: Payload, *, by: Literal["close_reason", "position"]
) -> pd.DataFrame:
    """Trades grouped by ``close_reason`` or ``position``, biggest P&L move first."""
    label_col = "Close reason" if by == "close_reason" else "Position"
    return _group_stats(trades_table(payload), by, label_col)


@dataclass(frozen=True)
class TradeFilter:
    """The dashboard blotter's per-column allowlists (empty = leave alone)."""

    symbols: tuple[str, ...] = ()
    positions: tuple[str, ...] = ()
    statuses: tuple[str, ...] = ()
    close_reasons: tuple[str, ...] = ()
    intervals: tuple[str, ...] = ()


def filter_trades(
    frame: pd.DataFrame, spec: TradeFilter = TradeFilter()
) -> pd.DataFrame:
    """Subset a trades frame; an empty tuple means "leave this column alone"."""
    masks: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("symbol", spec.symbols),
        ("position", spec.positions),
        ("status", spec.statuses),
        ("close_reason", spec.close_reasons),
        ("interval", spec.intervals),
    )
    out = frame
    for col, allowed in masks:
        if not allowed:
            continue
        if col not in out.columns:
            return out.iloc[0:0]
        out = out[out[col].isin(allowed)]
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------


def price_frame(frame: dict[str, Any]) -> pd.DataFrame:
    """Timestamp-indexed OHLCV frame from one symbol's bars."""
    price = pd.DataFrame(
        frame["bars"],
        columns=["ts", "open", "high", "low", "close", "volume"],
    )
    price["ts"] = pd.to_datetime(price["ts"])
    return price.sort_values("ts").set_index("ts")


def trades_for_frame(payload: Payload, symbol: str, interval: str) -> pd.DataFrame:
    """Trades for one symbol/interval pairing (columns used by the chart glyphs)."""
    cols = [
        "symbol",
        "position",
        "qty",
        "entry_time",
        "entry_fill_time",
        "entry_price",
        "exit_time",
        "exit_price",
    ]
    rows = [
        t
        for t in payload.get("trades", [])
        if t.get("symbol") == symbol and t.get("interval") == interval
    ]
    return pd.DataFrame(rows, columns=cols)


@dataclass(frozen=True)
class _SpecRow:
    """One plot-spec summary row's raw fields."""

    section: str
    name: str
    style: str
    points: int
    details: str


def _spec_row(row: _SpecRow) -> dict[str, str | int]:
    """One plot-spec summary row."""
    return {
        "Section": row.section,
        "Name": row.name,
        "Style": row.style,
        "Points": row.points,
        "Details": row.details,
    }


def _count_rows(
    section: str, items: list[dict[str, Any]]
) -> list[dict[str, str | int]]:
    """One row per ``kind`` with its point count (markers, legs)."""
    counts: dict[str, int] = {}
    for item in items:
        kind = str(item.get("kind", section.lower()))
        counts[kind] = counts.get(kind, 0) + 1
    return [
        _spec_row(_SpecRow(section, kind, "glyph", n, "")) for kind, n in counts.items()
    ]


def plot_spec_frame(frame: dict[str, Any]) -> pd.DataFrame:
    """Summarize a frame's ``plot`` spec: one row per overlay/panel/kind/profile."""
    spec = frame.get("plot") or {}
    rows: list[dict[str, str | int]] = []
    for ov in spec.get("overlays") or []:
        rows.append(
            _spec_row(
                _SpecRow(
                    "Overlay",
                    str(ov.get("name", "overlay")),
                    str(ov.get("style", "line")),
                    len(ov.get("series") or []),
                    f"panel: {ov.get('panel', 'price')}",
                )
            )
        )
    for panel in spec.get("panels") or []:
        hlines = (
            ", ".join(f"{float(h):g}" for h in panel.get("hlines") or []) or _EM_DASH
        )
        rows.append(
            _spec_row(
                _SpecRow(
                    "Panel",
                    str(panel.get("name", "panel")),
                    "line",
                    len(panel.get("series") or []),
                    f"hlines: {hlines}",
                )
            )
        )
    rows += _count_rows("Marker", spec.get("markers") or [])
    rows += _count_rows("Leg", spec.get("legs") or [])
    for prof in spec.get("profiles") or []:
        rows.append(
            _spec_row(
                _SpecRow(
                    "Profile",
                    str(prof.get("kind", "profile")),
                    "bins",
                    len(prof.get("bins") or []),
                    f"poc: {float(prof.get('poc', 0.0)):g}",
                )
            )
        )
    return pd.DataFrame(rows, columns=list(_PLOT_SPEC_COLS))


def _apply_theme(fig: go.Figure, *, height: int) -> go.Figure:
    """One shared dark look for every dashboard figure (font, grid, legend, hover)."""
    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        font={"family": _FONT_FAMILY, "size": 12, "color": _INK},
        hovermode="x unified",
        hoverlabel={
            "bgcolor": _HOVER_BG,
            "bordercolor": _HOVER_BORDER,
            "font": {"family": _FONT_FAMILY, "size": 12, "color": _INK},
        },
        xaxis_rangeslider_visible=False,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
            "bgcolor": "rgba(0, 0, 0, 0)",
            "font": {"color": _INK},
        },
        paper_bgcolor=_BG,
        plot_bgcolor=_BG,
    )
    fig.update_xaxes(
        gridcolor=_GRID,
        zeroline=False,
        linecolor=_GRID,
        tickfont={"color": _INK},
        title_font={"color": _INK},
    )
    fig.update_yaxes(
        gridcolor=_GRID,
        zeroline=False,
        linecolor=_GRID,
        tickfont={"color": _INK},
        title_font={"color": _INK},
    )
    return fig


@dataclass(frozen=True)
class ChartOptions:
    """Optional overlays for :func:`build_chart`: plot spec and volume row."""

    plot: dict[str, Any] | None = None
    show_volume: bool = False


def build_chart(
    price: pd.DataFrame,
    trades: pd.DataFrame,
    options: ChartOptions = ChartOptions(),
) -> go.Figure:
    """OHLC candles + open/close trade glyphs for one symbol/interval.

    ``options.plot`` is an optional declarative spec (as serialized by
    ``output.render_plot_json``): overlays, markers, legs and oscillator panels.
    ``options.show_volume`` adds a volume sub-row under the price pane. With
    neither, the bare single-pane figure is reproduced exactly.
    """
    panels = (options.plot or {}).get("panels") or []
    if panels or options.show_volume:
        return _build_with_panels(price, trades, options)
    fig = go.Figure()
    _add_candles(fig, price)
    _add_open_markers(fig, trades)
    _add_close_markers(fig, trades)
    _add_plot_artifacts(fig, _PricePane(price=price), options.plot)
    return _apply_theme(fig, height=560)


@dataclass(frozen=True)
class _PricePane:
    """Price frame plus the subplot row it lives in (``None`` = bare figure)."""

    price: pd.DataFrame
    row: int | None = None


def _add_volume(fig: go.Figure, price: pd.DataFrame, row: int) -> None:
    """Volume bars for the price frame, in the candle grey."""
    if "volume" not in price.columns:
        return
    fig.add_trace(
        go.Bar(
            x=price.index,
            y=price["volume"],
            name="Volume",
            marker_color=_GREY_LIGHT,
            opacity=0.6,
        ),
        row=row,
        col=1,
    )


def _build_with_panels(
    price: pd.DataFrame,
    trades: pd.DataFrame,
    options: ChartOptions,
) -> go.Figure:
    """Price row + optional volume row + one sub-row per oscillator panel."""
    plot = options.plot
    show_volume = options.show_volume
    spec = plot or {}
    panels = spec.get("panels") or []
    extra = (1 if show_volume else 0) + len(panels)
    # Price row weighs 3x each sub-row so the price pane keeps most of the height;
    # each extra row adds its own slice on top of the bare 560px figure.
    fig = make_subplots(
        rows=1 + extra,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[3] + [1] * extra,
    )
    _add_candles(fig, price, row=1)
    _add_open_markers(fig, trades, row=1)
    _add_close_markers(fig, trades, row=1)
    _add_plot_artifacts(fig, _PricePane(price=price, row=1), spec)
    if show_volume:
        _add_volume(fig, price, row=2)
    for offset, panel in enumerate(panels):
        r = 2 + (1 if show_volume else 0) + offset
        xs, ys = _series_xy(panel.get("series", []))
        fig.add_trace(
            go.Scatter(x=xs, y=ys, mode="lines", name=panel.get("name", "panel")),
            row=r,
            col=1,
        )
        for hline in panel.get("hlines", []):
            fig.add_hline(y=float(hline), row=r, col=1, line_dash="dot")
    return _apply_theme(fig, height=560 + 112 * extra)


def _add_candles(fig: go.Figure, price: pd.DataFrame, row: int | None = None) -> None:
    """Grey OHLC candles (the price row of any layout)."""
    trace = go.Candlestick(
        x=price.index,
        open=price["open"],
        high=price["high"],
        low=price["low"],
        close=price["close"],
        name="OHLC",
        increasing_line_color=_GREY_LIGHT,
        decreasing_line_color=_GREY_DARK,
        increasing_fillcolor=_GREY_LIGHT,
        decreasing_fillcolor=_GREY_DARK,
    )
    if row is None:
        fig.add_trace(trace)
    else:
        fig.add_trace(trace, row=row, col=1)


def _series_xy(
    series: list[list[float]],
) -> tuple[pd.DatetimeIndex, list[float]]:
    """``[[ms_epoch, value], ...]`` -> (timestamps, values) for plotly."""
    xs = pd.to_datetime([int(ms_val) for ms_val, _ in series], unit="ms")
    ys = [float(val) for _, val in series]
    return xs, ys


def _add_plot_artifacts(
    fig: go.Figure,
    pane: _PricePane,
    plot: dict[str, Any] | None,
) -> None:
    """Overlays + pivot/divergence markers + legs from a serialized plot spec."""
    if not plot:
        return
    _add_overlays(fig, plot.get("overlays", []), pane)
    _add_markers(fig, plot.get("markers", []), row=pane.row)
    _add_legs(fig, plot.get("legs", []), row=pane.row)
    _add_profiles(fig, plot.get("profiles", []), pane)


def _add_trace(
    fig: go.Figure, trace: go.Scatter | go.Bar, row: int | None = None
) -> None:
    """Add a trace to row 1, or the bare figure when no subplots exist."""
    if row is None:
        fig.add_trace(trace)
    else:
        fig.add_trace(trace, row=row, col=1)


def _overlay_range_ok(ys: list[float], price: pd.DataFrame, style: str) -> bool:
    """Guard an overlay whose range dwarfs price (an oscillator mislabelled).

    A line/dots overlay more than 5x the price span would collapse the y-axis,
    so it is skipped. Band/histogram overlays carry no y-scale intent and are
    always drawn.
    """
    if style in ("band", "histogram") or not ys:
        return True
    price_span = float(price["high"].max() - price["low"].min())
    span = max(ys) - min(ys)
    return price_span <= 0 or span <= 5 * price_span


def _add_overlays(
    fig: go.Figure,
    overlays: list[dict[str, Any]],
    pane: _PricePane,
) -> None:
    """Render price-pane overlays: lines/dots as scatter, band/hist as bars."""
    for ov in overlays:
        style = ov.get("style", "line")
        xs, ys = _series_xy(ov.get("series", []))
        if not _overlay_range_ok(ys, pane.price, style):
            continue
        name = ov.get("name", "overlay")
        if style in ("band", "histogram"):
            trace: go.Scatter | go.Bar = go.Bar(x=xs, y=ys, name=name, opacity=0.3)
        else:
            trace = go.Scatter(
                x=xs,
                y=ys,
                mode="markers" if style == "dots" else "lines",
                marker={"size": 3} if style == "dots" else None,
                name=name,
            )
        _add_trace(fig, trace, row=pane.row)


def _add_markers(
    fig: go.Figure, markers: list[dict[str, Any]], row: int | None = None
) -> None:
    """Fold markers into one scatter trace per kind, reusing trade glyph style."""
    glyphs: dict[str, tuple[str, str, int]] = {
        "pivot_low": ("\u25b3", _GREY_DARK, 10),
        "pivot_high": ("\u25bd", _GREY_DARK, 10),
        "div_long": ("\u27cb", _GREEN, 22),
        "div_short": ("\u27cb", _RED, 22),
        "signal": ("\u25cf", _GREEN, 12),
    }
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for m in markers:
        by_kind.setdefault(m.get("kind", "signal"), []).append(m)
    for kind, items in by_kind.items():
        glyph, color, size = glyphs.get(kind, glyphs["signal"])
        trace = go.Scatter(
            x=[pd.Timestamp(int(m["ts"]), unit="ms") for m in items],
            y=[float(m["price"]) for m in items],
            mode="text",
            text=[glyph] * len(items),
            textfont={"size": size, "color": color},
            textposition="middle center",
            name=kind,
        )
        _add_trace(fig, trace, row=row)


def _add_legs(
    fig: go.Figure, legs: list[dict[str, Any]], row: int | None = None
) -> None:
    """One line per divergence leg, green (long) / red (short)."""
    for leg in legs:
        color = _GREEN if leg.get("kind") == "div_long" else _RED
        trace = go.Scatter(
            x=[
                pd.Timestamp(int(leg["a_ts"]), unit="ms"),
                pd.Timestamp(int(leg["b_ts"]), unit="ms"),
            ],
            y=[float(leg["a_price"]), float(leg["b_price"])],
            mode="lines",
            line={"color": color, "width": 2},
            name=str(leg.get("kind", "leg")),
            showlegend=False,
        )
        _add_trace(fig, trace, row=row)


def _profile_segments(
    prof: dict[str, Any],
    max_span: pd.Timedelta,
) -> list[tuple[str, list[Any], list[Any], float, float]]:
    """(label, xs, ys, width, opacity) per profile group; POC bin drawn bolder."""
    bins = [(float(p), float(v)) for p, v in prof.get("bins", []) if float(v) > 0]
    if not bins:
        return []
    anchor = pd.Timestamp(int(prof["ts"]), unit="ms")
    top = max(v for _, v in bins)
    poc = float(prof["poc"])
    segments: list[tuple[str, list[Any], list[Any], float, float]] = []
    for label, chosen, width, opacity in (
        ("profile poc", [b for b in bins if b[0] == poc], 3.0, 0.95),
        ("profile", [b for b in bins if b[0] != poc], 1.5, 0.35),
    ):
        if not chosen:
            continue
        xs: list[Any] = []
        ys: list[Any] = []
        for price_mid, vol in chosen:
            xs += [anchor, anchor + max_span * (vol / top), None]
            ys += [price_mid, price_mid, None]
        segments.append((label, xs, ys, width, opacity))
    return segments


def _add_profiles(
    fig: go.Figure,
    profiles: list[dict[str, Any]],
    pane: _PricePane,
) -> None:
    """Anchored volume profiles: a horizontal segment per price bin.

    Each segment runs right from the anchor bar; its length is the bin's
    volume relative to that profile's POC bin, scaled to a fixed number of
    median bar spacings so widths stay comparable across profiles. The POC
    bin is drawn bolder than the rest.
    """
    price = pane.price
    row = pane.row
    if not profiles or len(price) < 2:
        return
    spacing = price.index.to_series().diff().median()
    if not isinstance(spacing, pd.Timedelta) or spacing <= pd.Timedelta(0):
        spacing = pd.Timedelta(hours=1)
    max_span = cast(pd.Timedelta, spacing * 24)
    for prof in profiles:
        color = _GREEN if prof.get("kind") == "long" else _RED
        for label, xs, ys, width, opacity in _profile_segments(prof, max_span):
            _add_trace(
                fig,
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    line={"color": color, "width": width},
                    opacity=opacity,
                    name=label,
                    showlegend=False,
                ),
                row=row,
            )


def _entry_x(sub: pd.DataFrame) -> pd.Series:
    """Open-glyph x: the entry FILL bar when recorded, else the signal bar."""
    signal = pd.to_datetime(sub["entry_time"])
    if "entry_fill_time" not in sub.columns:
        return signal
    fill = pd.to_datetime(sub["entry_fill_time"])
    return fill.where(fill.notna(), signal)


def _add_open_markers(
    fig: go.Figure, trades: pd.DataFrame, row: int | None = None
) -> None:
    """Long ▲ green, short ▼ red at entry."""
    if trades.empty or "position" not in trades.columns:
        return
    glyphs = {
        "long": ("\u25b2", _GREEN),
        "short": ("\u25bc", _RED),
    }
    for pos, (glyph, color) in glyphs.items():
        sub = trades[trades["position"] == pos]
        if sub.empty:
            continue
        _add_trace(
            fig,
            go.Scatter(
                x=_entry_x(sub),
                y=sub["entry_price"],
                mode="text",
                text=[glyph] * len(sub),
                textfont={"size": 17, "color": color},
                textposition="middle center",
                name=f"open {pos}",
            ),
            row=row,
        )


def _add_close_markers(
    fig: go.Figure, trades: pd.DataFrame, row: int | None = None
) -> None:
    """Flags colored opposite the position at exit."""
    if trades.empty or "position" not in trades.columns:
        return
    glyphs = {
        "long": ("\u2691", _RED),  # red flag on long close
        "short": ("\u2691", _GREEN),  # green flag on short close
    }
    for pos, (glyph, color) in glyphs.items():
        closed = trades[(trades["position"] == pos) & trades["exit_time"].notna()]
        if closed.empty:
            continue
        _add_trace(
            fig,
            go.Scatter(
                x=pd.to_datetime(closed["exit_time"]),
                y=closed["exit_price"],
                mode="text",
                text=[glyph] * len(closed),
                textfont={"size": 24, "color": color},
                textposition="top center",
                name=f"close {pos}",
            ),
            row=row,
        )
