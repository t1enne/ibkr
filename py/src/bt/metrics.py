from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
import pandas as pd

from src.bt.state import Trade
from src.bt.table import LABEL_MAX_WIDTH, Col, Table, render
from src.bt.types import (
    ActionType,
    AnalysisOptions,
    PortfolioResult,
    PortfolioResultInputs,
)


@dataclass
class PerformanceMetrics:
    annual_return: float
    annual_volatility: float
    sharpe_ratio: float
    calmar_ratio: float
    sortino_ratio: float
    stability: float
    max_drawdown: float
    omega_ratio: float
    skewness: float
    kurtosis: float
    alpha: float
    beta: float


@dataclass
class PeriodDrawdown:
    """Deepest within-period peak-to-trough drawdown (prop-firm style)."""

    period: str
    net_drawdown_pct: float
    peak_date: pd.Timestamp
    valley_date: pd.Timestamp


@dataclass
class DrawdownPeriod:
    peak_date: pd.Timestamp | None
    valley_date: pd.Timestamp
    recovery_date: pd.Timestamp | None
    duration: int
    net_drawdown_pct: float


def _get_returns(equity_curve: pd.Series) -> pd.Series:
    returns = equity_curve.pct_change().dropna()
    return returns


def _daily_returns(equity_curve: pd.Series) -> pd.Series:
    """Per-session returns: one return per calendar date, in order.

    The engine samples the equity curve once per BASE bar, so an intraday-base
    run oversamples the same equity path relative to a daily-base run: a day's
    move is spread across its intraday bars, separated by exact-zero returns
    while the book is flat. Moments computed from those per-bar returns are a
    function of the base interval, not of risk.

    Collapsing to one value per calendar date (the day's last mark) first makes
    the returns cadence-invariant: the same dated equity path reports the same
    tail statistics whether it was sampled once a session or many times within
    it. When the curve is already one point per date -- a daily-base run -- the
    collapse is the identity, so those numbers are unchanged.

    Non-datetime indices (e.g. a synthetic positional curve) are returned as
    per-step returns unchanged; there is no calendar to collapse on.
    """
    if len(equity_curve) < 2:
        return equity_curve.diff().dropna()
    if not isinstance(equity_curve.index, pd.DatetimeIndex):
        return _get_returns(equity_curve)
    # ``Grouper(freq="D")`` reindexes onto every calendar day, so empty
    # (non-session) days appear as NaN groups -- drop them, keeping only dates
    # the curve actually sampled.
    last_per_date = equity_curve.groupby(pd.Grouper(freq="D")).last().dropna()
    returns = last_per_date.pct_change().dropna()
    return returns


def _equity_curve_time_info(equity_curve: pd.Series) -> tuple[float, float]:
    if len(equity_curve) < 2:
        return 0.0, 0.0

    index = equity_curve.index
    if isinstance(index, pd.DatetimeIndex):
        start = index[0]
        end = index[-1]
        try:
            elapsed_seconds = float((end - start).total_seconds())
        except AttributeError:
            elapsed_seconds = 0.0

        if elapsed_seconds > 0:
            elapsed_years = elapsed_seconds / (365.25 * 24 * 60 * 60)
            periods = len(equity_curve) - 1
            periods_per_year = periods / elapsed_years if elapsed_years > 0 else 0.0
            return elapsed_years, periods_per_year

    periods = len(equity_curve) - 1
    if periods <= 0:
        return 0.0, 0.0
    elapsed_years = periods / 252.0
    return elapsed_years, 252.0


def periods_per_year(equity_curve: pd.Series) -> float:
    _, ppy = _equity_curve_time_info(equity_curve)
    return ppy


def annual_return(equity_curve: pd.Series) -> float:
    if len(equity_curve) < 2:
        return 0.0
    total_return = (equity_curve.iloc[-1] / equity_curve.iloc[0]) - 1
    years, _ = _equity_curve_time_info(equity_curve)
    if years <= 0:
        return 0.0
    cagr = ((1 + total_return) ** (1 / years)) - 1
    return cagr


def annual_volatility(equity_curve: pd.Series) -> float:
    returns = _get_returns(equity_curve)
    if len(returns) == 0:
        return 0.0
    ppy = periods_per_year(equity_curve)
    if ppy <= 0:
        return 0.0
    return float(returns.std() * np.sqrt(ppy))


def max_drawdown(equity_curve: pd.Series) -> float:
    rolling_max = equity_curve.cummax()
    drawdown = (equity_curve - rolling_max) / rolling_max
    return float(drawdown.min())


def drawdown_periods(
    equity_curve: pd.Series, min_drawdown: float = 0.05
) -> list[DrawdownPeriod]:
    """Episodes where the curve sits below a prior peak by more than ``min_drawdown``.

    An episode opens on the first bar whose drawdown exceeds the threshold and
    is anchored to the *running-maximum* bar (the true peak), not the bar before
    it. The valley is the episode-local minimum, and recovery is the bar that
    returns the curve to its prior peak. A still-open episode at the end of the
    curve reports ``recovery_date=None`` with its valley taken from within that
    episode only -- never a global argmin, which could land before the peak.

    Only episodes whose valley exceeds ``min_drawdown`` are emitted.
    """
    if len(equity_curve) == 0:
        return []

    rolling_max = equity_curve.cummax()
    drawdown = (equity_curve - rolling_max) / rolling_max

    periods: list[DrawdownPeriod] = []
    dates = list(drawdown.index)
    values = drawdown.values

    peak_idx: pd.Timestamp | None = None
    valley_idx: int | None = None
    in_drawdown = False

    def _close_episode(
        recovery: pd.Timestamp | None,
    ) -> None:
        nonlocal peak_idx, valley_idx, in_drawdown
        if peak_idx is None or valley_idx is None:
            peak_idx = None
            valley_idx = None
            in_drawdown = False
            return
        net_dd_pct = abs(float(values[valley_idx])) * 100
        if net_dd_pct / 100 >= min_drawdown:
            end = recovery if recovery is not None else dates[-1]
            periods.append(
                DrawdownPeriod(
                    peak_date=peak_idx,
                    valley_date=dates[valley_idx],
                    recovery_date=recovery,
                    duration=(end - peak_idx).days,
                    net_drawdown_pct=net_dd_pct,
                )
            )
        peak_idx = None
        valley_idx = None
        in_drawdown = False

    for i, (date, value) in enumerate(zip(dates, values)):
        value = float(value)
        if value >= 0:
            # At (or back to) a new high: any open episode has recovered.
            if in_drawdown:
                _close_episode(recovery=date)
            continue

        if value > -min_drawdown:
            # Below the peak but not deep enough -- the episode never opened.
            # Keep ``peak_idx`` tracking only while an episode is open.
            continue

        if not in_drawdown:
            in_drawdown = True
            peak_idx = dates[i - 1] if i > 0 else dates[0]
            valley_idx = i
        elif valley_idx is None or value < float(values[valley_idx]):
            valley_idx = i

    if in_drawdown:
        _close_episode(recovery=None)

    return sorted(periods, key=lambda x: x.net_drawdown_pct, reverse=True)


def period_drawdowns(
    equity_curve: pd.Series,
    period: Literal["day", "month"],
    top: int = 3,
) -> list[PeriodDrawdown]:
    """Deepest within-period peak-to-trough drawdowns, worst first.

    The running maximum is reset at every period boundary, so a period is
    scored against its OWN peak (seeded with the period's first mark) -- the
    reference a prop firm's daily/monthly loss limit uses. This is not the
    worst period return: a session that opens at its high and bleeds scores
    deep here and shallow by close-to-close return.

    ``net_drawdown_pct`` is a positive magnitude. Returns ``[]`` for an empty
    curve or a non-datetime index (no calendar to bucket on).
    """
    if len(equity_curve) < 2 or not isinstance(equity_curve.index, pd.DatetimeIndex):
        return []
    code = "D" if period == "day" else "M"
    keys = equity_curve.index.to_period(code)
    out: list[PeriodDrawdown] = []
    for key, group in equity_curve.groupby(keys):
        values = group.to_numpy(dtype=float)
        drawdown = values / np.maximum.accumulate(values) - 1.0
        valley = int(drawdown.argmin())
        worst = float(drawdown[valley])
        if worst >= 0.0:
            continue
        peak = int(values[: valley + 1].argmax())
        out.append(
            PeriodDrawdown(
                period=str(key),
                net_drawdown_pct=abs(worst) * 100.0,
                peak_date=group.index[peak],
                valley_date=group.index[valley],
            )
        )
    out.sort(key=lambda p: p.net_drawdown_pct, reverse=True)
    return out[:top]


def sortino_ratio(equity_curve: pd.Series, risk_free_rate: float = 0.0) -> float:
    returns = _get_returns(equity_curve)
    if len(returns) == 0:
        return 0.0
    downside_returns = returns[returns < 0]
    downside_std = float(downside_returns.std()) if len(downside_returns) > 0 else 0.0
    if downside_std == 0:
        return 0.0
    ret = annual_return(equity_curve)
    ppy = periods_per_year(equity_curve)
    if ppy <= 0:
        return 0.0
    downside_std_annual = downside_std * np.sqrt(ppy)
    return (ret - risk_free_rate) / downside_std_annual
    # return (ret - risk_free_rate) / downside_std


def omega_ratio(equity_curve: pd.Series, risk_free_rate: float = 0.0) -> float:
    returns = _get_returns(equity_curve)
    if len(returns) == 0:
        return 0.0
    ppy = periods_per_year(equity_curve)
    per_period_rf = risk_free_rate / ppy if ppy > 0 else 0.0
    gain = float(returns[returns > per_period_rf].sum())
    loss = float(-returns[returns < per_period_rf].sum())
    if loss == 0:
        return 1.0
    return gain / loss


def skewness(equity_curve: pd.Series) -> float:
    """Per-session return skewness (see :func:`_daily_returns`).

    Cadence-invariant: sampling the same dated equity path once a session or
    many times within it yields the same value, so runs at different base
    intervals are comparable. Zero for fewer than three session returns.
    """
    returns = _daily_returns(equity_curve)
    if len(returns) < 3:
        return 0.0
    return float(returns.skew())


def kurtosis(equity_curve: pd.Series) -> float:
    """Per-session excess return kurtosis (see :func:`_daily_returns`).

    Cadence-invariant: sampling the same dated equity path once a session or
    many times within it yields the same value, so a base-interval change does
    not move the tail statistic. Zero for fewer than four session returns.
    """
    returns = _daily_returns(equity_curve)
    if len(returns) < 4:
        return 0.0
    return float(returns.kurt())


def stability(equity_curve: pd.Series) -> float:
    # Imported here: scipy is only needed for this one regression, and the
    # backtest combiner imports this module for ``alpha_beta`` without ever
    # calling it.
    from scipy import stats

    clean = equity_curve.dropna()
    if len(clean) < 2:
        return 0.0
    x = np.arange(len(clean), dtype=float)
    y = clean.values
    result = stats.linregress(x, y)
    r_value: Any = getattr(result, "rvalue", None)
    if r_value is None:
        r_value = result[2] if isinstance(result, tuple) else 0.0
    r2 = float(r_value) ** 2
    return r2 if not np.isnan(r2) else 0.0


def alpha_beta(
    equity_curve: pd.Series,
    benchmark_curve: pd.Series | None = None,
) -> tuple[float, float]:
    returns = _get_returns(equity_curve).dropna()
    if len(returns) < 2:
        return 0.0, 1.0

    if benchmark_curve is not None:
        market_returns = _get_returns(benchmark_curve).dropna()
        # Align indices
        common = returns.index.intersection(market_returns.index)
        if len(common) < 2:
            return 0.0, 1.0
        returns = returns.loc[common]
        market_returns = market_returns.loc[common]
    else:
        return 0.0, 1.0

    covariance = np.cov(returns, market_returns)[0][1]
    market_variance = np.var(market_returns)

    if market_variance == 0:
        return 0.0, 1.0

    beta = float(covariance / market_variance)
    period_alpha = float(returns.mean() - beta * market_returns.mean())
    ppy = periods_per_year(equity_curve)
    if ppy <= 0:
        return 0.0, beta

    annualized_alpha = ((1 + period_alpha) ** ppy) - 1 if period_alpha > -1 else -1

    return annualized_alpha, beta


def calmar_ratio(equity_curve: pd.Series) -> float:
    ret = annual_return(equity_curve)
    max_dd = abs(max_drawdown(equity_curve))
    if max_dd == 0:
        return 0.0
    return ret / max_dd


def analyze_portfolio(result: PortfolioResult) -> PerformanceMetrics:
    """Project PortfolioResult → PerformanceMetrics (no recomputation)."""
    return PerformanceMetrics(
        annual_return=result.annual_return,
        annual_volatility=result.annual_volatility,
        sharpe_ratio=result.sharpe_ratio,
        calmar_ratio=result.calmar_ratio,
        sortino_ratio=result.sortino_ratio,
        stability=result.stability,
        max_drawdown=result.max_drawdown,
        omega_ratio=result.omega_ratio,
        skewness=result.skewness,
        kurtosis=result.kurtosis,
        alpha=result.alpha,
        beta=result.beta,
    )


def capital_utilization(
    equity_points: tuple[Any, ...] | None,
) -> float:
    """Average fraction of equity deployed in positions.

    Computed from per-candle EquityPoint(equity, cash, positions_value)
    snapshots: mean(positions_value / equity) over the window.
    Returns 0.0 when no points are provided or equity <= 0.
    """
    if not equity_points:
        return 0.0
    ratios: list[float] = []
    for p in equity_points:
        equity = float(p.equity)
        if equity <= 0:
            continue
        ratios.append(float(p.positions_value) / equity)
    if not ratios:
        return 0.0
    return float(np.mean(ratios))


def calculate_portfolio_result(inputs: PortfolioResultInputs) -> PortfolioResult:
    """Calculate portfolio result from an equity curve and trades.

    ``inputs`` carries the run's equity curve, trades, starting capital,
    optional benchmark/equity-point series, and the engine's scaled/rejected
    fill counts.

    Returns:
        PortfolioResult with all calculated metrics
    """
    equity_curve = inputs.equity_curve
    trades = inputs.trades
    initial_capital = inputs.initial_capital
    benchmark_curve = inputs.benchmark_curve
    equity_points = inputs.equity_points
    returns = equity_curve.pct_change().dropna()
    ppy = periods_per_year(equity_curve)

    total_return = (equity_curve.iloc[-1] - initial_capital) / initial_capital

    sharpe = 0.0
    if len(returns) > 0 and returns.std() != 0 and ppy > 0:
        sharpe = returns.mean() / returns.std() * np.sqrt(ppy)

    alpha, beta = alpha_beta(equity_curve, benchmark_curve)

    return PortfolioResult(
        total_return=total_return,
        sharpe_ratio=sharpe,
        trades=tuple(trades),
        equity_curve=equity_curve,
        annual_return=annual_return(equity_curve),
        annual_volatility=annual_volatility(equity_curve),
        max_drawdown=max_drawdown(equity_curve),
        calmar_ratio=calmar_ratio(equity_curve),
        sortino_ratio=sortino_ratio(equity_curve),
        omega_ratio=omega_ratio(equity_curve),
        skewness=skewness(equity_curve),
        kurtosis=kurtosis(equity_curve),
        stability=stability(equity_curve),
        alpha=alpha,
        beta=beta,
        capital_utilization=capital_utilization(equity_points),
        scaled_trades=int(inputs.scaled_trades),
        rejected_trades=int(inputs.rejected_trades),
    )


@dataclass(frozen=True)
class SymbolAttribution:
    """Per-symbol return driver stats."""

    symbol: str
    total_pnl: float
    trade_count: int
    win_rate: float
    avg_pnl_per_trade: float


@dataclass(frozen=True)
class PeriodAttribution:
    """Per-period (e.g. yearly) return driver stats.

    ``total_pnl`` is equity-based (mark-to-market change across the period),
    while ``trade_count`` and ``win_rate`` describe closed trades exited in it.
    """

    period: str
    total_pnl: float
    trade_count: int
    win_rate: float
    avg_pnl_per_trade: float


def _trade_year_stats(
    trades: tuple[Trade, ...],
) -> dict[str, tuple[int, int, float]]:
    """Closed-trade (count, wins, realized P&L) keyed by exit year."""
    stats: dict[str, tuple[int, int, float]] = {}
    for t in trades:
        if t.status.value != "closed" or t.exit_time is None:
            continue
        year = str(t.exit_time.year)
        count, wins, pnl = stats.get(year, (0, 0, 0.0))
        stats[year] = (count + 1, wins + (1 if t.pnl > 0 else 0), pnl + t.pnl)
    return stats


def _equity_pnl_by_year(equity_curve: pd.Series) -> dict[str, float]:
    """Mark-to-market yearly P&L: the change in year-end equity.

    The first year's delta runs from the curve's first mark to its first
    year-end; each later year runs from the prior year-end. Requires a
    DatetimeIndex (the caller checks).
    """
    index = equity_curve.index
    assert isinstance(index, pd.DatetimeIndex)
    year_end = equity_curve.groupby(pd.Grouper(freq="YE")).last().dropna()
    pnl: dict[str, float] = {}
    prev = float(equity_curve.iloc[0])
    for stamp, value in year_end.items():
        end = float(value)
        pnl[str(cast(pd.Timestamp, stamp).year)] = end - prev
        prev = end
    return pnl


def build_period_attribution(
    trades: tuple[Trade, ...],
    equity_curve: pd.Series,
) -> tuple[PeriodAttribution, ...]:
    """Yearly return drivers: equity-based P&L plus closed-trade stats.

    Years are driven by the equity curve; trades attach where their exit year
    matches. A non-datetime index has no calendar to bucket equity on, so P&L
    falls back to realized trade P&L by exit year (deterministic, if skewed).
    """
    if equity_curve.empty:
        return ()
    has_calendar = isinstance(equity_curve.index, pd.DatetimeIndex)
    stats = _trade_year_stats(trades)
    pnl_by_year = _equity_pnl_by_year(equity_curve) if has_calendar else {}
    years = sorted(pnl_by_year) if has_calendar else sorted(stats)

    results: list[PeriodAttribution] = []
    for year in years:
        count, wins, realized = stats.get(year, (0, 0, 0.0))
        pnl = pnl_by_year[year] if has_calendar else realized
        results.append(
            PeriodAttribution(
                period=year,
                total_pnl=pnl,
                trade_count=count,
                win_rate=wins / count if count > 0 else 0.0,
                avg_pnl_per_trade=pnl / count if count > 0 else 0.0,
            )
        )
    return tuple(results)


@dataclass(frozen=True)
class CostBreakdown:
    """Reconciled P&L split: net = gross − commission − (spread + slippage)."""

    gross_pnl: float
    commission: float
    spread: float
    slippage: float
    net_pnl: float


def build_cost_breakdown(
    trades: tuple[Trade, ...], equity_curve: pd.Series
) -> CostBreakdown:
    """Split realized P&L into gross and each friction, reconciled to equity.

    ``trade.pnl`` is net of every friction, so adding the recorded costs back
    recovers the frictionless gross; subtracting them again returns net. Net
    equals the equity change across the run by construction.
    """
    commission = sum(t.commission or 0.0 for t in trades)
    spread = sum(t.spread or 0.0 for t in trades)
    slippage = sum(t.slippage or 0.0 for t in trades)
    gross_pnl = sum(
        (t.pnl or 0.0) + (t.commission or 0.0) + (t.spread or 0.0) + (t.slippage or 0.0)
        for t in trades
    )
    if equity_curve.empty:
        return CostBreakdown(0.0, commission, spread, slippage, 0.0)
    net_pnl = float(equity_curve.iloc[-1] - equity_curve.iloc[0])
    return CostBreakdown(
        gross_pnl=gross_pnl,
        commission=commission,
        spread=spread,
        slippage=slippage,
        net_pnl=net_pnl,
    )


def build_symbol_attribution(
    trades: tuple[Any, ...],
) -> tuple[SymbolAttribution, ...]:
    """Compute per-symbol P&L attribution from closed trades.

    Returns tuple sorted by absolute P&L contribution descending.
    """
    from collections import defaultdict

    closed = [t for t in trades if getattr(t.status, "value", None) == "closed"]
    if not closed:
        return ()

    by_sym: dict[str, dict[str, float]] = defaultdict(
        lambda: {"pnl": 0.0, "costs": 0.0, "wins": 0.0, "losses": 0.0, "count": 0.0}
    )

    for t in closed:
        s = by_sym[t.symbol]
        s["pnl"] += t.pnl
        s["costs"] += (t.commission or 0.0) + (t.slippage or 0.0)
        s["count"] += 1
        if t.pnl > 0:
            s["wins"] += 1
        elif t.pnl < 0:
            s["losses"] += 1

    results: list[SymbolAttribution] = []
    for sym, s in by_sym.items():
        n = int(s["count"])
        w = int(s["wins"])
        results.append(
            SymbolAttribution(
                symbol=sym,
                total_pnl=s["pnl"],
                trade_count=n,
                win_rate=w / n if n > 0 else 0.0,
                avg_pnl_per_trade=s["pnl"] / n if n > 0 else 0.0,
            )
        )

    return tuple(sorted(results, key=lambda x: x.total_pnl, reverse=True))


def _safe_ts_str(ts: pd.Timestamp) -> str:
    """Minute-precision stamp -- one bar's valley is not tellable by date alone."""
    return cast(Any, ts).strftime("%Y-%m-%d %H:%M")


def _max_bars_per_period(equity_curve: pd.Series, code: str) -> int:
    """Most marks the curve carries in any one calendar bucket."""
    if not isinstance(equity_curve.index, pd.DatetimeIndex):
        return 0
    counts = equity_curve.groupby(equity_curve.index.to_period(code)).size()
    return int(cast(Any, counts.max())) if len(counts) else 0


def _render_period_drawdowns(equity_curve: pd.Series) -> list[str]:
    """Worst day / worst month peak-to-trough table (run-only detail).

    A period the curve never samples twice (a daily-base run's day) has no
    within-period path, so its row is omitted rather than reported as zero.
    """
    rows: list[tuple[str, ...]] = []
    for label, period, code in (("Day", "day", "D"), ("Month", "month", "M")):
        if _max_bars_per_period(equity_curve, code) < 2:
            continue
        worst = period_drawdowns(equity_curve, period, top=1)
        if not worst:
            rows.append((label, "—", "—", "—"))
            continue
        rows.append(
            (
                label,
                f"{worst[0].net_drawdown_pct:.2f}%",
                _safe_ts_str(worst[0].peak_date),
                _safe_ts_str(worst[0].valley_date),
            )
        )
    if not rows:
        return []
    cols = (
        Col("Period", "<"),
        Col("Max DD", ">"),
        Col("Peak", ">"),
        Col("Valley", ">"),
    )
    return [
        "\nPeriod Drawdowns (peak-to-trough within period)",
        *render(Table(columns=cols, rows=tuple(rows))),
    ]


def _safe_date_str(date: object | None) -> str:
    if date is None:
        return "NaT"
    if hasattr(date, "strftime"):
        return cast(Any, date).strftime("%Y-%m-%d")
    return str(date)[:10]


def _trade_row(t: Trade) -> tuple[str, ...]:
    """One trade -> a row of cells for the text ``Trades`` table."""
    exit_price = f"{t.exit_price:.2f}" if t.exit_price is not None else "—"
    pos_str = "L" if t.position == ActionType.long else "S"
    reason = str(t.close_reason)
    if len(reason) > 30:
        reason = reason[:27] + "..."
    sl_tp = (
        f"{t.stop_loss:.2f}/{t.take_profit:.2f}"
        if t.stop_loss and t.take_profit
        else "—"
    )
    return (
        t.symbol,
        f"{t.entry_price * t.qty:.2f}",
        # Entry$/Exit$ are FILL prices, so the dates beside them must be the
        # fill bars: ``Trade.entry_time`` is the SIGNAL bar by the engine's
        # convention, one bar earlier than the price it sits next to.
        _safe_date_str(t.entry_fill_time or t.entry_time),
        _safe_date_str(t.exit_time),
        f"{t.entry_price:.2f}",
        exit_price,
        f"{t.pnl:.2f}",
        pos_str,
        reason,
        sl_tp,
    )


def _render_trades_section(
    trades: tuple[Trade, ...], include_trades: bool
) -> list[str]:
    """The ``Trades`` block: full table, a count-only note, or ``(none)``.

    With ``include_trades`` False the header is kept and the body collapses to
    one count line, so a suppressed run stays readable.
    """
    if not trades:
        return ["\nTrades", "  (none)"]
    if not include_trades:
        return [
            "\nTrades",
            f"  {len(trades):,} trades — list omitted (pass --trades to print)",
        ]
    trade_cols = (
        Col("Sym", "<", max_width=LABEL_MAX_WIDTH),
        Col("Notional$", ">"),
        Col("Entry", ">"),
        Col("Exit", ">"),
        Col("Entry$", ">"),
        Col("Exit$", ">"),
        Col("PnL$", ">"),
        Col("Pos", ">"),
        Col("Exit Reason", "<"),
        Col("SL/TP", "<"),
    )
    rows = tuple(_trade_row(t) for t in trades)
    return ["\nTrades", *render(Table(columns=trade_cols, rows=rows))]


def get_backtest_results_analysis(
    result: PortfolioResult,
    options: AnalysisOptions | None = None,
) -> str:
    if options is None:
        options = AnalysisOptions()
    metrics = options.metrics
    title = options.title
    benchmark_curves = options.benchmark_curves
    include_trades = options.include_trades
    if metrics is None:
        metrics = analyze_portfolio(result)

    equity_curve = result.equity_curve
    trades = result.trades
    closed_trades = [t for t in trades if t.status.value == "closed"]
    profitable = [t for t in closed_trades if t.pnl > 0] if closed_trades else []
    win_rate = len(profitable) / len(closed_trades) if closed_trades else 0.0

    # -- Build lines --
    lines: list[str] = []

    lines.append(f"\n{title}")
    lines.append("=" * 80)

    # --- Drawdowns ---
    dds = drawdown_periods(equity_curve)
    if dds:
        lines.append("\nWorst Drawdown Periods")
        dd_cols = (
            Col("Net DD %", ">"),
            Col("Peak Date", ">"),
            Col("Valley Date", ">"),
            Col("Recovery", ">"),
            Col("Days", ">"),
        )
        dd_rows: list[tuple[str, ...]] = []
        for dd in dds[:5]:
            rec_str = (
                _safe_date_str(dd.recovery_date)
                if dd.recovery_date is not None
                else "—"
            )
            dd_rows.append(
                (
                    f"{dd.net_drawdown_pct:.2f}%",
                    _safe_date_str(dd.peak_date),
                    _safe_date_str(dd.valley_date),
                    rec_str,
                    str(dd.duration),
                )
            )
        if dd_rows:
            lines.extend(render(Table(columns=dd_cols, rows=tuple(dd_rows))))
        else:
            lines.append("  (none)")
    else:
        lines.append("\nWorst Drawdown Periods")
        lines.append("  (none)")

    lines.extend(_render_period_drawdowns(equity_curve))

    # --- Trades ---
    lines.extend(_render_trades_section(trades, include_trades))

    # --- Trading Statistics ---
    lines.append("\nTrading Statistics")
    stat_cols = (Col("Metric", "<"), Col("Value", ">"))
    total_pnl = equity_curve.iloc[-1] - equity_curve.iloc[0]
    breakdown = build_cost_breakdown(trades, equity_curve)
    spread_slip = breakdown.spread + breakdown.slippage
    stat_rows: tuple[tuple[str, ...], ...] = (
        ("Starting Capital", f"{equity_curve.iloc[0]:,.2f}"),
        ("Total Trades", str(len(trades))),
        ("Closed Trades", str(len(closed_trades))),
        ("Win Rate", f"{win_rate:.2%}"),
        ("Total P&L (Net)", f"{total_pnl:,.2f}"),
        ("Gross P&L", f"{breakdown.gross_pnl:,.2f}"),
        ("Commission Costs", f"{breakdown.commission:,.2f}"),
        ("Spread+Slippage Costs", f"{spread_slip:,.2f}"),
        ("Net P&L", f"{breakdown.net_pnl:,.2f}"),
        ("Capital Utilization", f"{result.capital_utilization:.1%}"),
    )
    lines.extend(render(Table(columns=stat_cols, rows=stat_rows)))

    # --- Symbol Attribution (Return Drivers) ---
    attribution = build_symbol_attribution(trades)
    if len(attribution) > 1:  # only interesting for multi-symbol
        lines.append("\nReturn Drivers (per Symbol)")
        attr_cols = (
            Col("Symbol", "<", max_width=LABEL_MAX_WIDTH),
            Col("P&L", ">"),
            Col("Trades", ">"),
            Col("Win Rate", ">"),
            Col("% of Total", ">"),
        )
        total_pnl = sum(a.total_pnl for a in attribution)
        attr_rows: list[tuple[str, ...]] = []
        for a in attribution:
            pct = (a.total_pnl / total_pnl * 100) if abs(total_pnl) > 1e-9 else 0.0
            attr_rows.append(
                (
                    a.symbol,
                    f"{a.total_pnl:,.2f}",
                    str(a.trade_count),
                    f"{a.win_rate:.0%}",
                    f"{pct:.1f}%",
                )
            )
        lines.extend(render(Table(columns=attr_cols, rows=tuple(attr_rows))))

    # --- Period Attribution (Return Drivers by Year) ---
    period_attr = build_period_attribution(trades, equity_curve)
    if len(period_attr) > 1:
        lines.append("\nReturn Drivers (per Year)")
        period_cols = (
            Col("Year", "<"),
            Col("P&L", ">"),
            Col("Trades", ">"),
            Col("Win Rate", ">"),
            Col("% of Total", ">"),
        )
        total_pnl_period = sum(a.total_pnl for a in period_attr)
        period_rows: list[tuple[str, ...]] = []
        for a in period_attr:
            pct = (
                (a.total_pnl / total_pnl_period * 100)
                if abs(total_pnl_period) > 1e-9
                else 0.0
            )
            period_rows.append(
                (
                    a.period,
                    f"{a.total_pnl:,.2f}",
                    str(a.trade_count),
                    f"{a.win_rate:.0%}",
                    f"{pct:.1f}%",
                )
            )
        lines.extend(render(Table(columns=period_cols, rows=tuple(period_rows))))

    # --- Date Range ---
    first_str = _safe_date_str(equity_curve.index[0])
    last_str = _safe_date_str(equity_curve.index[-1])
    lines.append(f"\nData: {first_str} → {last_str}")

    # --- Duration ---
    n_periods = len(equity_curve)
    duration_parts = [f"{n_periods} periods"]
    if isinstance(equity_curve.index, pd.DatetimeIndex) and n_periods > 1:
        try:
            elapsed_days = (
                equity_curve.index[-1] - equity_curve.index[0]
            ).total_seconds() / 86400
        except AttributeError:
            elapsed_days = 0.0
        if elapsed_days > 0:
            months = elapsed_days / 30.44
            if months >= 12:
                duration_parts.append(f"{months / 12:.1f} years")
            else:
                duration_parts.append(f"{months:.1f} months")
    lines.append(f"Duration: {' · '.join(duration_parts)}")

    # --- Metrics Table ---
    lines.append("\nPerformance Metrics")
    metric_cols: tuple[Col, ...]
    metric_rows: tuple[tuple[str, ...], ...]

    bm_names: list[str] = sorted(benchmark_curves) if benchmark_curves else []
    bm_stats: dict[str, dict[str, float]] = {}

    if benchmark_curves:
        for sym, eq in benchmark_curves.items():
            bm_total = (eq.iloc[-1] - eq.iloc[0]) / eq.iloc[0]
            bm_ann = annual_return(eq)
            bm_vol = annual_volatility(eq)
            bm_sharpe = bm_ann / bm_vol if bm_vol > 0 else 0.0
            bm_dd = max_drawdown(eq)
            bm_alpha, bm_beta = alpha_beta(equity_curve, eq)
            bm_stats[sym] = {
                "ann_ret": bm_ann,
                "vol": bm_vol,
                "sharpe": bm_sharpe,
                "max_dd": bm_dd,
                "total_ret": bm_total,
                "alpha": bm_alpha,
                "beta": bm_beta,
            }

        metric_cols = (Col("Metric", "<"), Col("Strategy", ">")) + tuple(
            Col(s, ">") for s in bm_names
        )

        metric_rows = (
            ("Total Return", f"{result.total_return:.2%}")
            + tuple(f"{bm_stats[s]['total_ret']:.2%}" for s in bm_names),
            ("Annual Return", f"{metrics.annual_return:.2%}")
            + tuple(f"{bm_stats[s]['ann_ret']:.2%}" for s in bm_names),
            ("Annual Volatility", f"{metrics.annual_volatility:.2%}")
            + tuple(f"{bm_stats[s]['vol']:.2%}" for s in bm_names),
            ("Sharpe Ratio", f"{metrics.sharpe_ratio:.2f}")
            + tuple(f"{bm_stats[s]['sharpe']:.2f}" for s in bm_names),
            ("Max Drawdown", f"{metrics.max_drawdown:.2%}")
            + tuple(f"{bm_stats[s]['max_dd']:.2%}" for s in bm_names),
            ("", "") + tuple("" for _ in bm_names),
            ("Calmar Ratio", f"{metrics.calmar_ratio:.2f}")
            + tuple("—" for _ in bm_names),
            ("Sortino Ratio", f"{metrics.sortino_ratio:.2f}")
            + tuple("—" for _ in bm_names),
            ("Omega Ratio", f"{metrics.omega_ratio:.2f}")
            + tuple("—" for _ in bm_names),
            ("Stability", f"{metrics.stability:.2f}") + tuple("—" for _ in bm_names),
            ("Skewness", f"{metrics.skewness:.2f}") + tuple("—" for _ in bm_names),
            ("Kurtosis", f"{metrics.kurtosis:.2f}") + tuple("—" for _ in bm_names),
            ("Scaled Trades", str(result.scaled_trades)) + tuple("—" for _ in bm_names),
            ("Rejected Trades", str(result.rejected_trades))
            + tuple("—" for _ in bm_names),
            ("Alpha", "—") + tuple(f"{bm_stats[s]['alpha']:.2f}" for s in bm_names),
            ("Beta", "—") + tuple(f"{bm_stats[s]['beta']:.2f}" for s in bm_names),
        )

    else:
        metric_cols = (Col("Metric", "<"), Col("Value", ">"))
        metric_rows = (
            ("Annual Return", f"{metrics.annual_return:.2%}"),
            ("Annual Volatility", f"{metrics.annual_volatility:.2%}"),
            ("Sharpe Ratio", f"{metrics.sharpe_ratio:.2f}"),
            ("Calmar Ratio", f"{metrics.calmar_ratio:.2f}"),
            ("Sortino Ratio", f"{metrics.sortino_ratio:.2f}"),
            ("Omega Ratio", f"{metrics.omega_ratio:.2f}"),
            ("Max Drawdown", f"{metrics.max_drawdown:.2%}"),
            ("Stability", f"{metrics.stability:.2f}"),
            ("Skewness", f"{metrics.skewness:.2f}"),
            ("Kurtosis", f"{metrics.kurtosis:.2f}"),
            ("Scaled Trades", str(result.scaled_trades)),
            ("Rejected Trades", str(result.rejected_trades)),
            ("Alpha", f"{metrics.alpha:.2f}"),
            ("Beta", f"{metrics.beta:.2f}"),
        )
    lines.extend(render(Table(columns=metric_cols, rows=metric_rows)))
    return "\n".join(lines)


def exposure_and_turnover(
    result: PortfolioResult,
) -> dict[str, float]:
    trades = result.trades
    closed_trades = [t for t in trades if t.status.value == "closed"]

    if closed_trades:
        turnover = sum(abs(t.qty * t.entry_price) for t in closed_trades)
        ppy = periods_per_year(result.equity_curve)
        num_periods = len(result.equity_curve) - 1
        annualized_turnover = (
            turnover * ppy / num_periods if num_periods > 0 and ppy > 0 else turnover
        )
    else:
        turnover = 0.0
        annualized_turnover = 0.0

    return {
        "gross_exposure": turnover,
        "turnover": turnover,
        "annualized_turnover": float(annualized_turnover),
    }


def closed_trades(result: PortfolioResult) -> list:
    """Closed trades only — the denominator for win rate / trade count."""
    return [t for t in result.trades if t.status.value == "closed"]


def trade_count(result: PortfolioResult) -> int:
    """Number of closed trades in a result."""
    return len(closed_trades(result))


def win_rate(result: PortfolioResult) -> float:
    """Fraction of closed trades with positive PnL (0.0 when no closed trades)."""
    closed = closed_trades(result)
    if not closed:
        return 0.0
    return sum(1.0 for t in closed if t.pnl > 0) / len(closed)
