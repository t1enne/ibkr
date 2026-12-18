"""Blend arithmetic, statistics and cell formatting for ``bt combo``.

Every function here is stateless: it takes already-loaded series/frames and
returns new values. I/O, subprocess re-runs and candle loading live in
``src.bt.combo.runs``; table assembly lives in ``src.bt.combo.report``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from src.bt.combo.types import WeightVector
from src.bt.metrics import alpha_beta

#: Weight vectors must sum to 1 within this tolerance.
WEIGHT_TOL: float = 1e-6
#: Annualisation factor for daily-return statistics.
TRADING_DAYS: float = 252.0
#: Separator inside a per-year cell (``"<SR> / <return>"``).
YEAR_SEP: str = " / "


def blend_returns(returns: pd.DataFrame, weights: WeightVector) -> pd.Series:
    """Daily-rebalanced blend of the aligned return columns: ``sum(w_i * r_i)``."""
    assert len(weights) == returns.shape[1]
    assert abs(sum(weights) - 1.0) < WEIGHT_TOL
    return returns.mul(pd.Series(weights, index=returns.columns), axis="columns").sum(
        axis=1
    )


def stats(returns: pd.Series) -> dict[str, float]:
    """Sharpe / annualised return / vol / max drawdown / total from a return series."""
    eq = (1.0 + returns).cumprod()
    ann = float(eq.iloc[-1] ** (TRADING_DAYS / len(returns)) - 1.0)
    vol = float(returns.std() * np.sqrt(TRADING_DAYS))
    dd = float((eq / eq.cummax() - 1.0).min())
    sr = (
        float(returns.mean() / returns.std() * np.sqrt(TRADING_DAYS))
        if vol > 0
        else 0.0
    )
    return {
        "SR": sr,
        "Ann": ann,
        "Vol": vol,
        "MaxDD": dd,
        "Tot": float(eq.iloc[-1] - 1.0),
        "Kurt": float(returns.kurtosis()),
        "Skew": float(returns.skew()),
    }


def clip[SeriesOrFrame: (pd.Series, pd.DataFrame)](
    data: SeriesOrFrame, start: str | None, end: str | None
) -> SeriesOrFrame:
    """Inclusive ``start``/``end`` row window on a daily frame or one leg's curve."""
    out = data
    if start is not None:
        out = out.loc[start:]
    if end is not None:
        out = out.loc[:end]
    return out


def to_daily(series: pd.Series) -> pd.Series:
    """One point per calendar day (last value), so legs on different base bars align.

    Empty days become NaN and the caller's ``dropna`` removes them, so the blend
    still intersects the legs' real trading days.
    """
    return series.resample("1D").last().dropna()


def dedupe(labels: Sequence[str]) -> list[str]:
    """Unique labels, later duplicates suffixed ``_2``, ``_3``, ... deterministically."""
    used: set[str] = set()
    out: list[str] = []
    for label in labels:
        n = 1
        candidate = label
        while candidate in used:
            n += 1
            candidate = f"{label}_{n}"
        used.add(candidate)
        out.append(candidate)
    assert len(out) == len(labels)
    return out


def weight_groups(spec: str | None, n: int) -> list[WeightVector]:
    """Weight vectors from ``"w1,w2;w3,w4"``; a group that misses one is a hard error.

    A group whose sum is off by more than ``WEIGHT_TOL`` aborts with the actual
    sum rather than being rescaled silently; inside tolerance it is renormalised.
    """
    assert n >= 1
    if spec is None:
        return [(1.0 / n,) * n]
    groups: list[WeightVector] = []
    for chunk in spec.split(";"):
        parts = [p.strip() for p in chunk.split(",")]
        if len(parts) != n:
            raise SystemExit(
                f"--weights group {chunk!r} has {len(parts)} values; need {n}"
            )
        try:
            weights = tuple(float(p) for p in parts)
        except ValueError as exc:
            raise SystemExit(f"--weights group {chunk!r} is not numeric") from exc
        total = float(sum(weights))
        if abs(total - 1.0) > WEIGHT_TOL:
            raise SystemExit(
                f"--weights group {chunk!r} sums to {total!r}, not 1 "
                f"(tolerance {WEIGHT_TOL})"
            )
        groups.append(tuple(w / total for w in weights))
    assert groups
    return groups


def calendar_years(index: pd.DatetimeIndex) -> np.ndarray:
    """Calendar year per date; typed stand-in for the unstubbed ``index.year``."""
    return np.array([timestamp.year for timestamp in index], dtype=int)


def monthly(returns: pd.DataFrame) -> pd.DataFrame:
    """Plain return per calendar month: the SUM of the month's daily returns.

    Deliberately NOT ``(1 + r).prod() - 1``: the report's monthly figure is the
    additive daily-return sum, so it does not compound within the month.
    """
    assert len(returns) >= 1
    index = returns.index
    assert isinstance(index, pd.DatetimeIndex)
    return returns.groupby(index.to_period("M")).sum()


def period_rows(perioded: pd.DataFrame) -> list[tuple[str, tuple[float, ...]]]:
    """``(period key, cell values)`` rows from a period-indexed return frame."""
    return [
        (str(key), tuple(float(v) for v in values))
        for key, values in zip(perioded.index, perioded.to_numpy())
    ]


def pct_rows(
    rows: Sequence[tuple[str, Sequence[float]]],
) -> list[tuple[str, ...]]:
    """Period key then signed 2dp percent cells, one row per period."""
    assert rows
    return [(key, *(f"{v:+.2%}" for v in values)) for key, values in rows]


def perf_row(
    label: str, s: Mapping[str, float], beta_value: float, corr_value: float
) -> tuple[str, ...]:
    """Performance row: ``label``, SR / Ann / Vol / MaxDD / Tot / Kurt / Skew, beta, corr."""
    return (
        label,
        f"{s['SR']:.2f}",
        f"{s['Ann']:.2%}",
        f"{s['Vol']:.2%}",
        f"{s['MaxDD']:.2%}",
        f"{s['Tot']:.1%}",
        f"{s['Kurt']:.1f}",
        f"{s['Skew']:.2f}",
        f"{beta_value:.2f}",
        f"{corr_value:+.2f}",
    )


def beta(equity: pd.Series, benchmark_curve: pd.Series) -> float:
    """Beta to the benchmark, via the bt report's own ``alpha_beta``.

    ``alpha_beta`` intersects the two curves' return indexes itself, so a leg and
    the benchmark are regressed on identical dates. Its degenerate path returns a
    sentinel beta of 1.0, which is why ``load_benchmark`` refuses to run unless
    the aligned sample is long enough and the market variance is non-zero.
    """
    _, beta_value = alpha_beta(equity, benchmark_curve)
    return beta_value


def corr(returns: pd.Series, market: pd.Series) -> float:
    """Pearson correlation of two daily return series on their shared dates."""
    aligned = pd.concat([returns, market], axis=1, join="inner").dropna()
    assert len(aligned) >= 2
    assert aligned.shape[1] == 2
    # A flat leg (no trades in the window) has no defined correlation; numpy
    # would warn on the zero stddev that gives it, so keep the NaN quiet.
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(np.corrcoef(aligned.iloc[:, 0], aligned.iloc[:, 1])[0][1])


def equity(returns: pd.Series, base: pd.Timestamp) -> pd.Series:
    """Curve compounding ``returns``, seeded at 1.0 on the bar before the first return.

    Seeding is what keeps ``pct_change`` of the curve equal to ``returns`` itself:
    a bare ``cumprod`` starts on the first return's date and ``pct_change`` would
    eat that return, regressing a blend on one bar fewer than a leg.
    """
    assert len(returns) >= 1
    assert base < returns.index[0]
    seed = pd.Series([1.0], index=pd.DatetimeIndex([base]))
    curve = pd.concat([seed, (1.0 + returns).cumprod()])
    assert len(curve) == len(returns) + 1
    assert curve.index.is_monotonic_increasing
    return curve


def year_row(
    year: int, returns: pd.DataFrame, labels: Sequence[str], first_blend: pd.Series
) -> tuple[str, ...]:
    """``year``, then each leg's and the blend's ``SR / plain period return`` cell.

    The return is the SUM of the year's daily returns — plain, never compounded —
    the same additive definition the monthly table uses. SR comes first, then the
    return, separated by ``YEAR_SEP``.
    """
    index = returns.index
    assert isinstance(index, pd.DatetimeIndex)
    blend_index = first_blend.index
    assert isinstance(blend_index, pd.DatetimeIndex)
    in_year = returns[calendar_years(index) == year]
    columns = [
        *(in_year[name] for name in labels),
        first_blend[calendar_years(blend_index) == year],
    ]
    assert len(columns) == len(labels) + 1
    cells = tuple(
        f"{stats(series)['SR']:.2f}{YEAR_SEP}{float(series.sum()):+.2%}"
        for series in columns
    )
    assert len(cells) == len(columns)
    return (str(year), *cells)
