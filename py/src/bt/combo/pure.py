"""Blend arithmetic and statistics for ``bt combo``.

Every function here is stateless: it takes already-loaded series/frames and
returns new values. I/O, subprocess re-runs and candle loading live in
``src.bt.combo.runs``; the numeric table build in ``src.bt.combo.build``; the
dumb views in ``src.bt.combo.report``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import pandas as pd

from src.bt.combo.types import WeightVector
from src.bt.metrics import alpha_beta

#: Weight vectors must sum to 1 within this tolerance.
WEIGHT_TOL: float = 1e-6
#: Annualisation factor for daily-return statistics.
TRADING_DAYS: float = 252.0
#: Characters kept from the start of a truncated strategy label.
LABEL_HEAD: Final[int] = 8
#: Characters kept from the end of a truncated strategy label.
LABEL_TAIL: Final[int] = 8
#: Marker standing in for the dropped middle of a truncated label.
LABEL_SEP: Final[str] = ".."
#: Longest label that already fits head + separator + tail.
LABEL_FITS: Final[int] = LABEL_HEAD + len(LABEL_SEP) + LABEL_TAIL


def blend_returns(returns: pd.DataFrame, weights: WeightVector) -> pd.Series:
    """Daily-rebalanced blend of the aligned return columns: ``sum(w_i * r_i)``."""
    assert len(weights) == returns.shape[1]
    assert abs(sum(weights) - 1.0) < WEIGHT_TOL
    return returns.mul(pd.Series(weights, index=returns.columns), axis="columns").sum(
        axis=1
    )


def sharpe(returns: pd.Series) -> float:
    """Annualised Sharpe of a daily return series; 0.0 when the vol is zero.

    The cheapest correct SR: mean over std, annualised by ``TRADING_DAYS``, with
    no compounding, drawdown or tail work — the per-year table needs only this.
    """
    std = returns.std()
    vol = float(std * np.sqrt(TRADING_DAYS))
    return float(returns.mean() / std * np.sqrt(TRADING_DAYS)) if vol > 0 else 0.0


def stats(returns: pd.Series) -> dict[str, float]:
    """Sharpe / annualised return / vol / max drawdown / total from a return series."""
    eq = (1.0 + returns).cumprod()
    ann = float(eq.iloc[-1] ** (TRADING_DAYS / len(returns)) - 1.0)
    vol = float(returns.std() * np.sqrt(TRADING_DAYS))
    dd = float((eq / eq.cummax() - 1.0).min())
    return {
        "SR": sharpe(returns),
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


def short_label(label: str) -> str:
    """Strategy label trimmed to its head and tail, or left alone if it fits.

    Head + separator + tail is 18 characters; anything up to that prints in
    full so short names stay readable, and anything longer keeps the END (which
    is where the symbol usually sits) as well as the start.
    """
    assert label
    if len(label) <= LABEL_FITS:
        return label
    return f"{label[:LABEL_HEAD]}{LABEL_SEP}{label[-LABEL_TAIL:]}"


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
    A single leg yields NO groups: its only possible vector is 100% of that same
    leg (equal-weight default or explicit ``--weights`` alike), so no blend is
    built anywhere downstream. The spec is still validated either way.
    """
    assert n >= 1
    if spec is None:
        groups: list[WeightVector] = [(1.0 / n,) * n]
    else:
        groups = []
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
    # The one single-leg decision site: a lone leg has no blend, whatever the
    # spec said (an explicit vector is still parsed and validated above).
    return [] if n == 1 else groups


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


def monthly_drawdowns(returns: pd.DataFrame) -> pd.DataFrame:
    """Worst within-month peak-to-trough drawdown per calendar month, per column.

    Within each month the equity is ``(1 + r).cumprod()`` starting from a
    month-open baseline of 1.0, its running peak is that baseline together with
    the within-month ``cummax`` (``clip(lower=1.0)``), and the cell is the
    minimum of ``equity / peak - 1`` (therefore always <= 0). NaN days are
    treated as missing observations (a zero return in the compounding path),
    matching ``monthly``'s NaN-skipping sum; a month with no observed day is NaN.
    Vectorised with grouped cumprod/cummax/min: the metrics layer's
    single-series ``max_drawdown`` has no period key to group on, so the same
    formula runs here grouped.
    """
    assert len(returns) >= 1
    index = returns.index
    assert isinstance(index, pd.DatetimeIndex)
    assert returns.shape[1] >= 1
    period = index.to_period("M")
    equity = (1.0 + returns.fillna(0.0)).groupby(period).cumprod()
    peak = equity.groupby(period).cummax().clip(lower=1.0)
    drawdown = equity / peak - 1.0
    worst = drawdown.groupby(period).min()
    observed = returns.notna().groupby(period).sum()
    out = worst.where(observed > 0)
    assert out.shape == worst.shape
    values = out.to_numpy(dtype=float)
    assert np.all(np.isnan(values) | (values <= 0.0))
    return out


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
