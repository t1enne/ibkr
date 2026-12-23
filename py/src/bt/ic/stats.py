"""Pure rank-IC statistics: forward returns, per-bar Spearman IC, summary.

No I/O and no engine wiring; these functions are unit-tested in isolation.

Conventions:
- ``forward_returns`` computes ``close[t + h] / close[t] - 1`` per symbol on
  that symbol's own finite base bars (``h`` of its own bars), then aligns to
  the supplied frame index by ``ffill``; the last ``h`` own bars are NaN.
- ``rank_ic`` computes one cross-sectional Spearman correlation per row across
  symbols. A row is NaN unless at least three symbols have finite values in
  BOTH inputs and the score row has non-zero variance.
- Pooled fallback: a panel with fewer than three symbol columns makes
  ``rank_ic`` pool every finite ``(score, fwd)`` pair into one Spearman
  correlation and returns it as a one-element Series, so a single-symbol
  strategy still reports a number.
- ``ic_summary`` aggregates the finite per-bar ICs: mean, t-stat
  ``mean / (std(ddof=1) / sqrt(n))``, information ratio ``mean / std`` and
  hit rate (fraction > 0). Fewer than two valid bars yields NaN for t/IR/hit.
- Timing convention: the score at bar ``t`` comes from signals emitted during
  bar ``t`` (visible at ``t``, no future leakage); the forward return is
  ``close[t] -> close[t + h]`` whereas the engine's default fills at the NEXT
  bar's open, so this IC measures signal quality, not executable PnL.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.bt.ic.types import IcSummary

_MIN_CROSS_SECTION = 3


def forward_returns(close: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Return ``close[t + horizon] / close[t] - 1`` per symbol on its own bars.

    Each column's non-NaN series is shifted by ``horizon`` of its own bars,
    then reindexed to the frame's index with ``method="ffill"`` so a symbol
    missing a union row carries its last own bar's forward return (a NaN row
    stays NaN).

    Args:
        close: Wide close-price frame (rows = base-bar timestamps, columns =
            symbols), NaN where a symbol has no bar.
        horizon: Forward horizon in the symbol's own base bars (must be >= 1).

    Returns:
        Same-shape DataFrame of simple forward returns; each column's last
        ``horizon`` own bars are NaN.
    """
    assert horizon >= 1, f"horizon must be >= 1, got {horizon}"
    fwd: dict[str, pd.Series] = {}
    for column in close.columns:
        own = close[column].dropna()
        raw = own.shift(-horizon) / own - 1.0
        fwd[column] = raw.reindex(close.index, method="ffill")
    return pd.DataFrame(fwd, index=close.index, columns=close.columns)


def _finite(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of ``df`` as float with non-finite entries replaced by NaN."""
    numeric = df.astype(float)
    return numeric.where(np.isfinite(numeric))


def _pooled_spearman(score: pd.DataFrame, fwd: pd.DataFrame) -> float:
    """One Spearman correlation over all finite paired observations."""
    x = score.to_numpy(dtype=float).ravel()
    y = fwd.to_numpy(dtype=float).ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) < 2:
        return float("nan")
    rx = pd.Series(x[ok]).rank(method="average").to_numpy(dtype=float)
    ry = pd.Series(y[ok]).rank(method="average").to_numpy(dtype=float)
    if np.ptp(rx) == 0.0 or np.ptp(ry) == 0.0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def rank_ic(score: pd.DataFrame, fwd: pd.DataFrame) -> pd.Series:
    """Per-row cross-sectional Spearman IC of ``score`` against ``fwd``.

    Vectorized over rows: average ranks per row, then per-row Pearson on the
    centered ranks. Rows with fewer than three symbols finite in both frames,
    or with a zero-variance score row, yield NaN. A panel with fewer than
    three symbol columns falls back to ONE pooled Spearman over all finite
    ``(score, fwd)`` pairs, returned as a one-element Series.
    """
    fwd = fwd.reindex(index=score.index, columns=score.columns)
    if score.shape[1] < _MIN_CROSS_SECTION:
        return pd.Series([_pooled_spearman(score, fwd)])
    xs = _finite(score)
    ys = _finite(fwd)
    valid = xs.notna() & ys.notna()
    rx = xs.where(valid).rank(axis=1, method="average")
    ry = ys.where(valid).rank(axis=1, method="average")
    xr = rx.sub(rx.mean(axis=1), axis=0).where(valid, 0.0)
    yr = ry.sub(ry.mean(axis=1), axis=0).where(valid, 0.0)
    num = (xr * yr).sum(axis=1)
    den = np.sqrt((xr * xr).sum(axis=1) * (yr * yr).sum(axis=1))
    corr = num.div(den.where(den > 0.0))
    count = valid.sum(axis=1)
    return corr.where(count >= _MIN_CROSS_SECTION)


def ic_summary(ic: pd.Series) -> IcSummary:
    """Aggregate a per-bar IC series into mean / t / IR / hit rate / n.

    Non-finite entries are dropped before aggregation. With zero valid bars
    every statistic is NaN; with one valid bar only the mean is finite and
    t/IR/hit are NaN rather than raising. Zero standard deviation likewise
    yields NaN t/IR.
    """
    vals = ic.to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    n = int(vals.size)
    if n == 0:
        nan = float("nan")
        return IcSummary(mean=nan, t_stat=nan, ir=nan, hit_rate=nan, n=0)
    mean = float(vals.mean())
    if n < 2:
        return IcSummary(
            mean=mean, t_stat=float("nan"), ir=float("nan"), hit_rate=float("nan"), n=n
        )
    std = float(vals.std(ddof=1))
    hit_rate = float((vals > 0.0).mean())
    if not math.isfinite(std) or std <= 1e-15:
        return IcSummary(
            mean=mean, t_stat=float("nan"), ir=float("nan"), hit_rate=hit_rate, n=n
        )
    return IcSummary(
        mean=mean,
        t_stat=mean / (std / float(np.sqrt(n))),
        ir=mean / std,
        hit_rate=hit_rate,
        n=n,
    )


__all__ = ["forward_returns", "ic_summary", "rank_ic"]
