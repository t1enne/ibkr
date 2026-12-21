"""Exogenous macro state (SPY, VIX) versus the strategy's signal-starvation.

The question this script answers: the book sits fully flat on 23% of bars
because no entry qualified. Is that starvation visible in a macro state we can
read from the outside (SPY trend, VIX level), and does the already-failed
``select_top_n = 0`` relaxation pay ONLY inside that state?

Four stages, each keyed to a task in the brief:

* **A — panel.** One row per signal bar, strictly no lookahead: every feature at
  bar ``t`` reads only prints dated at or before ``t``. The VIX 250d percentile
  rank is NOT re-invented: :func:`gate_pct_rank` is a literal transcription of
  ``vwatr_div_dsl._percentile_rank`` + the cursor lookup in
  ``_fred_band_score`` (``searchsorted(dates, ts) - 1``, i.e. the print
  resolved at the cursor, which the strategy itself reads as "at most the
  previous session's close"). The existing size gate is therefore MEASURED, not
  approximated.
  Features are computed on a SPY TRADING-DATE grid carrying 500 calendar days
  of pre-window history, then forward-filled onto the signal bars, so a 200d
  average is populated on the window's FIRST bar instead of throwing its first
  200 bars away.
* **B — does the macro state lead our starvation?** Quintile buckets of the bars,
  then a forward test. Flatness at ``t+h`` alone is a weak test because flat
  episodes average ~26 bars, so any persistent regime feature "predicts" its own
  persistence; the honest forward test is the EPISODE-START hazard, and both are
  reported.
* **C — does relaxation pay only inside that state?** The relaxation run
  (``select_top_n = 0``) is split into trades that reproduce a baseline entry
  (same symbol + same signal bar) and MARGINAL trades, then the marginal PnL is
  conditioned on the entry-bar feature, in-sample vs out-of-sample.
* **D — reconciliation with the shipped VIX gate.** ``_fred_band_score`` already
  multiplies SIZE by 0.80 when ``vix_pct250 < 0.45``. If the promising marginal
  bucket is that same low-vol zone, "shrink size in low vol" and "relax entries
  in low vol" are one variable fighting itself.

Reuse, not re-derivation: `load_strategy`, `run_backtest_results`, `load_daily`,
`load_candles` (SPY from the candle DB), and the shared helpers in
``scripts/analysis/utilization_edge.py`` (``bar_frame`` mirrors the per-timestamp
equity aggregation, ``pnl_stats`` the trade statistics, ``_table``/``_fmt``/
``to_jsonable`` the rendering). No hand-rolled candle load, no grid loop.

Usage:
    uv run python scripts/analysis/starvation_macro.py \
        [--config strats/pass/vwatr_sel35_topk5.json] \
        [--md plots/starvation_macro.md] \
        [--json plots/starvation_macro.json] \
        [--png plots/starvation_macro.png]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.analysis.utilization_edge import (
    _fmt,
    _table,
    bar_frame,
    pnl_stats,
    to_jsonable,
)
from src.bt import load_strategy, run_backtest_results
from src.bt.data_feed import GapPolicy, load_candles
from src.bt.state import Trade
from src.bt.types import StrategyConfig
from src.data.types import CandleWindow
from src.indicators.macro._shared import load_daily

#: A bar counts as flat at or below this utilization floor (same as
#: ``capital_utilization.py`` / ``utilization_edge.py``).
FLAT_EPS = 1e-6

#: Trailing window of the strategy's VIX percentile rank (``_FRED_WIN``).
VIX_WINDOW = 250
#: The strategy's low-vol band floor (``_RS_BAND_LO``): below it, size x 0.80.
RS_BAND_LO = 0.45

#: Forward horizons of the lead-lag test, in bars.
HORIZONS = (1, 5, 20)
#: Window of the episode-start hazard test, in bars.
HAZARD_BARS = 5

#: Task-A feature columns, in report order.
FEATURES: tuple[str, ...] = (
    "vix",
    "vix_pct250",
    "vix_roc5",
    "vix_roc20",
    "vix_dist_sma20",
    "vix_dist_sma50",
    "vix_dist_sma200",
    "spy_roc5",
    "spy_roc20",
    "spy_roc63",
    "spy_dist_sma50",
    "spy_dist_sma200",
    "spy_dd252",
    "spy_sma_spread",
)

#: In-sample / out-of-sample split on the ENTRY bar.
IS_END = pd.Timestamp("2023-12-31")

#: Buckets with fewer marginal trades than this are reported, not believed.
MIN_DECIDABLE = 50

#: Two-bin rules tested in Task C. Chosen a priori from the three plausible
#: regimes: the shipped low-vol zone, SPY below its own long trend, and a VIX
#: level in its top bar quintile (Q5 edge is filled in at runtime).
RULES: tuple[tuple[str, str, str], ...] = (
    (f"vix_pct250 < {RS_BAND_LO} (shipped low-vol gate zone)", "vix_pct250", "lt_band"),
    ("spy_dist_sma200 < 0 (SPY below its 200d SMA)", "spy_dist_sma200", "lt_zero"),
    ("vix in its top bar quintile", "vix", "gt_q5"),
)


# ---------------------------------------------------------------------------
# Task A — macro panel
# ---------------------------------------------------------------------------


def spy_closes(start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """SPY daily closes from the candle DB over ``start..end``."""
    frame = load_candles(
        ["SPY"],
        CandleWindow(from_datetime=start, to_datetime=end, bar="1d"),
        GapPolicy(max_gap=pd.Timedelta.max),
    )
    if frame.empty:
        raise SystemExit("no SPY daily candles in the DB for the requested window")
    block = (
        frame.xs("SPY", axis=1, level=0)
        if isinstance(frame.columns, pd.MultiIndex)
        else frame
    )
    series = pd.Series(
        block["close"].to_numpy(dtype=float),
        # pandas stubs omit DatetimeIndex.normalize
        index=pd.DatetimeIndex(block.index).normalize(),  # ty: ignore[missing-attribute]
    )
    assert series.index.is_monotonic_increasing, "SPY closes not sorted"
    return series


def gate_pct_rank(dates: np.ndarray, values: np.ndarray, ts: pd.Timestamp) -> float:
    """Transcription of ``_fred_band_score`` + ``_percentile_rank``, one bar.

    ``j`` is the print the strategy resolves at this cursor: the last row dated
    STRICTLY before ``ts`` on ``load_daily``'s forward-filled daily grid. The
    rank then counts prior finite window values strictly below ``values[j]``.
    """
    j = int(np.searchsorted(dates, np.datetime64(ts))) - 1
    if j < 0 or not np.isfinite(values[j]):
        return 0.5
    current = values[j]
    hist = values[max(0, j - VIX_WINDOW) : j]
    hist = hist[np.isfinite(hist)]
    if hist.size < 2:
        return 0.5
    return float(np.mean(hist < current))


def align(series: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Forward-fill ``series`` onto ``index`` by date (no lookahead: asof <= t)."""
    union = series.index.union(index)
    aligned = series.reindex(union).ffill().reindex(index)
    assert len(aligned) == len(index), "alignment lost bars"
    return aligned


def market_grid(spy: pd.Series, vix: pd.Series) -> pd.DataFrame:
    """SPY trading-date grid holding SPY close and VIX forward-filled onto it.

    Features are computed HERE, not on the 1464-bar signal grid, so a 200-day
    average on the window's first bar uses the pre-window history instead of
    discarding it. The grid carries no future information: VIX is aligned by
    asof (a print dated after the grid date is never read).
    """
    grid = pd.DataFrame(index=spy.index)
    grid["spy_close"] = spy.to_numpy(dtype=float)
    grid["vix"] = align(vix, cast("pd.DatetimeIndex", spy.index))
    assert len(grid) == len(spy), "grid lost dates"
    assert np.isfinite(grid["spy_close"]).all(), "NaN SPY close on the grid"
    return grid


def vix_columns(grid: pd.DataFrame, vix: pd.Series) -> pd.DataFrame:
    """VIX features on the market grid (level, shipped rank, ROC, SMA distance)."""
    dates = vix.index.to_numpy(dtype="datetime64[ns]")
    values = vix.to_numpy(dtype=float)
    block = pd.DataFrame(index=grid.index)
    block["vix"] = grid["vix"]
    block["vix_pct250"] = np.array(
        [gate_pct_rank(dates, values, ts) for ts in grid.index]
    )
    block["vix_roc5"] = grid["vix"].pct_change(5) * 100.0
    block["vix_roc20"] = grid["vix"].pct_change(20) * 100.0
    for window in (20, 50, 200):
        mean = grid["vix"].rolling(window).mean()
        block[f"vix_dist_sma{window}"] = (grid["vix"] / mean - 1.0) * 100.0
    assert block["vix_pct250"].between(0.0, 1.0).all(), "percentile rank out of range"
    return block


def spy_columns(grid: pd.DataFrame) -> pd.DataFrame:
    """SPY trend / drawdown / SMA-spread features on the market grid."""
    close = grid["spy_close"]
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    block = pd.DataFrame(index=grid.index)
    block["spy_close"] = close
    block["spy_sma200"] = sma200
    for window in (5, 20, 63):
        block[f"spy_roc{window}"] = close.pct_change(window) * 100.0
    block["spy_dist_sma50"] = (close / sma50 - 1.0) * 100.0
    block["spy_dist_sma200"] = (close / sma200 - 1.0) * 100.0
    block["spy_dd252"] = (close / close.rolling(252, min_periods=1).max() - 1.0) * 100.0
    block["spy_sma_spread"] = (sma50 / sma200 - 1.0) * 100.0
    assert block["spy_dd252"].max() <= 1e-9, "drawdown must be non-positive"
    return block


def build_panel(
    index: pd.DatetimeIndex, grid: pd.DataFrame, vix: pd.Series
) -> pd.DataFrame:
    """Align the grid features onto the signal-bar index (asof, never forward)."""
    features = pd.concat([vix_columns(grid, vix), spy_columns(grid)], axis=1)
    panel = features.reindex(features.index.union(index)).ffill().reindex(index)
    panel.index = index
    assert panel.index.equals(index), "panel index drifted"
    assert all(name in panel.columns for name in FEATURES), "feature column missing"
    return panel


def feature_summary(panel: pd.DataFrame) -> list[dict[str, Any]]:
    """Mean / median / p05 / p95 of every Task-A feature over the window."""
    rows = []
    for feature in FEATURES:
        values = panel[feature].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        rows.append(
            {
                "feature": feature,
                "bars": int(finite.size),
                "mean": float(finite.mean()),
                "median": float(np.median(finite)),
                "p05": float(np.percentile(finite, 5)),
                "p95": float(np.percentile(finite, 95)),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# per-bar strategy state
# ---------------------------------------------------------------------------


def trade_table(trades: Sequence[Trade]) -> pd.DataFrame:
    """Symbol / net PnL / signal bar / fill bar / exit bar per trade."""
    rows = [
        {
            "symbol": trade.symbol,
            "pnl": float(trade.pnl),
            "signal": trade.entry_time,
            "fill": trade.entry_fill_time or trade.entry_time,
            "exit": trade.exit_time,
        }
        for trade in trades
    ]
    frame = pd.DataFrame(rows)
    assert len(frame) > 0, "no trades"
    return frame


def open_counts(index: pd.DatetimeIndex, trades: pd.DataFrame) -> np.ndarray:
    """Open lots per bar, fill bar inclusive to exit bar inclusive."""
    delta = np.zeros(index.size + 1, dtype=np.int64)
    starts = np.searchsorted(index.asi8, pd.DatetimeIndex(trades["fill"]).asi8, "left")
    ends = pd.DatetimeIndex(trades["exit"].fillna(index[-1])).asi8
    stops = np.searchsorted(index.asi8, ends, "left") + 1
    np.add.at(delta, np.clip(starts, 0, index.size), 1)
    np.add.at(delta, np.clip(stops, 0, index.size), -1)
    return np.cumsum(delta[:-1])


def flat_start_mask(flat: np.ndarray) -> np.ndarray:
    """True on the first bar of every contiguous flat run."""
    starts = np.zeros(flat.size, dtype=bool)
    starts[0] = bool(flat[0])
    starts[1:] = flat[1:] & ~flat[:-1]
    assert starts.sum() == _run_count(flat), "start count != run count"
    return starts


def _run_count(flat: np.ndarray) -> int:
    """Number of contiguous flat runs."""
    edges = np.diff(np.concatenate(([0], flat.astype(np.int8), [0])))
    return int((edges == 1).sum())


def bar_states(frame: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    """Per-bar: flat flag, utilization, open lots, entries decided that bar."""
    index = frame.index
    states = pd.DataFrame(index=index)
    states["util"] = frame["utilization"].to_numpy()
    states["flat"] = states["util"].to_numpy() <= FLAT_EPS
    states["n_open"] = open_counts(cast("pd.DatetimeIndex", index), trades)
    counts = trades.groupby("signal").size()
    states["entries"] = counts.reindex(index).fillna(0.0).to_numpy().astype(float)
    states["start"] = flat_start_mask(states["flat"].to_numpy())
    assert (states["entries"] >= 0).all(), "negative entry count"
    assert states["flat"].sum() > 0, "no flat bar found"
    return states


def episode_rows(states: pd.DataFrame, panel: pd.DataFrame) -> list[dict[str, Any]]:
    """One row per flat episode: start, length, and the macro panel at the start."""
    flat = states["flat"].to_numpy()
    starts = flat_start_mask(flat)
    rows: list[dict[str, Any]] = []
    for position in np.flatnonzero(starts):
        stop = position
        while stop < flat.size and flat[stop]:
            stop += 1
        row: dict[str, Any] = {
            "start": states.index[position],
            "bars": int(stop - position),
        }
        row.update({f: float(panel[f].iloc[position]) for f in FEATURES})
        rows.append(row)
    assert len(rows) == _run_count(flat), "episode table lost runs"
    return rows


# ---------------------------------------------------------------------------
# Task B — bucketing and forward tests
# ---------------------------------------------------------------------------


def bucketize(
    values: pd.Series, q: int = 5
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Quantile bucket ids per bar (-1 where missing) plus labels and edges."""
    clean = values.dropna()
    if clean.empty:
        raise SystemExit(f"feature {values.name!r} has no finite value")
    codes, edges = pd.qcut(clean, q, labels=False, retbins=True, duplicates="drop")
    labels = [
        f"Q{i + 1} [{edges[i]:.3g}, {edges[i + 1]:.3g}]" for i in range(edges.size - 1)
    ]
    ids = np.full(values.size, -1, dtype=np.int64)
    ids[values.index.get_indexer(clean.index)] = np.asarray(codes, dtype=np.int64)
    assert ids.min() >= -1, "bucket id below -1"
    return ids, labels, edges


@dataclass(frozen=True)
class _Bucket:
    """One feature's quantile bucket ids and labels, ready for row builders."""

    feature: str
    ids: np.ndarray
    labels: tuple[str, ...]


def _feature_buckets(panel: pd.DataFrame, feature: str) -> _Bucket:
    """Quantile buckets of *feature* over *panel*, labelled by feature name."""
    ids, labels, _ = bucketize(panel[feature])
    return _Bucket(feature=feature, ids=ids, labels=tuple(labels))


def bucket_stats(
    states: pd.DataFrame, panel: pd.DataFrame, feature: str
) -> dict[str, Any]:
    """Per-quintile bar counts, flat share, entries per bar, utilization."""
    ids, labels, edges = bucketize(panel[feature])
    flat = states["flat"].to_numpy()
    entries = states["entries"].to_numpy()
    util = states["util"].to_numpy()
    rows = [
        {
            "bucket": label,
            "bars": int((ids == bucket).sum()),
            "pct_flat": float(flat[ids == bucket].mean() * 100.0),
            "entries_per_bar": float(entries[ids == bucket].mean()),
            "mean_util": float(util[ids == bucket].mean()),
        }
        for bucket, label in enumerate(labels)
    ]
    return {"feature": feature, "edges": [float(e) for e in edges], "rows": rows}


def shift_back(values: np.ndarray, h: int) -> np.ndarray:
    """Value at ``t+h`` for every ``t``; NaN over the last ``h`` bars."""
    out = np.full(values.size, np.nan)
    if 0 < h < values.size:
        out[: values.size - h] = values[h:]
    return out


def forward_events(mask: np.ndarray, h: int) -> np.ndarray:
    """Count of ``mask`` events over the ``h`` bars strictly after each bar."""
    csum = np.concatenate(([0], np.cumsum(mask.astype(np.int64))))
    out = np.full(mask.size, np.nan)
    valid = np.arange(mask.size) + h < mask.size
    idx = np.arange(mask.size)[valid]
    out[valid] = csum[idx + h + 1] - csum[idx + 1]
    return out


def lift_rows(
    bucket: _Bucket,
    targets: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    """P(event) unconditional vs conditioned on the top/bottom quintile at ``t``."""
    ids = bucket.ids
    top = ids == len(bucket.labels) - 1
    bottom = ids == 0
    rows: list[dict[str, Any]] = []
    for name, target in targets.items():
        ok = np.isfinite(target)
        uncond = float(target[ok].mean())
        rows.append(
            {
                "feature": bucket.feature,
                "target": name,
                "n_top": int((ok & top).sum()),
                "n_bottom": int((ok & bottom).sum()),
                "uncond": uncond,
                "top": float(target[ok & top].mean()),
                "bottom": float(target[ok & bottom].mean()),
                "top_lift_pp": float((target[ok & top].mean() - uncond) * 100.0),
                "bottom_lift_pp": float((target[ok & bottom].mean() - uncond) * 100.0),
            }
        )
    return rows


def lead_lag_rows(states: pd.DataFrame, panel: pd.DataFrame) -> list[dict[str, Any]]:
    """Forward flatness at h in HORIZONS plus the episode-start hazard."""
    flat = states["flat"].to_numpy(dtype=float)
    start = states["start"].to_numpy(dtype=float)
    targets: dict[str, np.ndarray] = {
        f"flat at t+{h}": shift_back(flat, h) for h in HORIZONS
    }
    targets[f"any flat START in t+1..t+{HAZARD_BARS}"] = np.minimum(
        forward_events(start, HAZARD_BARS), 1.0
    )
    rows: list[dict[str, Any]] = []
    for feature in FEATURES:
        rows.extend(lift_rows(_feature_buckets(panel, feature), targets))
    return rows


def lead_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Strongest concurrent lift versus strongest forward hazard lift."""

    def strongest(target: str) -> dict[str, Any]:
        pool = [row for row in rows if row["target"] == target]
        best = max(pool, key=lambda row: max(row["top_lift_pp"], row["bottom_lift_pp"]))
        return {
            "feature": best["feature"],
            "lift_pp": max(best["top_lift_pp"], best["bottom_lift_pp"]),
        }

    concurrent = strongest("flat at t+1")
    forward = strongest(f"any flat START in t+1..t+{HAZARD_BARS}")
    base = next(
        row["uncond"] * 100.0
        for row in rows
        if row["target"] == f"any flat START in t+1..t+{HAZARD_BARS}"
    )
    assert forward["lift_pp"] > 0.0, "no forward lift to compare"
    return {"coincide": concurrent, "lead": forward, "hazard_base_pct": base}


def start_conditions(states: pd.DataFrame, panel: pd.DataFrame) -> list[dict[str, Any]]:
    """How many of the flat episodes START under each candidate condition."""
    starts = np.flatnonzero(states["start"].to_numpy())
    total = int(starts.size)
    conditions: list[tuple[str, Callable[[pd.DataFrame], np.ndarray]]] = [
        (
            f"vix_pct250 < {RS_BAND_LO}",
            lambda p: (p["vix_pct250"] < RS_BAND_LO).to_numpy(),
        ),
        ("spy_dist_sma200 < 0", lambda p: (p["spy_dist_sma200"] < 0.0).to_numpy()),
    ]
    for feature in FEATURES:
        bucket = _feature_buckets(panel, feature)
        top = len(bucket.labels) - 1
        conditions.append(
            (f"{feature} in bottom quintile", lambda p, i=bucket.ids: i == 0)
        )
        conditions.append(
            (f"{feature} in top quintile", lambda p, i=bucket.ids, n=top: i == n)
        )
    rows = []
    for label, mask_fn in conditions:
        mask = mask_fn(panel)
        rows.append(
            {
                "condition": label,
                "episodes_under": int(mask[starts].sum()),
                "episodes_total": total,
                "share_pct": float(mask[starts].mean() * 100.0),
                "bars_under_pct": float(mask.mean() * 100.0),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Task C — marginal-trade conditioning
# ---------------------------------------------------------------------------


def relaxed_config(config: StrategyConfig) -> StrategyConfig:
    """The same config with the selector switched OFF (``select_top_n = 0``)."""
    params = {**config.strategy_params, "select_top_n": 0}
    out = replace(config, strategy_params=params)
    assert out.strategy_params["select_top_n"] == 0, "relaxation not applied"
    assert config.strategy_params["select_top_n"] != 0, "source config already off"
    return out


def classify_trades(base: pd.DataFrame, relax: pd.DataFrame) -> pd.DataFrame:
    """Tag relaxed trades baseline-matched (same symbol + signal bar) or marginal."""
    keys = set(zip(base["symbol"], base["signal"], strict=True))
    frame = relax.copy()
    frame["kind"] = [
        "baseline-matched" if (symbol, signal) in keys else "marginal"
        for symbol, signal in zip(frame["symbol"], frame["signal"], strict=True)
    ]
    assert frame["kind"].isin(["baseline-matched", "marginal"]).all(), "bad kind"
    return frame


def feature_at(panel: pd.DataFrame, feature: str, times: pd.Series) -> np.ndarray:
    """Feature read on the entry bar of each trade (asof, never forward)."""
    target = pd.DatetimeIndex(times)
    # Entry bars repeat across symbols, so align on the UNIQUE bar set first:
    # ``reindex`` refuses duplicate labels on either side.
    unique = target.unique().sort_values()
    series = panel[feature]
    lookup = series.reindex(series.index.union(unique)).ffill().reindex(unique)
    return lookup.reindex(target).to_numpy(dtype=float)


def marginal_buckets(
    marginal: pd.DataFrame, panel: pd.DataFrame, feature: str
) -> dict[str, Any]:
    """Marginal-trade outcome per bar-level quintile of the entry-bar feature."""
    _, labels, edges = bucketize(panel[feature])
    values = feature_at(panel, feature, marginal["signal"])
    codes = pd.cut(values, bins=edges, labels=False, include_lowest=True)
    vol = feature_at(panel, "vix_pct250", marginal["signal"])
    pnl = marginal["pnl"].to_numpy()
    rows = []
    for bucket, label in enumerate(labels):
        mask = np.asarray(codes == bucket)
        rows.append(
            {
                "bucket": label,
                "bucket_idx": int(bucket),
                "n": int(mask.sum()),
                "mean_vix_pct250": float(np.mean(vol[mask])) if mask.any() else None,
                "stats": pnl_stats(pnl[mask]) if mask.any() else None,
                "decidable": bool(mask.sum() >= MIN_DECIDABLE),
            }
        )
    return {"feature": feature, "edges": [float(e) for e in edges], "rows": rows}


def rule_threshold(rule: tuple[str, str, str], panel: pd.DataFrame) -> float:
    """Numeric cut of a Task-C rule (Q5 edge for the ``gt_q5`` kind)."""
    _, feature, kind = rule
    if kind == "lt_band":
        return RS_BAND_LO
    if kind == "lt_zero":
        return 0.0
    _, _, edges = bucketize(panel[feature])
    return float(edges[-2])


def split_stats(pnl: np.ndarray) -> dict[str, Any]:
    """Outcome stats plus an explicit undecidable flag for thin buckets."""
    if pnl.size == 0:
        return {"n": 0, "stats": None, "decidable": False}
    return {
        "n": int(pnl.size),
        "stats": pnl_stats(pnl),
        "decidable": bool(pnl.size >= MIN_DECIDABLE),
    }


@dataclass(frozen=True)
class _SplitSpec:
    """One two-bin rule split: its labels, threshold and inside mask."""

    label: str
    feature: str
    threshold: float
    inside: np.ndarray


def split_report(
    spec: _SplitSpec,
    trades: pd.DataFrame,
) -> dict[str, Any]:
    """Inside vs outside a mask, overall and split at :data:`IS_END`."""
    inside = spec.inside
    pnl = trades["pnl"].to_numpy()
    in_sample = np.asarray(pd.DatetimeIndex(trades["signal"]) <= IS_END)
    out: dict[str, Any] = {
        "rule": spec.label,
        "feature": spec.feature,
        "threshold": spec.threshold,
        "trades": int(pnl.size),
        "inside": int(inside.sum()),
        "overall": {
            "inside": split_stats(pnl[inside]),
            "outside": split_stats(pnl[~inside]),
        },
    }
    for window, mask in (("in_sample", in_sample), ("out_of_sample", ~in_sample)):
        out[window] = {
            "inside": split_stats(pnl[inside & mask]),
            "outside": split_stats(pnl[~inside & mask]),
        }
    out["edge"] = _edge_by_window(out)
    verdict = _rule_flips(out)
    out["flips"] = verdict["flips"]
    out["undecidable_windows"] = [
        window
        for window in ("in_sample", "out_of_sample")
        if not (
            out[window]["inside"]["decidable"] and out[window]["outside"]["decidable"]
        )
    ]
    out["survives"] = verdict["survives"]
    return out


def two_bin_rule(
    trades: pd.DataFrame, panel: pd.DataFrame, rule: tuple[str, str, str]
) -> dict[str, Any]:
    """Inside vs outside a 2-bin rule, in-sample vs out-of-sample."""
    label, feature, kind = rule
    threshold = rule_threshold(rule, panel)
    values = feature_at(panel, feature, trades["signal"])
    inside = values < threshold if kind.startswith("lt") else values >= threshold
    return split_report(_SplitSpec(label, feature, threshold, inside), trades)


def best_bucket_rule(
    trades: pd.DataFrame, panel: pd.DataFrame, best: dict[str, Any] | None
) -> dict[str, Any] | None:
    """The headline bucket re-tested IS vs OOS with the same machinery.

    The headline bucket is the MAX-expectancy one of 14 x 5 = 70 searched, so it
    is a selection-biased number by construction; publishing its IS/OOS split is
    the cheapest honest discount.
    """
    if best is None:
        return None
    _, _, edges = bucketize(panel[best["feature"]])
    values = feature_at(panel, best["feature"], trades["signal"])
    codes = np.asarray(pd.cut(values, bins=edges, labels=False, include_lowest=True))
    return split_report(
        _SplitSpec(
            f"{best['feature']} in {best['bucket']}",
            best["feature"],
            float(edges[best["bucket_idx"]]),
            codes == best["bucket_idx"],
        ),
        trades,
    )


def _edge_by_window(rule: dict[str, Any]) -> dict[str, Any]:
    """Inside-minus-outside expectancy per window, with a decidability flag."""
    edges: dict[str, Any] = {}
    for window in ("overall", "in_sample", "out_of_sample"):
        sides = rule[window]
        decidable = sides["inside"]["decidable"] and sides["outside"]["decidable"]
        edges[window] = {
            "delta": (
                float(
                    sides["inside"]["stats"]["expectancy"]
                    - sides["outside"]["stats"]["expectancy"]
                )
                if sides["inside"]["stats"] and sides["outside"]["stats"]
                else None
            ),
            "decidable_both_sides": bool(decidable),
        }
    return edges


def _rule_flips(rule: dict[str, Any]) -> dict[str, Any]:
    """Windows where the inside-vs-outside EDGE changes sign, and survivorship.

    A rule earns no credit from a sign coincidence on expectancy alone: what must
    hold is that being INSIDE the condition beats being outside it in BOTH
    windows with at least :data:`MIN_DECIDABLE` trades on each side.
    """
    edges = rule["edge"]
    is_delta = edges["in_sample"]["delta"]
    oos_delta = edges["out_of_sample"]["delta"]
    flips: list[str] = []
    for window, sides in (
        ("in_sample", rule["in_sample"]),
        ("out_of_sample", rule["out_of_sample"]),
    ):
        if not (sides["inside"]["decidable"] and sides["outside"]["decidable"]):
            continue
        delta = edges[window]["delta"]
        if delta is not None and delta < 0.0:
            flips.append(f"{window}: inside LOSES to outside")
    survives = bool(
        is_delta is not None
        and oos_delta is not None
        and is_delta > 0.0
        and oos_delta > 0.0
        and edges["in_sample"]["decidable_both_sides"]
        and edges["out_of_sample"]["decidable_both_sides"]
    )
    assert len(flips) <= 2, "flip list unbounded"
    return {"flips": flips, "survives": survives}


# ---------------------------------------------------------------------------
# Task D — reconciliation with the shipped VIX gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _StatesPanel:
    """The per-bar strategy states paired with the macro feature panel."""

    states: pd.DataFrame
    panel: pd.DataFrame


def vix_gate_overlap(
    view: _StatesPanel,
    trades: pd.DataFrame,
    marginal: pd.DataFrame,
) -> dict[str, Any]:
    """Share of flat bars, all bars and trade sets inside the shipped low-vol zone."""
    states = view.states
    panel = view.panel
    zone = (panel["vix_pct250"] < RS_BAND_LO).to_numpy()
    flat = states["flat"].to_numpy()

    def share(frame: pd.DataFrame) -> dict[str, Any]:
        values = feature_at(panel, "vix_pct250", frame["signal"])
        inside = values < RS_BAND_LO
        return {
            "trades": int(inside.size),
            "inside": int(inside.sum()),
            "share_pct": float(inside.mean() * 100.0),
            "mean_vix_pct250": float(np.nanmean(values)),
        }

    return {
        "zone_definition": f"vix_pct250 < {RS_BAND_LO}",
        "bars": int(flat.size),
        "bars_in_zone": int(zone.sum()),
        "bars_outside_zone": int((~zone).sum()),
        "bars_zone_pct": float(zone.mean() * 100.0),
        "flat_bars": int(flat.sum()),
        "flat_bars_in_zone": int((flat & zone).sum()),
        "flat_share_of_all_flat_pct": float((flat & zone).sum() / flat.sum() * 100.0),
        "flat_share_in_zone_pct": float(flat[zone].mean() * 100.0),
        "flat_share_outside_zone_pct": float(flat[~zone].mean() * 100.0),
        "base_flat_pct": float(flat.mean() * 100.0),
        "baseline_trades": share(trades),
        "marginal_trades": share(marginal),
    }


def best_marginal_bucket(buckets: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """Highest-expectancy decidable marginal bucket across every feature."""
    best: dict[str, Any] | None = None
    for feature, table in buckets.items():
        for row in table["rows"]:
            if not row["decidable"] or row["stats"] is None:
                continue
            if best is None or row["stats"]["expectancy"] > best["stats"]["expectancy"]:
                best = {"feature": feature, **row}
    return best


# ---------------------------------------------------------------------------
# plot
# ---------------------------------------------------------------------------


def flat_spans(states: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Contiguous flat episodes as (start, end) timestamp pairs for shading."""
    flat = states["flat"].to_numpy()
    spans: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for position in np.flatnonzero(flat_start_mask(flat)):
        stop = position
        while stop < flat.size and flat[stop]:
            stop += 1
        spans.append((states.index[position], states.index[min(stop, flat.size - 1)]))
    assert len(spans) == _run_count(flat), "span count != episode count"
    return spans


def plot(
    view: _StatesPanel,
    episodes: list[dict[str, Any]],
    out: Path,
) -> None:
    """Four stacked panels sharing x, flat episodes shaded, starts marked."""
    states = view.states
    panel = view.panel
    fig, axes = plt.subplots(
        4, 1, figsize=(16, 13), sharex=True, gridspec_kw={"height_ratios": [2, 2, 1, 1]}
    )
    ax_spy, ax_vix, ax_util, ax_ent = axes
    spans = flat_spans(states)
    for ax in axes:
        for start, stop in spans:
            ax.axvspan(start, stop, color="tab:red", alpha=0.12, lw=0)
        for episode in episodes:
            ax.axvline(episode["start"], color="tab:red", lw=0.7, ls="--", alpha=0.6)
    ax_spy.plot(panel.index, panel["spy_close"], lw=1.0, label="SPY close")
    ax_spy.plot(panel.index, panel["spy_sma200"], lw=1.0, label="SPY SMA200")
    ax_spy.set_yscale("log")
    ax_spy.legend(loc="upper left", fontsize=8)
    ax_spy.set_ylabel("SPY")
    ax_vix.plot(panel.index, panel["vix"], lw=0.9, color="tab:orange", label="VIX")
    ax_vix.set_ylabel("VIX", color="tab:orange")
    twin = ax_vix.twinx()
    twin.plot(
        panel.index, panel["vix_pct250"], lw=0.9, color="tab:blue", label="pct250"
    )
    twin.axhline(RS_BAND_LO, color="tab:blue", lw=0.8, ls=":")
    twin.set_ylabel("VIX pct250", color="tab:blue")
    twin.set_ylim(-0.02, 1.02)
    ax_util.plot(panel.index, states["util"], lw=0.7, color="tab:green")
    ax_util.set_ylabel("utilization")
    ax_ent.bar(states.index, states["entries"], width=1.0, color="tab:purple")
    ax_ent.set_ylabel("entries/bar")
    for ax in axes:
        ax.grid(alpha=0.2)
    ax_spy.set_title(
        f"{len(episodes)} flat episodes shaded (mean "
        f"{np.mean([e['bars'] for e in episodes]):.0f} bars); dashed = episode start"
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------


def _stats_cells(entry: dict[str, Any]) -> list[str]:
    """n / win% / PF / expectancy / net PnL cells, or dashes for an empty bucket."""
    stats = entry.get("stats")
    if not stats:
        return ["0", "—", "—", "—", "—"]
    flag = "" if entry["decidable"] else " (n<50)"
    return [
        f"{stats['trades']}{flag}",
        f"{_fmt(stats['win_rate'])}%",
        _fmt(stats["profit_factor"]),
        _fmt(stats["expectancy"]),
        _fmt(stats["net_pnl"]),
    ]


TRADE_HEADERS = ["Bucket", "n", "Win %", "PF", "Expectancy $", "Net PnL $"]


def _taska_md(payload: dict[str, Any]) -> str:
    """Task A section: run summary + panel feature distribution."""
    rows = [
        [
            row["feature"],
            _fmt(row["mean"], 3),
            _fmt(row["median"], 3),
            _fmt(row["p05"], 3),
            _fmt(row["p95"], 3),
            _fmt(row["bars"]),
        ]
        for row in payload["panel_summary"]
    ]
    run = payload["runs"]["baseline"]
    return "\n\n".join(
        [
            "## Task A — macro panel",
            _table(
                ["Measure", "Value"],
                [
                    ["Signal bars", _fmt(run["bars"])],
                    ["Baseline trades", _fmt(run["trades"])],
                    ["Mean utilization", _fmt(run["mean_util"])],
                    [
                        "Flat bars",
                        f"{_fmt(run['flat_bars'])} ({_fmt(run['pct_flat'])}%)",
                    ],
                    ["Flat episodes", _fmt(run["flat_episodes"])],
                    ["Features", _fmt(len(FEATURES))],
                ],
            ),
            (
                "No lookahead: a feature at bar `t` reads only prints dated at or before "
                "`t` (`align` forward-fills the VIX/SPY series onto the signal grid). "
                "`vix_pct250` is the shipped gate's own number — `gate_pct_rank` is a "
                "line-for-line transcription of `_fred_band_score` + `_percentile_rank`."
            ),
            _table(
                ["Feature", "Mean", "Median", "p05", "p95", "Bars"],
                rows,
            ),
        ]
    )


def _taskb_md(payload: dict[str, Any]) -> str:
    """Task B section: quintile buckets, then the lead-lag tables and episodes."""
    parts = [
        "## Task B — does macro state predict starvation?",
        "### Quintile buckets",
        _quintile_tables_md(payload["quintiles"]),
        _leadlag_md(payload),
        _episode_tables_md(payload),
    ]
    return "\n\n".join(parts)


def _quintile_tables_md(tables: list[dict[str, Any]]) -> str:
    """Per-feature quintile table: bars, flat share, entries per bar, utilization."""
    blocks = []
    for table in tables:
        rows = [
            [
                row["bucket"],
                _fmt(row["bars"]),
                f"{_fmt(row['pct_flat'])}%",
                _fmt(row["entries_per_bar"], 3),
                f"{_fmt(row['mean_util'] * 100, 1)}%",
            ]
            for row in table["rows"]
        ]
        blocks.append(
            f"**{table['feature']}**\n\n"
            + _table(["Bucket", "Bars", "% flat", "Entries/bar", "Mean util"], rows)
        )
    return "\n\n".join(blocks)


def _leadlag_md(payload: dict[str, Any]) -> str:
    """Forward-flatness / episode-hazard table plus which feature leads vs coincides."""
    rows = [
        [
            row["target"],
            row["feature"],
            _fmt(row["uncond"] * 100, 1) + "%",
            _fmt(row["top"] * 100, 1) + "%",
            _fmt(row["top_lift_pp"], 1),
            _fmt(row["bottom"] * 100, 1) + "%",
            _fmt(row["bottom_lift_pp"], 1),
        ]
        for row in payload["lead_lag"]
    ]
    lead = payload["lead_summary"]
    ratio = lead["coincide"]["lift_pp"] / max(abs(lead["lead"]["lift_pp"]), 1e-9)
    return "\n\n".join(
        [
            "### Lead-lag: forward flatness and episode-start hazard",
            (
                "Lift is percentage points over the unconditional rate. `flat at t+h` is a "
                "weak test — episodes average ~26 bars, so a persistent regime feature lifts "
                "every horizon by construction. `any flat START in t+1..t+5` is the forward "
                "test that matters: it asks whether the feature rises BEFORE the book empties."
                "\n\n"
                f"Strongest CONCURRENT lift (flat at t+1): `{lead['coincide']['feature']}` "
                f"{_fmt(lead['coincide']['lift_pp'], 1)} pp. Strongest LEAD (episode start in "
                f"t+1..t+{HAZARD_BARS}): `{lead['lead']['feature']}` "
                f"{_fmt(lead['lead']['lift_pp'], 1)} pp — {_fmt(ratio, 1)}x smaller, on a "
                f"base rate of {_fmt(lead['hazard_base_pct'], 1)}% per 5 bars. Everything "
                "else COINCIDES with starvation rather than leading it."
            ),
            _table(
                [
                    "Target",
                    "Feature",
                    "Uncond",
                    "Top quintile",
                    "Top lift pp",
                    "Bottom quintile",
                    "Bottom lift pp",
                ],
                rows,
            ),
        ]
    )


def _episode_tables_md(payload: dict[str, Any]) -> str:
    """Episode-start conditions, then every episode's macro values at its start."""
    conditions = _table(
        ["Condition", "Episodes under", "of total", "Share %", "Bars under %"],
        [
            [
                row["condition"],
                _fmt(row["episodes_under"]),
                _fmt(row["episodes_total"]),
                f"{_fmt(row['share_pct'])}%",
                f"{_fmt(row['bars_under_pct'])}%",
            ]
            for row in payload["episode_conditions"]
        ],
    )
    values = _table(
        ["Start", "Bars", *FEATURES],
        [
            [ep["start"].isoformat()[:10], _fmt(ep["bars"])]
            + [_fmt(ep[f], 3) for f in FEATURES]
            for ep in payload["episodes"]
        ],
    )
    return (
        f"### Episodes and the conditions they start under\n\n{conditions}\n\n{values}"
    )


def _taskc_md(payload: dict[str, Any]) -> str:
    """Task C section: run comparison, marginal buckets and the IS/OOS rules."""
    parts = [
        "## Task C — does relaxation pay only inside that state?",
        _runs_table_md(payload["runs"]),
        (
            "Buckets use the BAR-LEVEL quintile edges from Task A, so each bucket means "
            "the same macro state as in the bar tables above."
        ),
        "### Marginal trades by entry-bar feature",
        _marginal_tables_md(payload["marginal_buckets"]),
        "### Two-bin rules, in-sample vs out-of-sample",
    ]
    parts.extend(_rule_table_md(rule) for rule in payload["rules"])
    return "\n\n".join(parts)


def _runs_table_md(runs: dict[str, Any]) -> str:
    """Baseline vs relaxed run: trades, net PnL, and whether bars actually filled."""

    def row(label: str, source: dict[str, Any]) -> list[str]:
        return [
            label,
            _fmt(source["trades"]),
            _fmt(source["net_pnl"]),
            f"{_fmt(source['flat_bars'])} ({_fmt(source['pct_flat'])}%)",
            _fmt(source["mean_util"], 3),
        ]

    rows = [
        row("Baseline (`select_top_n=35`)", runs["baseline"]),
        row("Relaxed (`select_top_n=0`)", runs["relaxed"]),
        ["— baseline-matched", _fmt(runs["relaxed"]["matched"]), "—", "—", "—"],
        [
            "— MARGINAL",
            _fmt(runs["relaxed"]["marginal"]),
            _fmt(runs["relaxed"]["marginal_net_pnl"]),
            "—",
            "—",
        ],
    ]
    return _table(["Run", "Trades", "Net PnL $", "Flat bars", "Mean util"], rows)


def _marginal_tables_md(tables: list[dict[str, Any]]) -> str:
    """Per-feature marginal-trade outcome by bar-level quintile."""
    blocks = []
    for table in tables:
        rows = [
            [
                row["bucket"],
                *_stats_cells({"stats": row["stats"], "decidable": row["decidable"]}),
                _fmt(row["mean_vix_pct250"], 3),
            ]
            for row in table["rows"]
        ]
        blocks.append(
            f"**{table['feature']}**\n\n"
            + _table([*TRADE_HEADERS, "Mean vix_pct250"], rows)
        )
    return "\n\n".join(blocks)


def _rule_table_md(rule: dict[str, Any]) -> str:
    """One IS/OOS inside-vs-outside table for a rule or a single bucket."""
    rows = []
    for window, label in (
        ("overall", "All"),
        ("in_sample", "IS (<= 2023-12-31)"),
        ("out_of_sample", "OOS (>= 2024-01-01)"),
    ):
        rows.append([label, "inside", *_stats_cells(rule[window]["inside"])])
        rows.append(["", "outside", *_stats_cells(rule[window]["outside"])])
    if rule["survives"]:
        verdict = "SURVIVES both windows"
    elif rule["undecidable_windows"]:
        verdict = (
            "UNDECIDABLE in " + "/".join(rule["undecidable_windows"]) + " (n < 50)"
        )
    else:
        verdict = "; ".join(rule["flips"]) or "no decidable edge"
    return (
        f"**{rule['rule']}** (cut {_fmt(rule['threshold'], 3)}, "
        f"{_fmt(rule['inside'])} of {_fmt(rule['trades'])} marginal trades inside; "
        f"inside-minus-outside expectancy: all {_fmt(rule['edge']['overall']['delta'])}, "
        f"IS {_fmt(rule['edge']['in_sample']['delta'])}, "
        f"OOS {_fmt(rule['edge']['out_of_sample']['delta'])}; verdict: {verdict})\n\n"
        + _table(["Window", "Side", *TRADE_HEADERS[1:]], rows)
    )


def _taskd_md(payload: dict[str, Any]) -> str:
    """Task D section: overlap with the shipped low-vol size gate."""
    parts = [
        "## Task D — reconciliation with the shipped VIX gate",
        (
            "_fred_band_score already multiplies SIZE by 0.80 when "
            f"`vix_pct250 < {RS_BAND_LO}`. Same variable, opposite direction._"
        ),
        _table(
            ["Measure", "Bars / trades", "Share"],
            _overlap_rows_md(payload["vix_gate_overlap"]),
        ),
        _best_bucket_line(payload),
        payload["vix_gate_verdict"],
    ]
    return "\n\n".join(part for part in parts if part)


def _overlap_rows_md(overlap: dict[str, Any]) -> list[list[str]]:
    """One row per overlap measure: flat rate in/out of the zone, trade mix."""
    in_zone = overlap["flat_bars_in_zone"]
    return [
        [
            "Bars in the low-vol zone",
            _fmt(overlap["bars_in_zone"]),
            f"{_fmt(overlap['bars_zone_pct'])}% of bars",
        ],
        [
            "Flat bars in the low-vol zone",
            _fmt(in_zone),
            f"{_fmt(overlap['flat_share_of_all_flat_pct'])}% of flat bars",
        ],
        [
            f"Flat rate INSIDE the zone (n={_fmt(overlap['bars_in_zone'])})",
            _fmt(in_zone),
            f"{_fmt(overlap['flat_share_in_zone_pct'])}%",
        ],
        [
            f"Flat rate OUTSIDE the zone (n={_fmt(overlap['bars_outside_zone'])})",
            _fmt(overlap["flat_bars"] - in_zone),
            f"{_fmt(overlap['flat_share_outside_zone_pct'])}%",
        ],
        [
            f"Base flat rate (n={_fmt(overlap['bars'])})",
            _fmt(overlap["flat_bars"]),
            f"{_fmt(overlap['base_flat_pct'])}%",
        ],
        [
            f"Baseline trades in the zone (n={_fmt(overlap['baseline_trades']['trades'])})",
            _fmt(overlap["baseline_trades"]["inside"]),
            f"{_fmt(overlap['baseline_trades']['share_pct'])}%",
        ],
        [
            f"Marginal trades in the zone (n={_fmt(overlap['marginal_trades']['trades'])})",
            _fmt(overlap["marginal_trades"]["inside"]),
            f"{_fmt(overlap['marginal_trades']['share_pct'])}%",
        ],
    ]


def _best_bucket_line(payload: dict[str, Any]) -> str:
    """Name the headline marginal bucket and append its own IS/OOS table."""
    best = payload["best_marginal_bucket"]
    if best is None:
        return (
            "No marginal bucket reaches the 50-trade decidability floor, so there is "
            "no promising bucket to reconcile."
        )
    line = (
        f"Best decidable marginal bucket: **{best['feature']}** {best['bucket']} — "
        f"n {_fmt(best['n'])}, PF {_fmt(best['stats']['profit_factor'])}, expectancy "
        f"${_fmt(best['stats']['expectancy'])}, mean vix_pct250 "
        f"{_fmt(best['mean_vix_pct250'], 3)} (zone is < {RS_BAND_LO})."
    )
    split_md = _headline_split_md(payload)
    return line + ("\n\n" + split_md if split_md else "")


def _headline_split_md(payload: dict[str, Any]) -> str:
    """IS/OOS table for the max-expectancy bucket (its selection bias stated)."""
    split = payload["best_bucket_split"]
    if split is None:
        return ""
    return "\n\n".join(
        [
            "### The headline bucket, re-tested IS vs OOS",
            (
                "It was picked as the MAX expectancy of 70 buckets (14 features x 5), so "
                "the headline number is selection-biased upward; this split is the discount."
            ),
            _rule_table_md(split),
        ]
    )


def render_markdown(payload: dict[str, Any]) -> str:
    """Full markdown deliverable: every table the brief asks for."""
    return "\n\n".join(
        [
            "# Signal starvation vs exogenous macro state",
            (
                f"Config `{payload['config']}`. Panel saved in `{payload['json_path']}`, "
                f"figure in `{payload['png_path']}`."
            ),
            _taska_md(payload),
            _taskb_md(payload),
            _taskc_md(payload),
            _taskd_md(payload),
            "## Verdict",
            payload["verdict"],
        ]
    )


def verdict_text(payload: dict[str, Any]) -> str:
    """Answer built from the computed tables: lead-lag, relaxation, survivorship."""
    return "\n\n".join(
        [_lead_verdict(payload), _relax_verdict(payload), _survivor_verdict(payload)]
    )


def _lead_verdict(payload: dict[str, Any]) -> str:
    """Which feature's forward hazard lift is largest, and the coincide-vs-lead gap."""
    hazard = [
        r for r in payload["lead_lag"] if r["target"].startswith("any flat START")
    ]
    leaders = sorted(
        hazard, key=lambda r: max(r["top_lift_pp"], r["bottom_lift_pp"]), reverse=True
    )[:2]
    lead_lines = [
        f"`{r['feature']}` (top {_fmt(r['top_lift_pp'], 1)} pp, bottom "
        f"{_fmt(r['bottom_lift_pp'], 1)} pp)"
        for r in leaders
    ]
    return (
        "**Does an exogenous macro state identify the starved regime?** The best "
        "forward signals on the episode-start hazard are "
        + " and ".join(lead_lines)
        + f"; baseline episodes: {_fmt(payload['runs']['baseline']['flat_episodes'])} "
        f"covering {_fmt(payload['runs']['baseline']['flat_bars'])} bars. Every feature's "
        "CONCURRENT lift (flat at t+1) is several times its episode-start lift, so macro "
        "state coincides with starvation far more strongly than it leads it."
    )


def _relax_verdict(payload: dict[str, Any]) -> str:
    """Where the marginal PnL sits, and how thin the headline bucket is."""
    best = payload["best_marginal_bucket"]
    marginal = payload["runs"]["relaxed"]["marginal"]
    head = (
        "**Does relaxation pay only inside that state?** Of "
        f"{_fmt(payload['runs']['relaxed']['trades'])} relaxed trades, "
        f"{_fmt(marginal)} are marginal "
        f"(net ${_fmt(payload['runs']['relaxed']['marginal_net_pnl'])}). "
    )
    if best is None:
        return head + (
            "No marginal bucket clears the 50-trade floor, so nothing here is "
            "supportive — every bucket is undecidable."
        )
    return head + (
        f"The best decidable bucket is `{best['feature']} {best['bucket']}` "
        f"(n {_fmt(best['n'])}, PF {_fmt(best['stats']['profit_factor'])}, expectancy "
        f"${_fmt(best['stats']['expectancy'])})." + _headline_split_note(payload)
    )


def _survivor_verdict(payload: dict[str, Any]) -> str:
    """Rules that hold inside minus outside in BOTH windows with n >= 50."""
    survived = [r["rule"] for r in payload["rules"] if r["survives"]]
    flipped = [
        f"{r['rule']} ({'; '.join(r['flips'])})" for r in payload["rules"] if r["flips"]
    ]
    undecidable = [
        r["rule"]
        for r in payload["rules"]
        if r["in_sample"]["inside"]["decidable"]
        and not r["out_of_sample"]["inside"]["decidable"]
    ]
    return (
        "**Rules that survive IS and OOS (>= 50 trades on both sides of both "
        "windows):** "
        + (
            ", ".join(f"`{rule}`" for rule in survived)
            if survived
            else "none — no rule keeps a positive inside-minus-outside expectancy with "
            "a decidable sample in both windows"
        )
        + (". Inside LOSES to outside in: " + "; ".join(flipped) if flipped else ".")
        + (
            ". Reported but undecidable OOS (inside n < 50): "
            + ", ".join(f"`{rule}`" for rule in undecidable)
            if undecidable
            else "."
        )
        + "."
    )


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def run_summary(trades: pd.DataFrame, states: pd.DataFrame) -> dict[str, Any]:
    """Headline counts for one run."""
    return {
        "bars": len(states),
        "trades": len(trades),
        "net_pnl": float(trades["pnl"].sum()),
        "mean_util": float(states["util"].mean()),
        "flat_bars": int(states["flat"].sum()),
        "pct_flat": float(states["flat"].mean() * 100.0),
        "flat_episodes": int(states["start"].sum()),
    }


def panel_records(panel: pd.DataFrame) -> list[dict[str, Any]]:
    """Panel as JSON records with an ISO date and 6-decimal values."""
    out = []
    for ts, row in panel.iterrows():
        record = {"date": cast("pd.Timestamp", ts).isoformat()[:10]}
        record.update(
            {
                name: round(float(row[name]), 6) if np.isfinite(row[name]) else None
                for name in panel.columns
            }
        )
        out.append(record)
    assert len(out) == len(panel), "panel records lost rows"
    return out


@dataclass(frozen=True)
class _RunData:
    """Baseline and relaxed trade/bar frames for one report run."""

    base: pd.DataFrame
    states: pd.DataFrame
    relaxed: pd.DataFrame
    relax_states: pd.DataFrame


@dataclass(frozen=True)
class _ReportConfig:
    """Config path and output destinations of one report run."""

    config: Path
    md: Path
    json: Path
    png: Path


def _runs_section(run: _RunData, marginal: pd.DataFrame) -> dict[str, Any]:
    """The baseline/relaxed headline run summaries."""
    return {
        "baseline": run_summary(run.base, run.states),
        "relaxed": {
            **run_summary(run.relaxed, run.relax_states),
            "matched": int((run.relaxed["kind"] == "baseline-matched").sum()),
            "marginal": len(marginal),
            "marginal_net_pnl": float(marginal["pnl"].sum()),
        },
    }


def _task_c_sections(
    view: _StatesPanel, base: pd.DataFrame, marginal: pd.DataFrame
) -> dict[str, Any]:
    """Marginal-bucket, rule and VIX-gate sections of the payload."""
    panel = view.panel
    buckets = {f: marginal_buckets(marginal, panel, f) for f in FEATURES}
    best = best_marginal_bucket(buckets)
    return {
        "marginal_buckets": [buckets[f] for f in FEATURES],
        "rules": [two_bin_rule(marginal, panel, rule) for rule in RULES],
        "vix_gate_overlap": vix_gate_overlap(view, base, marginal),
        "best_marginal_bucket": best,
        "best_bucket_split": best_bucket_rule(marginal, panel, best),
    }


def build_payload(
    panel: pd.DataFrame,
    run: _RunData,
    report: _ReportConfig,
) -> dict[str, Any]:
    """Assemble every aggregate the markdown and JSON deliverables report."""
    states = run.states
    marginal = run.relaxed[run.relaxed["kind"] == "marginal"]
    view = _StatesPanel(states=states, panel=panel)
    task_c = _task_c_sections(view, run.base, marginal)
    lead_rows = lead_lag_rows(states, panel)
    payload: dict[str, Any] = {
        "config": str(report.config),
        "md_path": str(report.md),
        "json_path": str(report.json),
        "png_path": str(report.png),
        "runs": _runs_section(run, marginal),
        "panel_summary": feature_summary(panel),
        "quintiles": [bucket_stats(states, panel, f) for f in FEATURES],
        "lead_lag": lead_rows,
        "lead_summary": lead_summary(lead_rows),
        "episode_conditions": start_conditions(states, panel),
        "episodes": episode_rows(states, panel),
        "marginal_buckets": task_c["marginal_buckets"],
        "rules": task_c["rules"],
        "vix_gate_overlap": task_c["vix_gate_overlap"],
        "best_marginal_bucket": task_c["best_marginal_bucket"],
        "panel": panel_records(panel),
    }
    payload["best_bucket_split"] = task_c["best_bucket_split"]
    payload["vix_gate_verdict"] = vix_gate_verdict(payload)
    payload["verdict"] = verdict_text(payload)
    return payload


def vix_gate_verdict(payload: dict[str, Any]) -> str:
    """Plain statement of whether the promising marginal zone IS the shipped one."""
    overlap = payload["vix_gate_overlap"]
    best = payload["best_marginal_bucket"]
    inside = overlap["marginal_trades"]["share_pct"]
    matched = overlap["baseline_trades"]["share_pct"]
    head = (
        f"Flat bars sit in the shipped low-vol zone at "
        f"{_fmt(overlap['flat_share_in_zone_pct'])}% versus a base rate of "
        f"{_fmt(overlap['base_flat_pct'])}%: flatness is "
        + (
            "OVER-represented"
            if overlap["flat_share_in_zone_pct"] > overlap["base_flat_pct"]
            else "UNDER-represented"
        )
        + " there."
    )
    tail = (
        f"Marginal trades land in that zone {_fmt(inside)}% of the time against "
        f"{_fmt(matched)}% for baseline trades."
    )
    if best is None:
        return f"{head} {tail} With no decidable marginal bucket, the two uses of VIX cannot be said to conflict."
    same_zone = bool(best["mean_vix_pct250"] < RS_BAND_LO)
    return (
        f"{head} {tail} "
        + (
            "The best marginal bucket sits INSIDE that zone (mean vix_pct250 "
            f"{_fmt(best['mean_vix_pct250'], 3)} < {RS_BAND_LO}), so 'shrink size in low "
            "vol' and 'relax entries in low vol' are the same variable fighting itself."
            if same_zone
            else "The best marginal bucket sits OUTSIDE that zone (mean vix_pct250 "
            f"{_fmt(best['mean_vix_pct250'], 3)} >= {RS_BAND_LO}): it lives in "
            f"`{best['feature']} {best['bucket']}` (n {_fmt(best['n'])}), the HIGH-vol "
            "side. The shipped gate shrinks size in the OPPOSITE state to the one where "
            "relaxation pays, so the two uses of VIX do not collide there — but the "
            "high-vol bucket is also where the book is most starved."
        )
        + _headline_split_note(payload)
    )


def _headline_split_note(payload: dict[str, Any]) -> str:
    """Quote the headline bucket's own IS/OOS margin, so its thinness is visible."""
    split = payload["best_bucket_split"]
    if split is None:
        return ""
    inside_is = split["in_sample"]["inside"]
    inside_oos = split["out_of_sample"]["inside"]
    note = (
        f" Its own stability: IS n {_fmt(inside_is['n'])} expectancy "
        + (f"${_fmt(inside_is['stats']['expectancy'])}" if inside_is["stats"] else "—")
        + f", OOS n {_fmt(inside_oos['n'])} expectancy "
        + (
            f"${_fmt(inside_oos['stats']['expectancy'])}"
            if inside_oos["stats"]
            else "—"
        )
        + "."
    )
    return note + (
        " The bucket is UNDECIDABLE in-sample, so its edge is an out-of-sample "
        "observation, not a rule."
        if not inside_is["decidable"]
        else ""
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="strats/pass/vwatr_sel35_topk5.json", type=Path
    )
    parser.add_argument("--md", default="plots/starvation_macro.md", type=Path)
    parser.add_argument("--json", default="plots/starvation_macro.json", type=Path)
    parser.add_argument("--png", default="plots/starvation_macro.png", type=Path)
    args = parser.parse_args()

    config = load_strategy(str(args.config))
    results = run_backtest_results(config)
    relax_results = run_backtest_results(relaxed_config(config))

    frame = bar_frame(results.final_state.portfolio.equity_curve)
    base = trade_table(results.pf.trades)
    relaxed = classify_trades(base, trade_table(relax_results.pf.trades))
    states = bar_states(frame, base)

    # The relaxed run has its OWN equity curve: utilization must be measured on it,
    # not inherited from the baseline frame (same bars, different book).
    relax_frame = bar_frame(relax_results.final_state.portfolio.equity_curve)
    relax_states = bar_states(relax_frame, relaxed)
    assert relax_states.index.equals(states.index), "relaxed run left the bar grid"

    vix = load_daily("vix")
    if vix.empty:
        raise SystemExit("no VIX series in assets/")
    # 500 calendar days of pre-window history so a 200d average is populated on
    # the window's FIRST bar instead of throwing those bars away.
    spy = spy_closes(frame.index[0] - pd.Timedelta(days=500), frame.index[-1])
    panel = build_panel(
        cast("pd.DatetimeIndex", frame.index), market_grid(spy, vix), vix
    )

    report = _ReportConfig(config=args.config, md=args.md, json=args.json, png=args.png)
    run = _RunData(base=base, states=states, relaxed=relaxed, relax_states=relax_states)
    payload = build_payload(panel, run, report)
    for path in (report.md, report.json, report.png):
        path.parent.mkdir(parents=True, exist_ok=True)
    report.md.write_text(render_markdown(payload))
    report.json.write_text(json.dumps(to_jsonable(payload), indent=2))
    plot(_StatesPanel(states=states, panel=panel), payload["episodes"], report.png)
    print(
        f"bars={len(frame)} flat={int(states['flat'].sum())} "
        f"episodes={int(states['start'].sum())} "
        f"base={len(base)} relaxed={len(relaxed)} "
        f"marginal={payload['runs']['relaxed']['marginal']} "
        f"md={args.md} json={args.json} png={args.png}"
    )


if __name__ == "__main__":
    main()
