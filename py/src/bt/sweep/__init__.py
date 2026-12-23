"""Hyperparameter sweep for a strategy.

The sweep input is a partial config JSON that deep-merges into the strategy
config: top-level keys override ``StrategyConfig`` fields and a nested
``strategy_params`` object merges into the strategy's own params. Any value
that is a list is swept (cartesian product over all list-valued leaves).

Example (mirrors the config shape, no extra routing keys):

    {"strategy_params": {"position_size": [0.7, 0.85, 1.0], "rebalance_frequency": [2, 5]}}

Pure grid/expand logic lives here (test-friendly); engine wiring is
``run_sweep``. Mirrors the repo's ``pure.py`` convention.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, fields
from itertools import product
from typing import Any

import pandas as pd

from src.bt.ic import (
    IcSummary,
    IntentCollector,
    IntentScope,
    ic_cells,
    ic_dict,
    ic_from_panels,
    intent_panels,
)
from src.bt.types import PortfolioResult, StrategyConfig
from src.data.types import CandleWindow


@dataclass(frozen=True)
class SweepResult:
    """One grid combination, its backtest result and its signal IC summary."""

    overrides: dict[str, Any]
    params: dict[str, Any]  # merged strategy_params (for reporting)
    pf: PortfolioResult
    ic: IcSummary


@dataclass(frozen=True)
class SweepProgress:
    """Where a streamed combo sits in the sweep: 0-based index and total count."""

    index: int
    total: int


@dataclass(frozen=True)
class SweepRequest:
    """Everything one ``run_sweep`` call needs, in one frozen payload."""

    cfg: StrategyConfig
    merge: dict
    sort_metric: str = "annual_return"
    on_result: Callable[[SweepProgress, SweepResult], None] | None = None
    workers: int = 1
    max_gap: pd.Timedelta | None = None
    ic_horizon: int = 1


# ---------------------------------------------------------------------------
# deep merge + grid expansion
# ---------------------------------------------------------------------------


def _deep_merge(base: dict, update: dict) -> dict:
    """Recursively merge ``update`` into ``base`` (nested dicts merged in place)."""
    out = dict(base)
    for key, value in update.items():
        cur = out.get(key)
        if isinstance(value, dict) and isinstance(cur, dict):
            out[key] = _deep_merge(cur, value)
        else:
            out[key] = value
    return out


def _expand_leaves(node: dict) -> list[tuple[tuple[str, ...], Any]]:
    """Collect every (path, candidate values) leaf that is a list."""
    leaves: list[tuple[tuple[str, ...], Any]] = []

    def walk(sub: dict, path: tuple[str, ...]) -> None:
        for key, value in sub.items():
            child = path + (key,)
            if isinstance(value, list):
                leaves.append((child, value))
            elif isinstance(value, dict):
                walk(value, child)

    walk(node, ())
    return leaves


def grid_combos(merge: dict) -> list[dict[str, Any]]:
    """Expand list-valued leaves in a deep-merge override into combos.

    Scalar values are fixed; every list-valued leaf is swept. Returns one
    merged override dict per cartesian combination (empty ``merge`` -> ``[{}]``).
    """
    leaves = _expand_leaves(merge)
    if not leaves:
        return [merge]
    keys, value_lists = zip(*leaves)
    combos: list[dict[str, Any]] = []
    for values in product(*value_lists):
        out = deepcopy(merge)
        for path, val in zip(keys, values):
            cursor = out
            for segment in path[:-1]:
                cursor = cursor[segment]
            cursor[path[-1]] = val
        combos.append(out)
    return combos


def build_config(cfg: StrategyConfig, merge: dict) -> StrategyConfig:
    """Deep-merge ``merge`` into ``cfg`` and rebuild the config.

    Top-level keys override ``StrategyConfig`` fields; ``strategy_params``
    merges into the config's strategy params dict.
    """
    config_dict = {f.name: getattr(cfg, f.name) for f in fields(StrategyConfig)}
    merged = _deep_merge(config_dict, merge)
    return StrategyConfig(**merged)


def _flat_overrides(merge: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Flatten a patch's swept leaf values to {dot-joined-path: value}."""
    overrides: dict[str, Any] = {}
    for path, _ in _expand_leaves(merge):
        node: Any = patch
        for segment in path:
            node = node[segment]
        overrides[".".join(path)] = node
    return overrides


def _combo_data_span(conf: StrategyConfig) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return the (warmup start, test_end) load span a combo needs."""
    from src.bt import warmup_load_start
    from src.bt.engine.backtest import Backtest

    b = Backtest(conf)
    return warmup_load_start(conf, b.window.test_start), b.window.test_end


def _sweep_worker(task: tuple[tuple[str, ...], str, dict[str, Any]]) -> SweepResult:
    """Run one sweep combo inside a worker process (or sequentially).

    Task is ``(symbols, bar, patch)``; the candle feed + base config + merge
    come from the per-worker ``WORKER_STATE`` cache (populated by the pool
    initializer) so the shared feed is pickled once per worker, not per combo.
    """
    from src.bt.engine.backtest import Backtest, BacktestInputs, run
    from src.bt.engine.utils import cached_htf_feeds
    from src.bt.parallel import WORKER_STATE
    from src.bt.strategies import init_strat
    from src.bt.window import window_df

    symbols, bar, patch = task
    cfg = WORKER_STATE["cfg"]
    merge = WORKER_STATE["merge"]
    feeds = WORKER_STATE["feeds"]

    strat_mod = init_strat(cfg.strategy_type)
    reset = getattr(strat_mod, "reset_global", None)
    if reset is not None:
        reset()

    conf = build_config(cfg, patch)
    bt = Backtest(conf)
    data = window_df(feeds[(symbols, bar)], bt.window.test_end)
    htf = cached_htf_feeds(WORKER_STATE["htf_cache"], data, conf)
    collector = IntentCollector()
    res = run(
        bt,
        data,
        BacktestInputs(
            strategy_mod=strat_mod,
            signal_observer=collector.on_signal,
            htf_feeds=htf,
        ),
    )
    score, close = intent_panels(
        data,
        IntentScope(tuple(conf.symbols), bt.window.test_start, bt.window.test_end),
        collector.signals(),
    )
    ic = ic_from_panels(score, close, WORKER_STATE["ic_horizon"])

    overrides = _flat_overrides(merge, patch)
    return SweepResult(
        overrides=overrides,
        params=dict(conf.strategy_params),
        pf=res.pf,
        ic=ic,
    )


def run_sweep(request: SweepRequest) -> list[SweepResult]:
    """Sweep ``merge`` (partial config JSON) over ``cfg``, ranked by sort_metric.

    List-valued leaves in ``merge`` are swept (cartesian). Scalar leaves
    override once. Strategy module state resets between runs.

    Data loading is grouped by symbol set: for each distinct ``symbols`` list
    across combos, candles load once over the *union* of all that set's spans
    (warmup_start..test_end), then each combo's window is sliced from that feed
    via ``window_df`` — no per-combo reload, and sweeping top-level
    ``symbols`` / ``warmup`` / ``trading_start`` / ``trading_end``
    now works correctly.

    ``on_result`` (optional) is called with (index, total, flat_overrides, pf)
    as each combo finishes, letting callers stream results live instead of
    waiting for the full ranking.

    ``workers`` parallelizes combo backtests over a process pool (default 1 =
    sequential). With ``workers > 1`` each combo runs in a worker process;
    results and ``on_result`` order are unaffected. The shared candle feed is
    pickled once per worker, not once per combo.
    """
    cfg = request.cfg
    merge = request.merge
    sort_metric = request.sort_metric
    metric_names = {f.name for f in fields(PortfolioResult)}
    sortable = metric_names | {"ic", "ic_t"}
    if sort_metric not in sortable:
        raise ValueError(
            f"Unknown sort metric {sort_metric!r}; available: "
            f"{', '.join(sorted(sortable))}"
        )
    if request.ic_horizon < 1:
        raise ValueError(f"ic_horizon must be >= 1, got {request.ic_horizon}")

    from src.bt.data_feed import DEFAULT_MAX_GAP, GapPolicy, load_candles
    from src.bt.parallel import ProcessPoolOptions, run_in_processes

    combos = grid_combos(merge)
    total = len(combos)

    # Bucket combos by (symbol set, bar) so each distinct set loads exactly once.
    confs = [build_config(cfg, patch) for patch in combos]
    by_key: dict[tuple[tuple[str, ...], str], list[StrategyConfig]] = {}
    for conf in confs:
        by_key.setdefault((tuple(conf.symbols), conf.bars[0]), []).append(conf)

    # Load once per key over the union of that set's spans (warmup_start..test_end).
    policy = GapPolicy(
        max_gap=DEFAULT_MAX_GAP if request.max_gap is None else request.max_gap
    )
    feed_cache: dict[tuple[tuple[str, ...], str], pd.DataFrame] = {}
    for (symbols, bar), conf_list in by_key.items():
        spans = [_combo_data_span(c) for c in conf_list]
        load_start = min(s for s, _ in spans)
        load_end = max(e for _, e in spans)
        feed_cache[(symbols, bar)] = load_candles(
            list(symbols),
            CandleWindow(from_datetime=load_start, to_datetime=load_end, bar=bar),
            policy,
        )

    # One task per combo: (symbols, bar, patch). The shared feed, base config
    # and merge travel in WORKER_STATE so they pickle once, not per combo.
    tasks: list[tuple[tuple[str, ...], str, dict[str, Any]]] = []
    for patch, conf in zip(combos, confs):
        feed_key = (tuple(conf.symbols), conf.bars[0])
        tasks.append((*feed_key, patch))

    def _stream(i: int, sr: SweepResult) -> None:
        if request.on_result is not None:
            request.on_result(SweepProgress(index=i, total=total), sr)

    results = run_in_processes(
        _sweep_worker,
        tasks,
        ProcessPoolOptions(
            workers=request.workers,
            init_data={
                "cfg": cfg,
                "merge": merge,
                "feeds": feed_cache,
                "ic_horizon": request.ic_horizon,
                "htf_cache": {},
            },
            on_complete=_stream,
        ),
    )

    # Higher is better for every metric we order by (max_drawdown is negative,
    # so ascending = descending here too). IC/t sort descending with NaN last.
    if sort_metric in {"ic", "ic_t"}:
        attr = "mean" if sort_metric == "ic" else "t_stat"
        results.sort(key=lambda r: _ic_sort_key(getattr(r.ic, attr)))
    else:
        results.sort(key=lambda r: getattr(r.pf, sort_metric), reverse=True)
    return results


def _ic_sort_key(value: float) -> tuple[bool, float]:
    """Descending sort key with NaN summaries ordered last."""
    return (True, 0.0) if not math.isfinite(value) else (False, -value)


def render_sweep_report(
    results: list[SweepResult],
    sort_metric: str,
    limit: int | None = None,
) -> str:
    """Render ranked sweep results as an aligned table.

    Empty metrics columns use the canonical labels; the ``params`` column is
    one ``k=v`` per line so a wide swept grid grows row height instead of
    blowing the line width.
    """
    from src.bt.report_metrics import metric_cells, metric_labels
    from src.bt.table import LABEL_MAX_WIDTH, Col, Table, render

    shown = results if limit is None else results[:limit]

    # Param columns: union of all swept keys across results, stable order.
    all_keys: list[str] = []
    for r in shown:
        for k in r.overrides:
            if k not in all_keys:
                all_keys.append(k)

    headers: tuple[Col, ...] = (
        (Col("params", "<", max_width=LABEL_MAX_WIDTH),)
        + tuple(Col(label, ">") for label in metric_labels())
        + (Col("IC", ">"), Col("t", ">"))
    )

    rows: tuple[tuple[str, ...], ...] = tuple(
        (
            "\n".join(f"{k}={r.overrides[k]}" for k in all_keys),
            *metric_cells(r.pf),
            *ic_cells(r.ic),
        )
        for r in shown
    )

    lines = [
        f"Sweep: {len(results)} combos · sorted by {sort_metric}",
        "(swept params in the `params` column; metrics as usual)",
    ]
    lines.extend(render(Table(columns=headers, rows=rows)))
    return "\n".join(lines).rstrip()


def sweep_report_to_json(results: list[SweepResult]) -> dict:
    """Serialize ranked sweep results into a JSON-ready dict.

    Each record's ``metrics`` is the canonical :func:`metric_dict` — the SAME
    field set the split/optimize JSON emitters produce.
    """
    from src.bt.report_metrics import metric_dict

    return {
        "results": [
            {
                "params": r.overrides,
                "metrics": metric_dict(r.pf),
                "ic": ic_dict(r.ic),
            }
            for r in results
        ]
    }


__all__ = [
    "SweepProgress",
    "SweepRequest",
    "SweepResult",
    "build_config",
    "grid_combos",
    "render_sweep_report",
    "run_sweep",
    "sweep_report_to_json",
]
