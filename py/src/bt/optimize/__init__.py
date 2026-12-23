"""Walk-forward parameter optimization.

Bridges `bt sweep` (tune params, whole window) and `bt split` (validate
locked params across IS/OOS). Per fold:

1. Sweep the param grid ON the fold's in-sample window — pick the combo
   with the best IS score (default: Sharpe).
2. Lock those params and run the fold's out-of-sample window with them.
3. Record both. OOS metrics are genuinely out-of-sample — they were never
   optimized against.

Answers the question `bt sweep` can't: "given I overfit a little per fold,
does the edge survive the next unseen window?" Mean OOS Sharpe + degradation
across folds summarise robustness. Tuning happens per fold (each fold's IS
ends before its OOS), so no lookahead: a fold's params never see its OOS.

Pure optimization logic lives here (test-friendly); engine wiring is
`run_optimize`. Reuses fold builders from `split.py` and grid/patch helpers
from `sweep.py`. Mirrors the repo's `pure.py` convention.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any

import pandas as pd

from src.bt.report_metrics import (
    metric_cells,
    metric_cells_from_dict,
    metric_dict,
    metric_labels,
)
from src.bt.split import TestFold
from src.bt.sweep import _flat_overrides, build_config, grid_combos
from src.bt.types import PortfolioResult, StrategyConfig
from src.bt.window import WindowRun, run_window, window_has_data
from src.data.types import CandleWindow


@dataclass(frozen=True)
class OptimizeResult:
    """One fold's IS-tuned params and their OOS outcome."""

    fold: TestFold
    best_params: dict[
        str, Any
    ]  # swept leaf values chosen on IS (dot-joined path -> value)
    is_metrics: dict[str, float | int]  # canonical metric_dict of the best IS combo
    oos: PortfolioResult

    def oos_metric(self, name: str) -> float:
        return float(getattr(self.oos, name))


def _metric_names() -> set[str]:
    return {f.name for f in fields(PortfolioResult)}


@dataclass(frozen=True)
class OptimizePorts:
    """I/O edges of :func:`run_optimize`, injectable by tests (None = real)."""

    load_candles: Callable[..., pd.DataFrame] | None = None
    run_window: Callable[[WindowRun], PortfolioResult] | None = None
    init_strat: Callable[[str], Any] | None = None


@dataclass(frozen=True)
class OptimizeRequest:
    """Everything one ``run_optimize`` call needs, in one frozen payload."""

    cfg: StrategyConfig
    folds: tuple[TestFold, ...]
    merge: dict[str, Any]
    sort_metric: str = "sharpe_ratio"
    on_result: Callable[[OptimizeResult], None] | None = None
    workers: int = 1
    max_gap: pd.Timedelta | None = None
    ports: OptimizePorts | None = None


@dataclass(frozen=True)
class _SweepPlan:
    """The per-run sweep context shared by every fold of one optimize run.

    Built once from the worker's ``WORKER_STATE`` cache (or the sequential
    path) and read by both ``_best_combo_on_window`` and ``_run_fold``, so the
    shared candle feed, benchmark feed and strategy module travel together
    instead of as 7 positional parameters.
    """

    cfg: StrategyConfig
    merge: dict[str, Any]
    merged_patches: tuple[dict[str, Any], ...]
    sort_metric: str
    strat_mod: Any
    data: pd.DataFrame
    bm_df: pd.DataFrame | None
    runner: Callable[[WindowRun], PortfolioResult] = run_window


def _best_combo_on_window(
    plan: _SweepPlan,
    is_start: pd.Timestamp,
    is_end: pd.Timestamp,
) -> tuple[dict[str, Any], PortfolioResult]:
    """Run every patch combo on the IS window; return (best_patch, is_pf).

    The best combo is the one maximizing ``sort_metric`` on the IS window. All
    combos share the window-sliced feed and pre-loaded benchmark candles via
    ``run_window`` — no per-combo data or benchmark reload.
    """
    assert len(plan.merged_patches) >= 1
    best_patch: dict[str, Any] = plan.merged_patches[0]
    best_pf: PortfolioResult | None = None
    best_val: float = float("-inf")

    for patch in plan.merged_patches:
        conf = build_config(plan.cfg, patch)
        pf = plan.runner(
            WindowRun(conf, plan.strat_mod, plan.data, plan.bm_df, is_start, is_end)
        )
        val = getattr(pf, plan.sort_metric)
        if val > best_val:
            best_val = val
            best_patch = patch
            best_pf = pf

    assert best_pf is not None  # merged_patches is non-empty
    return best_patch, best_pf


def _is_metrics(pf: PortfolioResult) -> dict[str, float | int]:
    """Canonical per-run metric record for an IS window (see report_metrics)."""
    return metric_dict(pf)


def _optimize_fold_worker(fold: TestFold) -> OptimizeResult:
    """Run one fold's IS sweep + OOS validation inside a worker (or seq).

    The shared candle feed, benchmark feed, base config, merge and the IS
    sort metric come from the per-worker WORKER_STATE cache (pool initializer)
    so they pickle once per worker, not per fold.
    """
    from src.bt.parallel import WORKER_STATE
    from src.bt.strategies import init_strat

    cfg = WORKER_STATE["cfg"]
    strat_mod = init_strat(cfg.strategy_type)
    plan = _SweepPlan(
        cfg=cfg,
        merge=WORKER_STATE["merge"],
        merged_patches=WORKER_STATE["merged_patches"],
        sort_metric=WORKER_STATE["sort_metric"],
        strat_mod=strat_mod,
        data=WORKER_STATE["data"],
        bm_df=WORKER_STATE.get("bm_df"),
    )
    return _run_fold(plan, fold)


def _run_fold(plan: _SweepPlan, fold: TestFold) -> OptimizeResult:
    """Tune on the fold's IS window, then validate the winner on its OOS window."""
    best_patch, is_pf = _best_combo_on_window(plan, fold.is_start, fold.is_end)
    best_conf = build_config(plan.cfg, best_patch)
    oos_pf = plan.runner(
        WindowRun(
            best_conf,
            plan.strat_mod,
            plan.data,
            plan.bm_df,
            fold.oos_start,
            fold.oos_end,
        )
    )
    return OptimizeResult(
        fold=fold,
        best_params=_flat_overrides(plan.merge, best_patch),
        is_metrics=_is_metrics(is_pf),
        oos=oos_pf,
    )


def run_optimize(
    request: OptimizeRequest,
) -> tuple[list[OptimizeResult], dict[str, float]]:
    """Walk-forward optimize: tune params per fold's IS, validate on its OOS.

    Args:
        cfg: base strategy config.
        folds: IS/OOS fold windows (from split.walk_forward_folds/anchor_split).
        merge: partial config JSON; list-valued leaves are swept (cartesian).
        sort_metric: PortfolioResult metric maximized on each fold's IS.

    Returns:
        (per-fold OptimizeResult, aggregate summary dict).
        Candles load once over the full window; every IS sweep and OOS run
        reuses them. DSL strategies get fresh per-run ``ctx.shared`` state per
        window, so folds are independent and parallelizable.

    ``workers`` parallelizes folds over a process pool (default 1 = sequential).
    The shared candle + benchmark feeds pickle once per worker, not per fold.
    """
    cfg = request.cfg
    folds = request.folds
    sort_metric = request.sort_metric
    merge = request.merge
    if sort_metric not in _metric_names():
        raise ValueError(
            f"Unknown sort metric {sort_metric!r}; available: "
            f"{', '.join(sorted(_metric_names()))}"
        )

    from src.bt import warmup_load_start
    from src.bt.data_feed import DEFAULT_MAX_GAP, GapPolicy
    from src.bt.data_feed import load_candles as real_load_candles
    from src.bt.engine.backtest import Backtest
    from src.bt.parallel import ProcessPoolOptions, run_in_processes

    ports = request.ports or OptimizePorts()
    load_candles = ports.load_candles or real_load_candles
    runner = ports.run_window or run_window

    effective_max_gap = DEFAULT_MAX_GAP if request.max_gap is None else request.max_gap
    if not folds:
        raise ValueError("No folds to run — check the split windows")

    merged_patches = tuple(grid_combos(merge))

    # Load once over ``warmup + earliest fold`` so every fold — including the
    # first — has its own warmup span of history in front of its bars. Each
    # window re-derives its warmup from its own ``trading_start`` in
    # ``run_window``; there is no per-run reload.
    probe = Backtest(cfg)
    load_start = warmup_load_start(cfg, min(fold.is_start for fold in folds))
    policy = GapPolicy(max_gap=effective_max_gap)
    data_window = CandleWindow(
        from_datetime=load_start, to_datetime=probe.window.test_end, bar=cfg.bars[0]
    )
    data = load_candles(cfg.symbols, data_window, policy)

    # Benchmark candles are stateless — load once, slice per window. Even a
    # single IS sweep runs `combos` window backtests, so this avoids a DB
    # read per combo.
    bm_df: pd.DataFrame | None = None
    if cfg.benchmark_symbols:
        bm_df = load_candles(cfg.benchmark_symbols, data_window, policy)

    # Fail fast on windows that fall in a data gap instead of sweeping an
    # empty window (which would silently produce degenerate IS scores).
    for fold in folds:
        for label, start, end in (
            ("IS", fold.is_start, fold.is_end),
            ("OOS", fold.oos_start, fold.oos_end),
        ):
            if not window_has_data(data, start, end):
                raise ValueError(
                    f"Fold {fold.index + 1}: no candles in {label} [{start}→{end}] "
                    "— the split may fall in a data gap or past the loaded range."
                )

    def _stream(i: int, r: OptimizeResult) -> None:
        if request.on_result is not None:
            request.on_result(r)

    if request.workers <= 1:
        # Sequential path: reuse module-level names so monkeypatched
        # `run_window` / `init_strat` in tests keep working. `best_params` is
        # already flattened, matching the pooled `on_result` contract.
        from src.bt.strategies import init_strat as real_init_strat

        init_strat = ports.init_strat or real_init_strat
        plan = _SweepPlan(
            cfg=cfg,
            merge=merge,
            merged_patches=merged_patches,
            sort_metric=sort_metric,
            strat_mod=init_strat(cfg.strategy_type),
            data=data,
            bm_df=bm_df,
            runner=runner,
        )
        results: list[OptimizeResult] = []
        for fold in folds:
            result = _run_fold(plan, fold)
            results.append(result)
            if request.on_result is not None:
                request.on_result(result)
    else:
        results = run_in_processes(
            _optimize_fold_worker,
            list(folds),
            ProcessPoolOptions(
                workers=request.workers,
                init_data={
                    "cfg": cfg,
                    "merge": merge,
                    "merged_patches": merged_patches,
                    "sort_metric": sort_metric,
                    "data": data,
                    "bm_df": bm_df,
                },
                on_complete=_stream,
            ),
        )

    agg = {
        "mean_oos_sharpe": (
            sum(float(r.oos.sharpe_ratio) for r in results) / len(results)
        ),
        "min_oos_sharpe": min(float(r.oos.sharpe_ratio) for r in results),
        "folds": len(results),
    }
    return results, agg


def _fold_rows(r: OptimizeResult) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """One fold's IS row and OOS row — never the same row.

    Side-by-side IS|OOS columns overflowed; stacking the pair keeps the table
    readable. The IS row is read from the serialized ``is_metrics`` dict (only
    the dict survives a worker round-trip), the OOS row from the live result;
    both from the same canonical metric set, so the rows align column-wise.
    """
    f = r.fold
    fold_col = str(f.index + 1)
    params = "\n".join(f"{k}={v}" for k, v in r.best_params.items()) or "—"
    is_row = (
        fold_col,
        "IS",
        f"{f.is_start.date()}→{f.is_end.date()}",
        params,
        *metric_cells_from_dict(r.is_metrics),
    )
    oos_row = (
        "",
        "OOS",
        f"{f.oos_start.date()}→{f.oos_end.date()}",
        "",
        *metric_cells(r.oos),
    )
    return is_row, oos_row


def _optimize_columns() -> tuple[tuple[str, str], ...]:
    """Fold/phase/window/params columns plus the canonical metric columns."""
    cols: list[tuple[str, str]] = [
        ("Fold", "<"),
        ("Phase", "<"),
        ("Window", "<"),
        ("Chosen params", "<"),
    ]
    cols.extend((label, ">") for label in metric_labels())
    return tuple(cols)


def render_optimize_report(results: list[OptimizeResult], agg: dict[str, float]) -> str:
    """Render every fold's IS-tuned/OOS-validated metrics as ONE table.

    Two rows per fold — the tuned in-sample row then its out-of-sample row —
    so degradation is read vertically without the column overflow of an
    IS|OOS pair on a single row. Kurtosis/skewness/win-rate/trade-count (and
    scaled-fill count) carry the tail risk and sample-size story a Sharpe-only
    view hides.
    """
    from src.bt.table import Col, Table, render

    table = Table(
        columns=tuple(Col(label, align) for label, align in _optimize_columns()),
        rows=tuple(row for r in results for row in _fold_rows(r)),
    )
    lines = render(table)
    lines.append("")
    lines.append(
        f"AGGREGATE: mean OOS Sharpe {agg['mean_oos_sharpe']:.2f} · "
        f"min OOS Sharpe {agg['min_oos_sharpe']:.2f} · "
        f"{agg['folds']} fold(s)"
    )
    return "\n".join(lines)


def optimize_report_to_json(
    results: list[OptimizeResult], agg: dict[str, float]
) -> dict:
    """Serialize per-fold optimization results into a JSON-ready dict.

    Each fold's IS/OOS record is the canonical :func:`metric_dict` — the same
    field set as sweep/split JSON.
    """
    return {
        "folds": [
            {
                "index": r.fold.index,
                "is_window": f"{r.fold.is_start.date()}→{r.fold.is_end.date()}",
                "oos_window": (f"{r.fold.oos_start.date()}→{r.fold.oos_end.date()}"),
                "chosen_params": r.best_params,
                "is": dict(r.is_metrics),
                "oos": metric_dict(r.oos),
            }
            for r in results
        ],
        "agg": agg,
    }


__all__ = [
    "OptimizePorts",
    "OptimizeRequest",
    "OptimizeResult",
    "optimize_report_to_json",
    "render_optimize_report",
    "run_optimize",
]
