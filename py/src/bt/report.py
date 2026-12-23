"""The ONE cached report seam shared by ``bt run`` and ``bt combo`` legs.

Both commands route every report through :func:`report_document`: resolve the
request to a config + gap, build the identity, look up the cache key, and serve
a validated hit or compute-and-store a miss. :func:`cached_report` is the
cache-only probe the combo parent uses so hits skip the worker pool entirely.

Report runs only: sweep / split / optimize / screen and the live path call the
engine directly and never touch this cache. A corrupt or mismatched entry is a
miss, never an error.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

import pandas as pd

from src.bt.cache import (
    CacheKey,
    RenderKey,
    ReportDocument,
    RunIdentity,
    cache_enabled,
    load_document,
    resolve_cache_dir,
    run_key,
    store_document,
)
from src.bt.types import StrategyConfig


@dataclass(frozen=True)
class RunRequest:
    """One report request before config resolution; ``window`` clamps a combo leg."""

    config_path: Path
    render: RenderKey
    max_gap: pd.Timedelta | None = None
    fill_next_bar: bool | None = None
    window: tuple[str, str] | None = None


@dataclass(frozen=True)
class ResolvedRun:
    """The resolved inputs a report computes from: merged config and gap."""

    config: StrategyConfig
    max_gap: pd.Timedelta | None


@dataclass(frozen=True)
class ReportResult:
    """A rendered report document and the cache key it lives under."""

    document: ReportDocument
    key: CacheKey


class ComputeFn(Protocol):
    """Engine seam: compute one report document (tests inject a stub)."""

    def __call__(self, resolved: ResolvedRun, render: RenderKey) -> ReportDocument: ...


def _resolve(request: RunRequest) -> ResolvedRun:
    """Load the config, stamp both resolution knobs and apply a combo window."""
    from src.bt import load_strategy
    from src.bt.cmds._shared import resolved_bt_config

    config = load_strategy(str(request.config_path))
    config = resolved_bt_config(config, request.fill_next_bar)
    if request.window is not None:
        config = replace(
            config, trading_start=request.window[0], trading_end=request.window[1]
        )
    return ResolvedRun(config=config, max_gap=request.max_gap)


def _identity(request: RunRequest, resolved: ResolvedRun) -> RunIdentity:
    """The hashed identity: request path + resolved config/gap + current DB."""
    from src.db.path import resolve_db_path

    return RunIdentity(
        config_path=request.config_path,
        config=resolved.config,
        max_gap=resolved.max_gap,
        render=request.render,
        db_path=resolve_db_path(),
    )


def _compute(resolved: ResolvedRun, render: RenderKey) -> ReportDocument:
    """Run the backtest and render the exact body for ``render``."""
    from src.bt import run_backtest_results
    from src.bt.metrics import get_backtest_results_analysis
    from src.bt.output import (
        render_plot_json,
        render_result_json,
        render_result_jsonl,
    )
    from src.bt.types import AnalysisOptions

    results = run_backtest_results(resolved.config, max_gap=resolved.max_gap)
    body: object
    if render.fmt == "plot":
        body = render_plot_json(
            results, plot=render.plot_spec, include_trades=render.include_trades
        )
    elif render.fmt == "json":
        body = render_result_json(results, include_trades=render.include_trades)
    elif render.fmt == "jsonl":
        body = render_result_jsonl(results, include_trades=render.include_trades)
    elif render.fmt == "text":
        body = get_backtest_results_analysis(
            results.pf,
            AnalysisOptions(
                benchmark_curves=results.benchmark_curves,
                include_trades=render.include_trades,
            ),
        )
    else:
        raise ValueError(f"unknown render format: {render.fmt}")
    return ReportDocument(fmt=render.fmt, body=body)


def report_key(request: RunRequest) -> CacheKey:
    """The cache key for ``request`` (resolves the config and DB stamp)."""
    resolved = _resolve(request)
    return run_key(_identity(request, resolved))


def cached_report(request: RunRequest) -> ReportResult | None:
    """Cache-only probe: the stored report for ``request``, else ``None``.

    Returns ``None`` when the cache is disabled, the entry is missing or the
    entry fails validation; the caller then computes.
    """
    if not cache_enabled():
        return None
    resolved = _resolve(request)
    key = run_key(_identity(request, resolved))
    document = load_document(resolve_cache_dir(), key)
    if document is None:
        return None
    assert document.fmt == request.render.fmt
    return ReportResult(document=document, key=key)


def report_document(
    request: RunRequest,
    *,
    use_cache: bool = True,
    compute: ComputeFn = _compute,
) -> ReportResult:
    """The report for ``request``: a validated hit replays, a miss stores.

    ``use_cache=False`` disables both read and write. ``compute`` is the
    injection seam for tests; production uses the engine.
    """
    resolved = _resolve(request)
    key = run_key(_identity(request, resolved))
    enabled = use_cache and cache_enabled()
    if enabled:
        cached = load_document(resolve_cache_dir(), key)
        if cached is not None:
            assert cached.fmt == request.render.fmt
            return ReportResult(document=cached, key=key)
    document = compute(resolved, request.render)
    assert document.fmt == request.render.fmt
    if enabled:
        store_document(resolve_cache_dir(), key, document)
    return ReportResult(document=document, key=key)


__all__ = [
    "ComputeFn",
    "ReportResult",
    "ResolvedRun",
    "RunRequest",
    "cached_report",
    "report_document",
    "report_key",
]
