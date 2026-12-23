"""Input loading, config re-runs and benchmark loading for ``bt combo``.

This is the I/O edge of the combiner: JSON reads, clamped config re-runs through
the shared report seam (in-process, pooled), and the benchmark's daily closes
from the candle DB. Everything numeric lives in ``src.bt.combo.pure``; table
assembly in ``src.bt.combo.report``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, NamedTuple, cast

import numpy as np
import pandas as pd

from src.bt.cache import RenderKey
from src.bt.combo.pure import to_daily
from src.bt.combo.types import Benchmark, Clamp, ComboRequest, Leg, Window
from src.bt.data_feed import GapPolicy, load_candles
from src.bt.parallel import MAX_WORKERS, ProcessPoolOptions, run_in_processes
from src.bt.report import ReportResult, RunRequest, cached_report, report_document
from src.data.types import CandleWindow

#: Config legs are re-run as the plain `-F json` payload (no trades, no plot spec).
_CONFIG_RENDER = RenderKey("json", False, False)

# (report result, failure message) from one config re-run; exactly one is set.
RunOutcome = tuple[ReportResult | None, str | None]


def _read_json(path: Path) -> dict[str, Any]:
    """A JSON object file, asserted to be a mapping."""
    raw: dict[str, Any] = json.loads(path.read_text())
    assert isinstance(raw, dict)
    return raw


class _ConfigLeg(NamedTuple):
    """One config leg's re-run work: index, path, clamped bounds, cache flag."""

    index: int
    path: Path
    start: str
    end: str
    use_cache: bool


def _config_request(leg: _ConfigLeg) -> RunRequest:
    """The report request for one config leg clamped to ``leg.start..leg.end``."""
    return RunRequest(
        config_path=leg.path,
        render=_CONFIG_RENDER,
        window=(leg.start, leg.end),
    )


def _config_payload(result: ReportResult) -> dict[str, Any]:
    """The run payload carried by a config leg's report document."""
    body = result.document.body
    assert isinstance(body, dict)
    assert "equity_curve" in body
    return body


def _run_config(leg: _ConfigLeg) -> RunOutcome:
    """Re-run one config leg at the CLAMPED window through the report seam.

    The clamp rides in the request's window, never a post-hoc trim of the
    loaded curve. Success is ``(result, None)``; any failure is returned as a
    value ``(None, failure)`` so the caller can report every failing leg once
    the pool has drained.
    """
    assert leg.index >= 0
    assert leg.start <= leg.end
    try:
        result = report_document(_config_request(leg), use_cache=leg.use_cache)
    except (Exception, SystemExit) as exc:  # noqa: BLE001  # leg failure is reported
        return None, f"bt run failed for {leg.path}:\n{exc}"
    return result, None


def _run_configs(legs: Sequence[_ConfigLeg], workers: int | None) -> list[ReportResult]:
    """Re-run every config leg in the process pool, results in INPUT ORDER.

    ``workers`` is the cap on legs in flight; ``None`` means the leg count
    capped at ``MAX_WORKERS``, and ``1`` runs sequentially in-process. Results
    are slotted back by input position, so completion order never reorders the
    report.
    """
    if not legs:
        return []
    assert workers is None or 1 <= workers <= MAX_WORKERS
    effective = (
        min(len(legs), MAX_WORKERS) if workers is None else min(workers, len(legs))
    )
    assert 1 <= effective <= MAX_WORKERS
    assert effective <= len(legs)
    raw = run_in_processes(_run_config, list(legs), ProcessPoolOptions(effective))
    outcomes = cast(list[RunOutcome], raw)
    assert len(outcomes) == len(legs)

    results: list[ReportResult] = []
    failures: list[str] = []
    for result, failure in outcomes:
        assert (result is None) != (failure is None)
        if failure is not None:
            failures.append(failure)
        else:
            assert result is not None
            results.append(result)
    if failures:
        raise SystemExit("\n".join(failures))
    assert len(results) == len(legs)
    return results


def _curve_from_payload(payload: dict[str, Any]) -> pd.Series:
    """Equity curve as a ``timestamp -> equity`` series sorted by time."""
    curve = payload["equity_curve"]
    points = curve if isinstance(curve, list) else curve["equity"]
    return pd.Series(
        {pd.Timestamp(p["ts"]): float(p["equity"]) for p in points}
    ).sort_index()


@dataclass(frozen=True)
class _LegRequest:
    """Which input path, mode and declared window one payload becomes a leg for."""

    path: Path
    mode: str
    window: Window


def _leg(payload: dict[str, Any], request: _LegRequest) -> Leg:
    """One combiner leg from a run payload, carrying the window it asked for."""
    series = _curve_from_payload(payload)
    label = payload.get("config", {}).get("name") or request.path.stem
    return Leg(str(label), series, request.mode, request.window)


def _leg_date(value: object, where: str) -> date:
    """An ISO ``YYYY-MM-DD`` leg bound, naming its source when it will not parse."""
    if not isinstance(value, str):
        raise SystemExit(f"{where}: trading bound is not an ISO date string: {value!r}")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise SystemExit(
            f"{where}: trading bound is not an ISO date (YYYY-MM-DD): {value!r}"
        ) from exc


def _declared_window(path: Path, raw: dict[str, Any], request: ComboRequest) -> Window:
    """The window a leg asks for, read BEFORE any re-run.

    A payload cannot be re-run, so its own curve's first and last day IS its
    window. A config leg takes the CLI override for the bound it gives, else the
    config's own ``trading_start``/``trading_end``.
    """
    if "equity_curve" in raw:
        curve = _curve_from_payload(raw)
        if curve.empty:
            raise SystemExit(f"{path}: run payload has an empty equity curve")
        return curve.index.min().date(), curve.index.max().date()
    cfg_start = request.start if request.start is not None else raw.get("trading_start")
    cfg_end = request.end if request.end is not None else raw.get("trading_end")
    return (
        _leg_date(cfg_start, f"{path} trading_start"),
        _leg_date(cfg_end, f"{path} trading_end"),
    )


def clamp_windows(windows: Sequence[Window], paths: Sequence[Path]) -> Clamp:
    """Intersect every leg's intended window; abort when the ranges do not overlap."""
    assert len(windows) == len(paths) >= 1
    start = max(window[0] for window in windows)
    end = min(window[1] for window in windows)
    if start > end:
        ranges = "\n  ".join(
            f"{path}: {window[0]} -> {window[1]}"
            for path, window in zip(paths, windows)
        )
        raise SystemExit(
            f"legs have no common window: latest start {start} is after earliest end "
            f"{end}\n  {ranges}"
        )
    return Clamp(start, end, any(window != (start, end) for window in windows))


def load_runs(
    request: ComboRequest, *, use_cache: bool = True
) -> tuple[list[Leg], Clamp]:
    """One combiner leg per input path in INPUT ORDER, plus the clamped window.

    The leg windows are read first and intersected, and every config leg is then
    re-run on that clamped window through the shared report seam, so the pool
    never backtests a window the blend will not report. A run payload (has
    ``equity_curve``) is read as-is and marked ``clipped`` when the clamp trims
    its own range; any other JSON is a strategy config. Cached config legs are
    served in the parent process and skip the pool; misses are re-run in the
    worker pool. Each leg is slotted back at its input index, so completion
    order can never reorder the report.
    """
    paths = request.paths
    assert len(paths) >= 1
    raws = [_read_json(path) for path in paths]
    windows = [_declared_window(path, raw, request) for path, raw in zip(paths, raws)]
    clamp = clamp_windows(windows, paths)
    legs: list[Leg | None] = [None] * len(paths)
    misses: list[_ConfigLeg] = []
    for index, (path, raw) in enumerate(zip(paths, raws)):
        window = windows[index]
        if "equity_curve" in raw:
            trimmed = window != (clamp.start, clamp.end)
            mode = "clipped" if trimmed else "as-reported"
            legs[index] = _leg(raw, _LegRequest(path, mode, window))
            continue
        leg = _ConfigLeg(
            index,
            path,
            clamp.start.isoformat(),
            clamp.end.isoformat(),
            use_cache,
        )
        cached = cached_report(_config_request(leg)) if use_cache else None
        if cached is None:
            misses.append(leg)
            continue
        legs[index] = _leg(_config_payload(cached), _LegRequest(path, "re-run", window))
    for config_leg, result in zip(misses, _run_configs(misses, request.workers)):
        assert legs[config_leg.index] is None
        legs[config_leg.index] = _leg(
            _config_payload(result),
            _LegRequest(config_leg.path, "re-run", windows[config_leg.index]),
        )
    assert all(leg is not None for leg in legs)
    return [leg for leg in legs if leg is not None], clamp


def load_benchmark(symbol: str, frame: pd.DataFrame) -> Benchmark:
    """The benchmark's daily closes over the common window, loaded from the candle DB.

    Returns are taken on the benchmark's OWN daily grid, then reindexed onto the
    legs' daily dates and intersected: the first frame date's return uses the
    benchmark's prior-day close, and a date the benchmark did not trade stays
    NaN and drops out (never forward-filled), so beta and correlation use the
    identical intersection of daily returns. A symbol with no data, too few
    aligned returns or a flat price aborts here — never a silent zero beta.
    """
    start = frame.index.min().date()
    end = frame.index.max().date()
    # The pandas stubs type the constructor as ``Timestamp | NaTType``; both bounds
    # are real dates, so the NaT arm is unreachable.
    start_ts = cast(pd.Timestamp, pd.Timestamp(start))
    end_ts = cast(pd.Timestamp, pd.Timestamp(end))
    # Warm-up/tail margin so the benchmark has its own close before the first
    # frame date and on the last one; without it the edge returns vanish.
    pad = pd.Timedelta(days=10)
    # The stubs type Timestamp arithmetic as ``Timestamp | NaTType`` too.
    warm_start = cast(pd.Timestamp, start_ts - pad)
    tail_end = cast(pd.Timestamp, end_ts + pad)
    loaded = load_candles(
        [symbol],
        CandleWindow(from_datetime=warm_start, to_datetime=tail_end, bar="1d"),
        # A benchmark holiday hole must not veto the report; the alignment below
        # is what drops the missing dates.
        GapPolicy(max_gap=pd.Timedelta.max),
    )
    if loaded.empty:
        raise SystemExit(f"benchmark {symbol}: no daily candles over {start} -> {end}")
    block = (
        loaded.xs(symbol, axis=1, level=0)
        if isinstance(loaded.columns, pd.MultiIndex)
        else loaded
    )
    closes = to_daily(
        pd.Series(
            block["close"].to_numpy(dtype=float),
            index=pd.DatetimeIndex(block.index),
        )
    )
    aligned = closes.reindex(frame.index)
    returns = closes.pct_change().reindex(frame.index).dropna()
    if len(returns) < 2 or float(np.var(returns)) == 0.0:
        raise SystemExit(
            f"benchmark {symbol}: {len(returns)} daily return(s) align with the legs' "
            f"window {start} -> {end}; need at least two and a non-flat price"
        )
    return Benchmark(symbol, aligned, returns)
