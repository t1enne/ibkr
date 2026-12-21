"""Input loading, config re-runs and benchmark loading for ``bt combo``.

This is the I/O edge of the combiner: JSON reads, clamped config re-runs through
the repo CLI, and the benchmark's daily closes from the candle DB. Everything
numeric lives in ``src.bt.combo.pure``; table assembly in ``src.bt.combo.report``.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, NamedTuple, cast

import numpy as np
import pandas as pd

from src.bt.combo.pure import to_daily
from src.bt.combo.types import Benchmark, Clamp, ComboRequest, Leg, Window
from src.bt.data_feed import GapPolicy, load_candles
from src.bt.parallel import MAX_WORKERS
from src.data.types import CandleWindow

REPO_ROOT = Path(__file__).resolve().parents[3]

# (payload, failure message) from one config re-run; exactly one is set.
RunOutcome = tuple[dict[str, Any] | None, str | None]


def _read_json(path: Path) -> dict[str, Any]:
    """A JSON object file, asserted to be a mapping."""
    raw: dict[str, Any] = json.loads(path.read_text())
    assert isinstance(raw, dict)
    return raw


class _ConfigLeg(NamedTuple):
    """One config leg's re-run work: input index, path, parsed config, clamped window, scratch dir."""

    index: int
    path: Path
    cfg: dict[str, Any]
    work: Path
    start: str
    end: str


def _run_config(leg: _ConfigLeg) -> RunOutcome:
    """Re-run a strategy config on the CLAMPED window, patched into a temp copy.

    The patch happens here, per leg, before the subprocess starts — the clamp is
    never a post-hoc trim of the loaded curve. Success is ``(payload, None)``; a
    non-zero CLI exit is ``(None, failure)``. The failure is a VALUE, not a raise,
    so the caller can report every failing leg once the pool has drained. Both
    files carry the leg's input index, so legs running at the same time never
    share a path, and stdout/stderr are captured so concurrent legs cannot
    interleave on the terminal.
    """
    assert leg.index >= 0
    assert leg.start <= leg.end
    cfg = dict(leg.cfg)
    cfg["trading_start"] = leg.start
    cfg["trading_end"] = leg.end
    cfg_path = leg.work / f"cfg-{leg.index}.json"
    out_path = leg.work / f"run-{leg.index}.json"
    cfg_path.write_text(json.dumps(cfg, indent=2))
    proc = subprocess.run(
        [
            "uv",
            "run",
            "ibkr",
            "bt",
            "run",
            str(cfg_path),
            "-F",
            "json",
            "-o",
            str(out_path),
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        output = proc.stderr if proc.stderr.strip() else proc.stdout
        tail = "\n".join(output.splitlines()[-20:])
        return None, f"bt run failed for {leg.path} (exit {proc.returncode}):\n{tail}"
    return _read_json(out_path), None


def _run_configs(
    legs: Sequence[_ConfigLeg], workers: int | None
) -> list[dict[str, Any]]:
    """Re-run every config leg, concurrently, returning payloads in INPUT ORDER.

    ``workers`` is the cap on legs in flight; ``None`` means the leg count capped
    at ``MAX_WORKERS``, and ``1`` runs strictly sequentially on the same path.
    ``pool.map`` slots results back by input position, which is what makes the
    report byte-identical to a sequential run regardless of completion order.
    """
    if not legs:
        return []
    assert workers is None or 1 <= workers <= MAX_WORKERS
    effective = (
        min(len(legs), MAX_WORKERS) if workers is None else min(workers, len(legs))
    )
    assert 1 <= effective <= MAX_WORKERS
    assert effective <= len(legs)
    outcomes: list[RunOutcome]
    if effective == 1:
        outcomes = [_run_config(leg) for leg in legs]
    else:
        with ThreadPoolExecutor(max_workers=effective) as pool:
            outcomes = list(pool.map(_run_config, legs))
    assert len(outcomes) == len(legs)

    payloads: list[dict[str, Any]] = []
    failures: list[str] = []
    for payload, failure in outcomes:
        assert (payload is None) != (failure is None)
        if failure is not None:
            failures.append(failure)
        else:
            assert payload is not None
            payloads.append(payload)
    if failures:
        raise SystemExit("\n".join(failures))
    assert len(payloads) == len(legs)
    return payloads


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


def load_runs(request: ComboRequest) -> tuple[list[Leg], Clamp]:
    """One combiner leg per input path in INPUT ORDER, plus the clamped window.

    The leg windows are read first and intersected, and every config leg is then
    re-run on that clamped window, so the pool never backtests a window the blend
    will not report. A run payload (has ``equity_curve``) is read as-is and marked
    ``clipped`` when the clamp trims its own range; any other JSON is a strategy
    config and is re-run in the worker pool. Each leg is slotted back at its input
    index, so the pool's completion order can never reorder the report.
    """
    paths = request.paths
    assert len(paths) >= 1
    raws = [_read_json(path) for path in paths]
    windows = [_declared_window(path, raw, request) for path, raw in zip(paths, raws)]
    clamp = clamp_windows(windows, paths)
    legs: list[Leg | None] = [None] * len(paths)
    config_legs: list[_ConfigLeg] = []
    with tempfile.TemporaryDirectory(prefix="combo-") as tmp:
        work = Path(tmp)
        for index, (path, raw) in enumerate(zip(paths, raws)):
            window = windows[index]
            if "equity_curve" in raw:
                trimmed = window != (clamp.start, clamp.end)
                mode = "clipped" if trimmed else "as-reported"
                legs[index] = _leg(raw, _LegRequest(path, mode, window))
            else:
                config_legs.append(
                    _ConfigLeg(
                        index,
                        path,
                        raw,
                        work,
                        clamp.start.isoformat(),
                        clamp.end.isoformat(),
                    )
                )
        payloads = _run_configs(config_legs, request.workers)
        for config_leg, payload in zip(config_legs, payloads):
            assert "equity_curve" in payload
            assert legs[config_leg.index] is None
            legs[config_leg.index] = _leg(
                payload,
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
