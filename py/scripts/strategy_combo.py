"""Blend N ``ibkr bt run -F json`` equity curves into one weighted portfolio.

Why this exists: ``bt`` models ONE strategy per run (one ``StrategyConfig``, one
shared cash account), so a multi-strategy allocation has no report of its own.
This script is the outer combiner only — it takes each run's OWN reported equity
curve, forms daily returns, and reports the blend. It does not re-derive or
filter any single run's metrics: every number in the report is this script's own
arithmetic over those reported curves, so the legs and the blend are measured
identically and are directly comparable.

Method (stated, not implied):

* Each input is either a ``bt run -F json`` payload (it has an ``equity_curve``)
  or a strategy config. Every leg's INTENDED window is read up front — a
  payload's own curve range, or a config's ``trading_start``/``trading_end`` with
  any ``--start``/``--end`` override taking precedence — and all legs are clamped
  to the INTERSECTION of those windows BEFORE any re-run: the config re-runs are
  patched to the clamped bounds, so no leg backtests a window it will not report
  and every leg's warmup is measured from the same clamped start. Legs whose
  intended windows do not overlap abort the script before a single subprocess
  runs. A config input is re-run through the repo CLI on a temporary copy; a run
  payload cannot be re-run, so the window CLIPS its curve instead. A non-zero
  CLI exit aborts this script with the subprocess stderr tail, never a silent
  fallback (every failing leg is listed, not just the first).
* The config re-runs are the only slow step and the only one run concurrently:
  they are subprocess I/O, so a thread pool — not an event loop — is the right
  tool, since the subprocess does the computing. Each leg gets its own files in
  one per-invocation scratch directory, so concurrent legs cannot collide, and
  legs are assembled in INPUT order, so the report is byte-identical to a
  sequential run. ``--workers`` bounds how many legs run at once.
* Each leg's curve is first resampled to one point per trading DAY (last value
  of the day), because a leg's curve carries its own base-bar grid (a ``1h``
  strategy reports hourly points). Without this step two legs on different base
  bars intersect to almost nothing.
* The clamped window is applied to the aligned daily frame BEFORE returns, so
  the first in-window day is the return base. The intersection is applied a
  second time after loading, as a safety net: a leg's real data can still begin
  later than its configured start (warmup shortfall, missing candles), and the
  effective common window actually reported is printed. On a clipped leg the
  curve is continuous and still carries positions opened earlier — only the
  report window shrank; the script prints that caveat.
* Each leg's daily return is ``equity_curve.pct_change()``, exactly as the run
  reported it (over the effective window).
* The blend at weight vector ``w`` is ``sum(w_i * r_i)`` — daily rebalanced to
  the target weights, each leg normalised to its own return series so a leg's
  absolute capital level does not matter. Weight vectors must sum to one; the
  sum is validated and renormalised, never silently rescaled.
* Every row of the Performance table — each leg, each blend, and the benchmark —
  is THIS script's arithmetic, not a ``bt`` report, and all of them come from the
  one ``stats`` function. Annualisation uses 252 trading days. The rows are every
  leg at 100% first, then one row per weight group, then the benchmark at 100%.
* The per-year and monthly tables report PLAIN period returns: the simple SUM
  of the in-period daily returns, never compounded, so a row there is not on
  the summary ``Tot`` definition. The per-year table carries ONE column per
  strategy (header = the FULL label, never abbreviated) with that strategy's
  Sharpe and plain return in a single cell (``-1.97 / -29.69%``: SR first, then
  the return, `` / `` separator), one row per year. The monthly table also
  carries the benchmark's plain returns as an extra column, and its strategy
  headers are shortened to the first ``MONTHLY_LABEL_CHARS`` characters so the
  month grid stays narrow (blend and benchmark headers untouched). Both tables
  carry the first weight vector's blend; the other vectors appear in the
  summary rows only.
* Legs are labelled by config ``name`` when present, else the file stem;
  colliding labels are disambiguated rather than overwritten. The correlation
  matrix is pairwise over the aligned daily returns of every leg, plus the
  benchmark's row and column.
* ``--benchmark SYMBOL`` (default ``SPY``) is loaded from the local candle DB with
  the repo's own reader (``src.bt.data_feed.load_candles``) and resampled to
  daily closes exactly as a leg's curve is. Its closes are REINDEXED onto the
  legs' daily dates — never forward-filled — so a date the benchmark did not
  trade drops out of the return sample on both sides and beta/correlation are
  computed on the identical intersection of daily returns. Beta reuses
  ``src.bt.metrics.alpha_beta``, the arithmetic the bt report itself uses
  (``np.cov`` at its default ddof=1 over ``np.var`` at ddof=0 — deliberately not
  "fixed"); correlation is ``np.corrcoef`` on the same aligned sample. The
  benchmark's own daily returns over the common window are run through the same
  ``stats`` function and printed as the closing ``SYMBOL 100%`` row (beta and
  correlation 1.00 against itself), so the table is self-contained. A symbol
  with no data over the common window aborts the script rather than printing a
  silent zero beta.

Usage:
    uv run python scripts/strategy_combo.py a.json b.json c.json
        [--weights "0.5,0.5,0.0;0.3,0.3,0.4"]
        [--start YYYY-MM-DD] [--end YYYY-MM-DD] [--workers N]
        [--benchmark SYMBOL]

``--weights`` takes one weight vector per argument, matched to the legs in
order; ``;``-separated groups each add a blend row. Omit it for equal weights.

``--workers N`` bounds how many config legs are re-run at once, in ``1``..the
pool cap; it defaults to the number of config legs, capped the same way.
``--workers 1`` is strictly sequential and exists to prove that equivalence.
The clamped window is patched into each leg's temporary config, so it is
applied before a leg is dispatched to the pool and never after.

``--benchmark SYMBOL`` names the regression benchmark (default ``SPY``).

Output, in order: the common-window line plus the clamp note and clipped-leg
caveat when they apply, then the Performance table (each leg, each blend, the
benchmark — stats and beta/correlation in one place), the Daily-Return
Correlation matrix, the blend-column note, the per-year SR-and-return table, and
the monthly plain-return table. There is no Inputs table: the clamp note
(printed only when the clamp moved at least one leg) is what tells the reader
which window was actually run. Every section prints as a fixed-width table in
the same style as the ``ibkr bt run`` text report — bare title line, header row,
a ``-`` rule of the header's width, then rows with labels left-aligned and
numbers right-aligned. Column widths follow the content, so a long blend label,
a long strategy name or a wide month series can never overstep the rule or
misalign; the per-year table prints strategy names IN FULL, never abbreviated,
while only the monthly table truncates them (see above). The
common-window line, the clipped-leg caveat, the clamp note and the blend-column
note stay plain lines.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any, NamedTuple, cast

import numpy as np
import pandas as pd

# The repo's own candle reader and the bt report's alpha/beta arithmetic. Both
# are reached through ``src.bt``, which initialises the package before importing
# anything below it — importing ``src.utils`` first would close an import cycle
# (``src.utils`` -> ``src.data`` -> ``src.bt`` -> ``src.utils``).
from src.bt.data_feed import load_candles
from src.bt.metrics import alpha_beta

REPO_ROOT = Path(__file__).resolve().parents[1]

WEIGHT_TOL = 1e-6
#: Concurrent config re-runs cap, mirroring ``src/bt/parallel.py:MAX_WORKERS``.
MAX_WORKERS = 4
#: Column gap of the bt text report (``src/bt/table.py:render``).
TABLE_SEP = "  "
#: Monthly-table strategy header cap; the per-year table never truncates.
MONTHLY_LABEL_CHARS = 12


WeightVector = tuple[float, ...]
# An inclusive date range; both bounds are dates, never timestamps, so the ISO
# comparison of two windows is plain ``max``/``min``.
Window = tuple[date, date]


class Leg(NamedTuple):
    """One combiner input as produced by ``load_runs``.

    ``window`` is the range the leg ASKED for (a payload's own curve range, or a
    config's dates with CLI overrides applied) — kept pre-clamp so the report
    shows what the clamp changed.
    """

    label: str
    curve: pd.Series
    mode: str
    window: Window


class Clamp(NamedTuple):
    """The window every leg actually covers: the intersection of its own windows."""

    start: date
    end: date
    moved: bool


class Benchmark(NamedTuple):
    """The benchmark over the common window: daily closes and their daily returns.

    ``closes`` is reindexed to the legs' daily dates (NaN where the benchmark did
    not trade) so ``returns`` is the return sample the legs also have.
    """

    symbol: str
    closes: pd.Series
    returns: pd.Series


# (payload, failure message) from one config re-run; exactly one is set.
RunOutcome = tuple[dict[str, Any] | None, str | None]


def _iso_date(value: str) -> str:
    """Validate an inclusive ``YYYY-MM-DD`` CLI bound and return it unchanged."""
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"not an ISO date (YYYY-MM-DD): {value!r}"
        ) from exc
    return value


def _workers(value: str) -> int:
    """Validate ``--workers``: an integer in ``1..MAX_WORKERS``, the pool cap."""
    try:
        n = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not an integer: {value!r}") from exc
    if not 1 <= n <= MAX_WORKERS:
        raise argparse.ArgumentTypeError(
            f"must be between 1 and {MAX_WORKERS}; {MAX_WORKERS} is the pool cap "
            "(src/bt/parallel.py:MAX_WORKERS)"
        )
    return n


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


def _leg(path: Path, payload: dict[str, Any], mode: str, window: Window) -> Leg:
    """One combiner leg from a run payload, carrying the window it asked for."""
    series = _curve_from_payload(payload)
    label = payload.get("config", {}).get("name") or path.stem
    return Leg(str(label), series, mode, window)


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


def _declared_window(
    path: Path, raw: dict[str, Any], start: str | None, end: str | None
) -> Window:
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
    cfg_start = start if start is not None else raw.get("trading_start")
    cfg_end = end if end is not None else raw.get("trading_end")
    return (
        _leg_date(cfg_start, f"{path} trading_start"),
        _leg_date(cfg_end, f"{path} trading_end"),
    )


def _clamp(windows: Sequence[Window], paths: Sequence[Path]) -> Clamp:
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
    paths: Sequence[Path],
    start: str | None,
    end: str | None,
    workers: int | None,
) -> tuple[list[Leg], Clamp]:
    """One combiner leg per input path in INPUT ORDER, plus the clamped window.

    The leg windows are read first and intersected, and every config leg is then
    re-run on that clamped window, so the pool never backtests a window the blend
    will not report. A run payload (has ``equity_curve``) is read as-is and marked
    ``clipped`` when the clamp trims its own range; any other JSON is a strategy
    config and is re-run in the worker pool. Each leg is slotted back at its input
    index, so the pool's completion order can never reorder the report.
    """
    assert len(paths) >= 1
    raws = [_read_json(path) for path in paths]
    windows = [
        _declared_window(path, raw, start, end) for path, raw in zip(paths, raws)
    ]
    clamp = _clamp(windows, paths)
    legs: list[Leg | None] = [None] * len(paths)
    config_legs: list[_ConfigLeg] = []
    with tempfile.TemporaryDirectory(prefix="combo-") as tmp:
        work = Path(tmp)
        for index, (path, raw) in enumerate(zip(paths, raws)):
            window = windows[index]
            if "equity_curve" in raw:
                trimmed = window != (clamp.start, clamp.end)
                mode = "clipped" if trimmed else "as-reported"
                legs[index] = _leg(path, raw, mode, window)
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
        payloads = _run_configs(config_legs, workers)
        for config_leg, payload in zip(config_legs, payloads):
            assert "equity_curve" in payload
            assert legs[config_leg.index] is None
            legs[config_leg.index] = _leg(
                config_leg.path, payload, "re-run", windows[config_leg.index]
            )
    assert all(leg is not None for leg in legs)
    return [leg for leg in legs if leg is not None], clamp


def _to_daily(series: pd.Series) -> pd.Series:
    """One point per calendar day (last value), so legs on different base bars align.

    Empty days become NaN and the caller's ``dropna`` removes them, so the blend
    still intersects the legs' real trading days.
    """
    return series.resample("1D").last().dropna()


def _dedupe(labels: Sequence[str]) -> list[str]:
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


def _weight_groups(spec: str | None, n: int) -> list[WeightVector]:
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
                f"--weights group {chunk!r} sums to {total!r}, not 1 (tolerance {WEIGHT_TOL})"
            )
        groups.append(tuple(w / total for w in weights))
    assert groups
    return groups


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
    ann = float(eq.iloc[-1] ** (252.0 / len(returns)) - 1.0)
    vol = float(returns.std() * np.sqrt(252.0))
    dd = float((eq / eq.cummax() - 1.0).min())
    sr = float(returns.mean() / returns.std() * np.sqrt(252.0)) if vol > 0 else 0.0
    return {
        "SR": sr,
        "Ann": ann,
        "Vol": vol,
        "MaxDD": dd,
        "Tot": float(eq.iloc[-1] - 1.0),
        "Kurt": float(returns.kurtosis()),
        "Skew": float(returns.skew()),
    }


def _table(
    columns: Sequence[tuple[str, str]], rows: Sequence[tuple[str, ...]]
) -> list[str]:
    """Header row, ``-`` rule, then aligned body — the bt text-report shape.

    Mirrors ``src/bt/table.py:render``: widths are the widest of a column's label
    and its cells, the rule spans the header line exactly, and cells are padded
    on the RAW text. Replicated rather than imported because importing
    ``src.bt.table`` executes ``src.bt.__init__``, which pulls the engine and
    strategy graph into this scripts-only process.
    """
    assert columns
    assert rows
    widths = [
        max([len(label)] + [len(row[i]) for row in rows])
        for i, (label, _) in enumerate(columns)
    ]
    for row in rows:
        assert len(row) == len(columns)

    def line(cells: Sequence[str]) -> str:
        assert len(cells) == len(columns)
        return TABLE_SEP.join(
            f"{cell:{align}{width}}"
            for cell, (_, align), width in zip(cells, columns, widths)
        )

    header = line([label for label, _ in columns])
    return [header, "-" * len(header), *(line(row) for row in rows)]


def _clip[SeriesOrFrame: (pd.Series, pd.DataFrame)](
    data: SeriesOrFrame, start: str | None, end: str | None
) -> SeriesOrFrame:
    """Inclusive ``start``/``end`` row window on a daily frame or one leg's curve."""
    out = data
    if start is not None:
        out = out.loc[start:]
    if end is not None:
        out = out.loc[:end]
    return out


def _monthly(returns: pd.DataFrame) -> pd.DataFrame:
    """Plain return per calendar month: the SUM of the month's daily returns.

    Deliberately NOT ``(1 + r).prod() - 1``: the report's monthly figure is the
    additive daily-return sum, so it does not compound within the month.
    """
    assert len(returns) >= 1
    return returns.groupby(returns.index.to_period("M")).sum()


def _rows(perioded: pd.DataFrame) -> list[tuple[str, tuple[float, ...]]]:
    """``(period key, cell values)`` rows from a period-indexed return frame."""
    return [
        (str(key), tuple(float(v) for v in values))
        for key, values in zip(perioded.index, perioded.to_numpy())
    ]


def _pct_rows(
    rows: Sequence[tuple[str, Sequence[float]]],
) -> list[tuple[str, ...]]:
    """Period key then signed 2dp percent cells, one row per period."""
    assert rows
    return [(key, *(f"{v:+.2%}" for v in values)) for key, values in rows]


def _perf_row(
    label: str, s: Mapping[str, float], beta: float, corr: float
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
        f"{beta:.2f}",
        f"{corr:+.2f}",
    )


def _print_inputs(frame: pd.DataFrame, legs: Sequence[Leg], clamp: Clamp) -> None:
    """Common window line, the clamp note and the clip caveat. No Inputs table.

    The clamp note — printed only when the clamp actually moved a leg — is what
    says which window was run; the common window line always carries the
    effective range after loading, which can still be narrower (warmup
    shortfall, missing bars).
    """
    common = (frame.index.min().date(), frame.index.max().date())
    print(f"common window: {common[0]} -> {common[1]}  ({len(frame)} bars)")
    if clamp.moved:
        print(
            f"clamped window run: {clamp.start} -> {clamp.end} (intersection of the "
            "legs' windows; every leg was re-run on it)"
        )
    if any(leg.mode == "clipped" for leg in legs):
        print(
            "clipped legs keep positions opened before the window: the curve "
            "is continuous, only the report window shrank."
        )


def _beta(equity: pd.Series, benchmark_curve: pd.Series) -> float:
    """Beta to the benchmark, via the bt report's own ``alpha_beta``.

    ``alpha_beta`` intersects the two curves' return indexes itself, so a leg and
    the benchmark are regressed on identical dates. Its degenerate path returns a
    sentinel beta of 1.0, which is why ``_benchmark`` refuses to run unless the
    aligned sample is long enough and the market variance is non-zero.
    """
    _, beta = alpha_beta(equity, benchmark_curve)
    return beta


def _corr(returns: pd.Series, market: pd.Series) -> float:
    """Pearson correlation of two daily return series on their shared dates."""
    aligned = pd.concat([returns, market], axis=1, join="inner").dropna()
    assert len(aligned) >= 2
    assert aligned.shape[1] == 2
    # A flat leg (no trades in the window) has no defined correlation; numpy
    # would warn on the zero stddev that gives it, so keep the NaN quiet.
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(np.corrcoef(aligned.iloc[:, 0], aligned.iloc[:, 1])[0][1])


def _benchmark(symbol: str, frame: pd.DataFrame) -> Benchmark:
    """The benchmark's daily closes over the common window, loaded from the candle DB.

    Closes are REINDEXED to the legs' daily dates, never forward-filled: a date
    the benchmark did not trade stays NaN, ``pct_change`` drops it, so beta and
    correlation are computed on the identical intersection of daily returns. A
    symbol with no data, too few aligned returns or a flat price aborts here —
    never a silent zero beta.
    """
    start = frame.index.min().date()
    end = frame.index.max().date()
    # The pandas stubs type the constructor as ``Timestamp | NaTType``; both bounds
    # are real dates, so the NaT arm is unreachable.
    start_ts = cast(pd.Timestamp, pd.Timestamp(start))
    end_ts = cast(pd.Timestamp, pd.Timestamp(end))
    loaded = load_candles(
        [symbol],
        start_ts,
        end_ts,
        "1d",
        # A benchmark holiday hole must not veto the report; the alignment below
        # is what drops the missing dates.
        max_gap=pd.Timedelta.max,
    )
    if loaded.empty:
        raise SystemExit(f"benchmark {symbol}: no daily candles over {start} -> {end}")
    block = (
        loaded.xs(symbol, axis=1, level=0)
        if isinstance(loaded.columns, pd.MultiIndex)
        else loaded
    )
    closes = _to_daily(
        pd.Series(
            block["close"].to_numpy(dtype=float),
            index=pd.DatetimeIndex(block.index),
        )
    )
    aligned = closes.reindex(frame.index)
    returns = aligned.pct_change().dropna()
    if len(returns) < 2 or float(np.var(returns)) == 0.0:
        raise SystemExit(
            f"benchmark {symbol}: {len(returns)} daily return(s) align with the legs' "
            f"window {start} -> {end}; need at least two and a non-flat price"
        )
    return Benchmark(symbol, aligned, returns)


def _equity(returns: pd.Series, base: pd.Timestamp) -> pd.Series:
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


def _print_performance(
    labels: Sequence[str],
    blend_labels: Sequence[str],
    weights: Sequence[WeightVector],
    returns: pd.DataFrame,
    bench: Benchmark,
) -> None:
    """One table: every leg at 100%, then each blend, then the benchmark at 100%.

    Each row is the one ``stats`` function over that row's daily returns, plus its
    beta and correlation to the benchmark on the identical aligned sample (the
    legs' return dates intersected with the benchmark's). The closing benchmark
    row runs the benchmark's own returns through the same ``stats`` function, so
    its Ann and MaxDD need no separate columns and its beta/correlation are 1.00
    against itself.
    """
    base = returns.index[0] - pd.Timedelta(days=1)
    series: list[tuple[str, pd.Series]] = [
        (f"{name} 100%", returns[name]) for name in labels
    ]
    series += [
        (label, blend_returns(returns, ws)) for label, ws in zip(blend_labels, weights)
    ]
    rows = [
        _perf_row(
            label,
            stats(one),
            _beta(_equity(one, base), bench.closes),
            _corr(one, bench.returns),
        )
        for label, one in series
    ]
    rows.append(_perf_row(f"{bench.symbol} 100%", stats(bench.returns), 1.0, 1.0))
    cols = (
        ("Strategy", "<"),
        ("SR", ">"),
        ("Ann", ">"),
        ("Vol", ">"),
        ("MaxDD", ">"),
        ("Tot", ">"),
        ("Kurt", ">"),
        ("Skew", ">"),
        ("Beta", ">"),
        ("Corr", ">"),
    )
    print("\nPerformance")
    for line in _table(cols, rows):
        print(line)


def _print_corr(labels: Sequence[str], corr: pd.DataFrame) -> None:
    """Pairwise daily-return correlation matrix, 2dp signed, diagonal blank.

    Row and column headers are the FULL leg labels (plus the benchmark), never
    abbreviated, and the stub column is headed ``strategy``.
    """
    assert len(labels) == corr.shape[0] == corr.shape[1]
    assert len(labels) >= 2
    cols = (("strategy", "<"), *((label, ">") for label in labels))
    rows = [
        (
            label,
            *(
                "" if i == j else f"{float(corr.iloc[i, j]):+.2f}"
                for j in range(len(labels))
            ),
        )
        for i, label in enumerate(labels)
    ]
    print("\nDaily-Return Correlation")
    for line in _table(cols, rows):
        print(line)


def _period_cols(key: str, columns: Sequence[str]) -> tuple[tuple[str, str], ...]:
    """Period key column, then one right-aligned column per given label."""
    assert columns
    assert all(column for column in columns)
    return ((key, "<"), *((column, ">") for column in columns))


def _year_cols(labels: Sequence[str]) -> tuple[tuple[str, str], ...]:
    """Year column, then ONE ``SR / Return`` column per leg and the blend.

    One column per strategy keeps the table half as wide as a doubled
    ``SR``/``Ret`` header set; the header stays the FULL label, never abbreviated.
    """
    names = (*labels, "blend")
    assert len(names) == len(labels) + 1
    return (("Year", "<"), *((name, ">") for name in names))


def _year_row(
    year: int, returns: pd.DataFrame, labels: Sequence[str], first_blend: pd.Series
) -> tuple[str, ...]:
    """``year``, then each leg's and the blend's ``SR / plain period return`` cell.

    The return is the SUM of the year's daily returns — plain, never compounded —
    the same additive definition the monthly table uses. SR comes first, then the
    return, so the cell reads ``-1.97 / -29.69%``.
    """
    in_year = returns[returns.index.year == year]
    columns = [
        *(in_year[name] for name in labels),
        first_blend[first_blend.index.year == year],
    ]
    assert len(columns) == len(labels) + 1
    cells = tuple(
        f"{stats(series)['SR']:.2f} / {float(series.sum()):+.2%}" for series in columns
    )
    assert len(cells) == len(columns)
    return (str(year), *cells)


def _print_per_year(
    returns: pd.DataFrame,
    labels: Sequence[str],
    first_blend: pd.Series,
) -> None:
    """ONE per-year table: SR and plain return per leg and the first blend, per year."""
    assert len(labels) >= 1
    assert len(labels) == returns.shape[1]
    years = sorted(set(returns.index.year))
    assert years
    rows = [_year_row(year, returns, labels, first_blend) for year in years]
    print("\nPer-Year SR and Return (plain sums, not compounded)")
    for line in _table(_year_cols(labels), rows):
        print(line)


def _print_monthly(
    returns: pd.DataFrame,
    labels: Sequence[str],
    first_blend: pd.Series,
    bench: Benchmark,
) -> None:
    """Plain monthly returns per leg, the first blend, and the benchmark.

    Each cell is the SUM of the month's daily returns (no compounding). The
    benchmark's own aligned daily returns join as one more column, so its month
    sits beside the legs' on the same additive definition. A date the benchmark
    did not trade carries NaN here and drops out of that month's sum; a whole
    month of benchmark silence would read 0.00%, which a listed ETF never does.
    Leg headers are truncated to ``MONTHLY_LABEL_CHARS`` characters; ``blend``
    and the benchmark symbol keep their full labels.
    """
    table = pd.concat(
        [
            returns.set_axis(labels, axis=1),
            first_blend.rename("blend"),
            bench.returns.rename(bench.symbol),
        ],
        axis=1,
    )
    assert table.shape[1] == len(labels) + 2
    # Only this table narrows the leg headers: the month grid is the widest in the
    # report, so a plain prefix keeps it readable. ``blend`` and the benchmark
    # symbol are already short and stay whole.
    short = [name[:MONTHLY_LABEL_CHARS] for name in labels]
    assert len(short) == len(labels)
    print("\nMonthly Return (plain sums, not compounded)")
    for line in _table(
        _period_cols("Month", (*short, "blend", bench.symbol)),
        _pct_rows(_rows(_monthly(table))),
    ):
        print(line)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--start", type=_iso_date, default=None)
    ap.add_argument("--end", type=_iso_date, default=None)
    ap.add_argument(
        "--workers",
        type=_workers,
        default=None,
        help=(
            f"concurrent config re-runs, 1..{MAX_WORKERS} (the pool cap); "
            f"default min(config legs, {MAX_WORKERS})"
        ),
    )
    ap.add_argument(
        "--benchmark",
        default="SPY",
        metavar="SYMBOL",
        help="regression benchmark symbol loaded from the candle DB (default SPY)",
    )
    args = ap.parse_args()
    weights = _weight_groups(args.weights, len(args.runs))

    legs, clamp = load_runs(args.runs, args.start, args.end, args.workers)
    labels = _dedupe([leg.label for leg in legs])
    daily = {name: _to_daily(leg.curve) for name, leg in zip(labels, legs)}
    # The clamp is already baked into every config leg's run; this second
    # intersection is the safety net for data that really begins later.
    frame = _clip(
        pd.concat(daily, axis=1, sort=True).dropna(),
        clamp.start.isoformat(),
        clamp.end.isoformat(),
    )
    if len(frame) < 2:
        raise SystemExit(
            f"clamped window {clamp.start} -> {clamp.end} leaves {len(frame)} common "
            "bars; need at least two to compute returns"
        )
    returns = frame.pct_change().dropna()
    blend_labels = _dedupe(
        [f"blend {'/'.join(f'{w:.0%}' for w in ws)}" for ws in weights]
    )
    bench = _benchmark(args.benchmark, frame)

    _print_inputs(frame, legs, clamp)
    _print_performance(labels, blend_labels, weights, returns, bench)

    if len(labels) > 1:
        # The benchmark label goes through the same dedupe as the legs, so a leg
        # already called SPY cannot collide with it.
        corr_labels = _dedupe([*labels, bench.symbol])
        corr = pd.concat(
            [returns.set_axis(labels, axis=1), bench.returns.rename(corr_labels[-1])],
            axis=1,
        ).corr()
        _print_corr(corr_labels, corr)

    first_blend = blend_returns(returns, weights[0])
    source = (
        "equal weight, no --weights given"
        if args.weights is None
        else f"first of {len(weights)} --weights group(s)"
    )
    print(
        f"\nPer-year and monthly tables, blend column = {blend_labels[0]} ({source}):"
    )
    _print_per_year(returns, labels, first_blend)
    _print_monthly(returns, labels, first_blend, bench)


if __name__ == "__main__":
    main()
