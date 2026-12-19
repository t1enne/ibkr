"""Blend N ``bt run -F json`` payloads / strategy configs into one portfolio report.

``bt`` models ONE strategy per run (one ``StrategyConfig``, one shared cash
account), so a multi-strategy allocation has no report of its own. This package
is the outer combiner only: it takes each run's OWN reported equity curve, forms
daily returns, and reports the blend. It does not re-derive or filter any single
run's metrics — every number in the report is this package's own arithmetic over
those reported curves.

Method:

* Each input is a ``bt run -F json`` payload (has an ``equity_curve``) or a
  strategy config. Leg windows are read up front and clamped to their
  INTERSECTION before any re-run; non-overlapping windows abort before a single
  subprocess runs. Config legs are re-run through the repo CLI on a temporary
  copy patched to the clamped bounds; payload legs are clipped to the window.
* Each leg's curve is resampled to one point per trading day (last value) so
  legs on different base bars align, then clamped and converted to daily
  ``pct_change`` returns. The blend is ``sum(w_i * r_i)`` — daily rebalanced.
* Weight vectors come from ``--weights "w1,w2;w3,w4"`` (must sum to 1; validated
  and renormalised, never silently rescaled). Omitted -> equal weights.
* Every Performance row (legs, blends, benchmark) comes from one ``stats``
  function annualised at ``TRADING_DAYS``. The per-year and monthly tables report
  PLAIN period returns (additive daily-return sum, never compounded); the monthly
  table also reports each member's within-month max drawdown (compounded
  intra-month).
* The benchmark (default ``SPY``) is loaded from the candle DB and reindexed onto
  the legs' daily dates; beta reuses ``src.bt.metrics.alpha_beta`` and
  correlation is ``np.corrcoef`` on the identical aligned sample.
* ``render_combo`` returns the report as lines; styling is injected (PLAIN on a
  pipe, COLOR on a TTY) and sign-colours return figures only.

Layers: ``runs`` loads (I/O), ``pure`` holds the arithmetic, ``build`` computes
ONE normalised returns frame (legs, then blends, then the benchmark) and every
numeric table from it, ``report`` paints those tables and knows nothing else.
The per-year and monthly tables show the FIRST blend and the benchmark; a
single leg has no blend anywhere — no blend row, column, payload entry or
preamble, because the build made none.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from src.bt.combo.build import (
    ComboData,
    Inputs,
    Labels,
    build_combo,
    combo_payload,
    leg_frame,
    resolve_labels,
)
from src.bt.combo.pure import (
    blend_returns,
    short_label,
    stats,
    weight_groups,
)
from src.bt.combo.report import (
    render_corr,
    render_inputs,
    render_monthly,
    render_per_year,
    render_performance,
)
from src.bt.combo.runs import load_benchmark, load_runs
from src.bt.combo.types import (
    Benchmark,
    Clamp,
    ComboPayload,
    ComboRequest,
    Leg,
    WeightVector,
    Window,
)
from src.shared.style import PLAIN, Styler


def _source(weights_spec: str | None, groups: int) -> str:
    """Which blend groups the period tables show, named for the preamble."""
    assert groups >= 1
    if weights_spec is None:
        return "equal weight, no --weights given"
    return f"first of {groups} --weights group(s)"


def _build_combo_data(
    request: ComboRequest,
) -> tuple[ComboData, list[WeightVector]]:
    """Load the legs, build every table once, and return them with the weights."""
    assert len(request.paths) >= 1
    assert request.benchmark
    weights = weight_groups(request.weights_spec, len(request.paths))
    legs, clamp = load_runs(request.paths, request.start, request.end, request.workers)
    labels = resolve_labels(legs, weights, request.benchmark)
    frame = leg_frame(legs, labels.legs, clamp)
    bench = load_benchmark(request.benchmark, frame)
    data: ComboData = build_combo(
        frame,
        clamp,
        weights,
        bench,
        labels,
        clipped=any(leg.mode == "clipped" for leg in legs),
    )
    assert len(weights) == len(data.labels.blends)
    return data, weights


def render_combo(
    paths: Sequence[Path],
    weights_spec: str | None,
    start: str | None,
    end: str | None,
    benchmark: str,
    workers: int | None,
    style: Styler = PLAIN,
) -> list[str]:
    """Full ``bt combo`` report as lines, in the original section order.

    Only orchestration lives here: load the legs, build the tables, hand each
    one to its dumb viewer. ``style`` is applied to table cells only (post-pad);
    PLAIN writes no escape byte. Errors abort with ``SystemExit``. The
    arguments are bundled into one ``ComboRequest`` for the build, which
    validates them.
    """
    data, weights = _build_combo_data(
        ComboRequest(tuple(paths), weights_spec, start, end, benchmark, workers)
    )
    lines = [
        *render_inputs(data.inputs, style),
        *render_performance(data.performance, style),
    ]
    if len(data.labels.legs) > 1:
        lines += render_corr(data.corr, style)
    if data.labels.blends:
        # The preamble names the blend column built data actually has; a
        # single-leg build made no blend, so the section needs no preamble.
        blend = data.labels.blends[0]
        lines += [
            "",
            (
                f"Per-year and monthly tables, blend column = "
                f"{short_label(blend)} "
                f"({_source(weights_spec, len(weights))}):"
            ),
        ]
    lines += render_per_year(data.per_year, style)
    lines += render_monthly(data.monthly, style)
    return lines


def render_combo_json(
    paths: Sequence[Path],
    weights_spec: str | None,
    start: str | None,
    end: str | None,
    benchmark: str,
    workers: int | None,
) -> ComboPayload:
    """JSON-ready ``bt combo`` report over the SAME tables as the text report."""
    data, weights = _build_combo_data(
        ComboRequest(tuple(paths), weights_spec, start, end, benchmark, workers)
    )
    return combo_payload(data, weights)


__all__ = [
    "Benchmark",
    "Clamp",
    "ComboData",
    "ComboPayload",
    "ComboRequest",
    "Inputs",
    "Labels",
    "Leg",
    "WeightVector",
    "Window",
    "blend_returns",
    "build_combo",
    "combo_payload",
    "leg_frame",
    "load_benchmark",
    "load_runs",
    "render_combo",
    "render_combo_json",
    "render_corr",
    "render_inputs",
    "render_monthly",
    "render_per_year",
    "render_performance",
    "resolve_labels",
    "short_label",
    "stats",
]
