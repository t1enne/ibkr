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
  PLAIN period returns (additive daily-return sum, never compounded).
* The benchmark (default ``SPY``) is loaded from the candle DB and reindexed onto
  the legs' daily dates; beta reuses ``src.bt.metrics.alpha_beta`` and
  correlation is ``np.corrcoef`` on the identical aligned sample.
* ``render_combo`` returns the report as lines; styling is injected (PLAIN on a
  pipe, COLOR on a TTY) and sign-colours return figures only.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from src.bt.combo.pure import (
    blend_returns,
    clip,
    dedupe,
    stats,
    to_daily,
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
from src.bt.combo.types import Benchmark, Clamp, Leg, WeightVector, Window
from src.shared.style import PLAIN, Styler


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

    ``style`` is applied to table cells only (post-pad); PLAIN writes no escape
    byte. Errors abort with ``SystemExit`` carrying the same messages as before.
    """
    assert len(paths) >= 1
    weights = weight_groups(weights_spec, len(paths))
    legs, clamp = load_runs(paths, start, end, workers)
    labels = dedupe([leg.label for leg in legs])
    daily = {name: to_daily(leg.curve) for name, leg in zip(labels, legs)}
    # The clamp is already baked into every config leg's run; this second
    # intersection is the safety net for data that really begins later.
    frame = clip(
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
    blend_labels = dedupe(
        [f"blend {'/'.join(f'{w:.0%}' for w in ws)}" for ws in weights]
    )
    bench = load_benchmark(benchmark, frame)
    source = (
        "equal weight, no --weights given"
        if weights_spec is None
        else f"first of {len(weights)} --weights group(s)"
    )
    lines = [
        *render_inputs(frame, legs, clamp),
        *render_performance(labels, blend_labels, weights, returns, bench, style),
    ]
    if len(labels) > 1:
        # The benchmark label goes through the same dedupe as the legs, so a leg
        # already called SPY cannot collide with it.
        corr_labels = dedupe([*labels, bench.symbol])
        matrix = pd.concat(
            [returns.set_axis(labels, axis=1), bench.returns.rename(corr_labels[-1])],
            axis=1,
        ).corr()
        lines += render_corr(corr_labels, matrix, style)
    first_blend = blend_returns(returns, weights[0])
    lines += [
        "",
        f"Per-year and monthly tables, blend column = {blend_labels[0]} ({source}):",
    ]
    lines += render_per_year(returns, labels, first_blend, style)
    lines += render_monthly(returns, labels, first_blend, bench, style)
    return lines


__all__ = [
    "Benchmark",
    "Clamp",
    "Leg",
    "WeightVector",
    "Window",
    "blend_returns",
    "load_benchmark",
    "load_runs",
    "render_combo",
    "stats",
]
