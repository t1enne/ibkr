"""`bt optimize` command."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime

import click

from src.bt.cmds._shared import (
    FILL_NEXT_BAR_HELP,
    cli_ts,
    format_option,
    parse_max_gap,
    parse_param_grid,
    resolved_bt_config,
)
from src.bt.parallel import MAX_WORKERS
from src.shared.cli import TypedCommand


@dataclass(frozen=True)
class OptimizeCli:
    """Frozen Click payload: field names match the ``optimize`` Click params."""

    strategy_file: str
    param_grid: str
    is_end: datetime | None
    folds: int | None
    min_is_years: float
    sort_by: str
    workers: int
    max_gap: str | None
    fmt: str
    fill_next_bar: bool | None
    ic_horizon: int


@click.command(name="optimize", cls=TypedCommand)
@click.argument("strategy_file", type=click.Path(exists=True))
@click.argument("param_grid", type=str)
@click.option(
    "--is-end",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    default=None,
    help="Anchor IS/OOS split date (single-split mode).",
)
@click.option(
    "--folds",
    type=int,
    default=None,
    help="Walk-forward fold count (overrides --is-end).",
)
@click.option(
    "--min-is-years",
    type=float,
    default=5.0,
    help="Min IS window length for walk-forward.",
)
@click.option(
    "--sort-by",
    default="sharpe_ratio",
    help="PortfolioResult metric maximized on each fold's IS window.",
)
@click.option(
    "--workers",
    type=click.IntRange(1, MAX_WORKERS),
    default=6,
    help=(
        f"Parallelize folds across N worker processes (default 6, max {MAX_WORKERS})."
    ),
)
@click.option(
    "--max-gap",
    "max_gap",
    type=str,
    default=None,
    help="Max tolerated bar gap (e.g. '7d'; default 4d/96h). 'off' disables.",
)
@click.option(
    "--ic-horizon",
    "ic_horizon",
    type=click.IntRange(min=1),
    default=1,
    help="Forward-return horizon in base bars for the reported IC/t columns.",
)
@format_option()
@click.option(
    "--fill-next-bar/--no-fill-next-bar",
    "fill_next_bar",
    default=None,
    help=FILL_NEXT_BAR_HELP,
)
def optimize(args: OptimizeCli) -> None:
    """Walk-forward optimize: tune params per fold's IS, validate on its OOS.

    Per fold: sweep PARAM_GRID on the in-sample window, pick the best combo
    by --sort-by (default sharpe_ratio), lock it, and run the out-of-sample
    window with those params. OOS metrics were never optimized against.

    Honest about overfitting: tuning per fold curve-fits the IS window; the
    OOS result prices that cost. If mean OOS Sharpe holds up across folds,
    the edge is likely real. If IS is strong but OOS collapses, the grid is
    fitting noise.

    PARAM_GRID: same JSON shape as `bt sweep`
    (list-valued leaves are swept; scalars override once).

    Example:
      uv run ibkr bt optimize strat.json '{"strategy_params":{"ma_slow":[50,100,200]}}' --folds 4

    Requires exactly one of --is-end or --folds.
    """
    from src.bt import load_strategy
    from src.bt.optimize import (
        OptimizeRequest,
        optimize_report_to_json,
        render_optimize_report,
        run_optimize,
    )
    from src.bt.split import FoldSpec, anchor_split, walk_forward_folds

    cfg = load_strategy(args.strategy_file)
    cfg = resolved_bt_config(cfg, args.fill_next_bar)

    def _stream_fold(result) -> None:
        if args.fmt == "json":
            return  # keep stdout a single parseable JSON document
        fold = result.fold
        params_desc = " ".join(f"{k}={v}" for k, v in result.best_params.items())
        click.echo(
            f"[fold {fold.index + 1}]  "
            f"IS {fold.is_start.date()}→{fold.is_end.date()} | "
            f"OOS {fold.oos_start.date()}→{fold.oos_end.date()}\n"
            f"  params: {params_desc or '(none)'}\n"
            f"  IS sharpe={result.is_metrics['sharpe_ratio']:.2f}  "
            f"OOS sharpe={result.oos.sharpe_ratio:.2f}  "
            f"OOS ann={result.oos.annual_return:.2%}  "
            f"OOS maxdd={result.oos.max_drawdown:.2%}"
        )

    try:
        grid: dict = parse_param_grid(args.param_grid)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc

    try:
        if args.folds is not None:
            folds_list = walk_forward_folds(
                cfg, FoldSpec(n_folds=args.folds, min_is_years=args.min_is_years)
            )
        elif args.is_end is not None:
            folds_list = anchor_split(cfg, cli_ts(args.is_end))
        else:
            raise click.UsageError(
                "Provide one of --is-end (single split) or --folds (walk-forward)."
            )

        results, agg = run_optimize(
            OptimizeRequest(
                cfg=cfg,
                folds=tuple(folds_list),
                merge=grid,
                sort_metric=args.sort_by,
                on_result=_stream_fold,
                workers=args.workers,
                max_gap=parse_max_gap(args.max_gap),
                ic_horizon=args.ic_horizon,
            )
        )
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc

    if args.fmt == "json":
        click.echo(json.dumps(optimize_report_to_json(results, agg), indent=2))
    else:
        click.echo(render_optimize_report(results, agg))


def register(group: click.Group) -> None:
    """Register this command onto the bt group."""
    group.add_command(optimize)
