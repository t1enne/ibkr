"""`bt sweep` command."""

from __future__ import annotations

import json
from dataclasses import dataclass

import click

from src.bt.cmds._shared import (
    FILL_NEXT_BAR_HELP,
    format_option,
    parse_max_gap,
    parse_param_grid,
    resolved_bt_config,
)
from src.bt.parallel import MAX_WORKERS
from src.shared.cli import TypedCommand


@dataclass(frozen=True)
class SweepCli:
    """Frozen Click payload: field names match the ``sweep`` Click params."""

    strategy_file: str
    param_grid: str
    sort_by: str
    top_n: int | None
    workers: int
    max_gap: str | None
    fmt: str
    fill_next_bar: bool | None
    ic_horizon: int


@click.command(name="sweep", cls=TypedCommand)
@click.argument("strategy_file", type=click.Path(exists=True))
@click.argument("param_grid", type=str)
@click.option(
    "--sort-by",
    default="annual_return",
    help=(
        "PortfolioResult metric to rank combos by (e.g. sharpe_ratio), or "
        "ic / ic_t for signal rank IC / its t-stat."
    ),
)
@click.option(
    "--limit",
    "top_n",
    type=int,
    default=None,
    help="Show only the top N combos (default: all).",
)
@click.option(
    "--workers",
    type=click.IntRange(1, MAX_WORKERS),
    default=1,
    help=(
        f"Parallelize combo backtests across N worker processes "
        f"(default 1, max {MAX_WORKERS})."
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
def sweep(args: SweepCli) -> None:
    """Sweep a strategy's params over a grid and rank backtest results.

    PARAM_GRID: a partial config JSON that deep-merges into the strategy
    config. Top-level keys override StrategyConfig fields; a nested
    "strategy_params" object merges into the strategy's own params. Any value
    that is a list is swept (cartesian product over all sweepable leaves);
    scalars override once.

    Example:
      ibkr bt sweep mystrat.json '{"strategy_params":{"position_size":[0.8,0.95], "drift_tolerance":[0.01,0.05]}}'
    """
    from src.bt import load_strategy
    from src.bt.sweep import (
        SweepRequest,
        render_sweep_report,
        run_sweep,
        sweep_report_to_json,
    )

    try:
        grid: dict = parse_param_grid(args.param_grid)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc

    cfg = load_strategy(args.strategy_file)
    cfg = resolved_bt_config(cfg, args.fill_next_bar)

    # Stream results to stdout as each combo finishes, then re-render the
    # ranked table once at the end.
    def _stream_result(progress, result) -> None:
        params_desc = " ".join(f"{k}={v}" for k, v in result.overrides.items())
        pf = result.pf
        click.echo(
            f"[{progress.index + 1}/{progress.total}] {params_desc}  "
            f"ann={pf.annual_return:.2%}  sharpe={pf.sharpe_ratio:.2f}  "
            f"maxdd={pf.max_drawdown:.2%}  trades={len(pf.trades)}"
        )

    try:
        results = run_sweep(
            SweepRequest(
                cfg=cfg,
                merge=grid,
                sort_metric=args.sort_by,
                on_result=None if args.fmt == "json" else _stream_result,
                workers=args.workers,
                max_gap=parse_max_gap(args.max_gap),
                ic_horizon=args.ic_horizon,
            )
        )
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc

    if args.fmt == "json":
        click.echo(json.dumps(sweep_report_to_json(results), indent=2))
    else:
        click.echo()
        click.echo(
            render_sweep_report(results, sort_metric=args.sort_by, limit=args.top_n)
        )


def register(group: click.Group) -> None:
    """Register this command onto the bt group."""
    group.add_command(sweep)
