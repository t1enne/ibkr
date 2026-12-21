"""`bt split` command."""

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
    resolved_bt_config,
)
from src.bt.parallel import MAX_WORKERS
from src.shared.cli import TypedCommand


@dataclass(frozen=True)
class SplitCli:
    """Frozen Click payload: field names match the ``split`` Click params."""

    strategy_file: str
    is_end: datetime | None
    folds: int | None
    min_is_years: float
    workers: int
    max_gap: str | None
    fmt: str
    fill_next_bar: bool | None


@click.command(name="split", cls=TypedCommand)
@click.argument("strategy_file", type=click.Path(exists=True))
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
@format_option()
@click.option(
    "--fill-next-bar/--no-fill-next-bar",
    "fill_next_bar",
    default=None,
    help=FILL_NEXT_BAR_HELP,
)
def split(args: SplitCli) -> None:
    """Walk-forward / single-split in-sample vs out-of-sample validation.

    Evaluates the strategy's FIXED params across IS/OOS windows. Reports
    out-of-sample Sharpe and IS to OOS degradation. Does NOT re-tune params.
    """
    from src.bt import load_strategy
    from src.bt.split import (
        FoldSpec,
        SplitRequest,
        anchor_split,
        render_split_report,
        run_split,
        split_report_to_dict,
        walk_forward_folds,
    )

    cfg = load_strategy(args.strategy_file)
    cfg = resolved_bt_config(cfg, args.fill_next_bar)

    def _stream_fold(fold, is_result, oos_result) -> None:
        click.echo(
            f"[fold {fold.index + 1}]  "
            f"IS {fold.is_start.date()}→{fold.is_end.date()} | "
            f"OOS {fold.oos_start.date()}→{fold.oos_end.date()}\n"
            f"  IS sharpe={is_result.sharpe_ratio:.2f}  ann={is_result.annual_return:.2%}\n"
            f"  OOS sharpe={oos_result.sharpe_ratio:.2f}  ann={oos_result.annual_return:.2%}  "
            f"maxdd={oos_result.max_drawdown:.2%}"
        )

    try:
        if args.folds is not None:
            folds_list = walk_forward_folds(
                cfg,
                FoldSpec(n_folds=args.folds, min_is_years=args.min_is_years),
            )
        elif args.is_end is not None:
            folds_list = anchor_split(cfg, cli_ts(args.is_end))
        else:
            raise click.UsageError(
                "Provide one of --is-end (single split) or --folds (walk-forward)."
            )

        report = run_split(
            SplitRequest(
                cfg=cfg,
                folds=tuple(folds_list),
                on_result=None if args.fmt == "json" else _stream_fold,
                workers=args.workers,
                max_gap=parse_max_gap(args.max_gap),
            )
        )
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc

    if args.fmt == "json":
        click.echo(json.dumps(split_report_to_dict(report), indent=2))
    else:
        click.echo(render_split_report(report))


def register(group: click.Group) -> None:
    """Register this command onto the bt group."""
    group.add_command(split)
