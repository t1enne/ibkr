"""`bt combo` command."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import click

from src.bt.parallel import MAX_WORKERS


def _iso_date(
    ctx: click.Context, param: click.Parameter, value: str | None
) -> str | None:
    """Validate an inclusive ``YYYY-MM-DD`` CLI bound and return it unchanged."""
    if value is None:
        return None
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise click.BadParameter(f"not an ISO date (YYYY-MM-DD): {value!r}") from exc
    return value


@click.command(name="combo")
@click.argument(
    "runs",
    nargs=-1,
    required=True,
    type=click.Path(exists=True, path_type=Path),
)
@click.option(
    "--weights",
    "weights_spec",
    type=str,
    default=None,
    help=(
        "Weight vectors matched to the legs in order; ';'-separated groups each "
        "add a blend row. Omit for equal weights."
    ),
)
@click.option(
    "--start",
    type=str,
    default=None,
    callback=_iso_date,
    help="Inclusive ISO date (YYYY-MM-DD) override for the common window start.",
)
@click.option(
    "--end",
    type=str,
    default=None,
    callback=_iso_date,
    help="Inclusive ISO date (YYYY-MM-DD) override for the common window end.",
)
@click.option(
    "--benchmark",
    type=str,
    default="SPY",
    metavar="SYMBOL",
    help="Regression benchmark symbol loaded from the candle DB (default SPY).",
)
@click.option(
    "--workers",
    type=click.IntRange(1, MAX_WORKERS),
    default=None,
    help=(
        f"Concurrent config re-runs, 1..{MAX_WORKERS} (the pool cap); "
        f"default min(config legs, {MAX_WORKERS})."
    ),
)
@click.option(
    "--format",
    "-F",
    "fmt",
    type=click.Choice(["text", "json"]),
    default="text",
    help="Report format.",
)
def combo(
    runs: tuple[Path, ...],
    weights_spec: str | None,
    start: str | None,
    end: str | None,
    benchmark: str,
    workers: int | None,
    fmt: str,
) -> None:
    """Blend N ``bt run -F json`` payloads / strategy configs into one report."""
    from src.bt.combo import render_combo, render_combo_json
    from src.shared.style import COLOR, PLAIN

    if fmt == "json":
        payload = render_combo_json(runs, weights_spec, start, end, benchmark, workers)
        click.echo(json.dumps(payload, indent=2, allow_nan=False))
        return
    style = COLOR if sys.stdout.isatty() else PLAIN
    lines = render_combo(
        runs, weights_spec, start, end, benchmark, workers, style=style
    )
    click.echo("\n".join(lines))


def register(group: click.Group) -> None:
    """Register this command onto the bt group."""
    group.add_command(combo)
