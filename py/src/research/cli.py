"""`ibkr research` top-level command — cross-sectional statistics engine."""

from __future__ import annotations

from dataclasses import dataclass

import click

from src.research.cmds.scan import run_scan
from src.research.types import DateBounds, ScanRequest
from src.shared.cli import TypedCommand


@dataclass(frozen=True)
class ResearchCli:
    """Click payload for ``ibkr research`` (field names == click parameter names)."""

    universe: str
    bench: str
    from_date: str | None
    to_date: str | None


@click.command(name="research", cls=TypedCommand)
@click.option(
    "--universe",
    "-U",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Universe .json file PATH (e.g. 'universes/biotech.json').",
)
@click.option(
    "--bench",
    required=True,
    help="Benchmark ETF to beta against (e.g. XBI for biotech, QQQ for nsdq).",
)
@click.option("--from", "-f", "from_date", help="Narrow panel start (YYYY-MM-DD).")
@click.option("--to", "-t", "to_date", help="Narrow panel end (YYYY-MM-DD).")
def research_cmd(args: ResearchCli) -> None:
    """Scan a universe of stocks against a benchmark for strategy-buildable stats.

    Reads the local candle DB, builds a rectangular daily panel of full-history
    members, then reports per-edge-family statistics: residual dispersion,
    cross-sectional momentum/reversal forecast, vol clustering & spike response,
    intraday catalyst drift-vs-fade, and benchmark-regime stability.
    """
    request = ScanRequest(
        universe_path=args.universe,
        bench=args.bench,
        bounds=DateBounds(args.from_date, args.to_date),
    )
    try:
        report = run_scan(request)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(report)


def register(owner: click.Group) -> None:
    """Attach the research command onto a CLI group (used by main)."""
    owner.add_command(research_cmd)
