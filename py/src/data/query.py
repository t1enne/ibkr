"""`data query` command — inspect OHLCV candles from the local database."""

from __future__ import annotations

from dataclasses import dataclass

import click

from src.data._shared import print_recap, resolve_symbol_list
from src.data.types import CandleWindow
from src.intervals import NATIVE_BAR
from src.shared.cli import TypedCommand
from src.timestamps import to_optional_ts


@dataclass(frozen=True)
class QueryCli:
    """Click payload for ``data query`` (field names == click parameter names)."""

    symbols: tuple[str, ...]
    universe: tuple[str, ...]
    from_date: str | None
    to_date: str | None
    bar: str


@click.command(name="query", cls=TypedCommand)
@click.argument("symbols", nargs=-1, required=False)
@click.option(
    "--universe",
    "-U",
    multiple=True,
    help="Universe/strategy file PATH (repeatable, or as a *.json positional).",
)
@click.option("--from", "-f", "from_date", help="Start date (YYYY-MM-DD)")
@click.option("--to", "-t", "to_date", help="End date (YYYY-MM-DD)")
@click.option(
    "--bar",
    default=NATIVE_BAR,
    help="Bar size: the stored 30m, or coarser (1h, 4h, 1d).",
)
def query_cmd(args: QueryCli) -> None:
    """Query OHLCV candles for SYMBOL from the local database.

    Shows a recap with date range, row count, and gaps >48h.
    """
    symbols_list = resolve_symbol_list(args.symbols, args.universe)
    window = CandleWindow(
        to_optional_ts(args.from_date), to_optional_ts(args.to_date), args.bar
    )
    print_recap(symbols_list.tickers, window)


def register(group: click.Group) -> None:
    """Register this command onto the data group."""
    group.add_command(query_cmd)
