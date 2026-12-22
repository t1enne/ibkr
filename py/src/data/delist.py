"""`data delist` / `data relist` — operator-only tape lifecycle stamps.

``delisted_at`` is external knowledge no fetch or live cycle can observe, so the
operator records it through these commands (the ``broker_symbol`` seed-tool
precedent). The stamp is the END of the named UTC day; clearing it re-opens the
tape for the next download.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time

import click

from src.data.symbols import set_delisted_at
from src.data.ticker import normalise
from src.shared.cli import TypedCommand


def _delisting_stamp(value: str | None) -> int:
    """ms epoch of the END of the UTC day *value* names (today when ``None``)."""
    day = date.fromisoformat(value) if value is not None else datetime.now(UTC).date()
    return int(datetime.combine(day, time.max, tzinfo=UTC).timestamp() * 1000)


@dataclass(frozen=True)
class DelistCli:
    """Click payload for ``data delist`` (field names == click parameter names)."""

    symbol: str
    date: str | None


@dataclass(frozen=True)
class RelistCli:
    """Click payload for ``data relist`` (field names == click parameter names)."""

    symbol: str


@click.command(name="delist", cls=TypedCommand)
@click.argument("symbol")
@click.option(
    "--date",
    "-d",
    "date",
    default=None,
    help="Delisting date (YYYY-MM-DD, UTC day). Default: today (UTC).",
)
def delist_cmd(args: DelistCli) -> None:
    """Stamp SYMBOL's tape end as --date (UTC day end), or today (UTC)."""
    key = normalise(args.symbol)
    stamp = _delisting_stamp(args.date)
    set_delisted_at(key, stamp)
    day = datetime.fromtimestamp(stamp / 1000, tz=UTC).strftime("%Y-%m-%d")
    click.echo(f"{key}: delisted {day}")


@click.command(name="relist", cls=TypedCommand)
@click.argument("symbol")
def relist_cmd(args: RelistCli) -> None:
    """Clear SYMBOL's delisting stamp so the next fetch can run again."""
    key = normalise(args.symbol)
    set_delisted_at(key, None)
    click.echo(f"{key}: listed again")


def register(group: click.Group) -> None:
    """Register both lifecycle commands onto the data group."""
    group.add_command(delist_cmd)
    group.add_command(relist_cmd)
