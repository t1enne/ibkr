"""Per-adapter position-book read seam for ``live adopt`` (read-only).

One call to :func:`position_book_reader` answers "what does the broker hold, in
the planner's neutral :class:`~src.live.adopt.BookPosition` shape?" for whichever
adapter is being adopted, so the CLI's plan/write path never branches on an
adapter name:

- ``ibkr`` — the STABLE position read: discard the gateway's cached snapshot,
  then trust the book only once two consecutive reads agree, cross-checked
  against our own open book (``read_stable_positions``).
- ``etoro`` — ONE demo portfolio GET through the adapter's own read path
  (``EtoroAdapter._fetch_positions``, which runs ``ensure_portfolio_mappings``
  with the caller's ``dry_run``) — there is no snapshot cache to invalidate and
  no stability retry, so the returned ``basis`` line says so.

Read-only: this module places, amends and cancels nothing and writes no live-book
row. A refusal (an unstable IBKR snapshot, an eToro read failure) comes back as a
typed :class:`BookRefusal`, never a traceback.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass

import pandas as pd

from src.data.ibkr.client import IbkrClient, IbkrError
from src.data.ibkr.gateway import IbkrGateway
from src.live.adapters.etoro.adapter import (
    ParsedPosition,
    build_etoro_adapter,
)
from src.live.adapters.ibkr.stable_positions import (
    ExpectedLot,
    InvalidateFn,
    ReadFn,
    StableSnapshot,
    read_stable_positions,
)
from src.live.adopt import BookPosition
from src.live.ledger import SqliteLedger
from src.live.result import Err, Ok, Result
from src.live.scope import AdapterName
from src.live.types import LiveConfig

#: The label an eToro portfolio read carries (the API exposes no account id).
_ETORO_ACCOUNT = "eToro demo (no account id exposed)"


@dataclass(frozen=True)
class PositionBook:
    """One adapter's read of the broker's positions, IN THE BROKER'S SYMBOL SPACE.

    ``positions`` are neutral :class:`BookPosition` values keyed by the adapter's
    durable lot key; the caller translates symbols to series keys once. ``basis``
    is the evidence line printed with a plan (snapshot agreement for IBKR, the
    single-read caveat for eToro), and ``warnings`` are the read's own notes.
    """

    positions: tuple[BookPosition, ...]
    account: str
    warnings: tuple[str, ...]
    basis: str


@dataclass(frozen=True)
class BookRefusal:
    """Why no trustworthy position book could be read (a typed exit-1 message)."""

    message: str


#: One callable that performs the adapter's position read.
BookReader = Callable[[], Awaitable[Result[PositionBook, BookRefusal]]]


def position_book_reader(
    adapter: AdapterName,
    cfg: LiveConfig,
    ledger: SqliteLedger,
    scope: str,
    *,
    dry_run: bool,
    expected: tuple[ExpectedLot, ...] = (),
) -> BookReader:
    """The position-book reader for *adapter* (a value, not a live session yet).

    *dry_run* is what an eToro read hands ``ensure_portfolio_mappings``: a
    plan-only run resolves a missing mapping IN MEMORY only and writes nothing
    (``--yes`` is the only writer of the fold and of the mapping row). *expected*
    is our own open book, which the IBKR stable read cross-checks against.
    """
    if adapter == "ibkr":
        return lambda: _read_ibkr_book(expected)
    if adapter == "etoro":
        return lambda: _read_etoro_book(cfg, scope, ledger, dry_run)
    raise ValueError(f"adapter {adapter!r} has no broker position book to adopt from")


async def _read_ibkr_book(
    expected: tuple[ExpectedLot, ...],
) -> Result[PositionBook, BookRefusal]:
    """One STABLE IBKR position read on the existing gateway session (read-only).

    The session client is ALWAYS closed; nothing is placed. An unstable snapshot
    (the read bound spent) or a gateway error is a typed refusal, so a plan drawn
    from a partial read is never built.
    """
    gateway = IbkrGateway(IbkrClient())
    try:
        account = await gateway.client.resolve_account()
        read = await read_stable_positions(
            _positions_reader(gateway, account),
            invalidate=_positions_invalidator(gateway, account),
            expected=expected,
        )
    except IbkrError as exc:
        return Err(BookRefusal(message=str(exc)))
    finally:
        await gateway.aclose()
    if isinstance(read, Err):
        return Err(BookRefusal(message=read.error.message))
    snapshot = read.value
    positions = tuple(
        BookPosition(
            key=str(position.conid),
            symbol=position.symbol,
            signed_qty=position.qty,
            avg_cost=position.avg_cost,
        )
        for position in snapshot.positions
    )
    return Ok(
        PositionBook(
            positions=positions,
            account=account,
            warnings=snapshot.warnings,
            basis=_snapshot_basis(snapshot),
        )
    )


async def _read_etoro_book(
    cfg: LiveConfig, scope: str, ledger: SqliteLedger, dry_run: bool
) -> Result[PositionBook, BookRefusal]:
    """ONE eToro demo portfolio read through the adapter's own read path.

    The adapter is built with *dry_run*, so a plan-only run resolves mappings in
    memory and writes nothing. There is no stability retry: the basis line states
    the single read.
    """
    adapter = build_etoro_adapter(cfg, scope, ledger, dry_run, _no_log)
    fetched = await adapter._fetch_positions()
    if isinstance(fetched, Err):
        return Err(BookRefusal(message=fetched.error.message))
    positions, _cash = fetched.value
    return Ok(
        PositionBook(
            positions=tuple(_etoro_position(position) for position in positions),
            account=_ETORO_ACCOUNT,
            warnings=(),
            basis=_etoro_basis(positions),
        )
    )


def _etoro_position(position: ParsedPosition) -> BookPosition:
    """One parsed eToro lot as a :class:`BookPosition` keyed by its ``etoro:<pid>``."""
    return BookPosition(
        key=position.position_id,
        symbol=position.ticker,
        signed_qty=position.units if position.is_buy else -position.units,
        avg_cost=position.open_rate,
    )


def _snapshot_basis(snapshot: StableSnapshot) -> str:
    """The IBKR plan's evidence line: count, agreeing reads and read instant."""
    return (
        f"snapshot: {len(snapshot.positions)} positions from {snapshot.attempts} "
        f"consecutive-agreeing reads, read at {snapshot.read_at.isoformat()}"
    )


def _etoro_basis(positions: tuple[ParsedPosition, ...]) -> str:
    """The eToro plan's evidence line: ONE read, and that is the whole caveat."""
    return (
        f"snapshot: {len(positions)} positions from ONE eToro portfolio read at "
        f"{pd.Timestamp.now(tz='UTC').isoformat()} — eToro has no stability "
        "cross-check, so a lagging read is possible"
    )


def _positions_reader(gateway: IbkrGateway, account: str) -> ReadFn:
    """The stable read's positions callable for *account* (the adopt one-shot)."""

    async def read() -> Iterable[object]:
        return list(await gateway.client.positions_all(account))

    return read


def _positions_invalidator(gateway: IbkrGateway, account: str) -> InvalidateFn:
    """The adopt read's cache-drop callable (``positions/invalidate``)."""

    async def invalidate() -> None:
        await gateway.client.positions_invalidate(account)

    return invalidate


def _no_log(_message: str) -> None:
    """The adapter's log seam, unused by a read-only position book."""


__all__ = [
    "BookReader",
    "BookRefusal",
    "PositionBook",
    "position_book_reader",
]
