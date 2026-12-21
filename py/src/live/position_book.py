"""Per-adapter position-book read seam for ``live adopt`` (read-only).

One call to :func:`position_book_reader` answers "what does the broker hold, in
the planner's neutral :class:`~src.live.adopt.BookPosition` shape?" for whichever
adapter is being adopted, so the CLI's plan/write path never branches on an
adapter name:

- ``ibkr`` — the adapter's own ``read_ibkr_account``: the consecutive-agreeing
  STABLE read, cross-checked against our own open book (``expected``).
- ``etoro`` — ONE demo portfolio GET through the adapter's own read path
  (``read_etoro_account``, which runs ``ensure_portfolio_mappings`` with the
  caller's ``dry_run`` and ``marks=False``) — there is no snapshot cache to
  invalidate and no stability retry, so the returned ``basis`` line says so.

Both paths translate the SAME :class:`~src.live.book.AccountLot` shape into
:class:`BookPosition` through ONE function, so a second projection of an account
book cannot drift from the first.

Read-only: this module places, amends and cancels nothing and writes no live-book
row. A refusal (an unstable IBKR snapshot, an eToro read failure) comes back as a
typed :class:`BookRefusal`, never a traceback.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, replace

from src.data.ibkr.client import IbkrClient, IbkrError
from src.data.ibkr.gateway import IbkrGateway
from src.live.adapters.etoro.adapter import (
    EtoroReadRequest,
    build_etoro_adapter,
    read_etoro_account,
)
from src.live.adapters.ibkr.account import AccountQuery, read_ibkr_account
from src.live.adapters.ibkr.mapping import SeriesSymbols
from src.live.adapters.ibkr.stable_positions import ExpectedLot
from src.live.adopt import BookPosition
from src.live.book import AccountBook, AccountLot
from src.live.result import Err, Ok, Result
from src.live.scope import AdapterName
from src.live.types import AdapterBuildRequest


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
    request: AdapterBuildRequest,
    expected: tuple[ExpectedLot, ...] = (),
) -> BookReader:
    """The position-book reader for *adapter* (a value, not a live session yet).

    *request* is the SAME frame the adapter factories take, so the plan's read and
    the cycle's adapter are built from one description of the scope; its
    ``dry_run`` is what an eToro read hands ``ensure_portfolio_mappings`` (a
    plan-only run resolves a missing mapping IN MEMORY only and writes nothing —
    ``--yes`` is the only writer of the fold and of the mapping row). *expected*
    is our own open book, which the IBKR stable read cross-checks against.
    """
    if adapter == "ibkr":
        return lambda: _read_ibkr_book(expected)
    if adapter == "etoro":
        return lambda: _read_etoro_book(request)
    raise ValueError(f"adapter {adapter!r} has no broker position book to adopt from")


async def _read_ibkr_book(
    expected: tuple[ExpectedLot, ...],
) -> Result[PositionBook, BookRefusal]:
    """One STABLE IBKR position read on the existing gateway session (read-only).

    The session client is ALWAYS closed; nothing is placed. An unstable snapshot
    (the read bound spent) or a gateway error is a typed refusal, so a plan drawn
    from a partial read is never built. Symbols stay in the broker's spelling
    (identity map): the caller translates to series keys once, before planning.
    """
    gateway = IbkrGateway(IbkrClient())
    try:
        account = await gateway.client.resolve_account()
        read = await read_ibkr_account(
            gateway.client,
            AccountQuery(account=account, symbols=SeriesSymbols(), expected=expected),
        )
    except IbkrError as exc:
        return Err(BookRefusal(message=str(exc)))
    finally:
        await gateway.aclose()
    if isinstance(read, Err):
        return Err(BookRefusal(message=read.error.message))
    book = read.value
    if book.snapshot_unstable is not None:
        return Err(BookRefusal(message=book.snapshot_unstable))
    return Ok(
        PositionBook(
            positions=_book_positions(book.lots),
            account=book.account,
            warnings=book.warnings,
            basis=_snapshot_basis(book),
        )
    )


async def _read_etoro_book(
    request: AdapterBuildRequest,
) -> Result[PositionBook, BookRefusal]:
    """ONE eToro demo portfolio read through the adapter's own read path.

    The adapter is built from the request's *dry_run* (a plan-only run resolves
    mappings in memory and writes nothing) and with the no-op log — a read-only
    position book has nothing to say to the operator's console. There is no
    stability retry: the basis line states the single read.
    """
    adapter = build_etoro_adapter(replace(request, log=_no_log))
    read = await read_etoro_account(
        EtoroReadRequest(
            client=adapter.client,
            data_db_path=adapter.data_db_path,
            dry_run=request.dry_run,
            marks=False,
        )
    )
    if isinstance(read, Err):
        return Err(BookRefusal(message=read.error.message))
    book = read.value
    return Ok(
        PositionBook(
            positions=_book_positions(book.lots),
            account=book.account,
            warnings=book.warnings,
            basis=_etoro_basis(book),
        )
    )


def _book_positions(lots: Iterable[AccountLot]) -> tuple[BookPosition, ...]:
    """THE translation: account lots -> the planner's neutral position shape."""
    return tuple(
        BookPosition(
            key=lot.key,
            symbol=lot.symbol,
            signed_qty=lot.qty if lot.side == "long" else -lot.qty,
            avg_cost=lot.avg_cost,
        )
        for lot in lots
    )


def _snapshot_basis(account: AccountBook) -> str:
    """The IBKR plan's evidence line: count and read instant."""
    return (
        f"snapshot: {len(account.lots)} positions from consecutive-agreeing "
        f"reads, read at {account.as_of.isoformat()}"
    )


def _etoro_basis(account: AccountBook) -> str:
    """The eToro plan's evidence line: ONE read, and that is the whole caveat."""
    return (
        f"snapshot: {len(account.lots)} positions from ONE eToro portfolio read "
        f"at {account.as_of.isoformat()} — eToro has no stability cross-check, "
        "so a lagging read is possible"
    )


def _no_log(_message: str) -> None:
    """The adapter's log seam, unused by a read-only position book."""


__all__ = [
    "BookReader",
    "BookRefusal",
    "PositionBook",
    "position_book_reader",
]
