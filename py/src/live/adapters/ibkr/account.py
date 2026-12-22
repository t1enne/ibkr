"""The IBKR account read: summary + working orders + a stable positions book.

ONE read of the broker ACCOUNT -> :class:`~src.live.book.AccountBook`, shared by
the cycle (``IbkrPortfolioSource.fetch``) and the report (``live pf``). Symbols
are translated to series keys HERE, once: a broker ``contractDesc`` (``ENI``)
becomes the store spelling the strategy uses (``ENI.MI``), so a report row and a
book row can never name one lot twice.

The positions come from :func:`read_stable_positions`: the gateway serves them
from a snapshot it regenerates on its own cadence, so the cache is discarded
FIRST and the book is trusted only once two consecutive reads agree. An unstable
snapshot is DATA on the ``AccountBook`` (``snapshot_unstable`` set, ``lots`` empty
by construction) — never an exception — so a report can render the refusal and a
cycle can fail closed on ``Err`` alone. Parser warnings (a skipped position, a
missing summary field, an unminted working order) are carried, never raised.

Read-only: nothing here places, cancels or writes a ledger row.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass

import pandas as pd

from src.data.ibkr.client import IbkrClient, IbkrError
from src.live.adapters.ibkr.mapping import (
    IbkrPosition,
    IbkrSummary,
    SeriesSymbols,
    parse_positions,
    parse_summary,
)
from src.live.adapters.ibkr.orders import parse_working_order
from src.live.adapters.ibkr.stable_positions import (
    ExpectedLot,
    StableReadOptions,
    StableSnapshot,
    UnstableSnapshot,
    WaitFn,
    read_stable_positions,
)
from src.live.book import AccountBook, AccountLot
from src.live.identity import WorkingOrder
from src.live.protect import StopKind, TakeKind, is_resting_status, kind_of
from src.live.result import Err, Ok, Result
from src.live.types import FeedError, feed_error


def _positions_reader(
    client: IbkrClient, account: str
) -> Callable[[], Awaitable[list[object]]]:
    """The stable read's page-walking positions callable for *account*."""

    async def read() -> list[object]:
        return list(await client.positions_all(account))

    return read


def _cache_dropper(client: IbkrClient, account: str) -> Callable[[], Awaitable[None]]:
    """The stable read's cache-drop callable (``positions/invalidate``)."""

    async def drop() -> None:
        await client.positions_invalidate(account)

    return drop


@dataclass(frozen=True)
class AccountQuery:
    """The caller-controlled inputs of ``read_ibkr_account``.

    ``account`` is the gateway account id the summary/positions are read for;
    ``symbols`` translates broker spellings to series keys; ``expected`` is our
    own open book the stable read cross-checks against; ``working_orders=False``
    skips the open-orders GET for a caller that never reads them (the cycle);
    ``wait`` is the retry pause seam so a test drives a sequence without sleeping.
    """

    account: str
    symbols: SeriesSymbols
    expected: tuple[ExpectedLot, ...] = ()
    working_orders: bool = True
    wait: WaitFn | None = None


@dataclass(frozen=True)
class AccountSource:
    """Where an account read's rows came from: account id, URL base, symbol map."""

    account: str
    source: str
    symbols: SeriesSymbols


@dataclass(frozen=True)
class _AccountParts:
    """The summary + parsed working orders + parser notes one read fetched."""

    summary: IbkrSummary
    working: tuple[WorkingOrder, ...]
    warnings: tuple[str, ...]


def _working_orders(entries: list[dict[str, object]]) -> tuple[WorkingOrder, ...]:
    """Parse the open-orders rows, dropping the ones with no ``order_ref``.

    A foreign order (another client, or the UI) carries no ``order_ref`` at all —
    measured against the captured endpoint — so it can never be mistaken for ours.
    """
    return tuple(
        order for entry in entries if (order := parse_working_order(entry)) is not None
    )


def lot_levels(
    conid: int, working: tuple[WorkingOrder, ...]
) -> tuple[float | None, float | None]:
    """The resting protective ``(stop_loss, take_profit)`` levels on *conid*.

    A RESTING (Submitted/PreSubmitted) STP leg on the conid supplies the stop
    and a resting LMT leg the target, each at the broker-reported ``level`` —
    the broker is the single source of truth for levels. Only a UNIQUE leg of a
    kind is trusted: two resting STP legs on one conid are an ambiguous
    duplicate no single level can be read from, so that level stays ``None``
    (the duplicate stays visible in the working-orders table).
    """
    legs = tuple(
        order
        for order in working
        if order.conid == conid and is_resting_status(order.status)
    )
    stops = tuple(order.level for order in legs if kind_of(order) == StopKind)
    takes = tuple(order.level for order in legs if kind_of(order) == TakeKind)
    return (
        stops[0] if len(stops) == 1 else None,
        takes[0] if len(takes) == 1 else None,
    )


def account_lot(
    position: IbkrPosition,
    symbols: SeriesSymbols,
    working: tuple[WorkingOrder, ...] = (),
) -> AccountLot:
    """One net IBKR position as an ``AccountLot`` in the STORE symbol spelling.

    ``working`` is the account's parsed open-orders read: the resting protective
    legs on this conid become the lot's ``stop_loss``/``take_profit`` so a report
    can show the levels the broker actually rests (IBKR's positions endpoint
    carries none). Display/evidence only — the CYCLES' protective logic reads the
    resting legs themselves, never these fields.
    """
    stop_loss, take_profit = lot_levels(position.conid, working)
    return AccountLot(
        key=str(position.conid),
        symbol=symbols.key_of(position.symbol),
        side="long" if position.qty > 0 else "short",
        qty=abs(position.qty),
        avg_cost=position.avg_cost,
        last_price=position.mkt_price if position.mkt_price > 0 else None,
        market_value=position.qty * position.mkt_price,
        stop_loss=stop_loss,
        take_profit=take_profit,
    )


def positions_book(
    raw: Iterable[object],
    source: AccountSource,
    as_of: pd.Timestamp,
) -> AccountBook:
    """One raw positions read -> the account's lots, translated once (no summary)."""
    positions, _warnings = parse_positions(raw)
    return AccountBook(
        adapter="ibkr",
        account=source.account,
        source=source.source,
        as_of=as_of,
        lots=tuple(account_lot(pos, source.symbols) for pos in positions),
        cash=None,
        net_liquidation=None,
    )


def _unstable_book(
    source: AccountSource, parts: _AccountParts, message: str
) -> AccountBook:
    """The refusal as DATA: ``lots`` empty, ``snapshot_unstable`` set, summary kept."""
    return AccountBook(
        adapter="ibkr",
        account=source.account,
        source=source.source,
        as_of=pd.Timestamp.now(tz="UTC"),
        lots=(),
        cash=parts.summary.total_cash,
        net_liquidation=parts.summary.net_liquidation,
        working_orders=parts.working,
        warnings=parts.warnings + (message,),
        snapshot_unstable=message,
    )


def _stable_book(
    source: AccountSource,
    parts: _AccountParts,
    snapshot: StableSnapshot,
) -> AccountBook:
    """A verified stable read as the ``AccountBook`` (symbols translated once)."""
    return AccountBook(
        adapter="ibkr",
        account=source.account,
        source=source.source,
        as_of=snapshot.read_at,
        lots=tuple(
            account_lot(pos, source.symbols, parts.working)
            for pos in snapshot.positions
        ),
        cash=parts.summary.total_cash,
        net_liquidation=parts.summary.net_liquidation,
        working_orders=parts.working,
        warnings=parts.warnings + snapshot.warnings,
    )


async def _fetch_parts(
    client: IbkrClient, query: AccountQuery
) -> tuple[_AccountParts, Result[StableSnapshot, UnstableSnapshot]]:
    """Summary, working orders (when asked) and the stable positions read."""
    if query.working_orders:
        summary_raw, orders_raw = await asyncio.gather(
            client.portfolio_summary(query.account), client.open_orders()
        )
        working = _working_orders(orders_raw)
    else:
        summary_raw = await client.portfolio_summary(query.account)
        working = ()
    summary, summary_warnings = parse_summary(summary_raw, query.account)
    read = await read_stable_positions(
        _positions_reader(client, query.account),
        StableReadOptions(
            invalidate=_cache_dropper(client, query.account),
            expected=query.expected,
            wait=query.wait,
        ),
    )
    return _AccountParts(
        summary=summary, working=working, warnings=summary_warnings
    ), read


async def read_ibkr_account(
    client: IbkrClient, query: AccountQuery
) -> Result[AccountBook, FeedError]:
    """Summary + working orders + the 2-agree STABLE positions read -> ``AccountBook``.

    ``query.expected`` is our own open book, which the stable read cross-checks
    against an empty/omitting snapshot. ``query.working_orders=False`` skips the
    open-orders GET for a caller that never reads them (the cycle); the field
    stays empty. ``query.wait`` is the retry pause seam, so a test drives a
    sequence without sleeping. An unstable snapshot is ``Ok(AccountBook)`` with
    ``snapshot_unstable`` set and ``lots`` empty; a gateway failure is ``Err``.
    """
    source = AccountSource(
        account=query.account, source=client.base_url, symbols=query.symbols
    )
    try:
        parts, read = await _fetch_parts(client, query)
    except IbkrError as exc:
        return Err(feed_error(exc.kind, str(exc)))
    if isinstance(read, Err):
        return Ok(_unstable_book(source, parts, read.error.message))
    return Ok(_stable_book(source, parts, read.value))


__all__ = [
    "AccountQuery",
    "AccountSource",
    "account_lot",
    "lot_levels",
    "positions_book",
    "read_ibkr_account",
]
