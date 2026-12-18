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
    StableSnapshot,
    UnstableSnapshot,
    WaitFn,
    read_stable_positions,
)
from src.live.book import AccountBook, AccountLot
from src.live.identity import WorkingOrder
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


def _working_orders(entries: list[dict[str, object]]) -> tuple[WorkingOrder, ...]:
    """Parse the open-orders rows, dropping the ones with no ``order_ref``.

    A foreign order (another client, or the UI) carries no ``order_ref`` at all —
    measured against the captured endpoint — so it can never be mistaken for ours.
    """
    return tuple(
        order for entry in entries if (order := parse_working_order(entry)) is not None
    )


def account_lot(position: IbkrPosition, symbols: SeriesSymbols) -> AccountLot:
    """One net IBKR position as an ``AccountLot`` in the STORE symbol spelling."""
    return AccountLot(
        key=str(position.conid),
        symbol=symbols.key_of(position.symbol),
        side="long" if position.qty > 0 else "short",
        qty=abs(position.qty),
        avg_cost=position.avg_cost,
        last_price=position.mkt_price if position.mkt_price > 0 else None,
        market_value=position.qty * position.mkt_price,
    )


def positions_book(
    raw: Iterable[object],
    *,
    account: str,
    source: str,
    as_of: pd.Timestamp,
    symbols: SeriesSymbols,
) -> AccountBook:
    """One raw positions read -> the account's lots, translated once (no summary)."""
    positions, _warnings = parse_positions(raw)
    return AccountBook(
        adapter="ibkr",
        account=account,
        source=source,
        as_of=as_of,
        lots=tuple(account_lot(pos, symbols) for pos in positions),
        cash=None,
        net_liquidation=None,
    )


def _unstable_book(
    account: str,
    source: str,
    summary: IbkrSummary,
    working: tuple[WorkingOrder, ...],
    summary_warnings: tuple[str, ...],
    message: str,
) -> AccountBook:
    """The refusal as DATA: ``lots`` empty, ``snapshot_unstable`` set, summary kept."""
    return AccountBook(
        adapter="ibkr",
        account=account,
        source=source,
        as_of=pd.Timestamp.now(tz="UTC"),
        lots=(),
        cash=summary.total_cash,
        net_liquidation=summary.net_liquidation,
        working_orders=working,
        warnings=summary_warnings + (message,),
        snapshot_unstable=message,
    )


def _stable_book(
    account: str,
    source: str,
    summary: IbkrSummary,
    working: tuple[WorkingOrder, ...],
    summary_warnings: tuple[str, ...],
    snapshot: StableSnapshot,
    symbols: SeriesSymbols,
) -> AccountBook:
    """A verified stable read as the ``AccountBook`` (symbols translated once)."""
    return AccountBook(
        adapter="ibkr",
        account=account,
        source=source,
        as_of=snapshot.read_at,
        lots=tuple(account_lot(pos, symbols) for pos in snapshot.positions),
        cash=summary.total_cash,
        net_liquidation=summary.net_liquidation,
        working_orders=working,
        warnings=summary_warnings + snapshot.warnings,
    )


async def _fetch_parts(
    client: IbkrClient,
    account: str,
    *,
    expected: tuple[ExpectedLot, ...],
    working_orders: bool,
    wait: WaitFn | None,
) -> tuple[
    IbkrSummary,
    tuple[str, ...],
    tuple[WorkingOrder, ...],
    Result[StableSnapshot, UnstableSnapshot],
]:
    """Summary, working orders (when asked) and the stable positions read."""
    if working_orders:
        summary_raw, orders_raw = await asyncio.gather(
            client.portfolio_summary(account), client.open_orders()
        )
        working = _working_orders(orders_raw)
    else:
        summary_raw = await client.portfolio_summary(account)
        working = ()
    summary, summary_warnings = parse_summary(summary_raw, account)
    read = await read_stable_positions(
        _positions_reader(client, account),
        invalidate=_cache_dropper(client, account),
        expected=expected,
        wait=wait,
    )
    return summary, summary_warnings, working, read


async def read_ibkr_account(
    client: IbkrClient,
    account: str,
    *,
    symbols: SeriesSymbols,
    expected: tuple[ExpectedLot, ...] = (),
    working_orders: bool = True,
    wait: WaitFn | None = None,
) -> Result[AccountBook, FeedError]:
    """Summary + working orders + the 2-agree STABLE positions read -> ``AccountBook``.

    *expected* is our own open book, which the stable read cross-checks against
    an empty/omitting snapshot. *working_orders=False* skips the open-orders GET
    for a caller that never reads them (the cycle); the field stays empty.
    *wait* is the retry pause seam, so a test drives a sequence without sleeping.
    An unstable snapshot is ``Ok(AccountBook)`` with ``snapshot_unstable`` set
    and ``lots`` empty; a gateway failure is ``Err``.
    """
    try:
        summary, summary_warnings, working, read = await _fetch_parts(
            client,
            account,
            expected=expected,
            working_orders=working_orders,
            wait=wait,
        )
    except IbkrError as exc:
        return Err(feed_error(exc.kind, str(exc)))
    if isinstance(read, Err):
        return Ok(
            _unstable_book(
                account,
                client.base_url,
                summary,
                working,
                summary_warnings,
                read.error.message,
            )
        )
    return Ok(
        _stable_book(
            account,
            client.base_url,
            summary,
            working,
            summary_warnings,
            read.value,
            symbols,
        )
    )


__all__ = ["account_lot", "positions_book", "read_ibkr_account"]
