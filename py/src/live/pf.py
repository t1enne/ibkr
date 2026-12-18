"""Side-by-side portfolio view: what the BROKER holds vs what OUR store records.

``ibkr live pf`` answers one operator question: do the broker's book and our
durable sqlite store agree? The two sides are read independently and rendered
together, so a divergence — a store lot the broker does not show, a lot both
books hold at different sizes, or (for ``sim``) a cash figure that moved on one
side only — is visible rather than assumed. A broker lot no scope claims is not
a divergence: it is a ``foreign`` row (``state=foreign``, ``owner=none``).

The shapes here are DISPLAY-ONLY: :class:`BrokerSide` for ``ibkr`` carries the
account summary numbers (net liquidation, cash) purely for the reader — the store
side is the authority on per-scope cash, and the summary is the whole account's,
shared by every strategy. The report's own view of a scope is the MERGED
:class:`PositionRow` (one row per symbol spanning the open lot, the newest order
intent and the stored fills) plus the :class:`ScopeStats` headline numbers, so
the raw lots/orders/trades reads are never rendered as three parallel tables.
Building a report never writes anything: no ledger row, no mapping row, no
lease, no DDL and no order. The async broker reads at the edge
(``read_ibkr_broker`` / ``read_etoro_broker``) are the I/O; an unmapped eToro
instrumentID resolves IN MEMORY only (``ensure_portfolio_mappings(dry_run=True)``)
— only a live cycle or ``live adopt --yes`` persists a ``broker_symbol`` row.
Everything else is pure.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import pandas as pd

from src.bt.cmds._shared import _json_default
from src.bt.table import Col, Table, render
from src.data.ibkr.client import IbkrClient
from src.live.adapters.etoro.adapter import (
    EtoroClient,
    EtoroError,
    ParsedPosition,
    ParsedQueuedOrder,
    ensure_portfolio_mappings,
    mid_price,
    parse_portfolio,
    parse_queued_orders,
)
from src.live.adapters.ibkr.mapping import (
    IbkrPosition,
    num,
    opt_str,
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
from src.live.adapters.sim.store import SimBookStore
from src.live.capabilities import capabilities_of
from src.live.divergence import book_from_executions
from src.live.identity import WorkingOrder, ref_is_ours
from src.live.ledger import ExecutionRecord, SqliteLedger, StrategyAudit
from src.live.result import Err, Result
from src.live.scope import AdapterName
from src.shared.style import PLAIN, Role, Styler

#: The side label a signed quantity reduces to; the broker side and the store
#: side both use it so a long/short lot compares directly.
_LONG = "long"
_SHORT = "short"


@dataclass(frozen=True)
class BrokerLot:
    """One broker position, keyed by the id our store would use for it.

    ``id`` is the ``conid`` for ``ibkr`` and the ``position_id`` for ``sim`` and
    ``etoro``, so ``owned`` (our store holds an OPEN lot with that id) is a direct
    comparison. ``side`` reduces the broker's signed quantity; ``qty`` is the
    ABSOLUTE size. ``instrument_id`` is the eToro instrument id a live mark is
    keyed by (``None`` on adapters whose lot already carries its own mark).

    ``stop_loss``/``take_profit`` are the broker's ATTACHED protective levels
    (eToro position rows), already through the adapter's fail-closed ``_level``
    sanity; ``None`` means the broker reports none or the level was rejected as
    a sentinel/wrong-side/too-far — never a guess and never store-derived.
    """

    symbol: str
    id: str
    qty: float
    side: str
    avg_cost: float
    last_price: float
    market_value: float
    owned: bool
    instrument_id: str | None = None
    stop_loss: float | None = None
    take_profit: float | None = None


@dataclass(frozen=True)
class BrokerSide:
    """The broker's book as read for the report (display-only numbers).

    For ``ibkr`` the ``net_liquidation``/``cash`` figures come from the account
    summary and are DISPLAY-ONLY: they describe the WHOLE account (every strategy
    sharing it), never this scope's cash — the store side owns that. They are
    ``None`` when the adapter cannot truthfully provide them (``etoro`` has only
    the body's ``credit`` cash, never a net-liquidation figure). ``working_orders``
    is every order the broker reports; ``ours_orders`` is the subset whose
    ``order_ref`` carries this scope's tag (``identity.ref_is_ours``).

    ``snapshot_unstable`` is set when the positions read could not be proven
    stable: ``positions`` is then EMPTY by construction and no divergence is
    computable, so the report names the unverified lots instead of printing a
    divergence list the read cannot support.
    """

    adapter: AdapterName
    source: str
    account: str
    net_liquidation: float | None
    cash: float | None
    positions: tuple[BrokerLot, ...]
    working_orders: tuple[WorkingOrder, ...]
    ours_orders: tuple[WorkingOrder, ...]
    warnings: tuple[str, ...]
    snapshot_unstable: str | None = None


@dataclass(frozen=True)
class StoreLot:
    """One OPEN lot from our durable book (``BookRow`` projected for display)."""

    id: str
    symbol: str
    side: str
    qty: float
    entry_price: float
    stop_loss: float | None
    take_profit: float | None
    tag: str
    order_ref: str


@dataclass(frozen=True)
class StoreSide:
    """Our durable store for one scope: audit rows, cash, lots and fills.

    ``db_path`` is the resolved sqlite file; ``strategy_rows`` is the scope's single
    audit row (the merged per-scope table) so the report can name the latest
    revision and its cycle. ``lots`` are the OPEN lots from the fill fold
    (``book_from_executions``) — there is no durable open-order store to read, so
    the fill fold and the broker reads are the whole picture; ``trades`` is every
    stored fill (oldest first). Both the IBKR reconcile book and the sim path
    report the same way.
    """

    scope: str
    db_path: str
    strategy_rows: tuple[StrategyAudit, ...]
    cash: float
    initial_capital: float
    lots: tuple[StoreLot, ...]
    trades: tuple[ExecutionRecord, ...]


@dataclass(frozen=True)
class PfReport:
    """One read: the store scopes asked for, plus the broker side when one ran.

    ``broker`` is ``None`` when no config was given — there is no adapter to
    resolve and no account to read, so the report covers the local store alone.
    ``stores`` holds one entry per scope: the config's scope, or every scope the
    store knows about.
    """

    as_of: pd.Timestamp
    stores: tuple[StoreSide, ...]
    broker: BrokerSide | None = None
    #: Render rows the fills already round-tripped (``qty == 0``). Off by
    #: default: a closed symbol is history, not exposure, and on a book with
    #: many round-trips it drowns the handful of rows that are still open.
    show_closed: bool = False


def read_store(
    ledger: SqliteLedger, scope: str, *, initial_capital: float = 0.0
) -> StoreSide:
    """Read our durable store for *scope* through the ledger's PUBLIC reads only.

    Every figure comes from a public read method (``cash_of``,
    ``initial_capital_of``, ``executions_of``, ``strategies_of``); this never
    writes and never touches a model directly. The stored ``initial_capital``
    wins for cash's seed; a scope that has never written falls back to
    *initial_capital* (``0.0`` without a config, so a scope read outside its own
    config invents no number).
    """
    executions = ledger.executions_of(scope)
    book = book_from_executions(executions)
    open_lots = tuple(
        StoreLot(
            id=position.position_id,
            symbol=position.symbol,
            side=position.type.value,
            qty=position.qty,
            entry_price=position.entry_price,
            stop_loss=position.stop_loss,
            take_profit=position.take_profit,
            tag=position.tag,
            order_ref="",
        )
        for lots in book.positions.values()
        for position in lots
    )
    return StoreSide(
        scope=scope,
        db_path=ledger.db_path,
        strategy_rows=ledger.strategies_of(scope),
        cash=ledger.cash_of(scope, initial_capital),
        initial_capital=ledger.initial_capital_of(scope) or initial_capital,
        lots=open_lots,
        trades=executions,
    )


def read_sim_broker(
    store: SimBookStore, scope: str, owned: frozenset[str]
) -> BrokerSide:
    """Read the sim ACCOUNT book from the JSON store (no fixture, no network).

    The JSON book is the human-editable side of the sim account; a lot is
    ``owned`` when its ``position_id`` is in the fill fold's open ids. ``source``
    names the JSON file path. The summary's cash/net-liquidation are display-only
    (the operator edits them to create a divergence).
    """
    book = store.read(scope)
    summary, _ = parse_summary(book.summary)
    return BrokerSide(
        adapter="sim",
        source=str(store.path),
        account=book.account,
        net_liquidation=summary.net_liquidation or None,
        cash=summary.total_cash,
        positions=_broker_lots(book.positions, owned),
        working_orders=(),
        ours_orders=(),
        warnings=(),
    )


def _broker_lots(
    rows: tuple[Mapping[str, object], ...], owned: frozenset[str]
) -> tuple[BrokerLot, ...]:
    """One broker lot per JSON position row, keyed by its ``position_id``.

    The rows are read DIRECTLY rather than through ``parse_positions``: the sim
    book is per-lot, and two lots of one symbol share the synthetic ``conid``, so
    a conid-keyed map would silently collapse them into one.
    """
    lots: list[BrokerLot] = []
    for row in rows:
        symbol = opt_str(row.get("contractDesc") or row.get("symbol"))
        pid = opt_str(row.get("position_id"))
        qty = num(row.get("position"))
        if not symbol or qty == 0.0:
            continue
        side = opt_str(row.get("side")) or (_LONG if qty > 0 else _SHORT)
        avg_cost = num(row.get("avgCost"))
        lots.append(
            BrokerLot(
                symbol=symbol,
                id=pid,
                qty=abs(qty),
                side=side,
                avg_cost=avg_cost,
                last_price=num(row.get("mktPrice")) or avg_cost,
                market_value=qty * avg_cost,
                owned=pid in owned,
            )
        )
    return tuple(lots)


async def read_etoro_broker(
    client: EtoroClient,
    data_db_path: Path,
    owned: frozenset[str],
) -> BrokerSide:
    """Read the eToro DEMO portfolio once as a ``BrokerSide`` (read-only book).

    One portfolio GET; any unmapped position instrumentID is resolved through the
    instruments API IN MEMORY only BEFORE ``parse_portfolio`` runs
    (``ensure_portfolio_mappings(dry_run=True)``) — this REPORT read writes NO
    ``broker_symbol`` row (only a live cycle or ``live adopt --yes`` persists
    mappings). Cash is the body's ``credit``; ``net_liquidation`` stays ``None``
    because the portfolio carries no net-liquidation figure — never invented from
    credit. A live mark is ONE ``rates()`` GET (mid per instrumentID); a missing
    rate keeps ``open_rate`` and is named in ``warnings`` (never a fake mark).
    Each lot also carries the position's broker-reported ``stopLossRate`` /
    ``takeProfitRate`` after the adapter's fail-closed ``_level`` sanity, so a
    sentinel (0.01/0.21) or wrong-side level reaches the report as ``None``.
    The portfolio exposes no realized PnL or closed-position history (spec Q4),
    so a warning states that realized stays our stored fill fold only.

    A lot is ``owned`` when its ``position_id`` is in the fill fold's open ids
    (the same ``etoro:<pid>`` string our store holds). ``working_orders`` and
    ``ours_orders`` stay EMPTY: eToro echoes no client ref and a queued
    ``ordersForOpen`` row carries no status, so a ``WorkingOrder`` row would be
    invented — queued rows surface as a warning instead. A broker/parse/resolve
    failure propagates as ``EtoroError`` for the CLI to map to ``SessionNotReady``.
    """
    body = await client.portfolio()
    reverse = await ensure_portfolio_mappings(client, data_db_path, body, dry_run=True)
    positions, cash = parse_portfolio(body, reverse)
    queued = parse_queued_orders(body)
    marks, rate_warning = await _etoro_marks(client, positions)
    missing = (
        tuple(
            f"{pos.ticker} ({pos.position_id})"
            for pos in positions
            if pos.instrument_id not in marks
        )
        if rate_warning is None
        else ()
    )
    return BrokerSide(
        adapter="etoro",
        source=f"{client.base_url}{client.endpoints.portfolio}",
        account="eToro demo (no account id exposed)",
        net_liquidation=None,
        cash=cash,
        positions=tuple(
            _etoro_lot(pos, owned, marks.get(pos.instrument_id)) for pos in positions
        ),
        working_orders=(),
        ours_orders=(),
        warnings=_etoro_warnings(missing, rate_warning, queued),
    )


async def _etoro_marks(
    client: EtoroClient, positions: tuple[ParsedPosition, ...]
) -> tuple[dict[str, float], str | None]:
    """Live mid per instrumentID from ONE rates GET; failure is a warning, not fatal.

    Empty when there is no position to mark (no pointless GET). A failed rates
    read degrades the whole report to entry prices and says so; a single unusable
    quote degrades only its lot.
    """
    if not positions:
        return {}, None
    try:
        body = await client.rates()
    except EtoroError as exc:
        return {}, (
            f"etoro rates read failed ({exc.message}); last/unrealized use "
            "openRate (entry)"
        )
    marks: dict[str, float] = {}
    for instrument_id in dict.fromkeys(pos.instrument_id for pos in positions):
        mid = mid_price(body, instrument_id)
        if mid is not None:
            marks[instrument_id] = mid
    return marks, None


def _etoro_lot(
    pos: ParsedPosition, owned: frozenset[str], mark: float | None
) -> BrokerLot:
    """One parsed eToro position as a ``BrokerLot``; no mark falls back to entry.

    ``stop_loss``/``take_profit`` arrive already through ``parse_position``'s
    ``_level`` fail-closed sanity and are passed through unchanged — pf never
    re-reads the raw ``stopLossRate``/``takeProfitRate`` fields.
    """
    last = pos.open_rate if mark is None else mark
    return BrokerLot(
        symbol=pos.ticker,
        id=pos.position_id,
        qty=pos.units,
        side=_LONG if pos.is_buy else _SHORT,
        avg_cost=pos.open_rate,
        last_price=last,
        market_value=pos.units * last,
        owned=pos.position_id in owned,
        instrument_id=pos.instrument_id,
        stop_loss=pos.stop_loss,
        take_profit=pos.take_profit,
    )


#: eToro's portfolio GET lists OPEN positions only — no realized PnL field, no
#: closed-position history, and no attributable history endpoint (spec Q4).
#: The report's realized figure is our stored fill fold; this warning keeps a
#: reader from mistaking it for a broker-reported number.
_ETORO_REALIZED_GAP = (
    "etoro portfolio exposes no realized PnL or closed-position history; "
    "realized is our stored fill fold only (not broker-reported)"
)


def _etoro_warnings(
    missing: tuple[str, ...],
    rate_warning: str | None,
    queued: tuple[ParsedQueuedOrder, ...],
) -> tuple[str, ...]:
    """Warn about degraded marks, unrenderable queued orders, and the realized gap."""
    if rate_warning is not None:
        notes: tuple[str, ...] = (rate_warning,)
    elif missing:
        notes = (
            (
                f"etoro: no live rate for {', '.join(missing)}; "
                "last/unrealized use openRate (entry)"
            ),
        )
    else:
        notes = ()
    tail: tuple[str, ...] = (_ETORO_REALIZED_GAP,)
    if queued:
        tail += (
            (
                f"etoro reports {len(queued)} queued open order(s) in ordersForOpen; "
                "they carry no client ref/status and are not shown as working orders"
            ),
        )
    return notes + tail


async def read_ibkr_broker(
    client: IbkrClient,
    account: str,
    scopes: tuple[str, ...],
    owned_conids: frozenset[str],
    expected: tuple[ExpectedLot, ...] = (),
    wait: WaitFn | None = None,
) -> BrokerSide:
    """Read the IBKR account's summary, positions and working orders (read-only).

    The summary numbers are DISPLAY-ONLY (the whole account, shared by every
    strategy). Parser warnings — a skipped position, a missing summary field, a
    row with no ``order_ref`` — are carried, never raised: one unreadable row
    must not blank the report. ``ours_orders`` is the working orders minted by
    ANY of *scopes* (``identity.ref_is_ours``, the cycle's own predicate).

    The positions come from :func:`read_stable_positions`: the gateway serves
    them from a snapshot it regenerates on its own cadence, so the cache is
    discarded FIRST and the book is trusted only once two consecutive reads
    agree. *expected* is our own open book, which that read cross-checks against.

    ``pf`` is a REPORT: an unstable read is rendered (``snapshot_unstable`` plus
    a warning naming the unverified lots), never raised — one flaky snapshot must
    not blank the report, and a divergence list drawn from it would be fiction.
    *wait* is the retry pause seam, so a test drives a sequence without sleeping.
    """
    summary_res, orders_res = await asyncio.gather(
        client.portfolio_summary(account), client.open_orders()
    )
    summary, summary_warnings = parse_summary(summary_res, account)
    working = _working_orders(orders_res)
    read = await read_stable_positions(
        _positions_reader(client, account),
        invalidate=_cache_dropper(client, account),
        expected=expected,
        wait=wait,
    )
    positions, position_warnings, unstable = _snapshot_side(read)
    return BrokerSide(
        adapter="ibkr",
        source=client.base_url,
        account=account,
        net_liquidation=summary.net_liquidation,
        cash=summary.total_cash,
        positions=tuple(_ibkr_lot(pos, owned_conids) for pos in positions),
        working_orders=working,
        ours_orders=_ours_orders(working, scopes),
        warnings=summary_warnings + position_warnings,
        snapshot_unstable=unstable,
    )


def _ours_orders(
    working: tuple[WorkingOrder, ...], scopes: tuple[str, ...]
) -> tuple[WorkingOrder, ...]:
    """The working orders whose ref carries ANY of *scopes* (``ref_is_ours``)."""
    return tuple(
        order
        for order in working
        if any(ref_is_ours(s, order.order_ref) for s in scopes)
    )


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


def _snapshot_side(
    read: Result[StableSnapshot, UnstableSnapshot],
) -> tuple[tuple[IbkrPosition, ...], tuple[str, ...], str | None]:
    """A stable read split for the report: its positions, notes, and refusal text.

    A refusal is a REPORTABLE state here: no positions means no divergence is
    computable, so the report carries the refusal message (which names the lots
    it could not verify) instead of a divergence list it cannot support.
    """
    if isinstance(read, Err):
        refusal = cast("UnstableSnapshot", read.error)
        return (), (refusal.message,), refusal.message
    snapshot = read.value
    return snapshot.positions, snapshot.warnings, None


def expected_lots(stores: tuple[StoreSide, ...]) -> tuple[ExpectedLot, ...]:
    """The OPEN lots our store claims, in our own symbol spelling.

    This is the cross-check's evidence for what the account MUST hold: an empty
    snapshot contradicts it, and a symbol it omits is reported as unverified.
    """
    return tuple(
        ExpectedLot(scope=store.scope, symbol=lot.symbol)
        for store in stores
        for lot in store.lots
    )


def _working_orders(entries: list[dict[str, object]]) -> tuple[WorkingOrder, ...]:
    """Parse the open-orders rows, dropping the ones with no ``order_ref``.

    A foreign order (another client, or the UI) carries no ``order_ref`` at all —
    measured against the captured endpoint — so it can never be mistaken for ours.
    """
    return tuple(
        order for entry in entries if (order := parse_working_order(entry)) is not None
    )


def _ibkr_lot(pos: IbkrPosition, owned_conids: frozenset[str]) -> BrokerLot:
    """One IBKR position as a ``BrokerLot``; the summary net is never the lot."""
    return BrokerLot(
        symbol=pos.symbol,
        id=str(pos.conid),
        qty=abs(pos.qty),
        side=_LONG if pos.qty > 0 else _SHORT,
        avg_cost=pos.avg_cost,
        last_price=pos.mkt_price,
        market_value=pos.qty * pos.mkt_price,
        owned=str(pos.conid) in owned_conids,
    )


@dataclass(frozen=True)
class _LotView:
    """One symbol's OPEN exposure collapsed from its lots (display-only)."""

    qty: float
    entry: float
    side: str
    stop_loss: float | None
    take_profit: float | None
    order_ref: str


@dataclass(frozen=True)
class _Flows:
    """One symbol's stored fills: net size, the two legs' averages and cash.

    ``cash`` is the summed ``cash_delta`` — every commission already deducted — so
    the entry commission of a lot that is still OPEN must be added back out of
    ``realized`` by the proportional share of the entry leg (``buy_comm`` for a
    long, ``sell_comm`` for a short).
    """

    net: float
    buy_qty: float
    buy_notional: float
    buy_comm: float
    sell_qty: float
    sell_notional: float
    sell_comm: float
    cash: float


_EMPTY_FLOWS = _Flows(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class PositionRow:
    """One symbol's whole lifecycle in a scope: its lot and its P&L.

    The merged view over the fill fold: the open position
    (``qty``/``entry``/``stop_loss``/``take_profit``) and the P&L the stored
    fills imply. ``status`` is derived from the book and fills alone (``open``
    with a live lot, ``closed`` when the fills net to zero) — there is no
    durable order-intent state to render. A closed symbol whose fills exist is
    still a row, so realized P&L is never dropped.

    ``unrealized`` is BROKER-MARKED: it is ``None`` when no mark for that symbol
    was read, never a guess re-derived from our own fills. ``realized`` is the
    stored cash flow plus the cost basis still open, so it covers everything
    already round-tripped; it is NEVER broker-sourced (no adapter's ``pf`` read
    supplies a realized figure — eToro exposes none and warns about the gap).
    ``stop_loss``/``take_profit`` favour the broker lot's reported levels over
    our lot's when the broker reports them (broker-authoritative protection).
    """

    scope: str
    symbol: str
    side: str
    status: str
    qty: float
    entry: float | None
    last: float | None
    unrealized: float | None
    realized: float
    stop_loss: float | None
    take_profit: float | None


@dataclass(frozen=True)
class ScopeStats:
    """A scope's headline numbers: cash, cost basis and realized/unrealized P&L.

    ``realized_pnl`` is the stored cash flows plus the cost basis of what is still
    open, so it is the P&L of everything already round-tripped — store-sourced,
    never a broker-reported number. ``unrealized_pnl``
    is ``None`` unless EVERY open position carries a broker mark (never a partial
    sum); ``total_pnl`` and ``total_return`` follow it, and a scope with nothing
    open totals its realized P&L without any broker read.
    """

    scope: str
    initial_capital: float
    cash: float
    open_cost: float
    realized_pnl: float
    unrealized_pnl: float | None
    total_pnl: float | None
    total_return: float | None
    commission: float
    open_lots: int
    trades: int
    wins: int
    losses: int


def position_rows(
    store: StoreSide, broker: BrokerSide | None = None
) -> tuple[PositionRow, ...]:
    """Every symbol *store* traded, merged into one row (broker marks optional).

    The symbol set is the UNION of the open lots and the stored fills — the fill
    fold is the only durable record, so a symbol with no fill has no row. There
    is no order-intent table to read. *broker* is read for last prices only.
    """
    views, symbols = _open_views(store, broker)
    flows = _flows(store.trades)
    marks = _marks(broker)
    return tuple(
        _position_row(
            store.scope,
            symbol,
            views.get(symbol),
            flows.get(symbol, _EMPTY_FLOWS),
            marks.get(symbol),
        )
        for symbol in symbols
    )


def scope_stats(store: StoreSide, broker: BrokerSide | None = None) -> ScopeStats:
    """The scope's headline numbers, from its own rows plus the broker's marks.

    Every figure is summed from :func:`position_rows`, so the stats table and the
    positions table can never disagree about what is open or what was made.
    """
    rows = position_rows(store, broker)
    realized = sum(row.realized for row in rows)
    unrealized = _aggregate_unrealized(rows)
    total = None if unrealized is None else realized + unrealized
    closed = tuple(row for row in rows if row.qty == 0.0)
    return ScopeStats(
        scope=store.scope,
        initial_capital=store.initial_capital,
        cash=store.cash,
        open_cost=sum(row.qty * (row.entry or 0.0) for row in rows),
        realized_pnl=realized,
        unrealized_pnl=unrealized,
        total_pnl=total,
        total_return=(
            total / store.initial_capital
            if total is not None and store.initial_capital
            else None
        ),
        commission=sum(abs(trade.commission) for trade in store.trades),
        open_lots=len(store.lots),
        trades=len(store.trades),
        wins=sum(1 for row in closed if row.realized > 0.0),
        losses=sum(1 for row in closed if row.realized < 0.0),
    )


def scope_holds_positions(store: StoreSide) -> bool:
    """True when the scope's own fill fold still holds an OPEN lot.

    The ``live pf`` default is to show only scopes that hold exposure: a scope
    whose fills all net to zero has nothing to reconcile against the broker, and
    a book with a long history accumulates one such scope per retired config
    revision. This filter is a read of our own fold — never the broker's book,
    and never a gate on reading the broker: the account is read either way.
    """
    return bool(store.lots)


def _visible_rows(
    store: StoreSide, broker: BrokerSide | None, show_closed: bool
) -> tuple[PositionRow, ...]:
    """The store's merged rows, with the round-tripped ones dropped by default."""
    rows = position_rows(store, broker)
    if show_closed:
        return rows
    return tuple(row for row in rows if row.qty != 0.0)


def _open_views(
    store: StoreSide, broker: BrokerSide | None
) -> tuple[dict[str, _LotView], list[str]]:
    """Open exposure per symbol, plus the deterministic list of symbols to show.

    Our book rows become views (collapsed per symbol); every stored fill names a
    symbol too. A symbol our book already covers is never re-added from the
    broker (the two adapters key lots differently).
    """
    account = {lot.id: lot for lot in broker.positions} if broker is not None else {}
    views = {
        symbol: _lot_view(lots, account)
        for symbol, lots in _lots_by_symbol(store.lots).items()
    }
    symbols = sorted(set(views) | {trade.symbol or "-" for trade in store.trades})
    return views, symbols


def _owned_lots(store: StoreSide) -> tuple[StoreLot, ...]:
    """The lots we own: the fill fold's open lots (``store.lots``)."""
    return store.lots


def _lots_by_symbol(lots: tuple[StoreLot, ...]) -> dict[str, tuple[StoreLot, ...]]:
    """Group our open book rows by symbol (one symbol may hold several lots)."""
    grouped: dict[str, list[StoreLot]] = {}
    for lot in lots:
        grouped.setdefault(lot.symbol, []).append(lot)
    return {symbol: tuple(rows) for symbol, rows in grouped.items()}


def _lot_view(lots: tuple[StoreLot, ...], account: Mapping[str, BrokerLot]) -> _LotView:
    """One symbol's lots collapsed: summed size, weighted entry, first stops set.

    Protective levels prefer the matching broker lot's reported value over our
    own (keyed by lot id, never by symbol); IBKR/sim report none, so their rows
    are unchanged.
    """
    qty = sum(lot.qty for lot in lots)
    cost = sum(lot.qty * lot.entry_price for lot in lots)
    levels = tuple(_lot_levels(lot, account) for lot in lots)
    return _LotView(
        qty=qty,
        entry=cost / qty if qty else lots[0].entry_price,
        side=lots[0].side,
        stop_loss=_first(stop for stop, _ in levels),
        take_profit=_first(take for _, take in levels),
        order_ref=_first(lot.order_ref or None for lot in lots) or "",
    )


def _lot_levels(
    lot: StoreLot, account: Mapping[str, BrokerLot]
) -> tuple[float | None, float | None]:
    """One store lot's ``(stop_loss, take_profit)``, broker lot's level winning."""
    acct = account.get(lot.id)
    if acct is None:
        return lot.stop_loss, lot.take_profit
    return (
        lot.stop_loss if acct.stop_loss is None else acct.stop_loss,
        lot.take_profit if acct.take_profit is None else acct.take_profit,
    )


def _first[T](values: Iterable[T | None]) -> T | None:
    """The first value that is not ``None`` (stops, refs — never a guess)."""
    return next((value for value in values if value is not None), None)


def _flows(trades: tuple[ExecutionRecord, ...]) -> dict[str, _Flows]:
    """Aggregate one scope's stored fills by symbol, buys and sells kept apart."""
    flows: dict[str, _Flows] = {}
    for trade in trades:
        symbol = trade.symbol or "-"
        prev = flows.get(symbol, _EMPTY_FLOWS)
        buy = trade.side.upper().startswith("B")
        flows[symbol] = _Flows(
            net=prev.net + (trade.qty if buy else -trade.qty),
            buy_qty=prev.buy_qty + (trade.qty if buy else 0.0),
            buy_notional=prev.buy_notional + (trade.qty * trade.price if buy else 0.0),
            buy_comm=prev.buy_comm + (abs(trade.commission) if buy else 0.0),
            sell_qty=prev.sell_qty + (0.0 if buy else trade.qty),
            sell_notional=prev.sell_notional
            + (0.0 if buy else trade.qty * trade.price),
            sell_comm=prev.sell_comm + (0.0 if buy else abs(trade.commission)),
            cash=prev.cash + trade.cash_delta,
        )
    return flows


def _marks(broker: BrokerSide | None) -> dict[str, float]:
    """The broker's last price per symbol (empty without a broker read)."""
    if broker is None:
        return {}
    return {lot.symbol: lot.last_price for lot in broker.positions if lot.last_price}


def _position_row(
    scope: str,
    symbol: str,
    view: _LotView | None,
    flow: _Flows,
    mark: float | None,
) -> PositionRow:
    """One merged row: the lot view when open, else the fill trail."""
    qty = view.qty if view is not None else abs(flow.net)
    side = _side(view, flow)
    entry = view.entry if view is not None else _avg_entry(flow)
    return PositionRow(
        scope=scope,
        symbol=symbol,
        side=side,
        status="open" if view is not None else _status(flow),
        qty=qty,
        entry=entry,
        last=mark if mark is not None else (None if qty else _avg_exit(flow)),
        unrealized=_unrealized(view, mark),
        realized=_realized(flow, side, qty, entry),
        stop_loss=view.stop_loss if view is not None else None,
        take_profit=view.take_profit if view is not None else None,
    )


def _realized(flow: _Flows, side: str, qty: float, entry: float | None) -> float:
    """The P&L the fills already round-tripped, closed size only.

    ``flow.cash`` holds every cash delta (commissions included), so the cost basis
    of what is still OPEN and that entry commission's proportional share are added
    back: the open lot's entry is not a result yet. The basis is SIGNED by the
    side — a long's basis is cash already spent, a short's is cash already taken —
    so an open short does not read as profit.
    """
    if qty == 0.0 or entry is None:
        return flow.cash
    long_side = side == _LONG
    entry_qty = flow.buy_qty if long_side else flow.sell_qty
    entry_comm = flow.buy_comm if long_side else flow.sell_comm
    share = qty / entry_qty if entry_qty else 0.0
    direction = 1.0 if long_side else -1.0
    return flow.cash + direction * qty * entry + entry_comm * share


def _side(view: _LotView | None, flow: _Flows) -> str:
    """``long``/``short``: the open lot's own side, else the fills'.

    With no lot and no fill there is no exposure to read a side off, so the side
    is BLANK: an unprovable side is never defaulted.
    """
    if view is not None:
        return view.side
    if flow.net != 0.0:
        return _LONG if flow.net > 0 else _SHORT
    if flow.buy_qty or flow.sell_qty:
        return _LONG if flow.buy_qty else _SHORT
    return ""


def _status(flow: _Flows) -> str:
    """A row with no lot: ``open``/``closed`` on the fills alone.

    A ``closed`` row means our fills net to zero and the book holds no lot; a
    non-zero ``qty`` with no lot is an open position our book lost — the fill
    trail is the only durable record.
    """
    return "closed" if flow.net == 0.0 else "open"


def _avg_entry(flow: _Flows) -> float | None:
    """The entry leg's average fill price (the buys, else the sells' average)."""
    qty = flow.buy_qty or flow.sell_qty
    notional = flow.buy_notional or flow.sell_notional
    return notional / qty if qty else None


def _avg_exit(flow: _Flows) -> float | None:
    """The closing leg's average fill price (``None`` when nothing was closed)."""
    if flow.buy_qty and flow.sell_qty:
        return flow.sell_notional / flow.sell_qty
    return None


def _unrealized(view: _LotView | None, mark: float | None) -> float | None:
    """Mark-to-market of the open lot, or ``None`` without a broker mark."""
    if view is None or mark is None:
        return None
    direction = 1.0 if view.side == _LONG else -1.0
    return (mark - view.entry) * view.qty * direction


def _aggregate_unrealized(rows: tuple[PositionRow, ...]) -> float | None:
    """Sum the open rows' marks; ``None`` when ANY open row lacks one (no partial)."""
    open_rows = tuple(row for row in rows if row.qty != 0.0)
    if not open_rows:
        return 0.0
    if any(row.unrealized is None for row in open_rows):
        return None
    return sum(cast("float", row.unrealized) for row in open_rows)


def render_pf(report: PfReport, fmt: str, style: Styler = PLAIN) -> str:
    """Deterministic text tables (default) or a JSON document for one pf read.

    *style* carries ANSI roles for the TEXT view only; JSON is parsed by machines,
    so it is never styled and *style* is ignored for it.
    """
    if fmt == "json":
        return _render_json(report)
    return _render_text(report, style)


#: The colour of each merged-position state — deliberately sparing: an ordinary
#: open lot is strong, a closed row is quiet, a broker lot no scope claims is a
#: caution. There is no durable order state to colour: statuses derive from the
#: fill fold alone (``open``/``closed``), plus the broker's ``foreign`` rows
#: (``state=foreign`` is the single signal for a lot no scope claims).
_STATE_ROLES: Mapping[str, Role] = {
    "open": "strong",
    "closed": "dim",
    "foreign": "warn",
}

#: Only OUR row is coloured: a foreign row's owner reads plain ``none`` (its
#: ``state=foreign`` carries the signal), never a warning.
_OWNER_ROLES: Mapping[str, Role] = {"ours": "good"}


_ORDER_COLS = (
    Col("symbol", role="strong"),
    Col("side"),
    Col("order_id"),
    Col("filled", ">"),
    Col("status"),
    Col("ref"),
    Col("owner", roles=_OWNER_ROLES),
)
_SCOPE_COLS = (
    Col("scope"),
    Col("rev", ">"),
    Col("id"),
    Col("name"),
    Col("created"),
    Col("last_cycle"),
)
_STATS_COLS = (
    Col("scope"),
    Col("initial", ">"),
    Col("cash", ">"),
    Col("open_cost", ">"),
    Col("realized", ">", sign=True),
    Col("unreal", ">", sign=True),
    Col("total", ">", sign=True),
    Col("ret%", ">", sign=True),
    Col("comm", ">"),
    Col("lots", ">"),
    Col("trd", ">"),
    Col("win", ">"),
    Col("loss", ">"),
)
_POSITION_COLS = (
    Col("scope"),
    Col("symbol", role="strong"),
    Col("side"),
    Col("state", roles=_STATE_ROLES),
    Col("qty", ">"),
    Col("entry", ">"),
    Col("last", ">"),
    Col("upnl", ">", sign=True),
    Col("rpnl", ">", sign=True),
    Col("sl", ">"),
    Col("tp", ">"),
    Col("acct_id"),
    Col("acct_qty", ">"),
    Col("acct_avg", ">"),
    Col("mktvalue", ">"),
    Col("owner", roles=_OWNER_ROLES),
)


def _render_json(report: PfReport) -> str:
    """JSON at the edge — reuse the shared encoder for Timestamps/Enums.

    The per-store ``lots``/``orders``/``trades`` arrays stay RAW (a machine
    consumer wants the rows, not the merge), while ``stats`` and ``positions``
    carry the same derived numbers the text view renders.
    """
    doc = {
        "as_of": report.as_of,
        "broker": asdict(report.broker) if report.broker is not None else None,
        "stores": [_store_dict(store) for store in report.stores],
        "stats": [asdict(scope_stats(store, report.broker)) for store in report.stores],
        "positions": [
            asdict(row)
            for store in report.stores
            for row in _visible_rows(store, report.broker, report.show_closed)
        ],
        "divergence": list(_divergence(report)),
    }
    return json.dumps(doc, default=_json_default, indent=2)


def _store_dict(store: StoreSide) -> dict[str, object]:
    """The store side as a plain mapping (audit rows + orders/trades flattened)."""
    return {
        "scope": store.scope,
        "db_path": store.db_path,
        "strategies": [asdict(row) for row in store.strategy_rows],
        "cash": store.cash,
        "initial_capital": store.initial_capital,
        "lots": [asdict(lot) for lot in store.lots],
        "trades": [asdict(trade) for trade in store.trades],
    }


def _render_text(report: PfReport, style: Styler = PLAIN) -> str:
    """Every side as one aggregated table (``src.bt.table``), no scalar run-on lines.

    All scopes fold into a SINGLE scopes / stats / positions table (each row
    carries its ``scope``), so a report over every scope stays the same height as
    one over a single config. ``positions`` is the ONE table the operator reads -
    each row is a symbol's lot, the newest order for it, the P&L its fills imply
    and, when the broker was read, the matching ACCOUNT lot (``acct_*``/``owner``)
    so the two books sit side by side without a second table. A broker lot no
    scope claims is appended as its own ``foreign`` row (its ``state=foreign`` is
    the signal; ``owner`` stays plain ``none``) rather than hidden.

    *style* is applied sparingly and only through named roles (a title, a caution,
    a sign) - see ``src.shared.style``; the default writes no escape byte.
    """
    blocks: list[list[str]] = [[style.role(f"as_of: {report.as_of}", "note")]]
    if report.stores:
        blocks.append(_table("scopes", _SCOPE_COLS, _scope_rows(report.stores), style))
        blocks.append(
            _table(
                "stats",
                _STATS_COLS,
                _stats_rows(report.stores, report.broker),
                style,
            )
        )
    blocks.append(
        _table(
            "positions",
            _POSITION_COLS,
            _position_text_rows(report.stores, report.broker, report.show_closed),
            style,
        )
    )
    if report.broker is not None:
        blocks.append(_broker_lines(report.broker, style))
    blocks.append(_divergence_block(report, _divergence(report), style))
    return "\n\n".join("\n".join(block) for block in blocks)


def _divergence_block(
    report: PfReport, divergence: tuple[str, ...], style: Styler
) -> list[str]:
    """The divergence block — or the reason there is no verdict to print.

    An unstable position snapshot yields NO verdict (``_divergence`` is empty),
    and "none" would then claim agreement the read never established, so the
    block says it is unverified and points at the warning that names the lots.
    """
    broker = report.broker
    if broker is None:
        return [style.role("divergence: - (broker not read)", "note")]
    if broker.snapshot_unstable is not None:
        return [
            style.role(
                "divergence: unverified — the position snapshot was unstable "
                "(see the broker warning for the lots it could not confirm)",
                "warn",
            )
        ]
    lines = [style.role(f"divergence: {item}", "warn") for item in divergence]
    return lines or [style.role("divergence: none", "note")]


def _table(
    title: str,
    columns: tuple[Col, ...],
    rows: tuple[tuple[str, ...], ...],
    style: Styler,
) -> list[str]:
    """A titled table block, or ``"<title>: none"`` when there is nothing to show."""
    if not rows:
        return [style.role(f"{title}:", "title") + style.role(" none", "note")]
    return [
        style.role(f"{title}:", "title"),
        *render(Table(columns=columns, rows=rows), styler=style),
    ]


def _broker_lines(broker: BrokerSide, style: Styler = PLAIN) -> list[str]:
    """The broker block: one scalar line, then its working orders and warnings.

    The account's positions are NOT repeated here - they are folded into the
    ``positions`` table, where each store row carries its matching ``acct_*``
    cells and any lot no scope claims appears as its own ``foreign`` row.
    """
    scalars = [f"adapter={broker.adapter}", f"source={broker.source or '-'}"]
    if broker.account:
        scalars.append(f"account={broker.account}")
    if broker.net_liquidation is not None:
        scalars.append(f"net_liq={broker.net_liquidation:.2f}")
    if broker.cash is not None:
        scalars.append(f"cash={broker.cash:.2f}")
    lines = [style.role("broker:", "title") + "  " + "  ".join(scalars)]
    lines.extend(
        _table(
            "working orders",
            _ORDER_COLS,
            tuple(
                (
                    order.symbol,
                    order.side,
                    order.order_id,
                    f"{order.filled_qty:g}",
                    order.status,
                    order.order_ref,
                    "ours" if order in broker.ours_orders else "foreign",
                )
                for order in broker.working_orders
            ),
            style,
        )
    )
    lines.extend(style.role(f"warning: {w}", "warn") for w in broker.warnings)
    return lines


def _scope_rows(stores: tuple[StoreSide, ...]) -> tuple[tuple[str, ...], ...]:
    """One row per scope: identity and audit only (cash and P&L live in ``stats``).

    The counts that used to sit here (lots/orders/trades/sim) are gone: every one
    of them is now visible as rows in ``positions``, so repeating them as scalars
    was the redundancy this report was rebuilt to drop.
    """
    return tuple(_scope_row(store) for store in stores)


def _scope_row(store: StoreSide) -> tuple[str, ...]:
    """One scope's identity — the latest revision read once, then its cells."""
    latest = _latest(store)
    return (
        store.scope,
        str(len(store.strategy_rows)),
        latest.strategy_id[:12] if latest else "-",
        latest.name if latest else "-",
        _ts(latest.created_at if latest else None),
        _ts(latest.last_cycle_at if latest else None),
    )


def _stats_rows(
    stores: tuple[StoreSide, ...], broker: BrokerSide | None
) -> tuple[tuple[str, ...], ...]:
    """One P&L row per scope, derived from the store plus the broker's marks."""
    return tuple(_stats_row(scope_stats(store, broker)) for store in stores)


def _stats_row(stats: ScopeStats) -> tuple[str, ...]:
    """One scope's headline cells; a number we cannot honestly state renders ``-``."""
    return (
        stats.scope,
        f"{stats.initial_capital:.2f}",
        f"{stats.cash:.2f}",
        f"{stats.open_cost:.2f}",
        f"{stats.realized_pnl:.2f}",
        _money(stats.unrealized_pnl),
        _money(stats.total_pnl),
        "-" if stats.total_return is None else f"{stats.total_return * 100:.2f}",
        f"{stats.commission:.2f}",
        str(stats.open_lots),
        str(stats.trades),
        str(stats.wins),
        str(stats.losses),
    )


def _position_text_rows(
    stores: tuple[StoreSide, ...],
    broker: BrokerSide | None,
    show_closed: bool = False,
) -> tuple[tuple[str, ...], ...]:
    """Every scope's merged position rows, each with its matching account cells.

    Store rows carry the ACCOUNT side of the same symbol (``acct_id``/``acct_qty``/
    ``acct_avg``/``mktvalue``/``owner``) so the two books read as one table. A
    broker lot no scope's book holds is appended as a ``foreign`` row (scope
    ``-``) whose ``state=foreign`` is its single signal: ``owner`` is plain
    ``none`` and it adds no divergence line. Folding the tables never hides
    exposure another scope or a human opened on the shared account.
    """
    account: dict[str, list[BrokerLot]] = {}
    for lot in broker.positions if broker is not None else ():
        account.setdefault(lot.symbol, []).append(lot)
    owned_ids = {lot.id for store in stores for lot in _owned_lots(store)}
    rows: list[tuple[str, ...]] = []
    matched: set[str] = set()
    for store in stores:
        for row in _visible_rows(store, broker, show_closed):
            lots = tuple(
                lot for lot in account.get(row.symbol, ()) if lot.id in owned_ids
            )
            matched.update(lot.id for lot in lots)
            rows.append(_position_cells(row, lots))
    for lots in account.values():
        for lot in lots:
            if lot.id not in matched:
                rows.append(_foreign_cells(lot))
    return tuple(rows)


def _position_cells(row: PositionRow, lots: tuple[BrokerLot, ...]) -> tuple[str, ...]:
    """A store row plus the ACCOUNT lot(s) our book pairs it with (``-`` if none)."""
    qty = sum(lot.qty for lot in lots)
    avg = sum(lot.qty * lot.avg_cost for lot in lots) / qty if qty else None
    return (
        row.scope,
        row.symbol,
        row.side,
        row.status,
        f"{row.qty:g}",
        _opt(row.entry),
        _opt(row.last),
        _money(row.unrealized),
        f"{row.realized:.2f}",
        _opt(row.stop_loss),
        _opt(row.take_profit),
        lots[0].id if lots else "-",
        f"{qty:g}" if lots else "-",
        _opt(avg),
        f"{sum(lot.market_value for lot in lots):.2f}" if lots else "-",
        "ours" if lots else "-",
    )


def _foreign_cells(lot: BrokerLot) -> tuple[str, ...]:
    """A broker lot no scope claims: ``state=foreign`` is the single signal.

    The lot is shown whole (its broker cells, including any reported protective
    levels, are the only data); ``owner`` names
    ``ours`` when the lot is in a scope's fill fold and the plain ``none`` marker
    otherwise — no warning style, and no divergence line.
    """
    return (
        "-",
        lot.symbol,
        lot.side,
        "foreign",
        f"{lot.qty:g}",
        _opt(lot.avg_cost),
        _opt(lot.last_price),
        "-",
        "-",
        _opt(lot.stop_loss),
        _opt(lot.take_profit),
        lot.id,
        f"{lot.qty:g}",
        _opt(lot.avg_cost),
        f"{lot.market_value:.2f}",
        "ours" if lot.owned else "none",
    )


def _money(value: float | None) -> str:
    """A cash cell at two decimals, or ``-`` when the number is unknown."""
    return "-" if value is None else f"{value:.2f}"


def _latest(store: StoreSide) -> StrategyAudit | None:
    """The scope's newest audit revision, or ``None`` when it has never written."""
    return store.strategy_rows[-1] if store.strategy_rows else None


def _ts(value: pd.Timestamp | None) -> str:
    """A UTC timestamp at second precision (``-`` for an unwritten column)."""
    return "-" if value is None else value.strftime("%Y-%m-%d %H:%M:%S")


def _opt(value: float | None) -> str:
    """A price cell at the table's precision, or ``-`` when the lot has none."""
    return "-" if value is None else f"{value:.4f}"


def _divergence(report: PfReport) -> tuple[str, ...]:
    """Where the broker and our store disagree: missing/mismatched lots, sim cash.

    The mismatches a human acts on: a store lot the broker does not show, a lot
    both books hold at different sizes, and — for ``sim``, whose broker cash IS
    this scope's cash — a cash figure that moved on one side only. A broker lot
    our fold does not own is foreign by definition (shown as a ``foreign`` row,
    never a divergence). Ownership is the scope's open lots (the fill fold's
    ``position_id`` space).

    Cash is only compared for ``sim``: an IBKR account's cash is shared by every
    strategy on it (and the store's own cash is the authority), so a difference
    there says nothing about this scope. Without a broker read — or with no
    store to compare against — the list is empty: nothing is claimed, so every
    broker lot is foreign, not divergent.
    """
    broker = report.broker
    if broker is None or not report.stores:
        return ()
    if broker.snapshot_unstable is not None:
        # No trusted snapshot: every "not at the broker" line would be an
        # artefact of the broken read, so there is nothing to report.
        return ()
    broker_qty = {lot.id: lot.qty for lot in broker.positions}
    # Keyed by id so a scope list that names the same lot twice reports it once;
    # the first sighting wins, which is the one carrying the symbol when any does.
    store_lots: dict[str, StoreLot] = {}
    for store in report.stores:
        for lot in _owned_lots(store):
            store_lots.setdefault(lot.id, lot)
    store_unmatched = tuple(
        f"store lot {lot.id} {lot.symbol or '-'} not at the broker"
        for lot in store_lots.values()
        if lot.id not in broker_qty
    )
    # A lot BOTH books hold but size differently: our fill fold says one number,
    # the (possibly hand-edited) broker book another. Keyed by id so it reports
    # once per lot; a tolerance keeps float noise out.
    qty_mismatch = tuple(
        f"qty mismatch {lot.id} {lot.symbol or '-'}: ours={lot.qty} "
        f"account={broker_qty[lot.id]}"
        for lot in store_lots.values()
        if lot.id in broker_qty and abs(lot.qty - broker_qty[lot.id]) > _CASH_TOLERANCE
    )
    cash = (
        _cash_divergence(broker, report.stores)
        if capabilities_of(broker.adapter).pf_cash_divergence
        else ()
    )
    return qty_mismatch + store_unmatched + cash


#: Cash differences below this are rounding, not a divergence worth a line.
_CASH_TOLERANCE = 0.01


def _cash_divergence(
    broker: BrokerSide, stores: tuple[StoreSide, ...]
) -> tuple[str, ...]:
    """Cash the sim broker's book and our store disagree on, per scope."""
    if broker.cash is None:
        return ()
    return tuple(
        f"cash: broker {broker.cash:.2f} vs store {store.cash:.2f} for "
        f"{store.scope} (edited fixture, or a cycle that did not settle)"
        for store in stores
        if abs(broker.cash - store.cash) > _CASH_TOLERANCE
    )


__all__ = [
    "BrokerLot",
    "BrokerSide",
    "PfReport",
    "PositionRow",
    "ScopeStats",
    "StoreLot",
    "StoreSide",
    "expected_lots",
    "position_rows",
    "read_etoro_broker",
    "read_ibkr_broker",
    "read_sim_broker",
    "read_store",
    "render_pf",
    "scope_stats",
]
