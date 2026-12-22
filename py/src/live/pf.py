"""Side-by-side portfolio view: what the BROKER holds vs what OUR store records.

``ibkr live pf`` answers one operator question: do the broker's book and our
durable sqlite store agree? The two sides are read independently and rendered
together, so a divergence — a store lot the broker does not show, a lot both
books hold at different sizes, or (for ``sim``) a cash figure that moved on one
side only — is visible rather than assumed. A broker lot no scope claims is not
a divergence: it is a ``foreign`` row (``state=foreign``, ``owner=none``).

The shapes here are DISPLAY-ONLY: the account summary numbers (net liquidation,
cash on the :class:`~src.live.book.AccountBook`) are for the reader — the store
side is the authority on per-scope cash, and the summary is the whole account's,
shared by every strategy. The report's own view of a scope is the MERGED
:class:`PositionRow` (one row per symbol spanning the open lot, the newest order
intent and the stored fills) plus the :class:`ScopeStats` headline numbers, so
the raw lots/orders/trades reads are never rendered as three parallel tables.
Building a report never writes anything: no ledger row, no mapping row, no
lease, no DDL and no order. The async account reads at the edge live in the
adapters and are supplied by the CLI; everything here is pure.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import cast

import pandas as pd

from src.bt.cmds._shared import _json_default
from src.bt.table import LABEL_MAX_WIDTH, Col, Table, render
from src.exec.refs import scope_tag
from src.live.book import (
    AccountBook,
    AccountLot,
    LotId,
    OpenLot,
    ScopeOwnership,
    foreign_lots,
    marks_by_symbol,
    open_lots,
    residuals,
)
from src.live.capabilities import capabilities_of
from src.live.identity import WorkingOrder, ref_is_tag
from src.live.ledger import ExecutionRecord, SqliteLedger, StrategyAudit
from src.live.protect import is_terminal_status, kind_of
from src.live.rounding import round2
from src.live.scope import AdapterName
from src.shared.style import PLAIN, Role, Styler

#: The side label a signed quantity reduces to; the broker side and the store
#: side both use it so a long/short lot compares directly.
_LONG = "long"
_SHORT = "short"


@dataclass(frozen=True)
class BrokerRead:
    """One account read and the scopes it answers for.

    ``account`` is the raw broker account read; ``ownership`` names the scopes
    this read answers for (filtered to the adapter's lot-id space);
    ``adapter_net`` is their signed booked net per lot id — the counterpart
    ``residuals`` compares the account's lots against.
    """

    account: AccountBook
    ownership: tuple[ScopeOwnership, ...]
    adapter_net: Mapping[LotId, float]


@dataclass(frozen=True)
class StoreSide:
    """Our durable store for one scope: audit rows, cash, lots and fills.

    ``db_path`` is the resolved sqlite file; ``strategy_rows`` is the scope's single
    audit row (the merged per-scope table) so the report can name the latest
    revision and its cycle. ``lots`` are the OPEN lots from the fill fold
    (``book.open_lots`` / ``OpenLot``) — there is no durable open-order store to
    read, so the fill fold and the broker reads are the whole picture; ``trades``
    is every stored fill (oldest first). Both the IBKR reconcile book and the sim
    path report the same way.
    """

    scope: str
    db_path: str
    strategy_rows: tuple[StrategyAudit, ...]
    cash: float
    initial_capital: float
    lots: tuple[OpenLot, ...]
    trades: tuple[ExecutionRecord, ...]


@dataclass(frozen=True)
class PfReport:
    """One read: the store scopes asked for, plus one read per account book.

    ``reads`` is empty when no adapter was resolved (store-only report): one
    read for a shared account answering for every adapter scope, or one read per
    scope for sim's per-scope JSON books. ``stores`` holds one entry per scope:
    the config's scope, or every scope the store knows about.
    """

    as_of: pd.Timestamp
    stores: tuple[StoreSide, ...]
    reads: tuple[BrokerRead, ...] = ()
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
    return StoreSide(
        scope=scope,
        db_path=ledger.db_path,
        strategy_rows=ledger.strategies_of(scope),
        cash=ledger.cash_of(scope, initial_capital),
        initial_capital=ledger.initial_capital_of(scope) or initial_capital,
        lots=open_lots(executions),
        trades=executions,
    )


#: eToro's portfolio GET lists OPEN positions only — no realized PnL field, no
#: closed-position history, and no attributable history endpoint (spec Q4).
#: The report's realized figure is our stored fill fold; this warning keeps a
#: reader from mistaking it for a broker-reported number.
_ETORO_REALIZED_GAP = (
    "etoro portfolio exposes no realized PnL or closed-position history; "
    "realized is our stored fill fold only (not broker-reported)"
)


def _etoro_report_warnings(queued: int) -> tuple[str, ...]:
    """The report-only notes: the realized gap and the unrenderable queued rows."""
    gap: tuple[str, ...] = (_ETORO_REALIZED_GAP,)
    if not queued:
        return gap
    return gap + (
        (
            f"etoro reports {queued} queued open order(s) in ordersForOpen; "
            "they carry no client ref/status and are not shown as working orders"
        ),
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
class _PositionRowSpec:
    """The row inputs for one symbol: identity, lot view, flows and mark."""

    scope: str
    symbol: str
    view: _LotView | None
    flow: _Flows
    mark: float | None


@dataclass(frozen=True)
class _OpenPosition:
    """The closed-size basis ``realized`` adds back (signed by the side)."""

    side: str
    qty: float
    entry: float | None


@dataclass(frozen=True)
class _TableBlock:
    """A titled table's contents, rendered with one style at the edge."""

    title: str
    columns: tuple[Col, ...]
    rows: tuple[tuple[str, ...], ...]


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
    store: StoreSide, account: AccountBook | None = None
) -> tuple[PositionRow, ...]:
    """Every symbol *store* traded, merged into one row (account marks optional).

    The symbol set is the UNION of the open lots and the stored fills — the fill
    fold is the only durable record, so a symbol with no fill has no row. There
    is no order-intent table to read. *account* is read for last prices only.
    """
    views, symbols = _open_views(store, account)
    flows = _flows(store.trades)
    marks = marks_by_symbol(store.lots, account)
    return tuple(
        _position_row(
            _PositionRowSpec(
                scope=store.scope,
                symbol=symbol,
                view=views.get(symbol),
                flow=flows.get(symbol, _EMPTY_FLOWS),
                mark=marks.get(symbol),
            )
        )
        for symbol in symbols
    )


def scope_stats(store: StoreSide, account: AccountBook | None = None) -> ScopeStats:
    """The scope's headline numbers, from its own rows plus the account's marks.

    Every figure is summed from :func:`position_rows`, so the stats table and the
    positions table can never disagree about what is open or what was made.
    """
    rows = position_rows(store, account)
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
    store: StoreSide, account: AccountBook | None, show_closed: bool
) -> tuple[PositionRow, ...]:
    """The store's merged rows, with the round-tripped ones dropped by default."""
    rows = position_rows(store, account)
    if show_closed:
        return rows
    return tuple(row for row in rows if row.qty != 0.0)


def _open_views(
    store: StoreSide, account: AccountBook | None
) -> tuple[dict[str, _LotView], list[str]]:
    """Open exposure per symbol, plus the deterministic list of symbols to show.

    Our book rows become views (collapsed per symbol); every stored fill names a
    symbol too. A symbol our book already covers is never re-added from the
    account (the two adapters key lots differently).
    """
    by_key = {lot.key: lot for lot in account.lots} if account is not None else {}
    views = {
        symbol: _lot_view(lots, by_key)
        for symbol, lots in _lots_by_symbol(store.lots).items()
    }
    symbols = sorted(set(views) | {trade.symbol or "-" for trade in store.trades})
    return views, symbols


def _lots_by_symbol(lots: tuple[OpenLot, ...]) -> dict[str, tuple[OpenLot, ...]]:
    """Group our open book rows by symbol (one symbol may hold several lots)."""
    grouped: dict[str, list[OpenLot]] = {}
    for lot in lots:
        grouped.setdefault(lot.symbol, []).append(lot)
    return {symbol: tuple(rows) for symbol, rows in grouped.items()}


def _lot_view(
    lots: tuple[OpenLot, ...], account: Mapping[LotId, AccountLot]
) -> _LotView:
    """One symbol's lots collapsed: summed size, weighted entry, first stops set.

    Protective levels prefer the matching account lot's reported value over our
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
    lot: OpenLot, account: Mapping[LotId, AccountLot]
) -> tuple[float | None, float | None]:
    """One store lot's ``(stop_loss, take_profit)``, account lot's level winning."""
    acct = account.get(lot.key)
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


def _position_row(spec: _PositionRowSpec) -> PositionRow:
    """One merged row: the lot view when open, else the fill trail."""
    view, flow = spec.view, spec.flow
    qty = view.qty if view is not None else abs(flow.net)
    side = _side(view, flow)
    entry = view.entry if view is not None else _avg_entry(flow)
    return PositionRow(
        scope=spec.scope,
        symbol=spec.symbol,
        side=side,
        status="open" if view is not None else _status(flow),
        qty=qty,
        entry=entry,
        last=spec.mark if spec.mark is not None else (None if qty else _avg_exit(flow)),
        unrealized=_unrealized(view, spec.mark),
        realized=_realized(flow, _OpenPosition(side=side, qty=qty, entry=entry)),
        stop_loss=view.stop_loss if view is not None else None,
        take_profit=view.take_profit if view is not None else None,
    )


def _realized(flow: _Flows, position: _OpenPosition) -> float:
    """The P&L the fills already round-tripped, closed size only.

    ``flow.cash`` holds every cash delta (commissions included), so the cost basis
    of what is still OPEN and that entry commission's proportional share are added
    back: the open lot's entry is not a result yet. The basis is SIGNED by the
    side — a long's basis is cash already spent, a short's is cash already taken —
    so an open short does not read as profit.
    """
    if position.qty == 0.0 or position.entry is None:
        return flow.cash
    long_side = position.side == _LONG
    entry_qty = flow.buy_qty if long_side else flow.sell_qty
    entry_comm = flow.buy_comm if long_side else flow.sell_comm
    share = position.qty / entry_qty if entry_qty else 0.0
    direction = 1.0 if long_side else -1.0
    return flow.cash + direction * position.qty * position.entry + entry_comm * share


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
    Col("symbol", role="strong", max_width=LABEL_MAX_WIDTH),
    Col("side"),
    Col("order_id"),
    Col("filled", ">"),
    Col("status"),
    Col("ref", max_width=LABEL_MAX_WIDTH),
    Col("owner", roles=_OWNER_ROLES),
)
_SCOPE_COLS = (
    Col("scope", max_width=LABEL_MAX_WIDTH),
    Col("rev", ">"),
    Col("id"),
    Col("name", max_width=LABEL_MAX_WIDTH),
    Col("created"),
    Col("last_cycle"),
)
_STATS_COLS = (
    Col("scope", max_width=LABEL_MAX_WIDTH),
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
    Col("scope", max_width=LABEL_MAX_WIDTH),
    Col("symbol", role="strong", max_width=LABEL_MAX_WIDTH),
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


def _accounts_by_scope(reads: tuple[BrokerRead, ...]) -> dict[str, AccountBook]:
    """Map every scope a read answers for to its account book."""
    return {own.scope: read.account for read in reads for own in read.ownership}


def _claimed_ids(read: BrokerRead) -> frozenset[LotId]:
    """Every lot id any scope this read answers for owns."""
    return frozenset(lot for own in read.ownership for lot in own.lot_ids)


def _owned_working_orders(read: BrokerRead) -> tuple[WorkingOrder, ...]:
    """Working orders whose ref carries any scope this read answers for."""
    return tuple(
        order
        for order in read.account.working_orders
        if any(
            ref_is_tag(order.order_ref, scope_tag(own.scope)) for own in read.ownership
        )
    )


def _bracket_legs(read: BrokerRead) -> frozenset[WorkingOrder]:
    """The open lots' own bracket legs — the rows the working-orders table hides.

    A leg is OURS (its ref carries a scope this read answers for), non-terminal,
    protective by wire ``orderType`` (STP/LMT) and on a conid an OPEN lot is
    held on (the account's lot OR one our scopes own). A lot's bracket is at
    most ONE STP and ONE LMT on its conid: a second leg of the same kind is an
    ambiguous orphan/duplicate, so NONE of that conid's legs are suppressed and
    all stay visible. A leg on a conid with no open lot (an orphan) and any
    foreign leg are never suppressed.
    """
    open_ids = {lot.key for lot in read.account.lots} | _claimed_ids(read)
    legs_by_conid: dict[str, list[WorkingOrder]] = {}
    for order in _owned_working_orders(read):
        if is_terminal_status(order.status) or not kind_of(order):
            continue
        if str(order.conid) not in open_ids:
            continue
        legs_by_conid.setdefault(str(order.conid), []).append(order)
    suppressed: set[WorkingOrder] = set()
    for legs in legs_by_conid.values():
        kinds = Counter(kind_of(order) for order in legs)
        if all(count == 1 for count in kinds.values()):
            suppressed.update(legs)
    return frozenset(suppressed)


def _display_working_orders(read: BrokerRead) -> tuple[WorkingOrder, ...]:
    """The non-terminal working orders minus the open lots' own bracket legs."""
    hidden = _bracket_legs(read)
    return tuple(
        order
        for order in read.account.working_orders
        if not is_terminal_status(order.status) and order not in hidden
    )


def _broker_warnings(read: BrokerRead) -> tuple[str, ...]:
    """The account warnings plus the report-only eToro notes when applicable."""
    warnings = read.account.warnings
    if read.account.adapter == "etoro":
        return warnings + _etoro_report_warnings(len(read.account.pending_orders))
    return warnings


def _display_last_price(lot: AccountLot, adapter: AdapterName) -> float:
    """The lot's display mark: its mark, else its entry price where honest."""
    if lot.last_price is not None:
        return lot.last_price
    return lot.avg_cost if adapter in ("etoro", "sim") else 0.0


def _broker_dict(read: BrokerRead) -> dict[str, object]:
    """One read as the report's display-only broker mapping."""
    account = read.account
    claimed = _claimed_ids(read)
    return {
        "adapter": account.adapter,
        "source": account.source,
        "account": account.account,
        "net_liquidation": account.net_liquidation,
        "cash": account.cash,
        "positions": [
            {
                "symbol": lot.symbol,
                "id": lot.key,
                "qty": lot.qty,
                "side": lot.side,
                "avg_cost": lot.avg_cost,
                "last_price": _display_last_price(lot, account.adapter),
                "market_value": lot.market_value,
                "owned": lot.key in claimed,
                "instrument_id": lot.instrument_id,
                "stop_loss": lot.stop_loss,
                "take_profit": lot.take_profit,
            }
            for lot in account.lots
        ],
        "working_orders": [asdict(order) for order in account.working_orders],
        "ours_orders": [asdict(order) for order in _owned_working_orders(read)],
        "warnings": list(_broker_warnings(read)),
        "snapshot_unstable": account.snapshot_unstable,
    }


def _broker_json(reads: tuple[BrokerRead, ...]) -> object:
    """One read as a mapping, several reads as a list, none as ``None``."""
    views = [_broker_dict(read) for read in reads]
    if not views:
        return None
    return views[0] if len(views) == 1 else views


def _render_json(report: PfReport) -> str:
    """JSON at the edge — reuse the shared encoder for Timestamps/Enums.

    The per-store ``lots``/``orders``/``trades`` arrays stay RAW (a machine
    consumer wants the rows, not the merge), while ``stats`` and ``positions``
    carry the same derived numbers the text view renders.
    """
    accounts = _accounts_by_scope(report.reads)
    doc = {
        "as_of": report.as_of,
        "broker": _broker_json(report.reads),
        "stores": [_store_dict(store) for store in report.stores],
        "stats": [
            asdict(scope_stats(store, accounts.get(store.scope)))
            for store in report.stores
        ],
        "positions": [
            asdict(row)
            for store in report.stores
            for row in _visible_rows(
                store, accounts.get(store.scope), report.show_closed
            )
        ],
        "divergence": list(_divergence(report)),
    }
    return json.dumps(doc, default=_json_default, indent=2)


def _store_lot_dict(lot: OpenLot) -> dict[str, object]:
    """One open lot in the store's JSON shape (``id`` keeps the report contract)."""
    return {
        "id": lot.key,
        "symbol": lot.symbol,
        "side": lot.side,
        "qty": lot.qty,
        "entry_price": lot.entry_price,
        "stop_loss": lot.stop_loss,
        "take_profit": lot.take_profit,
        "tag": lot.tag,
        "order_ref": lot.order_ref,
    }


def _store_dict(store: StoreSide) -> dict[str, object]:
    """The store side as a plain mapping (audit rows + orders/trades flattened)."""
    return {
        "scope": store.scope,
        "db_path": store.db_path,
        "strategies": [asdict(row) for row in store.strategy_rows],
        "cash": store.cash,
        "initial_capital": store.initial_capital,
        "lots": [_store_lot_dict(lot) for lot in store.lots],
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
    accounts = _accounts_by_scope(report.reads)
    blocks: list[list[str]] = [[style.role(f"as_of: {report.as_of}", "note")]]
    if report.stores:
        blocks.append(
            _table(
                _TableBlock("scopes", _SCOPE_COLS, _scope_rows(report.stores)),
                style,
            )
        )
        blocks.append(
            _table(
                _TableBlock(
                    "stats",
                    _STATS_COLS,
                    _stats_rows(report.stores, accounts),
                ),
                style,
            )
        )
    blocks.append(
        _table(
            _TableBlock(
                "positions",
                _POSITION_COLS,
                _position_text_rows(report.stores, report.reads, report.show_closed),
            ),
            style,
        )
    )
    for read in report.reads:
        blocks.append(_broker_lines(read, style))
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
    broker = report.reads
    if not broker:
        return [style.role("divergence: - (broker not read)", "note")]
    if any(read.account.snapshot_unstable is not None for read in broker):
        return [
            style.role(
                "divergence: unverified — the position snapshot was unstable "
                "(see the broker warning for the lots it could not confirm)",
                "warn",
            )
        ]
    lines = [style.role(f"divergence: {item}", "warn") for item in divergence]
    return lines or [style.role("divergence: none", "note")]


def _table(block: _TableBlock, style: Styler) -> list[str]:
    """A titled table block, or ``"<title>: none"`` when there is nothing to show."""
    if not block.rows:
        return [style.role(f"{block.title}:", "title") + style.role(" none", "note")]
    return [
        style.role(f"{block.title}:", "title"),
        *render(Table(columns=block.columns, rows=block.rows), styler=style),
    ]


def _broker_lines(read: BrokerRead, style: Styler = PLAIN) -> list[str]:
    """The broker block: one scalar line, then its working orders and warnings.

    The account's positions are NOT repeated here - they are folded into the
    ``positions`` table, where each store row carries its matching ``acct_*``
    cells and any lot no scope claims appears as its own ``foreign`` row.
    Terminal orders (``Filled``, ``Cancelled``, ``Inactive`` - ours or foreign)
    are dropped from the working-orders table (kept in the raw json): a filled
    or dead attempt is not state, and the cycle report already printed what
    happened. The open lots' own bracket legs are hidden too (the positions
    table's ``sl``/``tp`` cells carry their levels); a duplicate leg, an orphan
    leg whose lot is not open and any foreign live order still surface. Only
    these live rows remain; no rows renders ``working orders: none``.
    """
    account = read.account
    scalars = [f"adapter={account.adapter}", f"source={account.source or '-'}"]
    if account.account:
        scalars.append(f"account={account.account}")
    if account.net_liquidation is not None:
        scalars.append(f"net_liq={account.net_liquidation:.2f}")
    if account.cash is not None:
        scalars.append(f"cash={account.cash:.2f}")
    lines = [style.role("broker:", "title") + "  " + "  ".join(scalars)]
    ours = _owned_working_orders(read)
    lines.extend(
        _table(
            _TableBlock(
                "working orders",
                _ORDER_COLS,
                tuple(
                    (
                        order.symbol,
                        order.side,
                        order.order_id,
                        f"{round2(order.filled_qty):g}",
                        order.status,
                        order.order_ref,
                        "ours" if order in ours else "foreign",
                    )
                    for order in _display_working_orders(read)
                ),
            ),
            style,
        )
    )
    lines.extend(style.role(f"warning: {w}", "warn") for w in _broker_warnings(read))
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
    stores: tuple[StoreSide, ...], accounts: Mapping[str, AccountBook]
) -> tuple[tuple[str, ...], ...]:
    """One P&L row per scope, derived from the store plus its account's marks."""
    return tuple(
        _stats_row(scope_stats(store, accounts.get(store.scope))) for store in stores
    )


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
    reads: tuple[BrokerRead, ...],
    show_closed: bool = False,
) -> tuple[tuple[str, ...], ...]:
    """Every scope's merged position rows, each with its matching account cells.

    Store rows pair with the ACCOUNT lots of their own read BY LOT ID (never by
    symbol), so a non-US store symbol still pairs the same conid. Store rows
    carry the ACCOUNT side (``acct_id``/``acct_qty``/``acct_avg``/``mktvalue``/
    ``owner``); an unclaimed account lot is appended as a ``foreign`` row whose
    ``state=foreign`` is its single signal, with no divergence line.
    """
    accounts = _accounts_by_scope(reads)
    rows: list[tuple[str, ...]] = []
    for store in stores:
        rows.extend(_store_text_rows(store, accounts.get(store.scope), show_closed))
    for read in reads:
        claimed = _claimed_ids(read)
        rows.extend(
            _foreign_cells(lot, read.account.adapter)
            for lot in foreign_lots(read.account, claimed)
        )
    return tuple(rows)


def _store_text_rows(
    store: StoreSide, account: AccountBook | None, show_closed: bool
) -> list[tuple[str, ...]]:
    """One store's visible rows paired to its account lots by lot id."""
    by_key = {lot.key: lot for lot in account.lots} if account is not None else {}
    out: list[tuple[str, ...]] = []
    for row in _visible_rows(store, account, show_closed):
        keys = sorted(
            {
                lot.key
                for lot in store.lots
                if lot.symbol == row.symbol and lot.key in by_key
            }
        )
        out.append(_position_cells(row, tuple(by_key[key] for key in keys)))
    return out


def _position_cells(row: PositionRow, lots: tuple[AccountLot, ...]) -> tuple[str, ...]:
    """A store row plus the ACCOUNT lot(s) our book pairs it with (``-`` if none)."""
    qty = sum(lot.qty for lot in lots)
    avg = sum(lot.qty * lot.avg_cost for lot in lots) / qty if qty else None
    return (
        row.scope,
        row.symbol,
        row.side,
        row.status,
        f"{round2(row.qty):g}",
        _opt(row.entry),
        _opt(row.last),
        _money(row.unrealized),
        f"{row.realized:.2f}",
        _opt(row.stop_loss),
        _opt(row.take_profit),
        lots[0].key if lots else "-",
        f"{round2(qty):g}" if lots else "-",
        _opt(avg),
        f"{sum(lot.market_value for lot in lots):.2f}" if lots else "-",
        "ours" if lots else "-",
    )


def _foreign_cells(lot: AccountLot, adapter: AdapterName) -> tuple[str, ...]:
    """A broker lot no scope claims: ``state=foreign`` is the single signal.

    The lot is shown whole (its broker cells, including any reported protective
    levels, are the only data); ``owner`` is the plain ``none`` marker — no
    warning style, and no divergence line.
    """
    last = _display_last_price(lot, adapter)
    return (
        "-",
        lot.symbol,
        lot.side,
        "foreign",
        f"{round2(lot.qty):g}",
        _opt(lot.avg_cost),
        _opt(last),
        "-",
        "-",
        _opt(lot.stop_loss),
        _opt(lot.take_profit),
        lot.key,
        f"{round2(lot.qty):g}",
        _opt(lot.avg_cost),
        f"{lot.market_value:.2f}",
        "none",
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
    return "-" if value is None else f"{round2(value):g}"


def _divergence(report: PfReport) -> tuple[str, ...]:
    """Where the account and our booked folds disagree: residuals, sim cash.

    Each account read's ``residuals(account, adapter_net)`` supplies the booked
    lot discrepancies; an account lot no scope claims is ``unbooked`` and is a
    ``foreign`` row, never a divergence. Cash is compared only where
    ``pf_cash_divergence`` is honest (sim: per-scope JSON book), against the
    scope(s) that read answers for. Without a read or a store there is no claim
    to compare, so the list is empty.
    """
    if not report.reads or not report.stores:
        return ()
    if any(read.account.snapshot_unstable is not None for read in report.reads):
        return ()
    store_symbols = {
        lot.key: lot.symbol for store in report.stores for lot in store.lots
    }
    lines: list[str] = []
    for read in report.reads:
        lines.extend(_residual_lines(read, store_symbols))
        if capabilities_of(read.account.adapter).pf_cash_divergence:
            lines.extend(_cash_divergence(read, report.stores))
    return tuple(lines)


def _residual_lines(
    read: BrokerRead, store_symbols: Mapping[LotId, str]
) -> tuple[str, ...]:
    """Render one read's non-foreign lot residuals in the report's wording."""
    found: list[str] = []
    for residual in residuals(read.account, read.adapter_net):
        if residual.kind == "unbooked":
            continue
        symbol = residual.symbol or store_symbols.get(residual.lot, "-")
        if residual.kind == "missing_account":
            found.append(f"store lot {residual.lot} {symbol or '-'} not at the broker")
        else:
            found.append(
                f"qty mismatch {residual.lot} {symbol or '-'}: "
                f"ours={residual.booked_qty} account={residual.account_qty}"
            )
    return tuple(found)


#: Cash differences below this are rounding, not a divergence worth a line.
_CASH_TOLERANCE = 0.01


def _cash_divergence(
    read: BrokerRead, stores: tuple[StoreSide, ...]
) -> tuple[str, ...]:
    """Cash the sim account book and the store disagree on, per answered scope."""
    cash = read.account.cash
    if cash is None:
        return ()
    scopes = frozenset(own.scope for own in read.ownership)
    return tuple(
        f"cash: broker {cash:.2f} vs store {store.cash:.2f} for "
        f"{store.scope} (edited fixture, or a cycle that did not settle)"
        for store in stores
        if store.scope in scopes and abs(cash - store.cash) > _CASH_TOLERANCE
    )


__all__ = [
    "BrokerRead",
    "PfReport",
    "PositionRow",
    "ScopeStats",
    "StoreSide",
    "position_rows",
    "read_store",
    "render_pf",
    "scope_holds_positions",
    "scope_stats",
]
