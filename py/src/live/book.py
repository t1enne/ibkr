"""Pure scope-book model: one ownership concept for every live consumer.

The broker ACCOUNT is what the broker holds; the SCOPE BOOK is what one scope
owns. :class:`BookOwnership` names the three real adapter shapes so every
consumer asks the same question instead of re-deriving it from a bool:

- ``account_filtered`` (eToro): the account read is the book, minus lots owned
  by other scopes (per-pid lots on a shared demo account);
- ``account_unfiltered`` (sim): the account read IS the scope's book whole, so
  an operator edit stays visible to the divergence oracle;
- ``fold`` (IBKR): our fill fold IS the book; the account read supplies marks
  and account-side evidence only.

Everything here is pure — no I/O, no adapter imports, no clock. Adapters import
this module; this module imports only the live value types and the divergence
fold.

Dataclasses here are DATA ONLY: fields, no methods, no properties. Every
question a caller asks of a value is a module-level pure function taking that
value as its first argument (``filters_by_owned(ownership)``, never
``ownership.filters_by_owned``). Protocols/properties are reserved for interface
seams such as ``LiveAdapter.ownership``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Protocol, assert_never

import pandas as pd

from src.bt.state import ActionType, PortfolioState, Position
from src.live.clock import utc_naive
from src.live.divergence import book_from_executions
from src.live.identity import WorkingOrder
from src.live.scope import AdapterName, parse_scope
from src.live.types import ExecutionRecord
from src.shared.brokers import BrokerName

#: A lot's durable key in its adapter's lot space: a conid ("265598"), an eToro
#: pid ("etoro:910000001") or a sim lot id ("AAPL_1720000000_0").
type LotId = str

#: The same union ``AdapterName`` flattens, spelled for exhaustive narrowing.
type _AdapterNames = BrokerName | Literal["sim"]

#: Signed-quantity slack below which two book sizes count as the same lot size.
_QTY_TOLERANCE = 1e-6

#: Shared empty delta/default map (immutable, never mutated by a caller).
_EMPTY_DELTA: Mapping[str, float] = MappingProxyType({})


@dataclass(frozen=True)
class AccountLot:
    """One lot the BROKER ACCOUNT holds, in the adapter's own lot-id space.

    ``symbol`` is the STORE spelling (series key) — the adapter translates at its
    read boundary, so a report row and a book row can never spell one lot twice.
    ``last_price`` is ``None`` when the adapter was not asked for marks, never a
    guess; ``market_value`` is the broker's own figure.
    """

    key: LotId
    symbol: str
    side: Literal["long", "short"]
    qty: float
    avg_cost: float
    last_price: float | None
    market_value: float
    stop_loss: float | None = None
    take_profit: float | None = None
    instrument_id: str | None = None


@dataclass(frozen=True)
class PendingOpen:
    """One order the broker reports as pending-open (eToro ``ordersForOpen``)."""

    order_id: str
    instrument_id: str
    is_buy: bool
    qty: float
    amount: float
    #: Broker-reported external costs of the queued order; a fill settled from a
    #: queued row carries it as commission.
    total_external_costs: float = 0.0


@dataclass(frozen=True)
class AccountBook:
    """ONE read of the broker ACCOUNT — shared by every scope trading on it.

    ``lots`` is the whole account (or, for ``sim``, the one scope's JSON book).
    ``cash``/``net_liquidation`` are account-level and display-only on a shared
    account. ``snapshot_unstable`` is set when the positions read could not be
    proven stable (``lots`` is then empty by construction). Every advisory
    finding is DATA here — never an exception — so a report can render it and a
    cycle can fail closed on ``Err`` alone.
    """

    adapter: AdapterName
    account: str
    source: str
    as_of: pd.Timestamp
    lots: tuple[AccountLot, ...]
    cash: float | None
    net_liquidation: float | None
    working_orders: tuple[WorkingOrder, ...] = ()
    pending_orders: tuple[PendingOpen, ...] = ()
    warnings: tuple[str, ...] = ()
    snapshot_unstable: str | None = None


@dataclass(frozen=True)
class OpenLot:
    """One of OUR open lots — the scope's fill fold projected for every consumer.

    Replaces the report's former store lot and ``cli._open_lots``'s 3-tuple: the same value
    feeds the pf report, the ownership set, the adopt residual and the
    divergence fold.
    """

    key: LotId
    symbol: str
    side: Literal["long", "short"]
    qty: float
    entry_price: float
    stop_loss: float | None
    take_profit: float | None
    tag: str
    order_ref: str


@dataclass(frozen=True)
class ScopeOwnership:
    """The lot ids ONE scope owns: its fill fold's OPEN lots."""

    scope: str
    lot_ids: frozenset[LotId]


@dataclass(frozen=True)
class BookOwnership:
    """How a scope's book relates to the broker ACCOUNT book — a tagged union.

    ``account_filtered``   the account read IS the book, minus lots the scope does
                           not own (eToro: per-pid lots on a shared demo account).
    ``account_unfiltered`` the account read IS the book, whole (sim: the JSON book
                           is per scope and an operator edit must stay visible).
    ``fold``               our durable fold IS the book; the account read supplies
                           marks and the account-side evidence (IBKR: one account
                           nets a conid across scopes, so it cannot attribute a
                           size to one scope).
    """

    kind: Literal["account_filtered", "account_unfiltered", "fold"]


def filters_by_owned(ownership: BookOwnership) -> bool:
    """The account read must be filtered to the scope's owned lot ids."""
    match ownership.kind:
        case "account_filtered":
            return True
        case "account_unfiltered" | "fold":
            return False
        case _:
            assert_never(ownership.kind)


def closes_scoped_by_owned(ownership: BookOwnership) -> bool:
    """A close must be scoped to the owned lot ids (the book may hold foreign)."""
    match ownership.kind:
        case "account_unfiltered":
            return True
        case "account_filtered" | "fold":
            return False
        case _:
            assert_never(ownership.kind)


def records_results(ownership: BookOwnership) -> bool:
    """Placement results advance this scope's durable book."""
    match ownership.kind:
        case "fold":
            return False
        case "account_filtered" | "account_unfiltered":
            return True
        case _:
            assert_never(ownership.kind)


@dataclass(frozen=True)
class LotResidual:
    """One lot the ACCOUNT and the booked folds disagree on (signed quantities)."""

    kind: Literal["unbooked", "missing_account", "qty_mismatch"]
    lot: LotId
    symbol: str
    account_qty: float
    booked_qty: float


@dataclass(frozen=True)
class ExpectedLot:
    """One OPEN lot our store claims: the broker has to show it.

    ``symbol`` stays in the STORE's own spelling (a series key such as ``ENI.MI``),
    because it is the name an operator reads in ``live pf``; the comparison
    normalizes it to the gateway's bare symbol.
    """

    scope: str
    symbol: str


@dataclass(frozen=True)
class AdapterOwnership:
    """Every scope's booked open lots on ONE adapter, in that adapter's lot space.

    ``by_lot`` is the per-lot ownership (who claims it, at what signed size);
    ``net`` is the sum across scopes — the account's counterpart; ``expected`` is
    the stable read's completeness evidence, in the STORE's symbol spelling.
    ``symbols`` maps each lot id to its store symbol for the per-symbol view.
    """

    adapter: AdapterName
    by_lot: Mapping[LotId, tuple[tuple[str, float], ...]]
    expected: tuple[ExpectedLot, ...]
    symbols: Mapping[LotId, str] = MappingProxyType({})


class ExecutionSource(Protocol):
    """The ledger seam ``adapter_ownership`` needs: one scope's stored fills."""

    def executions_of(self, scope: str) -> tuple[ExecutionRecord, ...]:
        """Every stored fill of *scope*, oldest first."""
        ...


def adapter_ownership(
    ledger: ExecutionSource, adapter: AdapterName, scopes: Iterable[str]
) -> AdapterOwnership:
    """Every scope's booked open lots on ONE adapter, in that adapter's lot space.

    Scopes on another adapter — or that :func:`parse_scope` cannot read — are
    dropped, so two adapters' lot-id spaces never mix. ``by_lot`` keeps each
    claiming scope's signed size, ``symbols`` maps each lot to its store symbol
    and ``expected`` is the stable read's completeness evidence.
    """
    by_lot: dict[LotId, list[tuple[str, float]]] = {}
    symbols: dict[LotId, str] = {}
    expected: list[ExpectedLot] = []
    for scope in scopes:
        parts = parse_scope(scope)
        if parts is None or parts.adapter != adapter:
            continue
        for lot in open_lots(ledger.executions_of(scope)):
            if not lot.key:
                continue
            signed = _signed(lot.side, lot.qty)
            by_lot.setdefault(lot.key, []).append((scope, signed))
            symbols.setdefault(lot.key, lot.symbol)
            expected.append(ExpectedLot(scope=scope, symbol=lot.symbol.strip()))
    return AdapterOwnership(
        adapter=adapter,
        by_lot=MappingProxyType({key: tuple(owners) for key, owners in by_lot.items()}),
        expected=tuple(expected),
        symbols=MappingProxyType(symbols),
    )


def net_by_lot(ownership: AdapterOwnership) -> Mapping[LotId, float]:
    """Signed net per lot id, summed across every claiming scope."""
    return {
        lot: sum(signed for _, signed in owners)
        for lot, owners in ownership.by_lot.items()
    }


def net_by_symbol(ownership: AdapterOwnership) -> Mapping[str, float]:
    """Signed net per store symbol, summed over every claimed lot."""
    net: dict[str, float] = {}
    for lot, total in net_by_lot(ownership).items():
        symbol = ownership.symbols.get(lot, lot)
        net[symbol] = net.get(symbol, 0.0) + total
    return net


def open_lots(executions: tuple[ExecutionRecord, ...]) -> tuple[OpenLot, ...]:
    """THE fold projection: our OPEN lots from our stored fills.

    Delegates to :func:`src.live.divergence.book_from_executions`, so a round
    trip (open then close) folds away and leaves no lot.
    """
    book = book_from_executions(executions)
    return tuple(
        OpenLot(
            key=position.position_id,
            symbol=position.symbol,
            side="long" if position.type is ActionType.long else "short",
            qty=position.qty,
            entry_price=position.entry_price,
            stop_loss=position.stop_loss,
            take_profit=position.take_profit,
            tag=position.tag,
            order_ref="",
        )
        for positions in book.positions.values()
        for position in positions
    )


def ownership_of(scope: str, executions: tuple[ExecutionRecord, ...]) -> ScopeOwnership:
    """The ONE ownership producer: this scope's open lot keys from its fill fold."""
    return ScopeOwnership(
        scope=scope,
        lot_ids=frozenset(lot.key for lot in open_lots(executions) if lot.key),
    )


def scope_lots(
    account: AccountBook, ownership: ScopeOwnership
) -> tuple[AccountLot, ...]:
    """The account lots *ownership* claims (the eToro filter, as a pure value)."""
    return tuple(lot for lot in account.lots if lot.key in ownership.lot_ids)


def foreign_lots(
    account: AccountBook, claimed: frozenset[LotId]
) -> tuple[AccountLot, ...]:
    """Account lots no scope claims — the report's foreign rows, never a divergence."""
    return tuple(lot for lot in account.lots if lot.key not in claimed)


def _signed(side: Literal["long", "short"], qty: float) -> float:
    """Signed quantity: long adds, short subtracts."""
    return qty if side == "long" else -qty


def booked_net(lots: Iterable[OpenLot]) -> Mapping[LotId, float]:
    """Signed net per lot id (long +, short -), summed over *lots*."""
    net: dict[LotId, float] = {}
    for lot in lots:
        net[lot.key] = net.get(lot.key, 0.0) + _signed(lot.side, lot.qty)
    return net


def residuals(
    account: AccountBook, booked: Mapping[LotId, float]
) -> tuple[LotResidual, ...]:
    """Every lot where the account and *booked* disagree, sorted by lot id.

    *booked* is the SIGNED net summed over EVERY scope the caller considers.
    A lot only the account holds is ``unbooked``; a lot only the fold holds is
    ``missing_account``; both held at different sizes is ``qty_mismatch``.
    """
    account_net: dict[LotId, float] = {}
    symbols: dict[LotId, str] = {}
    for lot in account.lots:
        account_net[lot.key] = account_net.get(lot.key, 0.0) + _signed(
            lot.side, lot.qty
        )
        symbols.setdefault(lot.key, lot.symbol)
    found: list[LotResidual] = []
    for key in sorted(set(account_net) | set(booked)):
        account_qty = account_net.get(key, 0.0)
        booked_qty = booked.get(key, 0.0)
        if abs(account_qty - booked_qty) <= _QTY_TOLERANCE:
            continue
        found.append(
            LotResidual(
                kind=_residual_kind(account_qty, booked_qty),
                lot=key,
                symbol=symbols.get(key, ""),
                account_qty=account_qty,
                booked_qty=booked_qty,
            )
        )
    return tuple(found)


def _residual_kind(
    account_qty: float, booked_qty: float
) -> Literal["unbooked", "missing_account", "qty_mismatch"]:
    """Which side lacks the lot, or that both hold it at different sizes."""
    if abs(booked_qty) <= _QTY_TOLERANCE:
        return "unbooked"
    if abs(account_qty) <= _QTY_TOLERANCE:
        return "missing_account"
    return "qty_mismatch"


def unexplained(
    account: AccountBook,
    booked: Mapping[str, float],
    *,
    in_cycle_delta: Mapping[str, float] = _EMPTY_DELTA,
) -> Mapping[str, float]:
    """Symbol -> signed net the account holds that booked folds do not explain.

    The ONE open-guard oracle: ``account - booked - our own confirmed in-cycle
    closes``. Only symbols whose residual exceeds the tolerance appear; an empty
    map means the account is fully explained.
    """
    account_sym: dict[str, float] = {}
    for lot in account.lots:
        account_sym[lot.symbol] = account_sym.get(lot.symbol, 0.0) + _signed(
            lot.side, lot.qty
        )
    symbols = sorted(set(account_sym) | set(booked) | set(in_cycle_delta))
    found: dict[str, float] = {}
    for symbol in symbols:
        residual = (
            account_sym.get(symbol, 0.0)
            - booked.get(symbol, 0.0)
            - in_cycle_delta.get(symbol, 0.0)
        )
        if abs(residual) > _QTY_TOLERANCE:
            found[symbol] = residual
    return found


@dataclass(frozen=True)
class BookSeed:
    """The account-level scalars an account read projects into a ``PortfolioState``.

    ``cash`` is the account's cash balance (or the scope's ledger cash when the
    venue reports none); ``initial_capital`` is the capital the cycle sizes
    against; ``as_of`` stamps every projected lot's ``entry_time`` — the read
    instant, never a guess.
    """

    cash: float
    initial_capital: float
    as_of: pd.Timestamp


def book_to_state(lots: Iterable[AccountLot], seed: BookSeed) -> PortfolioState:
    """Account lots -> the cycle's PortfolioState, grouped per lot by symbol.

    A lot with no mark (``last_price is None``) falls back to its ``avg_cost``;
    a lot with no symbol cannot be shown and is skipped.
    """
    grouped: dict[str, list[Position]] = {}
    for lot in lots:
        if not lot.symbol:
            continue
        grouped.setdefault(lot.symbol, []).append(
            Position(
                symbol=lot.symbol,
                qty=lot.qty,
                entry_price=lot.avg_cost,
                entry_time=utc_naive(seed.as_of),
                stop_loss=lot.stop_loss,
                take_profit=lot.take_profit,
                last_price=lot.last_price
                if lot.last_price is not None
                else lot.avg_cost,
                type=ActionType.long if lot.side == "long" else ActionType.short,
                position_id=lot.key,
            )
        )
    return PortfolioState(
        cash=seed.cash,
        positions={symbol: tuple(items) for symbol, items in grouped.items()},
        trades=(),
        equity_curve=(),
        initial_capital=seed.initial_capital,
    )


def marks_by_symbol(
    lots: Iterable[OpenLot], account: AccountBook | None
) -> Mapping[str, float]:
    """Last price per symbol from the account lots matching OUR lot ids only."""
    if account is None:
        return {}
    by_key = {lot.key: lot for lot in account.lots}
    marks: dict[str, float] = {}
    for lot in lots:
        account_lot = by_key.get(lot.key)
        if account_lot is not None and account_lot.last_price is not None:
            marks[lot.symbol] = account_lot.last_price
    return marks


def capital_seed(stored: float, configured: float) -> float:
    """The ONE initial-capital rule: the stored seed wins, else the config's."""
    return stored if stored else configured


def ownership_table(adapter: AdapterName) -> BookOwnership:
    """The per-adapter BookOwnership — one exhaustive match, no default arm.

    Closed by :func:`typing.assert_never`, so adding an adapter name without its
    ownership shape is a type error rather than a silent fallback.
    """
    known: _AdapterNames = adapter
    match known:
        case "ibkr":
            return BookOwnership(kind="fold")
        case "etoro":
            return BookOwnership(kind="account_filtered")
        case "sim":
            return BookOwnership(kind="account_unfiltered")
        case _:
            assert_never(known)


__all__ = [
    "AccountBook",
    "AccountLot",
    "AdapterOwnership",
    "BookOwnership",
    "BookSeed",
    "ExecutionSource",
    "ExpectedLot",
    "LotId",
    "LotResidual",
    "OpenLot",
    "PendingOpen",
    "ScopeOwnership",
    "adapter_ownership",
    "book_to_state",
    "booked_net",
    "capital_seed",
    "closes_scoped_by_owned",
    "filters_by_owned",
    "foreign_lots",
    "marks_by_symbol",
    "net_by_lot",
    "net_by_symbol",
    "open_lots",
    "ownership_of",
    "ownership_table",
    "records_results",
    "residuals",
    "scope_lots",
    "unexplained",
]
