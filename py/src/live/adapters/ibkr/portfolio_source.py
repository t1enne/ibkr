"""The IBKR read path: our per-scope sqlite book + derived cash -> ``PortfolioState``.

Read-only. Nothing here places, cancels or modifies an order.

The book is assembled the way plan rev 4.1 §3 says. The account summary and
positions are **display-only**: N strategies share one account's cash and one
positions endpoint, so neither can be a per-strategy truth. A scope's book is
exactly the executions whose ``cOID`` carries its ``scope_tag`` prefix, applied
to the durable rows in sqlite (``trades.reconcile``); a position no scope owns is
IGNORED BY DESIGN — not our book, not a mismatch, never traded.

The account's own net is still READ for the conids this scope holds, and a
disagreement is reported as a WARNING (never a refusal — see
``_account_mismatch_warnings``). ``guard_divergence`` cannot do this job here:
it compares the fill fold against a book built from the SAME rows.

Cash and equity for a scope are derived from that scope's OWN executions (its
config ``initial_capital`` advanced by its fills and commissions), never read
from the summary. The summary is read for display context only.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace

import pandas as pd

from src.bt.state import ActionType, PortfolioState, Position
from src.data.ibkr.client import IbkrClient, IbkrError
from src.live.adapters.ibkr.account import AccountQuery, read_ibkr_account
from src.live.adapters.ibkr.mapping import (
    SeriesSymbols,
    executions_in_keys,
    parse_executions,
)
from src.live.adapters.ibkr.trades import BookRow, reconcile
from src.live.book import AccountBook, capital_seed
from src.live.clock import utc_naive
from src.live.ledger import BookSave, SqliteLedger, execution_cash_delta
from src.live.result import Err, Ok, Result
from src.live.types import (
    Execution,
    FeedError,
    PortfolioSnapshot,
    StrategyBook,
    feed_error,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IbkrBook:
    """The read result before it is wrapped in a ``Result`` (useful in tests)."""

    snapshot: PortfolioSnapshot
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class SnapshotInputs:
    """Everything ``build_snapshot`` needs to build one scope's snapshot."""

    rows: tuple[BookRow, ...]
    cash: float
    initial_capital: float
    account: AccountBook
    warnings: tuple[str, ...]
    as_of: pd.Timestamp


@dataclass(frozen=True)
class ScopeBook:
    """The durable scope book a fold writes/reads: ledger, scope key, capital."""

    ledger: SqliteLedger
    scope: str
    initial_capital: float


def build_snapshot(inputs: SnapshotInputs) -> IbkrBook:
    """Pure: our open book rows + derived cash -> ``PortfolioSnapshot``.

    Marks and the account's own net come from ``inputs.account`` (the ONE account
    read, keyed per lot id); the account's net is compared against our book for
    the conids we hold, and a disagreement joins ``inputs.warnings``.
    ``inputs.cash`` is the scope's own (derived) number, not the account
    summary's.
    """
    by_key = {lot.key: lot for lot in inputs.account.lots}
    grouped: dict[str, list[Position]] = {}
    for row in inputs.rows:
        if not row.is_open or not row.symbol:
            continue
        live = by_key.get(str(row.conid))
        mark = (
            live.last_price if live is not None and live.last_price is not None else 0.0
        )
        grouped.setdefault(row.symbol, []).append(_to_position(row, mark, inputs.as_of))
    portfolio = PortfolioState(
        cash=inputs.cash,
        positions={sym: tuple(items) for sym, items in grouped.items()},
        trades=(),
        equity_curve=(),
        initial_capital=inputs.initial_capital,
    )
    found = inputs.warnings + _account_mismatch_warnings(inputs.rows, inputs.account)
    return IbkrBook(
        snapshot=PortfolioSnapshot(
            portfolio=portfolio, as_of=inputs.as_of, warnings=found
        ),
        warnings=found,
    )


#: Signed-quantity difference below which our book and the account's net agree.
#: The account nets fractional sizes, so a small float difference is not news.
_QTY_EPS = 1e-6


def _account_mismatch_warnings(
    rows: tuple[BookRow, ...], account: AccountBook
) -> tuple[str, ...]:
    """Warn where the account's net on a conid WE hold differs from our book.

    A WARNING, never a refusal: one account is shared by several scopes and by
    manual trades, so the account net may legitimately carry exposure this scope
    does not own — and a conid absent from the positions read means the account's
    net is zero, which for a lot we hold is a real disagreement. The operator
    reconciles; this scope's own fill fold stays the sizing authority.
    """
    nets: dict[str, float] = {}
    for lot in account.lots:
        signed = lot.qty if lot.side == "long" else -lot.qty
        nets[lot.key] = nets.get(lot.key, 0.0) + signed
    found: list[str] = []
    for row in rows:
        if not row.is_open:
            continue
        ours = row.qty if row.side == "long" else -row.qty
        other = nets.get(str(row.conid), 0.0)
        if abs(ours - other) <= _QTY_EPS:
            continue
        found.append(
            f"account/our-book mismatch on {row.symbol or row.conid} (conid "
            f"{row.conid}): ours {round(ours, 2):+g}, account {round(other, 2):+g}; another scope "
            f"or a manual fill can share this conid"
        )
    return tuple(found)


def _to_position(row: BookRow, mkt_price: float, as_of: pd.Timestamp) -> Position:
    """One open book row -> a live ``Position`` (conid IS the position id).

    ``last_price`` is the symbol's mark when the positions endpoint carried one
    (so equity sizing marks to market), else the entry price.
    """
    return Position(
        symbol=row.symbol,
        qty=row.qty,
        entry_price=row.entry_price,
        entry_time=utc_naive(row.opened_at if row.opened_at is not None else as_of),
        stop_loss=row.stop_loss,
        take_profit=row.take_profit,
        last_price=mkt_price if mkt_price > 0 else row.entry_price,
        type=ActionType.long if row.side == "long" else ActionType.short,
        position_id=str(row.conid),
        tag=row.tag,
    )


def persist_advanced_book(
    fold: ScopeBook,
    advanced: StrategyBook,
    executions: tuple[Execution, ...],
) -> None:
    """Fold this window's fills into the DURABLE book — the one write in a read.

    Extracted as a free function so ``fetch``'s persist side effect is an
    explicit call with explicit state, not a method hiding a write inside a
    "read". ``read_book`` is therefore not side-effect-free
    (``LiveAdapter.read_book`` documents the seam's contract): the advanced
    rows, the execution rows and the scope's cash move together. Dry runs
    never call this.
    """
    fold.ledger.save_book(
        BookSave(
            scope=fold.scope,
            book=advanced,
            executions=executions,
            initial_capital=fold.initial_capital,
        )
    )


def _advance_scope_book(
    fold: ScopeBook,
    keyed: tuple[Execution, ...],
    *,
    dry_run: bool,
) -> tuple[StrategyBook, float, tuple[str, ...]]:
    """Reconcile the window into the durable book (persist unless dry) and price cash."""
    book = fold.ledger.load_book(fold.scope)
    advanced, reconcile_warnings = reconcile(fold.scope, keyed, book)
    new_ids = advanced.applied - book.applied
    if not dry_run:
        persist_advanced_book(fold, advanced, keyed)
    cash = fold.ledger.cash_of(fold.scope, fold.initial_capital)
    if dry_run:
        # Nothing was persisted, so fold this window's new fills in by hand.
        cash += sum(execution_cash_delta(e) for e in keyed if e.execution_id in new_ids)
    return advanced, cash, reconcile_warnings


@dataclass(frozen=True)
class IbkrPortfolioSource:
    """``PortfolioSource`` over the gateway: summary (display) + our scope book.

    Frozen dep bundle: the book advances from the trades window via
    ``trades.reconcile`` and is persisted by :func:`persist_advanced_book`. A
    dry run persists nothing.

    ``symbols`` translates the gateway's BARE ``contractDesc``/trade symbols to the
    scope's series keys (``ENI`` -> ``ENI.MI``) at this read boundary, BEFORE the
    fold and BEFORE the persist. So a book row, a stored fill and the replayed
    account book name a lot exactly as the strategy does — a foreign lot is then
    visible to its own exits instead of reading as a divergence. The default map
    is the identity, which is the historical US path.
    """

    client: IbkrClient
    scope: str
    ledger: SqliteLedger
    initial_capital: float
    account: str | None = None
    dry_run: bool = False
    now: pd.Timestamp | None = None
    symbols: SeriesSymbols = field(default_factory=SeriesSymbols)

    async def fetch(self) -> Result[PortfolioSnapshot, FeedError]:
        """Read summary/positions/trades; ADVANCE + persist the scope's book.

        The persist is a real write despite the read-shaped name — see
        ``LiveAdapter.read_book`` for why the seam's contract says so. Working
        orders are report-only, so this read skips their GET (``working_orders=
        False``): the cycle never consumes them.
        """
        try:
            account = self.account or await self.client.resolve_account()
            trades_raw = await self.client.trades()
        except IbkrError as exc:
            return Err(feed_error(exc.kind, str(exc)))
        read = await read_ibkr_account(
            self.client,
            AccountQuery(account=account, symbols=self.symbols, working_orders=False),
        )
        if isinstance(read, Err):
            return Err(read.error)
        account_book = read.value

        executions, execution_warnings = parse_executions(trades_raw)
        # Both the fold and the persisted rows must name a lot by SERIES KEY, so
        # the translation happens once, here, before either consumes it.
        keyed = executions_in_keys(executions, self.symbols)
        fold = ScopeBook(
            ledger=self.ledger,
            scope=self.scope,
            initial_capital=self.initial_capital,
        )
        advanced, cash, reconcile_warnings = _advance_scope_book(
            fold,
            keyed,
            dry_run=self.dry_run,
        )
        seed = capital_seed(
            self.ledger.initial_capital_of(self.scope), self.initial_capital
        )
        as_of = self.now if self.now is not None else pd.Timestamp.now(tz="UTC")
        built = build_snapshot(
            SnapshotInputs(
                rows=advanced.rows,
                cash=cash,
                initial_capital=seed,
                account=account_book,
                warnings=execution_warnings + reconcile_warnings,
                as_of=as_of,
            )
        )
        snapshot = _stamped_snapshot(built, account_book)
        for warning in snapshot.warnings:
            logger.warning("ibkr read: %s", warning)
        logger.info(
            "ibkr read scope=%s: cash %.2f derived from our own executions "
            "(account summary net_liquidation %.2f is display-only)",
            self.scope,
            cash,
            account_book.net_liquidation or 0.0,
        )
        return Ok(snapshot)


def _stamped_snapshot(built: IbkrBook, account_book: AccountBook) -> PortfolioSnapshot:
    """Carry every finding on the snapshot (the caller logs them)."""
    warnings = account_book.warnings + built.warnings
    return replace(built.snapshot, warnings=warnings)


__all__ = [
    "IbkrBook",
    "IbkrPortfolioSource",
    "ScopeBook",
    "SnapshotInputs",
    "build_snapshot",
    "persist_advanced_book",
]
