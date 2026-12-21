"""Stateless sim adapter — the simulated backend behind the ``LiveAdapter`` seam.

Two things make this a real adapter rather than a fixture reader:

1. **The book is a JSON file.** ``read_book`` builds the account book from the
   scope's ``sim_broker.json`` body (an operator-editable IBKR-shaped report), so
   a sim book persists across cycles and an operator can hand-edit the file to
   create a divergence. Nothing is held on the object; the ENGINE records our own
   fills into sqlite and this adapter writes the account side back.
2. **Fills go through the backtest execution core.** ``place_cohort`` runs the
   shared :func:`src.live.pure.sim_place_cohort` — per-order ``execute_signal``
   pricing, then ONE ``SimExchange.settle_cohort`` over the book it was given —
   with friction from ``exec_params_of(cfg)`` and the cohort scale from the shared
   ``apply_fills`` rule. The path is shared with every sim caller, never forked.

The returned ``OrderResult``s carry the settled ``position_id``/``filled_qty``;
``place_cohort`` then writes the account book back to the JSON file
(:func:`_write_back`), so the file is the durable account book and our sqlite
fill fold stays the single durable record of our own fills.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import cast

import pandas as pd

from src.bt.exchange import SimExchange, default_exchange
from src.bt.state import ActionType, PortfolioState
from src.exec.refs import scope_tag
from src.exec.types import OrderSide
from src.live.adapters.sim.protect import (
    BracketPlacement,
    BracketScope,
    ResyncRun,
    _order_id_of,
    apply_bracket,
    attest_protection,
    fire_stops,
)
from src.live.adapters.sim.store import (
    SimBook,
    SimBookStore,
    resolve_sim_book_path,
    synthetic_conid,
)
from src.live.book import (
    AccountBook,
    AccountLot,
    BookOwnership,
    BookSeed,
    book_to_state,
    capital_seed,
)
from src.live.capabilities import capabilities_of
from src.live.ledger import LedgerReadError, SqliteLedger
from src.live.protect import ProtectionTarget, bracket_children
from src.live.pure import OrderResult, sim_place_cohort
from src.live.pure_plan import _cash_delta
from src.live.result import Err, Ok, Result
from src.live.types import (
    AdapterBuildRequest,
    FeedError,
    LiveConfig,
    OrderIntent,
    PortfolioSnapshot,
    SimCohort,
    exec_params_of,
)

#: Absolute quantity below which a lot is flat for the backstop's target list.
_FLAT_QTY_EPS = 1e-9


@dataclass(frozen=True)
class SimAdapter:
    """The sim backend: JSON book, immediate deterministic fills, no gateway.

    A frozen dataclass of immutable deps — no mutable state. Its ownership is
    ``account_unfiltered``: the JSON account book may hold lots the strategy
    never opened, so a close is scoped to what the ledger says the scope owns.
    """

    scope: str
    config: LiveConfig
    ledger: SqliteLedger
    dry_run: bool
    log: Callable[[str], None]
    exchange: SimExchange
    store: SimBookStore

    @property
    def ownership(self) -> BookOwnership:
        """Sim's JSON book is the scope's own book, whole (never filtered)."""
        return capabilities_of("sim").book_ownership

    @property
    def _build_request(self) -> AdapterBuildRequest:
        """This adapter's fields as the shared factory/read request frame."""
        return AdapterBuildRequest(
            cfg=self.config,
            scope=self.scope,
            ledger=self.ledger,
            dry_run=self.dry_run,
            log=self.log,
        )

    async def read_book(self) -> Result[PortfolioSnapshot, FeedError]:
        """The scope's account book from JSON: its lots + its derived cash.

        Side-effect-free: the sim book IS the durable row set, so a read only
        projects it. An advancing book is the ibkr adapter's shape, not this
        one (see ``LiveAdapter.read_book``). An unreadable store is an ``Err``
        (refuse rather than trade a book we cannot read); a never-written scope
        reads as a flat funded book.
        """
        try:
            portfolio = build_account_book(self.store, self._build_request)
        except LedgerReadError as exc:
            return Err(FeedError(kind="bad_fixture", message=str(exc)))
        return Ok(
            PortfolioSnapshot(portfolio=portfolio, as_of=pd.Timestamp.now(tz="UTC"))
        )

    async def resync(self) -> Result[tuple[OrderResult, ...], FeedError]:
        """Fire the sim broker's own resting stops whose level the mark has breached.

        The sim's (coarse) stand-in for the resting-stop clock: a stop fires only
        when a cycle observes a mark past its level (see ``sim.protect``). The
        fired fill is booked into the account book by the broker itself — lot
        reduced, cash moved by the shared signed rule, trade appended, OCA sibling
        cancelled — and the result is REPORTED so the cycle records the close.
        """
        book = self.store.read(self.scope)
        results, updated = fire_stops(
            book,
            ResyncRun(
                scope=BracketScope(scope_tag=scope_tag(self.scope), log=self.log),
                params=exec_params_of(self.config),
                exchange=self.exchange,
                seed_cash=self.ledger.cash_of(self.scope, self.config.initial_capital),
            ),
        )
        if results:
            self.store.write(self.scope, updated)
        return Ok(results)

    async def attest_protection(
        self, book: PortfolioState
    ) -> Result[tuple[OrderResult, ...], FeedError]:
        """The sim per-cycle backstop: report every naked lot, write nothing (item 2).

        Feeds the SAME shared builders the IBKR edge uses (``ProtectionTarget`` +
        ``unprotected_targets``) into the sim broker's own working-orders read, so
        the rule cannot fork: a lone ``sl`` counts as protection on both edges,
        and a level-carrying lot resting nothing is ``UNPROTECTED`` (exit 3).
        Attest-only.

        The level gate mirrors the IBKR edge: only a lot the strategy armed (an
        advisory ``stop_loss``/``take_profit`` carried on the book) is a target,
        so a lot opened without a stop is never a permanent false alarm.
        """
        targets = tuple(
            ProtectionTarget(
                conid=synthetic_conid(lot.symbol),
                symbol=lot.symbol,
                position_id=str(lot.position_id),
                qty=lot.qty,
            )
            for lots in book.positions.values()
            for lot in lots
            if lot.qty > _FLAT_QTY_EPS
            and lot.position_id
            and (lot.stop_loss is not None or lot.take_profit is not None)
        )
        if not targets:
            return Ok(())
        results = await attest_protection(
            self.store.read(self.scope),
            targets,
            BracketScope(scope_tag=scope_tag(self.scope), log=self.log),
        )
        return Ok(results)

    async def place(
        self, book: PortfolioState, intent: OrderIntent
    ) -> Result[OrderResult, FeedError]:
        """Route ONE order as a cohort of one (a lone open fills or rejects as ever)."""
        placed: Result[tuple[OrderResult, ...], FeedError] = await self.place_cohort(
            book, (intent,)
        )
        if isinstance(placed, Err):
            return Err(cast("FeedError", placed.error))
        return Ok(placed.value[0])

    async def place_cohort(
        self, book: PortfolioState, intents: tuple[OrderIntent, ...]
    ) -> Result[tuple[OrderResult, ...], FeedError]:
        """Price + settle the cohort over *book*, write the account book back.

        ``dry_run`` refuses at the edge (defence in depth): a sim adapter built
        for a read-only cycle places nothing even if the caller drops the guard.
        """
        if self.dry_run:
            return Err(
                FeedError(
                    kind="auth",
                    message="sim adapter built for a dry run: refusing to place",
                )
            )
        if not intents:
            return Ok(())
        protective = tuple(i for i in intents if i.protective)
        entries = tuple(i for i in intents if not i.protective)
        _settled, results = sim_place_cohort(
            book,
            entries,
            SimCohort(
                params=exec_params_of(self.config),
                exchange=self.exchange,
                log=self.log,
            ),
        )
        skipped = self._write_back(
            results,
            self.ledger.cash_of(self.scope, self.config.initial_capital),
        )
        for pid in skipped:
            self.log(
                f"close {pid}: no account row to reduce; cash and trade not booked"
            )
        protected = self._place_protection(results, protective)
        return Ok(results + protected)

    async def close(self) -> Result[None, FeedError]:
        """Nothing to tear down: no session, no held book."""
        return Ok(None)

    async def cancel_order(self, order_id: str) -> Result[None, FeedError]:
        """Cancel one of OUR resting legs in the sim broker, confirming by re-read.

        The sim store confirms by construction (a removal is immediately visible
        to the next ``resting_rows`` read), so the confirming evidence is the
        re-read showing the ``orderId`` absent — the same rule the IBKR edge
        follows (a ``DELETE`` reply alone is never the confirmation).
        """
        book = self.store.read(self.scope)
        remaining = tuple(r for r in book.orders if _order_id_of(r) != order_id)
        if len(remaining) == len(book.orders):
            return Err(
                FeedError(
                    kind="unresolved",
                    message=(
                        f"cancel {order_id}: order not found in the sim broker's "
                        f"working read; whether it was cancelled is unknown"
                    ),
                )
            )
        self.store.write(self.scope, replace(book, orders=remaining))
        return Ok(None)

    def _place_protection(
        self, results: tuple[OrderResult, ...], protective: tuple[OrderIntent, ...]
    ) -> tuple[OrderResult, ...]:
        """Place the OCA pair for each confirmed entry, plus any level update.

        The pair is minted from the CONFIRMED fill (never the planned qty) with
        its ref anchored on the lot's own fill time, and written into the sim
        broker's working-orders surface — so ``resting_rows`` reads it back and
        the REPLACE diff sees it. Protective intents that arrive already minted
        (a level tighten from ``level_bracket_intents``) are placed the same way,
        anchored on the lot's own ``decision_ts``.
        """
        book = self.store.read(self.scope)
        placed: list[OrderResult] = []
        for result in results:
            if (
                not result.ok
                or result.fill is None
                or result.fill.signal.action is ActionType.close
            ):
                continue
            intent = result.intent
            children = bracket_children(
                intent,
                conid=synthetic_conid(intent.symbol),
                filled_qty=result.fill.filled_qty,
            )
            if not children:
                continue
            placed.extend(
                self._apply_pair(
                    book,
                    children,
                    anchor=result.fill.timestamp,
                )
            )
            book = self.store.read(self.scope)
        for intent in protective:
            if intent.position_side is None:
                continue
            anchor = (
                intent.decision_ts
                if intent.decision_ts is not None
                else cast("pd.Timestamp", pd.Timestamp(0))
            )
            placed.extend(
                self._apply_pair(
                    book,
                    (intent,),
                    anchor=anchor,
                )
            )
            book = self.store.read(self.scope)
        return tuple(placed)

    def _apply_pair(
        self,
        book: SimBook,
        children: tuple[OrderIntent, ...],
        *,
        anchor: pd.Timestamp,
    ) -> tuple[OrderResult, ...]:
        """Write ONE OCA pair (or a lone leg) into the sim working-orders surface."""
        symbol = children[0].symbol
        results, updated = apply_bracket(
            book,
            children,
            BracketPlacement(
                scope=BracketScope(scope_tag=scope_tag(self.scope), log=self.log),
                conid=synthetic_conid(symbol),
                anchor=anchor,
            ),
        )
        self.store.write(self.scope, updated)
        return results

    def _write_back(
        self,
        results: tuple[OrderResult, ...],
        seed_cash: float,
    ) -> tuple[str, ...]:
        """Fold the cycle's fills into the JSON account book and write it back.

        Re-reads the file (so a concurrent operator edit is not clobbered
        wholesale), then for each ``ok`` result with a fill appends a trade and
        upserts (open) or reduces (close) the matching position row, moving
        ``totalcashvalue`` by the signed cash delta of the RESOLVED leg side —
        ``pure_plan._cash_delta``'s ONE rule: a SELL credits, a BUY debits. A
        close that reduced no account row is SKIPPED (no cash, no trade; its id
        is returned for the caller to report), so a phantom close can never move
        cash while the lot stays on the book. A scope whose summary carries no
        cash row is FUNDED first (``seed_cash``), so the broker's cash starts at
        the config's initial capital rather than at zero.
        """
        book = self.store.read(self.scope)
        positions = [dict(row) for row in book.positions]
        trades = [dict(row) for row in book.trades]
        cash_delta = 0.0
        skipped: list[str] = []
        for result in results:
            fill = result.fill
            if not result.ok or fill is None:
                continue
            pid = result.position_id or result.intent.position_id
            if not pid:
                continue
            sym = result.intent.symbol
            opens = result.intent.action is not ActionType.close
            # A close's direction is the lot's MIRROR (long->Sell, short->Buy),
            # which the intent action alone cannot tell; the account row carries
            # the side.
            side = (
                _side_of(result.intent.action) if opens else _close_leg(positions, pid)
            )
            row = _FillRow(
                pid=pid,
                symbol=sym,
                qty=fill.filled_qty,
                price=fill.executed_price,
                commission=fill.commission or 0.0,
                side=side,
                opens=opens,
                stamp=fill.timestamp,
                stop=result.intent.stop_loss,
                take=result.intent.take_profit,
            )
            if not _apply_fill(positions, row):
                skipped.append(pid)
                continue
            trades.append(_trade_row(row))
            cash_delta += _cash_delta(
                _order_side(row.side), row.qty * row.price, row.commission
            )
        self.store.write(
            self.scope,
            replace(
                book,
                account=book.account or "SIM",
                summary=_advanced_summary(book.summary, cash_delta, seed_cash),
                positions=tuple(positions),
                trades=tuple(trades),
            ),
        )
        return tuple(skipped)


def read_sim_account(store: SimBookStore, scope: str) -> AccountBook:
    """The scope's JSON book -> ``AccountBook`` (per-lot, never collapsed).

    Every JSON position row keeps its own ``position_id`` as the lot key: two
    lots of one symbol share a synthetic conid, so a symbol/conid key would
    silently merge them. A row with no symbol or a zero size names no lot and
    is skipped. ``cash`` is the summary's ``totalcashvalue`` when present and
    ``None`` otherwise (the caller falls back to the scope's derived cash).
    """
    book = store.read(scope)
    return AccountBook(
        adapter="sim",
        account=book.account,
        source=str(store.path),
        as_of=pd.Timestamp.now(tz="UTC"),
        lots=tuple(
            lot for row in book.positions if (lot := _account_lot(row)) is not None
        ),
        cash=_summary_field(book.summary, "totalcashvalue"),
        net_liquidation=_summary_field(book.summary, "netliquidation"),
    )


def read_sim_account_flat(store: SimBookStore) -> AccountBook:
    """The whole sim JSON file as one flat account book (no scope to address).

    The sim ACCOUNT book IS this file, so a report with no sim scope (nothing
    written yet) still reads it instead of claiming a broker it never
    consulted. Every scope's lots keep their own ``position_id`` key, so a
    hand-written lot surfaces as a ``foreign`` row; ``cash`` is ``None`` —
    per-scope cash has no single sum to report.
    """
    return AccountBook(
        adapter="sim",
        account="",
        source=str(store.path),
        as_of=pd.Timestamp.now(tz="UTC"),
        lots=tuple(
            lot
            for _, book in store.read_all()
            for row in book.positions
            if (lot := _account_lot(row)) is not None
        ),
        cash=None,
        net_liquidation=None,
    )


def build_account_book(
    store: SimBookStore, request: AdapterBuildRequest
) -> PortfolioState:
    """The sim account book for *request.scope*: ``read_sim_account`` -> state.

    Cash is the JSON summary's ``totalcashvalue`` when present, else the scope's
    own derived number (the store side is the authority on per-scope cash; the
    summary row is what the operator edits). ``initial_capital`` falls back to the
    config's, so a never-written scope reads as a funded flat book.
    """
    account = read_sim_account(store, request.scope)
    cash = (
        account.cash
        if account.cash is not None
        else request.ledger.cash_of(request.scope, request.cfg.initial_capital)
    )
    return book_to_state(
        account.lots,
        BookSeed(
            cash=cash,
            initial_capital=capital_seed(
                request.ledger.initial_capital_of(request.scope),
                request.cfg.initial_capital,
            ),
            as_of=account.as_of,
        ),
    )


def _summary_field(summary: object, key: str) -> float | None:
    """``<key>.amount`` when present, else ``None`` (no such summary row)."""
    if not isinstance(summary, Mapping):
        return None
    total = summary.get(key)
    if not isinstance(total, Mapping):
        return None
    amount = total.get("amount")
    return float(amount) if isinstance(amount, (int, float)) else None


def _summary_cash(summary: object) -> float | None:
    """``totalcashvalue.amount`` when present, else ``None`` (no cash row to use)."""
    return _summary_field(summary, "totalcashvalue")


def _num(value: object, default: float = 0.0) -> float:
    """Best-effort float from a JSON value; garbage -> *default*."""
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip().replace(",", ""))
        except ValueError:
            return default
    return default


def _str(value: object, default: str = "") -> str:
    """Best-effort string from a JSON value; absent -> *default*."""
    return (
        default if value is None else (value if isinstance(value, str) else str(value))
    )


def _account_lot(row: object) -> AccountLot | None:
    """A JSON position row as an ``AccountLot`` (``None`` when it names no lot).

    A row with no symbol/size is skipped: it names a lot we cannot describe, and
    inventing a size would put a phantom position in the book the cycle sizes
    against. ``stop``/``take`` are the lot's advisory levels (``None`` when the
    row carries none), read back so the ratchet gate never widens the resting
    order it compares against.
    """
    if not isinstance(row, Mapping):
        return None
    symbol = _str(row.get("contractDesc") or row.get("symbol") or "")
    qty = _num(row.get("position"))
    price = _num(row.get("avgCost"))
    pid = _str(row.get("position_id"))
    if not symbol or qty == 0.0:
        return None
    side = _str(row.get("side"))
    if not side:
        side = "long" if qty > 0 else "short"
    mark = _freq_opt(row.get("mktPrice"))
    return AccountLot(
        key=pid,
        symbol=symbol,
        side="short" if side == "short" else "long",
        qty=abs(qty),
        avg_cost=price,
        last_price=mark,
        market_value=qty * price,
        stop_loss=_freq_opt(row.get("stop_loss")),
        take_profit=_freq_opt(row.get("take_profit")),
    )


def _freq_opt(value: object) -> float | None:
    """An optional finite positive price from a JSON value (``None`` otherwise)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if float(value) > 0 else None
    if isinstance(value, str):
        try:
            return float(value) if float(value) > 0 else None
        except ValueError:
            return None
    return None


@dataclass(frozen=True)
class _FillRow:
    """One booked fill's row facts, shared by the fold's row/trade builders."""

    pid: str
    symbol: str
    qty: float
    price: float
    commission: float
    side: str
    opens: bool
    stamp: pd.Timestamp
    stop: float | None = None
    take: float | None = None


def _advanced_summary(
    summary_obj: Mapping[str, object], cash_delta: float, seed_cash: float
) -> dict[str, object]:
    """The summary to write back: cash advanced by *cash_delta*.

    A scope whose summary carries no cash row is FUNDED first (``seed_cash``), so
    the broker's cash starts at the config's initial capital, never at zero.
    """
    summary = dict(summary_obj)
    prior = _summary_cash(summary)
    prior_cash = seed_cash if prior is None else prior
    summary["totalcashvalue"] = {"amount": prior_cash + cash_delta, "currency": "USD"}
    return summary


def _apply_fill(positions: list[dict[str, object]], row: _FillRow) -> bool:
    """Apply one fill's position-row change; ``False`` when a close reduced nothing.

    An open upserts the lot (stamping the entry's ADVISORY levels, the sim
    broker's lot-row record); a close reduces it and reports whether a row was
    actually hit (a close on an already-missing account row must not book cash).
    """
    if row.opens:
        _upsert_position(positions, row)
        return True
    return _reduce_position(positions, row)


def _trade_row(row: _FillRow) -> dict[str, object]:
    """The trade row a booked fill appends (``B``/``S`` mirror of the leg side)."""
    return {
        "execution_id": f"{row.pid}:{'open' if row.opens else 'close'}",
        #: ``OrderIntent`` carries no ``order_ref`` (that is minted at the
        #: identity layer per attempt), so the trade row leaves it blank.
        "order_ref": "",
        "symbol": row.symbol,
        "conid": synthetic_conid(row.symbol),
        "side": "B" if row.side == "BUY" else "S",
        "size": row.qty,
        "price": row.price,
        "commission": row.commission,
        "trade_time_r": int(row.stamp.timestamp() * 1000),
        "account": "SIM",
    }


def _order_side(side: str) -> OrderSide:
    """The resolved leg side (``BUY``/``SELL``) as the shared cash rule's enum."""
    return OrderSide.SELL if side == "SELL" else OrderSide.BUY


def _side_of(action: ActionType) -> str:
    """The side an OPEN leg trades: a long BUYS, a short SELLS."""
    return "BUY" if action is ActionType.long else "SELL"


def _close_leg(positions: list[dict[str, object]], pid: str) -> str:
    """The side a close trades, read from the account row it reduces.

    The intent action for a close is just ``close`` (no direction), so the leg is
    the lot's MIRROR: a long lot is closed by a SELL, a short by a BUY. An unknown
    row side falls back to SELL (a long-closing default), never a guess that could
    invert a position.
    """
    for row in positions:
        if row.get("position_id") == pid:
            stored = _str(row.get("side"))
            if stored == "short":
                return "BUY"
            # ``long`` or an unstated side both reduce a positive lot as a SELL.
            return "SELL"
    return "SELL"


def _upsert_position(positions: list[dict[str, object]], row: _FillRow) -> None:
    """Upsert the open position row by ``position_id`` (side, marks, cash price).

    ``row.qty`` is the fill's ABSOLUTE size and ``row.side`` its BUY/SELL
    direction, so a short open is stored as a NEGATIVE ``position`` with
    ``side='short'`` (IBKR's sign convention) — a positive one would read back as
    a long and make an unedited short book report a false divergence.
    ``row.stop``/``row.take`` are the entry's ADVISORY levels, stamped on the lot
    row so a later backstop can tell a lot meant to be protected from one opened
    unprotected by design.
    """
    signed = row.qty if row.side == "BUY" else -row.qty
    fields: dict[str, object] = {
        "conid": synthetic_conid(row.symbol),
        "contractDesc": row.symbol,
        "position": signed,
        "side": "long" if signed > 0 else "short",
        "avgCost": row.price,
        "mktPrice": row.price,
        "currency": "USD",
    }
    if row.stop is not None:
        fields["stop_loss"] = row.stop
    if row.take is not None:
        fields["take_profit"] = row.take
    for stored in positions:
        if stored.get("position_id") == row.pid:
            stored.update(fields)
            return
    positions.append({"position_id": row.pid, **fields})


def _reduce_position(positions: list[dict[str, object]], row: _FillRow) -> bool:
    """Apply a close's fill to its row: SELL reduces, BUY raises the signed size.

    A PARTIAL close therefore leaves the remainder on the book, exactly as our
    fill fold keeps the lot partially open, so the two books still agree.
    Returns ``False`` when no row carries ``row.pid`` (the close reduced nothing).
    """
    for stored in positions:
        if stored.get("position_id") != row.pid:
            continue
        remaining = _num(stored.get("position")) - (
            row.qty if row.side == "SELL" else -row.qty
        )
        stored["position"] = remaining
        if remaining != 0.0:
            stored["side"] = "long" if remaining > 0 else "short"
        return True
    return False


def build_sim_adapter(
    request: AdapterBuildRequest,
    store: SimBookStore | None = None,
) -> SimAdapter:
    """The sim adapter factory (see ``src.live.adapter.resolve_adapter``)."""
    return SimAdapter(
        scope=request.scope,
        config=request.cfg,
        ledger=request.ledger,
        dry_run=request.dry_run,
        log=request.log,
        exchange=default_exchange(),
        store=store if store is not None else SimBookStore(resolve_sim_book_path()),
    )


__all__ = [
    "SimAdapter",
    "build_account_book",
    "build_sim_adapter",
    "read_sim_account",
    "read_sim_account_flat",
]
