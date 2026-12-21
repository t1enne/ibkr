"""Tests for the live cycle engine: freshness gate, run_cycle."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import httpx
import pandas as pd
import pytest
import respx

from src.bt.state import ActionType, FillEvent, PortfolioState, Position
from src.data.db import get_connection
from src.data.ibkr.client import IbkrClient, IbkrClientConfig
from src.exec.refs import scope_tag
from src.live.adapters.ibkr.adapter import build_ibkr_adapter
from src.live.adapters.sim.adapter import SimAdapter, build_sim_adapter
from src.live.adapters.sim.store import SimBook, SimBookStore
from src.live.book import BookOwnership, ownership_table
from src.live.cycle import exit_code_of
from src.live.divergence import book_from_executions, guard_divergence
from src.live.lease import CycleInProgressError
from src.live.ledger import SqliteLedger
from src.live.pipeline import CycleInputs, run_cycle
from src.live.pure import OrderResult, intent_to_signal
from src.live.result import Err, Ok, Result
from src.live.run_once import render_report
from src.live.tests.ledgers import live_ledger
from src.live.types import (
    AdapterBuildRequest,
    FeedError,
    LiveConfig,
    LiveSignal,
    OrderIntent,
    PortfolioSnapshot,
    SignalAction,
)

TS = cast("pd.Timestamp", pd.Timestamp("2024-06-03 15:00"))
OLD = cast("pd.Timestamp", pd.Timestamp("2020-01-01"))

FetchResult = Ok[PortfolioSnapshot, FeedError] | Err[PortfolioSnapshot, FeedError]

#: The default FakeAdapter ownership: IBKR-style fold-derived book.
_FOLD_OWNERSHIP = BookOwnership(kind="fold")
PlaceResult = Ok[OrderResult, FeedError] | Err[OrderResult, FeedError]

CFG = LiveConfig(
    strategy_type="momentum",
    symbols=("AAPL",),
    initial_capital=100_000.0,
    strategy_params={},
    bars=("1d",),
    warmup="1y",
)


def book(*lots: Position) -> PortfolioState:
    grouped: dict[str, list[Position]] = {}
    for pos in lots:
        grouped.setdefault(pos.symbol, []).append(pos)
    return PortfolioState(
        cash=100_000.0,
        positions={sym: tuple(v) for sym, v in grouped.items()},
        trades=(),
        equity_curve=(),
        initial_capital=100_000.0,
    )


def lot(pid: str) -> Position:
    return Position(
        symbol="AAPL",
        qty=10.0,
        entry_price=100.0,
        entry_time=TS,
        stop_loss=None,
        take_profit=None,
        last_price=100.0,
        type=ActionType.long,
        position_id=pid,
    )


def signal(action: SignalAction, qty: float = 0.0) -> LiveSignal:
    return LiveSignal(
        symbol="AAPL",
        action=action,
        score=1.0,
        reasons=(),
        signal_ts=TS,
        price=100.0,
        qty=qty,
    )


def _open_result(pid: str) -> OrderResult:
    """An OK open fill minting ``<pid>:open`` — seeds ownership of *pid*."""
    intent = OrderIntent(
        symbol="AAPL",
        action=ActionType.long,
        qty=10.0,
        ref_price=100.0,
        reason="seed",
    )
    return OrderResult(
        intent=intent,
        fill=FillEvent(
            signal=intent_to_signal(intent, TS),
            filled_qty=10.0,
            executed_price=100.0,
            commission=0.0,
            slippage=0.0,
            timestamp=TS,
        ),
        ok=True,
        position_id=pid,
    )


@dataclass(frozen=True)
class _FakeAdapterOptions:
    """The FakeAdapter knob set (defaults are the fold replay double)."""

    ownership: BookOwnership = _FOLD_OWNERSHIP
    reject: bool = False
    open_pid: str | None = "L1"
    scope: str = "S1"


_FAKE_OPTIONS = _FakeAdapterOptions()


class FakeAdapter:
    """A ``LiveAdapter`` double: scripted book, recorded placements, no real edge.

    ``ownership`` defaults to ``fold`` (the IBKR replay: the book is already
    only our lots); ``ownership_table("sim")`` models the sim account book (which
    may hold lots we never opened, so closes are ledger-scoped and results are
    recorded).
    """

    def __init__(
        self,
        book: PortfolioState,
        options: _FakeAdapterOptions = _FAKE_OPTIONS,
    ) -> None:
        self._book = book
        self.ownership = options.ownership
        self.scope = options.scope
        self.seeded: PortfolioState | None = None
        self.placed: list[OrderIntent] = []
        self.resynced = 0
        self.attested = 0
        self.events: list[str] = []
        self._reject = options.reject
        self._open_pid = options.open_pid

    async def read_book(self) -> FetchResult:
        return Ok(PortfolioSnapshot(self._book, TS))

    async def resync(self) -> Result[tuple[OrderResult, ...], FeedError]:
        self.resynced += 1
        self.events.append("resync")
        return Ok(())

    async def attest_protection(
        self, book: PortfolioState
    ) -> Result[tuple[OrderResult, ...], FeedError]:
        self.attested += 1
        self.events.append("attest")
        return Ok(())

    async def place(self, book: PortfolioState, intent: OrderIntent) -> PlaceResult:
        self.events.append("place")
        self.seeded = book
        self.placed.append(intent)
        if self._reject:
            return Ok(OrderResult(intent=intent, fill=None, ok=False, message="no"))
        fill = FillEvent(
            signal=intent_to_signal(intent, TS),
            filled_qty=intent.qty,
            executed_price=intent.ref_price,
            commission=0.0,
            slippage=0.0,
            timestamp=TS,
        )
        pid = (
            intent.position_id if intent.action is ActionType.close else self._open_pid
        )
        return Ok(OrderResult(intent=intent, fill=fill, ok=True, position_id=pid))

    async def place_cohort(
        self, book: PortfolioState, intents: tuple[OrderIntent, ...]
    ) -> (
        Ok[tuple[OrderResult, ...], FeedError] | Err[tuple[OrderResult, ...], FeedError]
    ):
        results: list[OrderResult] = []
        for intent in intents:
            placed = await self.place(book, intent)
            assert isinstance(placed, Ok)
            results.append(cast("OrderResult", placed.value))
        return Ok(tuple(results))

    async def cancel_order(self, order_id: str) -> Result[None, FeedError]:
        self.events.append("cancel_order")
        return Ok(None)

    async def close(self) -> Ok[None, FeedError]:
        return Ok(None)


class ErrResyncAdapter(FakeAdapter):
    """An adapter whose cycle-start resync returns an ``Err``."""

    async def resync(
        self,
    ) -> Err[tuple[OrderResult, ...], FeedError]:
        self.resynced += 1
        return Err(FeedError(kind="transport", message="open_orders failed"))


class ErrCohortAdapter(FakeAdapter):
    """An adapter whose cohort placement fails at the cohort level (a port-level Err)."""

    async def place_cohort(
        self, book: PortfolioState, intents: tuple[OrderIntent, ...]
    ) -> Err[tuple[OrderResult, ...], FeedError]:
        return Err(FeedError(kind="transport", message="cohort refused"))


def make_candle_db(path: Path, ticker: str | None, ts: pd.Timestamp | None) -> None:
    """A minimal candle table with one row (``None`` -> an empty universe DB)."""
    con = get_connection(path)
    con.execute("CREATE TABLE candle (ticker TEXT, timestamp INTEGER)")
    if ticker is not None and ts is not None:
        con.execute(
            "INSERT INTO candle VALUES (?,?)", (ticker, int(ts.timestamp() * 1000))
        )
    con.commit()
    con.close()


def _source_fn(acts: tuple[tuple[SignalAction, float], ...]):
    def _f(
        path: str,
        max_age: int | None = None,
        *,
        book: PortfolioState | None = None,
    ) -> tuple[LiveSignal, ...]:
        return tuple(signal(a, q) for a, q in acts)

    return _f


LONG_10: tuple[tuple[SignalAction, float], ...] = (("long", 10.0),)
CLOSE: tuple[tuple[SignalAction, float], ...] = (("close", 0.0),)


# --- freshness gate ---------------------------------------------------------


# --- run_cycle --------------------------------------------------------------


@pytest.mark.asyncio
async def test_sim_ownership_survives_a_config_hash_change(tmp_path: Path) -> None:
    # A parameter edit changes the config-hash strategy_id, but ownership is the
    # stable scope: the earlier lot stays closable (never HOLD-forever).
    db = tmp_path / "c.sqlite"
    make_candle_db(db, "AAPL", TS)
    ledger = live_ledger(tmp_path / "l.sqlite")
    ledger.record_results("momentum", (_open_result("L1"),), TS)

    report = await run_cycle(
        CycleInputs(
            config=CFG,
            adapter=FakeAdapter(
                book(lot("L1")),
                replace(_FAKE_OPTIONS, ownership=ownership_table("sim")),
            ),
            ledger=ledger,
            strategy_id="hash-after-edit",
            scope="momentum",
            config_path="x.json",
            now=TS,
            db_path=db,
            signal_source=_source_fn(CLOSE),
        )
    )

    assert [i.position_id for i in report.intents] == ["L1"]


@pytest.mark.asyncio
async def test_run_cycle_refuses_when_a_cycle_lease_is_held(tmp_path: Path) -> None:
    # A cron overlap / racing human run must refuse to start, not both place.
    db = tmp_path / "c.sqlite"
    make_candle_db(db, "AAPL", TS)
    ledger = live_ledger(tmp_path / "l.sqlite")

    with ledger.cycle_lease("S1"), pytest.raises(CycleInProgressError):
        await run_cycle(
            CycleInputs(
                config=CFG,
                adapter=FakeAdapter(book()),
                ledger=ledger,
                strategy_id="S1",
                scope="S1",
                config_path="x.json",
                now=TS,
                db_path=db,
                signal_source=_source_fn(LONG_10),
            )
        )


@pytest.mark.asyncio
async def test_dry_run_takes_no_lease(tmp_path: Path) -> None:
    # A read-only run must never be blocked by a live cycle holding the lease.
    db = tmp_path / "c.sqlite"
    make_candle_db(db, "AAPL", TS)
    ledger = live_ledger(tmp_path / "l.sqlite")

    with ledger.cycle_lease("S1"):
        report = await run_cycle(
            CycleInputs(
                config=CFG,
                adapter=FakeAdapter(book()),
                ledger=ledger,
                strategy_id="S1",
                scope="S1",
                config_path="x.json",
                now=TS,
                db_path=db,
                dry_run=True,
                signal_source=_source_fn(LONG_10),
            )
        )

    assert [i.action for i in report.intents] == [ActionType.long]


@pytest.mark.asyncio
async def test_pre_place_runs_inside_lease_before_placement(
    tmp_path: Path,
) -> None:
    """Cat 6: ``pre_place`` runs under the cycle lease; raising places nothing."""
    from src.live.cycle import BotLiveRefusal

    db = tmp_path / "c.sqlite"
    make_candle_db(db, "AAPL", TS)
    ledger = live_ledger(tmp_path / "l.sqlite")
    adapter = FakeAdapter(book())
    held: list[bool] = []

    def guard() -> None:
        try:
            with SqliteLedger(tmp_path / "l.sqlite").cycle_lease("S1"):
                held.append(False)
        except CycleInProgressError:
            held.append(True)
        raise BotLiveRefusal("bot appeared")

    with pytest.raises(BotLiveRefusal, match="bot appeared"):
        await run_cycle(
            CycleInputs(
                config=CFG,
                adapter=adapter,
                ledger=ledger,
                strategy_id="S1",
                scope="S1",
                config_path="x.json",
                now=TS,
                db_path=db,
                signal_source=_source_fn(LONG_10),
                pre_place=guard,
            )
        )
    assert held == [True]
    assert adapter.placed == []


@pytest.mark.asyncio
async def test_sim_unnamed_open_records_nothing(tmp_path: Path) -> None:
    # A lot the broker did not name can never be targeted by a close: not owned.
    db = tmp_path / "c.sqlite"
    make_candle_db(db, "AAPL", TS)
    ledger = live_ledger(tmp_path / "l.sqlite")

    report = await run_cycle(
        CycleInputs(
            config=CFG,
            adapter=FakeAdapter(
                book(),
                replace(_FAKE_OPTIONS, ownership=ownership_table("sim"), open_pid=None),
            ),
            ledger=ledger,
            strategy_id="S1",
            scope="S1",
            config_path="x.json",
            now=TS,
            db_path=db,
            signal_source=_source_fn(LONG_10),
        )
    )

    assert report.results[0].ok
    assert ledger.ownership_of("S1").lot_ids == frozenset()


@respx.mock
@pytest.mark.asyncio
async def test_ibkr_cycle_book_is_fold_derived_not_the_account_book(
    tmp_path: Path,
) -> None:
    """IBKR's cycle book is our fill fold; the account positions are not the book.

    The account here holds a DIFFERENT size on our conid plus a foreign lot, so
    feeding the account book into the cycle would change both the symbol set and
    our lot size. The read must return only the fold's AAPL lot, agreeing with
    the stored fills.
    """
    base = "https://localhost:5000/v1/api/"
    scope = "ibkr_cycle_fold_aaaa1111"
    respx.get(f"{base}portfolio/DU1/summary").mock(
        return_value=httpx.Response(
            200,
            json={
                "netliquidation": {"amount": 50000.0},
                "totalcashvalue": {"amount": 40000.0},
            },
        )
    )
    respx.post(f"{base}portfolio/DU1/positions/invalidate").mock(
        return_value=httpx.Response(200, json={})
    )
    respx.get(f"{base}portfolio/DU1/positions/0").mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "acctId": "DU1",
                    "conid": 265598,
                    "contractDesc": "AAPL",
                    "position": 4,
                    "avgCost": 99.0,
                    "mktPrice": 101.0,
                    "currency": "USD",
                },
                {
                    "acctId": "DU1",
                    "conid": 999,
                    "contractDesc": "GOOG",
                    "position": 20,
                    "avgCost": 50.0,
                    "mktPrice": 51.0,
                    "currency": "USD",
                },
            ],
        )
    )
    respx.get(f"{base}iserver/account/trades").mock(
        return_value=httpx.Response(
            200,
            json=[
                {
                    "execution_id": "e1",
                    "order_id": "o1",
                    "order_ref": f"{scope_tag(scope)}-1a2b3c4d",
                    "conid": 265598,
                    "symbol": "AAPL",
                    "side": "B",
                    "size": 10,
                    "price": 100.0,
                    "commission": 1.0,
                    "trade_time_r": 1704191400000,
                }
            ],
        )
    )
    ledger = live_ledger(tmp_path / "l.sqlite")
    client = IbkrClient(IbkrClientConfig(base_url=base, account="DU1"))
    adapter = build_ibkr_adapter(
        AdapterBuildRequest(
            cfg=CFG,
            scope=scope,
            ledger=ledger,
            dry_run=False,
            log=lambda _m: None,
        ),
        client,
    )
    try:
        fetched = await adapter.read_book()
    finally:
        await client.aclose()

    assert isinstance(fetched, Ok)
    snapshot = cast("PortfolioSnapshot", fetched.value)
    assert list(snapshot.portfolio.positions) == ["AAPL"]
    (position,) = snapshot.portfolio.positions["AAPL"]
    assert (position.position_id, position.qty) == ("265598", 10.0)
    assert "GOOG" not in snapshot.portfolio.positions
    ours = book_from_executions(ledger.executions_of(scope))
    assert guard_divergence(ours, snapshot.portfolio) == ()


@pytest.mark.asyncio
async def test_sim_rejected_close_records_nothing(tmp_path: Path) -> None:
    # A rejected close records NOTHING: the lot stays owned for a later cycle.
    db = tmp_path / "c.sqlite"
    make_candle_db(db, "AAPL", TS)
    ledger = live_ledger(tmp_path / "l.sqlite")
    ledger.record_results("S1", (_open_result("L1"),), TS)

    await run_cycle(
        CycleInputs(
            config=CFG,
            adapter=FakeAdapter(
                book(lot("L1")),
                replace(_FAKE_OPTIONS, ownership=ownership_table("sim"), reject=True),
            ),
            ledger=ledger,
            strategy_id="S1",
            scope="S1",
            config_path="x.json",
            now=TS,
            db_path=db,
            signal_source=_source_fn(CLOSE),
        )
    )

    assert ledger.ownership_of("S1").lot_ids == frozenset({"L1"})


@pytest.mark.asyncio
async def test_dry_run_writes_nothing(tmp_path: Path) -> None:
    """A read-only cycle writes NOTHING — not a row, not a byte of schema.

    Deliberately bound to an UNMIGRATED file: the ledger owns no DDL at all, so
    even a dry run against a virgin path must leave ``sqlite_master`` empty and
    read the missing tables as an empty book.
    """
    db = tmp_path / "c.sqlite"
    make_candle_db(db, "AAPL", TS)
    ledger_path = tmp_path / "l.sqlite"
    ledger = SqliteLedger(ledger_path)
    adapter = FakeAdapter(book())

    report = await run_cycle(
        CycleInputs(
            config=CFG,
            adapter=adapter,
            ledger=ledger,
            strategy_id="S1",
            scope="S1",
            config_path="x.json",
            now=TS,
            db_path=db,
            dry_run=True,
            signal_source=_source_fn(LONG_10),
        )
    )

    assert [i.action for i in report.intents] == [ActionType.long]
    assert report.results == ()
    assert adapter.placed == []
    with get_connection(ledger_path) as con:
        tables = {
            r[0]
            for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    assert tables == set()  # no DDL written on a dry run


@pytest.mark.asyncio
async def test_run_cycle_cohort_error_is_surfaced_not_silently_empty(
    tmp_path: Path,
) -> None:
    """A cohort-level ``Err`` must reach the report, not read as "0 orders" (M1)."""
    db = tmp_path / "c.sqlite"
    make_candle_db(db, "AAPL", TS)
    ledger = live_ledger(tmp_path / "l.sqlite")

    report = await run_cycle(
        CycleInputs(
            config=CFG,
            adapter=ErrCohortAdapter(book()),
            ledger=ledger,
            strategy_id="S1",
            scope="S1",
            config_path="x.json",
            now=TS,
            db_path=db,
            signal_source=_source_fn(LONG_10),
        )
    )

    assert report.results == ()
    assert report.placement_error is not None
    assert report.placement_error.kind == "transport"
    assert "cohort refused" in report.placement_error.message


@pytest.mark.asyncio
async def test_dry_run_never_resyncs(tmp_path: Path) -> None:
    # resync persists state, which a read-only run must not do.
    db = tmp_path / "c.sqlite"
    make_candle_db(db, "AAPL", TS)
    ledger = live_ledger(tmp_path / "l.sqlite")
    adapter = FakeAdapter(book())

    await run_cycle(
        CycleInputs(
            config=CFG,
            adapter=adapter,
            ledger=ledger,
            strategy_id="S1",
            scope="S1",
            config_path="x.json",
            now=TS,
            db_path=db,
            dry_run=True,
            signal_source=_source_fn(LONG_10),
        )
    )

    assert adapter.resynced == 0


# --- the real sim adapter through the cycle (the seam, end to end) ----------


def _sim_adapter(
    ledger: SqliteLedger,
    scope: str,
    store: SimBookStore,
) -> SimAdapter:
    return build_sim_adapter(
        AdapterBuildRequest(
            cfg=CFG,
            scope=scope,
            ledger=ledger,
            dry_run=False,
            log=lambda _m: None,
        ),
        store=store,
    )


@pytest.mark.asyncio
async def test_a_sim_close_settles_and_leaves_the_book_flat(tmp_path: Path) -> None:
    """A close through the adapter+ledger round trip empties the book."""
    db = tmp_path / "c.sqlite"
    make_candle_db(db, "AAPL", TS)
    ledger = live_ledger(tmp_path / "l.sqlite")
    scope = "sim_momentum_1a2b3c4d"
    store = SimBookStore(tmp_path / "sim.json")

    await run_cycle(
        CycleInputs(
            config=CFG,
            adapter=_sim_adapter(ledger, scope, store),
            ledger=ledger,
            strategy_id="S1",
            scope=scope,
            config_path="x.json",
            now=TS,
            db_path=db,
            signal_source=_source_fn(LONG_10),
        )
    )
    assert ledger.ownership_of(scope).lot_ids != frozenset()

    closed = await run_cycle(
        CycleInputs(
            config=CFG,
            adapter=_sim_adapter(ledger, scope, store),
            ledger=ledger,
            strategy_id="S1",
            scope=scope,
            config_path="x.json",
            now=TS,
            db_path=db,
            signal_source=_source_fn(CLOSE),
        )
    )

    assert [i.action for i in closed.intents] == [ActionType.close]
    assert [r.ok for r in closed.results] == [True]
    assert ledger.ownership_of(scope).lot_ids == frozenset()


@pytest.mark.asyncio
async def test_a_second_cycle_on_the_same_scope_is_refused(tmp_path: Path) -> None:
    """The lease is PER SCOPE: one scope refuses a concurrent cycle."""
    db = tmp_path / "c.sqlite"
    make_candle_db(db, "AAPL", TS)
    ledger = live_ledger(tmp_path / "l.sqlite")

    with ledger.cycle_lease("sim_a_1"), pytest.raises(CycleInProgressError):
        await run_cycle(
            CycleInputs(
                config=CFG,
                adapter=_sim_adapter(
                    ledger, "sim_a_1", SimBookStore(tmp_path / "s.json")
                ),
                ledger=ledger,
                strategy_id="S1",
                scope="sim_a_1",
                config_path="x.json",
                now=TS,
                db_path=db,
                signal_source=_source_fn(LONG_10),
            )
        )


@pytest.mark.asyncio
async def test_a_hand_edited_account_lot_is_a_divergence_and_unsafe(
    tmp_path: Path,
) -> None:
    """The sim divergence path: our fill fold vs the JSON account book disagree.

    A human editing the JSON book (here: opening a lot the fills do not explain)
    must surface as a report ``Divergence`` and make the cycle unsafe. Silently
    adopting the edit would re-size onto a book we cannot explain.
    """
    db = tmp_path / "c.sqlite"
    make_candle_db(db, "AAPL", TS)
    ledger = live_ledger(tmp_path / "l.sqlite")
    scope = "sim_momentum_1a2b3c4d"
    store = SimBookStore(tmp_path / "sim.json")
    # An account lot with NO fill behind it (the edit a human makes).
    store.write(
        scope,
        SimBook(
            account="SIM",
            positions=(
                {
                    "conid": 265598,
                    "position_id": "HAND_1",
                    "contractDesc": "AAPL",
                    "position": 5.0,
                    "avgCost": 100.0,
                    "mktPrice": 100.0,
                    "currency": "USD",
                },
            ),
        ),
    )

    report = await run_cycle(
        CycleInputs(
            config=CFG,
            adapter=_sim_adapter(ledger, scope, store),
            ledger=ledger,
            strategy_id="S1",
            scope=scope,
            config_path="x.json",
            now=TS,
            db_path=db,
            signal_source=_source_fn(CLOSE),
        )
    )

    assert [d.position_id for d in report.divergences] == ["HAND_1"]
    assert report.divergences[0].kind == "missing_ours"
    assert report.is_unsafe()


@pytest.mark.asyncio
async def test_agreeing_books_report_no_divergence(tmp_path: Path) -> None:
    """A cycle whose fills explain its account rows is clean."""
    db = tmp_path / "c.sqlite"
    make_candle_db(db, "AAPL", TS)
    ledger = live_ledger(tmp_path / "l.sqlite")
    scope = "sim_momentum_1a2b3c4d"
    store = SimBookStore(tmp_path / "sim.json")

    first = await run_cycle(
        CycleInputs(
            config=CFG,
            adapter=_sim_adapter(ledger, scope, store),
            ledger=ledger,
            strategy_id="S1",
            scope=scope,
            config_path="x.json",
            now=TS,
            db_path=db,
            signal_source=_source_fn(LONG_10),
        )
    )
    second = await run_cycle(
        CycleInputs(
            config=CFG,
            adapter=_sim_adapter(ledger, scope, store),
            ledger=ledger,
            strategy_id="S1",
            scope=scope,
            config_path="x.json",
            now=TS,
            db_path=db,
            signal_source=_source_fn(LONG_10),
        )
    )

    assert first.divergences == ()
    assert second.divergences == ()
    assert not second.is_unsafe()


CLOSED = cast("pd.Timestamp", pd.Timestamp("2024-06-02 12:00", tz="UTC"))


@pytest.mark.asyncio
async def test_closed_venue_skips_placement_and_exits_clean(tmp_path: Path) -> None:
    db = tmp_path / "c.sqlite"
    make_candle_db(db, "AAPL", CLOSED)
    ledger = live_ledger(tmp_path / "l.sqlite")
    adapter = FakeAdapter(book())

    report = await run_cycle(
        CycleInputs(
            config=CFG,
            adapter=adapter,
            ledger=ledger,
            strategy_id="S1",
            scope="S1",
            config_path="x.json",
            now=CLOSED,
            db_path=db,
            signal_source=_source_fn(LONG_10),
        )
    )

    assert [i.symbol for i in report.intents] == ["AAPL"]
    assert adapter.placed == []
    assert "place" not in adapter.events
    assert report.results == ()
    assert [s.intent.symbol for s in report.skipped] == ["AAPL"]
    assert "venue closed" in report.skipped[0].reason
    assert report.skipped[0].next_open == pd.Timestamp("2024-06-03 13:30", tz="UTC")
    assert not report.is_unsafe()
    assert exit_code_of(report, False) == 0
    assert "AAPL" in render_report(report, "text", "S1")
    doc = json.loads(render_report(report, "json", "S1"))
    assert doc["skipped"][0]["symbol"] == "AAPL"
    assert "venue closed" in doc["skipped"][0]["reason"]


@pytest.mark.asyncio
async def test_allow_oth_bypasses_closed_venue_precheck(tmp_path: Path) -> None:
    db = tmp_path / "c.sqlite"
    make_candle_db(db, "AAPL", CLOSED)
    ledger = live_ledger(tmp_path / "l.sqlite")
    adapter = FakeAdapter(book())

    report = await run_cycle(
        CycleInputs(
            config=CFG,
            adapter=adapter,
            ledger=ledger,
            strategy_id="S1",
            scope="S1",
            config_path="x.json",
            now=CLOSED,
            db_path=db,
            signal_source=_source_fn(LONG_10),
            allow_oth=True,
        )
    )

    assert [p.symbol for p in adapter.placed] == ["AAPL"]
    assert report.skipped == ()
    assert [r.ok for r in report.results] == [True]


@pytest.mark.asyncio
async def test_venue_precheck_is_per_symbol_not_one_global_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ts = cast("pd.Timestamp", pd.Timestamp("2026-04-06 15:00", tz="UTC"))
    db = tmp_path / "c.sqlite"
    make_candle_db(db, "AAPL", ts)
    con = get_connection(db)
    con.execute(
        "INSERT INTO candle VALUES (?,?)", ("ENI.MI", int(ts.timestamp() * 1000))
    )
    con.commit()
    con.close()
    monkeypatch.setattr(
        "src.live.pipeline.market_for_ticker",
        lambda symbol: {"AAPL": "SMART", "ENI.MI": "BVME"}.get(symbol),
    )
    cfg = LiveConfig(
        strategy_type="momentum",
        symbols=("AAPL", "ENI.MI"),
        initial_capital=100_000.0,
        strategy_params={},
        bars=("1d",),
        warmup="1y",
    )

    def source(
        config_path: str,
        max_age_days: int | None = None,
        *,
        book: PortfolioState | None = None,
    ) -> tuple[LiveSignal, ...]:
        return tuple(
            LiveSignal(
                symbol=symbol,
                action="long",
                score=1.0,
                reasons=(),
                signal_ts=ts,
                price=100.0,
                qty=10.0,
            )
            for symbol in ("AAPL", "ENI.MI")
        )

    ledger = live_ledger(tmp_path / "l.sqlite")
    adapter = FakeAdapter(book())
    report = await run_cycle(
        CycleInputs(
            config=cfg,
            adapter=adapter,
            ledger=ledger,
            strategy_id="S1",
            scope="S1",
            config_path="x.json",
            now=ts,
            db_path=db,
            signal_source=source,
        )
    )

    assert [p.symbol for p in adapter.placed] == ["AAPL"]
    assert [s.intent.symbol for s in report.skipped] == ["ENI.MI"]
    assert report.skipped[0].market == "BVME"
    assert report.skipped[0].next_open == pd.Timestamp("2026-04-07 07:00", tz="UTC")
    assert not report.is_unsafe()


pytestmark = pytest.mark.db
