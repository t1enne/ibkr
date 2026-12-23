"""db-level guarantees of the per-scope sqlite book ledger: atomicity, lease, merge."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import pandas as pd
import peewee
import pytest

from src.bt.state import ActionType, FillEvent
from src.data.db import get_connection
from src.exec.refs import scope_tag
from src.exec.types import OrderSide
from src.live.adapters.ibkr.trades import Execution, StrategyBook, reconcile
from src.live.lease import CycleInProgressError
from src.live.ledger import BookSave, LedgerReadError, SqliteLedger
from src.live.pure import OrderResult, intent_to_signal
from src.live.tests.env import tables_of
from src.live.tests.fakes import book as _fakes_book
from src.live.tests.fakes import lot as _fakes_lot
from src.live.tests.ledgers import SeedSpec, live_ledger, seed_strategy
from src.live.types import OrderIntent

pytestmark = pytest.mark.db

TS = cast("pd.Timestamp", pd.Timestamp("2024-06-03T15:00:00Z"))
OLD = cast("pd.Timestamp", pd.Timestamp("2020-01-01T15:00:00Z"))


@pytest.fixture
def ledger(tmp_path: Path) -> SqliteLedger:
    return live_ledger(tmp_path / "ledger.sqlite")


@dataclass(frozen=True)
class _ExecSpec:
    """The execution fixture defaults (tests replace only their deltas)."""

    conid: int = 265598
    side: OrderSide = OrderSide.BUY
    qty: float = 10.0
    price: float = 100.0
    scope: str = "S1"
    ts: pd.Timestamp = TS


_EXEC = _ExecSpec()


def _exec(execution_id: str, spec: _ExecSpec = _EXEC) -> Execution:
    return Execution(
        execution_id=execution_id,
        order_id="o" + execution_id,
        order_ref=f"{scope_tag(spec.scope)}-1a2b3c4d",
        conid=spec.conid,
        symbol="AAPL",
        side=spec.side,
        qty=spec.qty,
        price=spec.price,
        commission=1.0,
        ts=spec.ts,
    )


def test_constructing_a_ledger_writes_no_ddl(tmp_path: Path) -> None:
    # A --dry-run must write nothing, including no schema.
    db = tmp_path / "fresh.sqlite"
    SqliteLedger(db)
    assert tables_of(db) == set()


def test_a_write_on_an_unmigrated_file_fails_loud_and_writes_no_ddl(
    tmp_path: Path,
) -> None:
    """The schema is ``ibkr db migrate``'s job: the ledger never builds one."""
    db = tmp_path / "unmigrated.sqlite"
    ledger = SqliteLedger(db)
    with pytest.raises(peewee.OperationalError, match="live_strategy"):
        seed_strategy(ledger, SeedSpec("S1", 1000.0, "h", "n"))
    assert tables_of(db) == set()


@pytest.mark.parametrize(
    ("ddl", "read"),
    [
        ("live_execution (scope TEXT, wrong INTEGER)", lambda led: led.load_book("S1")),
        (
            "live_strategy (scope TEXT, wrong INTEGER)",
            lambda led: led.cash_of("S1", 1000.0),
        ),
        ("live_execution (wrong INTEGER)", lambda led: led.scopes_of_store()),
        (
            "live_strategy (scope TEXT, wrong INTEGER)",
            lambda led: led.strategies_of("S1"),
        ),
    ],
    ids=["load_book", "cash_of", "scopes_of_store", "strategies_of"],
)
def test_a_shape_drifted_table_fails_loud_never_reads_as_empty(
    tmp_path: Path, ddl: str, read
) -> None:
    """Only a MISSING table is skipped; a drifted one must fail loudly.

    A table that exists but cannot be read must NOT read as an empty book: an
    empty book is "flat" downstream, i.e. re-open everything.
    """
    db = tmp_path / "drift.sqlite"
    with get_connection(db) as con:
        con.execute(f"CREATE TABLE {ddl}")
    with pytest.raises(LedgerReadError):
        read(SqliteLedger(db))


def test_cycle_lease_refuses_a_second_holder(tmp_path: Path) -> None:
    # A cron overlap / racing human run must REFUSE, not both place off one book.
    path = tmp_path / "l.sqlite"
    with (
        SqliteLedger(path).cycle_lease(),
        pytest.raises(CycleInProgressError),
        SqliteLedger(path).cycle_lease(),
    ):
        pass


def test_cycle_lease_releases_on_exit(tmp_path: Path) -> None:
    # The kernel drops the flock when the block ends, so a later cycle re-acquires.
    path = tmp_path / "l.sqlite"
    with SqliteLedger(path).cycle_lease():
        pass
    with SqliteLedger(path).cycle_lease():
        pass


def test_save_then_load_round_trips_one_row(ledger: SqliteLedger) -> None:
    ex = _exec("e1")
    book, _ = reconcile("S1", (ex,), StrategyBook())
    ledger.save_book(
        BookSave(scope="S1", book=book, executions=(ex,), initial_capital=100_000.0)
    )

    loaded = ledger.load_book("S1")
    assert len(loaded.rows) == 1
    assert loaded.rows[0].conid == 265598
    assert loaded.applied == frozenset({"e1"})
    assert loaded.rows[0].opened_at == TS


def test_scopes_do_not_leak(ledger: SqliteLedger) -> None:
    a = _exec("e1", replace(_EXEC, scope="alpha", conid=1))
    b = _exec("e2", replace(_EXEC, scope="beta", conid=2))
    abook, _ = reconcile("alpha", (a,), StrategyBook())
    bbook, _ = reconcile("beta", (b,), StrategyBook())
    ledger.save_book(
        BookSave(scope="alpha", book=abook, executions=(a,), initial_capital=1000.0)
    )
    ledger.save_book(
        BookSave(scope="beta", book=bbook, executions=(b,), initial_capital=2000.0)
    )
    assert {r.conid for r in ledger.load_book("alpha").rows} == {1}
    assert {r.conid for r in ledger.load_book("beta").rows} == {2}


def test_the_executions_book_refuses_a_non_conid_row(ledger: SqliteLedger) -> None:
    """A sim lot in the IBKR book is a LOUD failure, never a silently-missing lot."""
    ledger.record_results("S1", (_open_result("AAPL_1"),), TS)
    with pytest.raises(LedgerReadError):
        ledger.load_book("S1")


def test_two_ledgers_on_two_paths_do_not_retarget_each_other(tmp_path: Path) -> None:
    # peewee binds a model at CLASS level, so a single module-global database let a
    # second SqliteLedger silently retarget the first's connection (writes landing
    # in the wrong file, or a half-created schema). Each instance owns its db now.
    a = live_ledger(tmp_path / "a.sqlite")
    seed_strategy(a, SeedSpec("S1", 111.0, "h", "n"))
    b = live_ledger(tmp_path / "b.sqlite")
    seed_strategy(b, SeedSpec("S1", 222.0, "h", "n"))
    seed_strategy(a, SeedSpec("S2", 333.0, "h", "n"))  # a still writes to its OWN file

    assert a.initial_capital_of("S1") == 111.0
    assert b.initial_capital_of("S1") == 222.0
    assert a.initial_capital_of("S2") == 333.0
    assert b.initial_capital_of("S2") == 0.0  # b never saw a's later write


def test_a_later_ensure_strategy_never_resets_the_cash_seed(
    ledger: SqliteLedger,
) -> None:
    """The FIRST write seeds ``initial_capital``; a later cycle keeps it (plan §4)."""
    seed_strategy(ledger, SeedSpec("S1", 1000.0, "h1", "first"))
    seed_strategy(ledger, SeedSpec("S1", 9999.0, "h2", "second"))  # a config edit

    assert ledger.initial_capital_of("S1") == 1000.0
    (audit,) = ledger.strategies_of("S1")
    assert audit.strategy_id == "h2" and audit.name == "second"  # audit advances


def test_touch_cycle_stamps_the_scope_row(ledger: SqliteLedger) -> None:
    seed_strategy(ledger, SeedSpec("S1", 1000.0, "h", "n"))
    ledger.touch_cycle("S1", TS)
    (audit,) = ledger.strategies_of("S1")
    assert audit.last_cycle_at == TS


def _result(pid: str | None, intent: OrderIntent, *, price: float) -> OrderResult:
    return OrderResult(
        intent=intent,
        fill=FillEvent(
            signal=intent_to_signal(intent, TS),
            filled_qty=10.0,
            executed_price=price,
            commission=1.0,
            slippage=0.0,
            timestamp=TS,
        ),
        ok=True,
        position_id=pid,
    )


def _open_result(pid: str = "L1") -> OrderResult:
    return _result(
        pid,
        OrderIntent(
            symbol="AAPL",
            action=ActionType.long,
            qty=10.0,
            ref_price=100.0,
            reason="test",
        ),
        price=100.0,
    )


def _close_result(pid: str = "L1", *, price: float = 110.0) -> OrderResult:
    intent = OrderIntent(
        symbol="AAPL",
        action=ActionType.close,
        qty=10.0,
        ref_price=price,
        reason="test",
        position_id=pid,
    )
    # The close's leg side is the lot's MIRROR, which ``intent_to_signal`` reads
    # off the book; build the long lot the close targets so it sells, not buys.
    book = _fakes_book(_fakes_lot(pid), cash=0.0)
    return OrderResult(
        intent=intent,
        fill=FillEvent(
            signal=intent_to_signal(intent, TS, book),
            filled_qty=10.0,
            executed_price=price,
            commission=1.0,
            slippage=0.0,
            timestamp=TS,
        ),
        ok=True,
        position_id=None,
    )


def test_record_results_applies_every_write_of_a_cycle_atomically(
    ledger: SqliteLedger,
) -> None:
    """One cycle's results land TOGETHER: the caller never sees a half-cycle."""
    ledger.record_results("S1", (_open_result("L1"),), TS)
    _refuse_insert(ledger, "L2:close")
    with pytest.raises(peewee.IntegrityError):
        ledger.record_results("S1", (_open_result("L2"), _close_result("L2")), TS)
    assert ledger.ownership_of("S1").lot_ids == frozenset({"L1"})
    assert {r.execution_id for r in ledger.executions_of("S1")} == {"L1:open"}


def _refuse_insert(ledger: SqliteLedger, execution_id: str) -> None:
    """Make the store ABORT any insert of *execution_id* (a mid-batch failure)."""
    con = get_connection(ledger.db_path)
    try:
        con.execute(
            "CREATE TRIGGER refuse_mid_cycle BEFORE INSERT ON live_execution"
            f" WHEN NEW.execution_id = '{execution_id}'"
            " BEGIN SELECT RAISE(ABORT, 'forced mid-cycle failure'); END"
        )
        con.commit()
    finally:
        con.close()


def test_re_running_the_same_results_changes_nothing(ledger: SqliteLedger) -> None:
    """IGNORE keeps a re-applied cycle idempotent (a re-run is a no-op)."""
    results = (_open_result("L1"), _close_result("L1"))
    ledger.record_results("S1", results, TS)
    before = ledger.executions_of("S1")
    ledger.record_results("S1", results, TS)
    assert ledger.executions_of("S1") == before
    assert len(ledger.executions_of("S1")) == 2  # entry + exit, no duplicates


def test_a_round_trip_leaves_one_closed_book_row(ledger: SqliteLedger) -> None:
    """The derived book keeps ONE row for a round trip, at net zero and closed."""
    ledger.record_results("S1", (_open_result("265598"),), TS)
    assert ledger.ownership_of("S1").lot_ids == frozenset({"265598"})
    ledger.record_results("S1", (_close_result("265598"),), TS)

    assert ledger.ownership_of("S1").lot_ids == frozenset()
    (row,) = ledger.load_book("S1").rows
    assert row.qty == 0.0 and row.closed_at is not None


def test_booked_net_serves_conids_and_etoro_pids_across_scopes(
    ledger: SqliteLedger,
) -> None:
    """One lot-id method sums signed fills over every scope, no int conversion."""
    ledger.record_results(
        "S1", (_open_result("265598"), _open_result("etoro:910000001")), TS
    )
    ledger.record_results("S2", (_open_result("265598"),), TS)

    assert ledger.booked_net("265598") == 20.0
    assert ledger.booked_net("etoro:910000001") == 10.0
    assert ledger.booked_net("absent") == 0.0
