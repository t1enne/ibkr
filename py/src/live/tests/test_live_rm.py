"""Critical-path tests for ``ibkr live rm`` and the ``live pf`` scope filter."""

from __future__ import annotations

from typing import cast

import pandas as pd
import pytest
from click.testing import CliRunner, Result

from src.bot.registry import write_pid_row
from src.live import cli as live_cli
from src.live.ledger import BookSave, SqliteLedger
from src.live.pf import scope_holds_positions
from src.live.ports import LifeStamp
from src.live.tests.env import LivePaths, held_bot_lock
from src.live.tests.ledgers import SeedSpec, seed_strategy
from src.live.types import Execution, OrderSide, StrategyBook

_TS: pd.Timestamp = cast(pd.Timestamp, pd.Timestamp("2024-06-03T15:00:00Z"))
_OPEN_SCOPE = "ibkr_open_aaaa1111"
_FLAT_SCOPE = "ibkr_flat_bbbb2222"


def _fill(execution_id: str, *, opening: bool, lot: int = 265598) -> Execution:
    """One broker fill; ``opening`` buys the lot, otherwise sells it flat."""
    qty = 10.0
    return Execution(
        execution_id=execution_id,
        order_id=f"o{execution_id}",
        order_ref="",
        conid=lot,
        symbol="AAPL",
        side=OrderSide.BUY if opening else OrderSide.SELL,
        qty=qty,
        price=100.0,
        commission=1.0,
        ts=_TS,
    )


def _seed(ledger: SqliteLedger) -> None:
    """Two scopes: one holding an OPEN lot, one whose fills net to zero."""
    seed_strategy(ledger, SeedSpec(_OPEN_SCOPE, 50000.0, "audit1", "open_strat"))
    ledger.save_book(
        BookSave(
            scope=_OPEN_SCOPE,
            book=StrategyBook(applied=frozenset({"e1"})),
            executions=(_fill("e1", opening=True),),
            initial_capital=50000.0,
        )
    )
    seed_strategy(ledger, SeedSpec(_FLAT_SCOPE, 50000.0, "audit2", "flat_strat"))
    ledger.save_book(
        BookSave(
            scope=_FLAT_SCOPE,
            book=StrategyBook(applied=frozenset({"e2", "e3"})),
            executions=(_fill("e2", opening=True), _fill("e3", opening=False)),
            initial_capital=50000.0,
        )
    )


@pytest.fixture()
def book(live_env: LivePaths) -> SqliteLedger:
    """A migrated live book on the env-resolved temp file, holding both scopes."""
    ledger = SqliteLedger(live_env.live_db)
    _seed(ledger)
    return ledger


def _rm(*args: str) -> Result:
    return CliRunner().invoke(live_cli.live_rm, list(args))


# --- (a) the ledger delete: scope-scoped, both tables -------------------------


def test_delete_scope_removes_its_fills_and_audit_rows_only(
    book: SqliteLedger,
) -> None:
    """A flat scope goes entirely; the other scope's book is untouched."""
    strategies, executions = book.delete_scope(_FLAT_SCOPE)
    assert (strategies, executions) == (1, 2)
    assert book.executions_count_of(_FLAT_SCOPE) == 0
    assert book.strategies_of(_FLAT_SCOPE) == ()
    assert book.scopes_of_store() == (_OPEN_SCOPE,)
    # The sibling scope keeps its audit row AND its open fill.
    assert len(book.strategies_of(_OPEN_SCOPE)) == 1
    assert book.executions_count_of(_OPEN_SCOPE) == 1


# --- (b) the two refusal guards ----------------------------------------------


def test_rm_refuses_a_scope_whose_book_holds_an_open_lot(book: SqliteLedger) -> None:
    """Guard 2: forgetting an open position would re-enter it next cycle."""
    result = _rm("--yes", _OPEN_SCOPE)
    assert result.exit_code == 1
    assert book.executions_count_of(_OPEN_SCOPE) == 1  # NOT deleted


def test_rm_force_flat_deletes_the_same_scope(book: SqliteLedger) -> None:
    """The escape hatch is real, and it is the ONLY way past guard 2."""
    result = _rm("--yes", "--force-flat", _OPEN_SCOPE)
    assert result.exit_code == 0
    assert book.executions_count_of(_OPEN_SCOPE) == 0


def test_rm_refuses_a_live_bot(book: SqliteLedger, live_env: LivePaths) -> None:
    """Guard 1: a live bot's row must survive, or nothing can stop it by name."""
    write_pid_row(live_env.live_db, LifeStamp(_FLAT_SCOPE, 1, _TS), "x.json")
    with held_bot_lock(live_env.live_db, _FLAT_SCOPE):
        result = _rm("--yes", _FLAT_SCOPE)
    assert result.exit_code == 1
    assert book.executions_count_of(_FLAT_SCOPE) == 2  # NOT deleted


# --- (c) --yes is what writes ------------------------------------------------


def test_rm_without_yes_deletes_nothing(book: SqliteLedger) -> None:
    """A dry run reports the scope and writes no row."""
    result = _rm(_FLAT_SCOPE)
    assert result.exit_code == 0
    assert book.executions_count_of(_FLAT_SCOPE) == 2


# --- (d) the pf scope filter -------------------------------------------------


def test_scope_holds_positions_separates_open_from_round_tripped(
    book: SqliteLedger,
) -> None:
    """The default ``pf`` list is decided by this predicate."""
    from src.live.pf import read_store

    assert scope_holds_positions(read_store(book, _OPEN_SCOPE)) is True
    assert scope_holds_positions(read_store(book, _FLAT_SCOPE)) is False
