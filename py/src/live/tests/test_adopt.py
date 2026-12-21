"""Critical-path tests for ``ibkr live adopt`` — the book-repair plan and its write.

Nothing about rendering is pinned here. What is:

* the residual arithmetic — ``broker net - our open net`` — so a symbol another
  scope already books is skipped (never double-booked) and a PARTIAL residual
  adopts only the difference;
* the universe filter — a foreign instrument is never adopted;
* the sign and cash rule — the residual's sign picks the side, the cash delta
  follows the ONE signed-cash rule (a BUY debits, a SELL credits), so the scope's
  cash moves the way ``live pf`` computes it — and a residual whose side OPPOSES
  the broker's own position is skipped, never booked as a phantom fill;
* the ledger write — a batch lands in one transaction, an identical re-run writes
  ZERO rows (idempotent), and a re-sized re-run RAISES instead of overwriting;
* the cash seed — a re-minted scope (no ``live_strategy`` row) plans and seeds
  from the config's ``initial_capital``, while a scope that already has a row
  keeps its original seed and is never re-based;
* the CLI posture — without ``--yes`` nothing is written (not even the strategy
  row), and a scope the bot registry reports LIVE is refused (exit 1, naming the
  pid).

The broker read is injected (no gateway, no HTTP): the planner and the ledger are
called with values, and the CLI's read seam is replaced by a fake.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import pandas as pd
import peewee
import pytest
import respx
from click.testing import CliRunner, Result
from httpx import Response

from src.bot.liveness import bot_lock_path
from src.bot.registry import BotRegistry, write_pid_row
from src.db.models.broker_symbol import BROKER_SYMBOL_DDL
from src.live import cli as live_cli
from src.live.adopt import (
    AdoptionRequest,
    AdoptRow,
    BookPosition,
    LotOwner,
    Side,
    plan_adoption,
)
from src.live.book import ExpectedLot, adapter_ownership, net_by_lot
from src.live.cli import _config_scope
from src.live.lease import CycleInProgressError
from src.live.ledger import AdoptConflictError, SqliteLedger, StrategySeed
from src.live.ports import LifeStamp
from src.live.position_book import BookRefusal, PositionBook
from src.live.result import Ok
from src.live.result import Result as Outcome
from src.live.tests.ledgers import live_ledger

#: Reads a trusted snapshot costs at minimum: two must agree before it is trusted.
_AGREED_READS = 2

_TS: pd.Timestamp = cast(pd.Timestamp, pd.Timestamp("2024-06-03T15:00:00Z"))

_SCOPE = "ibkr_adopt_aaaa1111"

_CONFIG = {
    "name": "adopt_test",
    "strategy_type": "vwatr_div_dsl",
    "symbols": ["MPWR", "MU", "SNAP"],
    "initial_capital": 50000,
    "commission": 0.05,
    "warmup": "300d",
    "trading_start": "2020-09-01",
    "trading_end": "2026-09-01",
    "bars": ["1d"],
    "strategy_params": {"vwatr_period": 14},
}

_UNIVERSE = frozenset({"MPWR", "MU", "SNAP"})


def _pos(symbol: str, conid: int, qty: float) -> BookPosition:
    """One broker position as the planner sees it (qty SIGNED; key = ``str(conid)``)."""
    return BookPosition(key=str(conid), symbol=symbol, signed_qty=qty, avg_cost=100.0)


@dataclass(frozen=True)
class _EtoroAdoptSpec:
    """The eToro adoption fixture's symbol/mapping rows."""

    symbols: tuple[str, ...]
    mappings: tuple[tuple[str, str], ...]
    data_symbols: tuple[str, ...] = ()


def _rows(*specs: tuple[str, int, Side, float, float]) -> tuple[AdoptRow, ...]:
    """AdoptRows from ``(symbol, conid, side, qty, price)`` specs, cash derived."""
    return tuple(
        AdoptRow(
            symbol=symbol,
            lot_key=str(conid),
            side=side,
            qty=qty,
            price=price,
            cash_delta=(-qty * price if side == "BUY" else qty * price),
            execution_id=f"adopt-{conid}",
        )
        for symbol, conid, side, qty, price in specs
    )


# --- (a) the planner: residual, universe, sign, cash --------------------------


def test_partial_residual_adopts_only_the_difference() -> None:
    """``broker - owned`` on the SAME lot key: a partial short adopts the rest."""
    plan = plan_adoption(
        AdoptionRequest(
            scope=_SCOPE,
            universe=_UNIVERSE,
            positions=(replace(_pos("MPWR", 11, -3.0), avg_cost=500.0),),
            owned_by_key={"11": -1.0},
            owned_lots={"11": (LotOwner(scope=_SCOPE, qty=-1.0),)},
            cash=48554.5,
        )
    )
    assert plan.skipped == ()
    assert len(plan.rows) == 1
    row = plan.rows[0]
    assert (row.symbol, row.lot_key, row.side, row.qty, row.price) == (
        "MPWR",
        "11",
        "SELL",
        2.0,
        500.0,
    )
    assert row.cash_delta == pytest.approx(1000.0)  # a SELL credits
    assert row.execution_id == "adopt-11"
    assert plan.cash_before == 48554.5
    assert plan.cash_after == pytest.approx(49554.5)


def test_a_symbol_already_owned_is_skipped() -> None:
    """An exactly-owned symbol is a no-op, never a second lot."""
    plan = plan_adoption(
        AdoptionRequest(
            scope=_SCOPE,
            universe=_UNIVERSE,
            positions=(_pos("SNAP", 21, -606.0),),
            owned_by_key={"21": -606.0},
            owned_lots={"21": (LotOwner(scope=_SCOPE, qty=-606.0),)},
            cash=1000.0,
        )
    )
    assert plan.rows == ()
    assert plan.skipped == ("SNAP already owned",)
    assert plan.cash_after == 1000.0


def test_a_symbol_outside_the_universe_is_skipped() -> None:
    """A foreign instrument (another strategy's lot) is never adopted."""
    plan = plan_adoption(
        AdoptionRequest(
            scope=_SCOPE,
            universe=_UNIVERSE,
            positions=(_pos("TSLA", 31, 4.0),),
            owned_by_key={},
            owned_lots={},
            cash=0.0,
        )
    )
    assert plan.rows == ()
    assert plan.skipped == ("TSLA not in universe",)


def test_a_buy_residual_debits_cash() -> None:
    """The side follows the residual's sign and the cash delta follows the side."""
    plan = plan_adoption(
        AdoptionRequest(
            scope=_SCOPE,
            universe=_UNIVERSE,
            positions=(replace(_pos("MU", 41, 2.0), avg_cost=250.0),),
            owned_by_key={},
            owned_lots={},
            cash=5000.0,
        )
    )
    row = plan.rows[0]
    assert (row.side, row.qty, row.cash_delta) == ("BUY", 2.0, -500.0)
    assert plan.cash_after == pytest.approx(4500.0)


def test_an_opposing_residual_is_skipped_never_booked() -> None:
    """Broker LONG 3 against our LONG 10 would book SELL 7 on a broker-long conid.

    The residual agrees with itself (``3 - 10 = -7``), so the symbol-set check
    sees nothing wrong; the row's SIDE is what is wrong. An adopted row is an
    OPENING fill, so a SELL of a lot the broker holds LONG is a phantom position
    ``reconcile`` would later close with a real order. Skip it, name both numbers.
    """
    plan = plan_adoption(
        AdoptionRequest(
            scope=_SCOPE,
            universe=_UNIVERSE,
            positions=(_pos("MU", 41, 3.0),),
            owned_by_key={"41": 10.0},
            owned_lots={"41": (LotOwner(scope=_SCOPE, qty=10.0),)},
            cash=1000.0,
        )
    )
    assert plan.rows == ()
    assert plan.cash_after == 1000.0  # nothing written, nothing moved
    (reason,) = plan.skipped
    assert reason.startswith("MU would book SELL 7 but the broker holds +3")
    assert "verify by hand" in reason


def test_a_same_sign_residual_still_adopts() -> None:
    """The guard must not block a legitimate repair: broker LONG 3, ours LONG 1."""
    plan = plan_adoption(
        AdoptionRequest(
            scope=_SCOPE,
            universe=_UNIVERSE,
            positions=(replace(_pos("MU", 41, 3.0), avg_cost=250.0),),
            owned_by_key={"41": 1.0},
            owned_lots={"41": (LotOwner(scope=_SCOPE, qty=1.0),)},
            cash=1000.0,
        )
    )
    assert plan.skipped == ()
    assert [(row.side, row.qty) for row in plan.rows] == [("BUY", 2.0)]
    assert plan.cash_after == pytest.approx(500.0)


def test_two_positions_of_one_symbol_are_refused() -> None:
    """One conid cannot carry two lots' residual: skip rather than double-book."""
    plan = plan_adoption(
        AdoptionRequest(
            scope=_SCOPE,
            universe=_UNIVERSE,
            positions=(_pos("MU", 41, 2.0), _pos("MU", 42, 3.0)),
            owned_by_key={},
            owned_lots={},
            cash=0.0,
        )
    )
    assert plan.rows == ()
    assert plan.skipped == (
        "MU held as 2 lots — multi-lot symbols are skipped, never netted",
    )


def test_a_conid_open_in_another_scope_at_another_size_is_skipped() -> None:
    """The summed residual must not invent a lot the strategy never entered.

    Real account evidence: another scope books LRCX short 51 while the broker
    holds 46, so the per-symbol residual is ``-46 - (-51) = +5`` — a phantom BUY
    of a long-only strategy's lot, which ``reconcile`` would then close for real.
    """
    plan = plan_adoption(
        AdoptionRequest(
            scope=_SCOPE,
            universe=_UNIVERSE,
            positions=(replace(_pos("MPWR", 11, -46.0), avg_cost=267.83),),
            owned_by_key={"11": -51.0},
            owned_lots={"11": (LotOwner(scope="ibkr_entropy_85e504ae", qty=-51.0),)},
            cash=0.0,
        )
    )
    assert plan.rows == ()
    assert plan.skipped == ("MPWR held by ibkr_entropy_85e504ae (-51)",)
    assert plan.cash_after == 0.0


def test_a_conid_equally_owned_by_another_scope_is_still_already_owned() -> None:
    """An exact cross-scope match stays a no-op: the fix must not refuse it."""
    plan = plan_adoption(
        AdoptionRequest(
            scope=_SCOPE,
            universe=_UNIVERSE,
            positions=(_pos("SNAP", 21, -606.0),),
            owned_by_key={"21": -606.0},
            owned_lots={"21": (LotOwner(scope="ibkr_other_bbbb2222", qty=-606.0),)},
            cash=1000.0,
        )
    )
    assert plan.rows == ()
    assert plan.skipped == ("SNAP already owned",)


def test_a_conid_open_in_this_same_scope_is_still_adoptable() -> None:
    """A shortfall INSIDE our own fold is the legitimate repair adoption exists for."""
    plan = plan_adoption(
        AdoptionRequest(
            scope=_SCOPE,
            universe=_UNIVERSE,
            positions=(_pos("SNAP", 21, 4.0),),
            owned_by_key={"21": 1.0},
            owned_lots={"21": (LotOwner(scope=_SCOPE, qty=1.0),)},
            cash=0.0,
        )
    )
    assert [(row.side, row.qty) for row in plan.rows] == [("BUY", 3.0)]
    assert plan.skipped == ()


def test_an_unbooked_lot_key_is_not_netted_away_by_a_sibling_key() -> None:
    """B1: our fold holding pid A must not make broker pid B read already owned.

    Both lots share one symbol, so a per-symbol net (2 - 2 = 0) hid B as "already
    owned" even though B is precisely the lot adoption exists to repair.
    """
    plan = plan_adoption(
        AdoptionRequest(
            scope="etoro_cfg",
            universe=frozenset({"BTC@etoro"}),
            positions=(
                BookPosition(
                    key="etoro:222",
                    symbol="BTC@etoro",
                    signed_qty=2.0,
                    avg_cost=100.0,
                ),
            ),
            owned_by_key={"etoro:111": 2.0},
            owned_lots={"etoro:111": (LotOwner(scope="etoro_cfg", qty=2.0),)},
            cash=1000.0,
        )
    )
    assert plan.skipped == ()
    (row,) = plan.rows
    assert (row.lot_key, row.execution_id, row.side, row.qty) == (
        "etoro:222",
        "adopt-etoro:222",
        "BUY",
        2.0,
    )


def test_a_genuinely_booked_lot_key_is_still_skipped_as_already_owned() -> None:
    """Same key at the same size stays a no-op: the B1 fix must not double-book."""
    plan = plan_adoption(
        AdoptionRequest(
            scope="etoro_cfg",
            universe=frozenset({"BTC@etoro"}),
            positions=(
                BookPosition(
                    key="etoro:222",
                    symbol="BTC@etoro",
                    signed_qty=2.0,
                    avg_cost=100.0,
                ),
            ),
            owned_by_key={"etoro:222": 2.0},
            owned_lots={"etoro:222": (LotOwner(scope="etoro_cfg", qty=2.0),)},
            cash=1000.0,
        )
    )
    assert plan.rows == ()
    assert plan.skipped == ("BTC@etoro already owned",)


# --- (b) the ledger write: idempotent, and loud on a re-size ------------------


@pytest.fixture
def book(tmp_path: Path) -> SqliteLedger:
    """A migrated live book on a temp file, with the scope's cash seed written."""
    ledger = live_ledger(tmp_path / "live.db")
    ledger.ensure_strategy(
        StrategySeed(
            strategy_id="audit",
            scope=_SCOPE,
            name="adopt_strat",
            initial_capital=50000.0,
        )
    )
    return ledger


def test_first_batch_writes_every_row_and_moves_cash(book: SqliteLedger) -> None:
    """Two rows land, and the scope's cash advances by their signed deltas."""
    rows = _rows(("MU", 11, "BUY", 2.0, 100.0), ("SNAP", 12, "SELL", 6.0, 50.0))
    written = book.adopt_executions(_SCOPE, rows)
    assert written == rows
    assert book.executions_count_of(_SCOPE) == 2
    assert book.cash_of(_SCOPE) == pytest.approx(50000.0 - 200.0 + 300.0)
    # The point of the repair: each row folds into an OPEN lot keyed by the
    # broker conid, which is what makes ``live pf`` stop showing it as foreign.
    assert book.ownership_of(_SCOPE).lot_ids == frozenset({"11", "12"})


def test_second_identical_batch_writes_nothing(book: SqliteLedger) -> None:
    """A re-run of the same plan is a no-op, so cash never doubles."""
    rows = _rows(("MU", 11, "BUY", 2.0, 100.0))
    assert book.adopt_executions(_SCOPE, rows) == rows
    assert book.adopt_executions(_SCOPE, rows) == ()
    assert book.executions_count_of(_SCOPE) == 1
    assert book.cash_of(_SCOPE) == pytest.approx(50000.0 - 200.0)


def test_a_resized_adoption_raises_and_keeps_the_store(book: SqliteLedger) -> None:
    """A stale adoption of another size is refused, never overwritten or ignored."""
    book.adopt_executions(_SCOPE, _rows(("MU", 11, "BUY", 2.0, 100.0)))
    with pytest.raises(AdoptConflictError):
        book.adopt_executions(_SCOPE, _rows(("MU", 11, "BUY", 3.0, 100.0)))
    execution = book.executions_of(_SCOPE)[0]
    assert execution.qty == 2.0
    assert book.cash_of(_SCOPE) == pytest.approx(50000.0 - 200.0)


def test_an_opposite_side_re_adoption_raises(book: SqliteLedger) -> None:
    """Same id, same size, same price, OPPOSITE side is a different fill: refuse."""
    book.adopt_executions(_SCOPE, _rows(("MU", 11, "BUY", 3.0, 100.0)))
    with pytest.raises(AdoptConflictError):
        book.adopt_executions(_SCOPE, _rows(("MU", 11, "SELL", 3.0, 100.0)))
    execution = book.executions_of(_SCOPE)[0]
    assert (execution.side, execution.qty) == ("BUY", 3.0)
    assert book.executions_count_of(_SCOPE) == 1


def test_a_batch_conflict_rolls_the_whole_batch_back(book: SqliteLedger) -> None:
    """ONE transaction: a refused row un-writes the rows planned before it."""
    book.adopt_executions(_SCOPE, _rows(("MU", 11, "BUY", 2.0, 100.0)))
    with pytest.raises(AdoptConflictError):
        book.adopt_executions(
            _SCOPE,
            _rows(("SNAP", 12, "BUY", 1.0, 50.0), ("MU", 11, "BUY", 3.0, 100.0)),
        )
    assert book.ownership_of(_SCOPE).lot_ids == frozenset({"11"})
    assert book.executions_count_of(_SCOPE) == 1
    assert book.cash_of(_SCOPE) == pytest.approx(50000.0 - 200.0)


# --- (c) the CLI's ownership scan: every scope, right sign, loud on junk -------


def test_the_ownership_scan_covers_every_scope_with_the_right_sign(
    book: SqliteLedger,
) -> None:
    """Two scopes, one OPEN lot each: the planner sees both — a sign bug cannot hide.

    ``adapter_ownership`` is the only thing standing between the broker's book and
    the residual arithmetic, so it is pinned end-to-end: its two halves feed the
    planner, which must answer "already owned" for both symbols.
    """
    book.adopt_executions("ibkr_alpha_aaaa1111", _rows(("MU", 41, "BUY", 5.0, 100.0)))
    book.adopt_executions("ibkr_beta_bbbb2222", _rows(("SNAP", 51, "SELL", 6.0, 50.0)))
    owned = adapter_ownership(book, "ibkr", book.scopes_of_store())
    owned_by_key = net_by_lot(owned)
    conids = live_cli._lot_owners(owned)
    assert owned_by_key == {"41": 5.0, "51": -6.0}
    assert sorted(conids) == ["41", "51"]
    # The same walk yields the lots the broker MUST show, so an empty broker read
    # can be refused instead of planned from.
    assert sorted((lot.scope, lot.symbol) for lot in owned.expected) == [
        ("ibkr_alpha_aaaa1111", "MU"),
        ("ibkr_beta_bbbb2222", "SNAP"),
    ]
    plan = plan_adoption(
        AdoptionRequest(
            scope=_SCOPE,
            universe=_UNIVERSE,
            positions=(
                _pos("MU", 41, 5.0),
                replace(_pos("SNAP", 51, -6.0), avg_cost=50.0),
            ),
            owned_by_key=owned_by_key,
            owned_lots=conids,
            cash=0.0,
        )
    )
    assert plan.rows == ()
    assert plan.skipped == ("MU already owned", "SNAP already owned")


def test_adapter_ownership_expected_contains_only_the_adapters_lots(
    book: SqliteLedger,
) -> None:
    """R: ``expected``/``by_lot``/``symbols`` cover ONE adapter, never a foreign id.

    Mutation: drop the per-adapter scope filter and the eToro pid lands in an IBKR
    stable read's completeness evidence, where the broker can never show it.
    """
    book.adopt_executions("ibkr_alpha_aaaa1111", _rows(("MU", 41, "BUY", 5.0, 100.0)))
    book.adopt_executions(
        "etoro_beta_bbbb2222",
        (
            AdoptRow(
                symbol="AAPL",
                lot_key="etoro:910000001",
                side="BUY",
                qty=1.5,
                price=100.0,
                cash_delta=-150.0,
                execution_id="seed-etoro:910000001",
            ),
        ),
    )
    owned = adapter_ownership(book, "ibkr", book.scopes_of_store())
    assert net_by_lot(owned) == {"41": 5.0}
    assert sorted(owned.by_lot) == ["41"]
    assert dict(owned.symbols) == {"41": "MU"}
    assert owned.expected == (ExpectedLot(scope="ibkr_alpha_aaaa1111", symbol="MU"),)


def test_adopt_on_a_shared_account_plans_only_the_residual(
    wired: tuple[SqliteLedger, str],
) -> None:
    """R: the shared account's sibling lots are owned; only OUR residual is planned.

    A sibling IBKR scope already books SNAP (conid 12), so the account's SNAP lot is
    owned and never adopted into this scope; the target scope's MU lot is planned.
    Dropping the per-adapter scope filter counts the SIM scope's ``11`` lot and
    hides MU as already owned; scanning only the target scope would plan SNAP.
    """
    ledger, config_path = wired
    ledger.adopt_executions(
        "ibkr_sibling_bbbb2222", _rows(("SNAP", 12, "SELL", 606.0, 20.0))
    )
    ledger.adopt_executions("sim_other", _rows(("MU", 11, "BUY", 2.0, 100.0)))

    result = _adopt(config_path)

    assert result.exit_code == 0, result.output
    assert "adopt-11" in result.output
    assert "adopt-12" not in result.output
    assert "skipped SNAP already owned" in result.output
    assert ledger.executions_count_of(_scope(config_path)) == 0


def test_an_unreadable_scope_is_warned_about_not_silently_dropped(
    wired: tuple[SqliteLedger, str],
) -> None:
    """A dropped scope reads as unowned — the direction that permits double-booking."""
    ledger, config_path = wired
    ledger.adopt_executions("junk", _rows(("MU", 41, "BUY", 5.0, 100.0)))

    result = _adopt(config_path)

    assert result.exit_code == 0, result.output
    assert "junk" in result.stderr


# --- (d) the CLI posture: dry by default, refuse a live bot -------------------

_POSITIONS = (_pos("MU", 11, 2.0), replace(_pos("SNAP", 12, -606.0), avg_cost=20.0))

#: What the fake snapshot's two rows move: MU BUY 2@100 (-200) + SNAP SELL
#: 606@20 (+12120) = +11920.
_PLANNED_DELTA = -200.0 + 12120.0

#: The position book the fake broker read returns: two reads agreed, on the instant.
_BOOK = PositionBook(
    positions=_POSITIONS,
    account="DU1",
    warnings=(),
    basis=(
        f"snapshot: 2 positions from {_AGREED_READS} consecutive-agreeing reads, "
        f"read at {_TS.isoformat()}"
    ),
)


@pytest.fixture
def wired(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[SqliteLedger, str]:
    """A temp book + a fake broker read, wired into the CLI's own seams."""
    path = tmp_path / "live.db"
    ledger = live_ledger(path)
    monkeypatch.setattr(live_cli, "SqliteLedger", lambda: ledger)
    monkeypatch.setattr(live_cli, "resolve_live_db_path", lambda: path)
    monkeypatch.setattr(live_cli, "BotRegistry", lambda db: BotRegistry(db))

    async def fake_read() -> Outcome[PositionBook, BookRefusal]:
        # The lease must ALREADY be held HERE, at broker-read time: the read sits
        # inside it, so a cycle can neither interleave between the read and the
        # write nor free the lease there. Acquiring it succeeding is that hole.
        try:
            with ledger.cycle_lease(_scope(str(config))):
                raise AssertionError(
                    "the cycle lease was FREE at broker-read time: the read ran "
                    "outside the lease, so a cycle can interleave before the write"
                )
        except CycleInProgressError:
            pass
        return Ok(_BOOK)

    monkeypatch.setattr(
        live_cli, "position_book_reader", lambda *_args, **_kwargs: fake_read
    )
    config = tmp_path / "live_config.json"
    config.write_text(json.dumps(_CONFIG))
    return ledger, str(config)


def _adopt(*args: str) -> Result:
    return CliRunner().invoke(live_cli.live_adopt, ["--adapter", "ibkr", *args])


def _scope(config_path: str) -> str:
    return _config_scope(config_path, "ibkr")


def test_without_yes_nothing_is_written(wired: tuple[SqliteLedger, str]) -> None:
    """The dry run prints the plan and writes no fill."""
    ledger, config_path = wired
    result = _adopt(config_path)
    assert result.exit_code == 0
    assert "dry run" in result.output
    assert ledger.executions_count_of(_scope(config_path)) == 0


def test_with_yes_the_plan_lands(wired: tuple[SqliteLedger, str]) -> None:
    """``--yes`` is what writes, and the printed cash matches the store."""
    ledger, config_path = wired
    result = _adopt(config_path, "--yes")
    assert result.exit_code == 0
    scope = _scope(config_path)
    assert ledger.executions_count_of(scope) == 2
    assert sorted(row.symbol for row in ledger.executions_of(scope)) == ["MU", "SNAP"]
    assert f"cash {ledger.cash_of(scope):.2f}" in result.output


def test_a_live_bot_refuses_the_adoption(
    wired: tuple[SqliteLedger, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A running cycle must never have its book mutated under it."""
    ledger, config_path = wired
    scope = _scope(config_path)
    db = tmp_path / "live.db"
    # ``probe_live`` opens the lock file WITHOUT ``O_CREAT``, so it must exist.
    Path(bot_lock_path(db, scope)).touch()
    write_pid_row(db, LifeStamp(scope, 4242, _TS), config_path)
    registry = BotRegistry(db, flock=_LiveFlock())
    monkeypatch.setattr(live_cli, "BotRegistry", lambda _path: registry)
    result = _adopt(config_path, "--yes")
    assert result.exit_code == 1
    assert "LIVE" in result.stderr
    assert "4242" in result.stderr  # the message NAMES the bot
    assert ledger.executions_count_of(scope) == 0


def test_a_cycle_holding_the_lease_refuses_the_adoption(
    wired: tuple[SqliteLedger, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lease held by an in-flight cycle must refuse BEFORE the broker read."""
    ledger, config_path = wired
    scope = _scope(config_path)
    reads: list[str] = []

    async def watched() -> Outcome[PositionBook, BookRefusal]:
        reads.append("read")
        return Ok(_BOOK)

    monkeypatch.setattr(
        live_cli, "position_book_reader", lambda *_args, **_kwargs: watched
    )
    with ledger.cycle_lease(scope):
        result = _adopt(config_path, "--yes")
    assert result.exit_code == 1
    assert "cycle" in result.stderr.lower()
    # The lease spans the probe, the READ and the write. A lease narrowed to wrap
    # only the write still exits 1 with 0 fills (the write refuses too) — so the
    # read happening at all is what reddens this test: the broker was consulted
    # before the lock was confirmed, and a cycle could mutate the book in between.
    assert reads == []
    assert ledger.executions_count_of(scope) == 0


def test_a_locked_database_is_a_refusal_not_a_traceback(
    wired: tuple[SqliteLedger, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A locked db is the SAME refusal as a held lease: exit 1 with a message."""
    ledger, config_path = wired

    def locked(_scope: str, _rows: object) -> None:
        raise peewee.OperationalError("database is locked")

    monkeypatch.setattr(ledger, "adopt_executions", locked)
    result = _adopt(config_path, "--yes")
    assert result.exit_code == 1
    assert "locked" in result.stderr.lower()


def test_a_sim_adapter_is_refused(wired: tuple[SqliteLedger, str]) -> None:
    """``sim`` has no broker position book: there is nothing to adopt from."""
    _, config_path = wired
    result = CliRunner().invoke(live_cli.live_adopt, [config_path, "--adapter", "sim"])
    assert result.exit_code == 1
    assert "no broker position book" in result.stderr


class _LiveFlock:
    """A flock seam that reports every lock as HELD (a bot owns the scope)."""

    def acquire(self, fd: int, blocking: bool) -> bool:
        return False

    def release(self, fd: int) -> None:
        return None


# --- (e) the cash seed: a re-minted scope starts from the config's capital ----
#
# A strategy-intent edit changes the config hash, so the scope is re-minted with
# NO `live_strategy` row. Planning from `cash_of`'s 0.0 default would then book
# fills onto a 0.00 base and, on `--yes`, seed a book whose base is permanently
# zero (`ensure_strategy` seeds on the FIRST write and never resets). The base is
# therefore `initial_capital_of(scope) or cfg.initial_capital`.


def test_yes_seeds_a_fresh_scope_with_the_config_capital(
    wired: tuple[SqliteLedger, str],
) -> None:
    """No row yet: `--yes` seeds `cfg.initial_capital`, cash = seed + the fills."""
    ledger, config_path = wired
    scope = _scope(config_path)
    assert ledger.strategies_of(scope) == ()  # the re-minted-scope premise

    result = _adopt(config_path, "--yes")

    assert result.exit_code == 0
    assert ledger.initial_capital_of(scope) == pytest.approx(50000.0)
    sunk = sum(row.cash_delta for row in ledger.executions_of(scope))
    assert ledger.cash_of(scope) == pytest.approx(50000.0 + sunk)
    assert sunk == pytest.approx(_PLANNED_DELTA)


def test_yes_keeps_an_existing_scope_seed_and_never_re_seeds(
    wired: tuple[SqliteLedger, str],
) -> None:
    """An existing book's seed WINS over the config's: never silently re-based."""
    ledger, config_path = wired
    scope = _scope(config_path)
    ledger.ensure_strategy(
        StrategySeed(
            strategy_id="audit",
            scope=scope,
            name="adopt_strat",
            initial_capital=40000.0,
        )
    )

    result = _adopt(config_path, "--yes")

    assert result.exit_code == 0
    # The config says 50000; the stored row must keep its original 40000.
    assert ledger.initial_capital_of(scope) == pytest.approx(40000.0)
    sunk = sum(row.cash_delta for row in ledger.executions_of(scope))
    assert ledger.cash_of(scope) == pytest.approx(40000.0 + sunk)
    assert "seed: live row" in result.output


def test_dry_run_plans_from_the_config_seed_and_writes_nothing(
    wired: tuple[SqliteLedger, str],
) -> None:
    """The plan uses the config's seed, prints which base it used, writes NOTHING."""
    ledger, config_path = wired
    scope = _scope(config_path)

    result = _adopt(config_path)

    assert result.exit_code == 0
    assert ledger.executions_count_of(scope) == 0
    assert ledger.strategies_of(scope) == ()  # not even the strategy row
    assert ledger.initial_capital_of(scope) == 0.0
    assert "seed: no strategy row yet" in result.output
    assert (
        f"cash: 50000.00 (seed: no strategy row yet) -> {50000.0 + _PLANNED_DELTA:.2f}"
        in result.output
    )


# --- (f) eToro adoption: fixture-driven, pid-keyed, single-read caveat --------

_ETORO_PORTFOLIO = "https://public-api.etoro.com/api/v1/trading/info/demo/portfolio"
_ETORO_RATES = "https://public-api.etoro.com/api/v1/market-data/instruments/rates"
_ETORO_INSTRUMENTS = "https://public-api.etoro.com/api/v1/market-data/instruments"


def _etoro_fixture(name: str) -> tuple[int, object]:
    """A captured eToro fixture's ``(status, body)`` pair."""
    path = (
        Path(__file__).resolve().parents[1]
        / "adapters"
        / "etoro"
        / "tests"
        / "fixtures"
        / name
    )
    doc = json.loads(path.read_text())
    return int(doc["status"]), doc["body"]


def _etoro_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spec: _EtoroAdoptSpec,
) -> tuple[SqliteLedger, str]:
    """Temp live/data DBs, eToro credentials and a config whose symbols are *symbols*."""
    live_path = tmp_path / "live.db"
    ledger = live_ledger(live_path)
    monkeypatch.setattr("src.db.path.LIVE_DB_PATH", live_path)
    data_db = tmp_path / "data.sqlite"
    conn = sqlite3.connect(data_db)
    conn.execute(
        "CREATE TABLE symbol (conid INTEGER PRIMARY KEY, ticker TEXT NOT NULL,"
        " name TEXT, market TEXT NOT NULL, currency TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE candle (conid INTEGER NOT NULL, ticker TEXT NOT NULL,"
        " timestamp INTEGER NOT NULL, open REAL, high REAL, low REAL,"
        " close REAL, volume REAL)"
    )
    conn.execute(BROKER_SYMBOL_DDL)
    conn.executemany(
        "INSERT INTO symbol (conid, ticker, name, market, currency)"
        " VALUES (?, ?, NULL, 'SMART', 'USD')",
        [(i, ticker) for i, ticker in enumerate(spec.data_symbols, start=1)],
    )
    conn.executemany(
        "INSERT INTO broker_symbol (broker, ticker, broker_id, updated_at, source)"
        " VALUES ('etoro', ?, ?, 't', 'capture:2026-01-01')",
        spec.mappings,
    )
    conn.commit()
    conn.close()
    monkeypatch.setattr("src.db.path.DEFAULT_DB_PATH", data_db)
    monkeypatch.setenv("ETORO_PUBLIC_KEY", "public")
    monkeypatch.setenv("ETORO_API_KEY", "user")
    settings = tmp_path / "config.toml"
    settings.write_text("")
    monkeypatch.setattr("src.config.CONFIG_PATH", settings)
    config = tmp_path / "cfg.json"
    config.write_text(json.dumps({**_CONFIG, "symbols": list(spec.symbols)}))
    return ledger, str(config)


def test_etoro_adopt_dry_plan_uses_pid_keys_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dry plan: pid-keyed rows, entry cash deltas, the single-read caveat, no writes."""
    ledger, config_path = _etoro_env(
        tmp_path,
        monkeypatch,
        _EtoroAdoptSpec(
            symbols=("AAPL", "TSLA"),
            mappings=(("AAPL", "3000"), ("TSLA", "3006")),
        ),
    )
    status, body = _etoro_fixture("portfolio_with_positions.json")
    with respx.mock(assert_all_called=False) as router:
        portfolio = router.get(_ETORO_PORTFOLIO).mock(
            side_effect=lambda _request: Response(status, json=body)
        )
        result = CliRunner().invoke(
            live_cli.live_adopt, [config_path, "--adapter", "etoro"]
        )
    assert result.exit_code == 0, result.output
    assert portfolio.call_count == 1
    assert "adopt-etoro:910000001" in result.output
    assert "etoro:910000001" in result.output
    assert "conid" not in result.output.lower()
    assert "from ONE eToro portfolio read" in result.output
    # AAPL BUY 1.5@500 (-750) + TSLA SELL 2@10 (+20) = -730 off the 50000 seed.
    assert "cash: 50000.00 (seed: no strategy row yet) -> 49270.00" in result.output
    scope = _config_scope(config_path, "etoro")
    assert ledger.executions_count_of(scope) == 0
    assert ledger.strategies_of(scope) == ()


def test_etoro_adopt_yes_writes_the_fold_and_pf_reports_the_lots_as_owned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--yes`` writes pid-keyed fills; ``live pf`` then pairs them as owner=ours."""
    ledger, config_path = _etoro_env(
        tmp_path,
        monkeypatch,
        _EtoroAdoptSpec(
            symbols=("AAPL", "TSLA"),
            mappings=(("AAPL", "3000"), ("TSLA", "3006")),
        ),
    )
    scope = _config_scope(config_path, "etoro")
    p_status, p_body = _etoro_fixture("portfolio_with_positions.json")
    r_status, r_body = _etoro_fixture("rates.json")
    with respx.mock(assert_all_called=False) as router:
        router.get(_ETORO_PORTFOLIO).mock(
            side_effect=lambda _request: Response(p_status, json=p_body)
        )
        adopted = CliRunner().invoke(
            live_cli.live_adopt, [config_path, "--adapter", "etoro", "--yes"]
        )
    assert adopted.exit_code == 0, adopted.output
    fills = ledger.executions_of(scope)
    assert sorted((f.execution_id, f.position_id) for f in fills) == [
        ("adopt-etoro:910000001", "etoro:910000001"),
        ("adopt-etoro:910000002", "etoro:910000002"),
    ]
    assert ledger.cash_of(scope) == pytest.approx(49270.0)
    with respx.mock(assert_all_called=False) as router:
        router.get(_ETORO_PORTFOLIO).mock(
            side_effect=lambda _request: Response(p_status, json=p_body)
        )
        router.get(_ETORO_RATES).mock(
            side_effect=lambda _request: Response(r_status, json=r_body)
        )
        as_json = CliRunner().invoke(
            live_cli.live_pf, [config_path, "--adapter", "etoro", "-F", "json"]
        )
        as_text = CliRunner().invoke(
            live_cli.live_pf, [config_path, "--adapter", "etoro"]
        )
    assert as_json.exit_code == 0, as_json.output
    report = json.loads(as_json.output)
    assert [lot["owned"] for lot in report["broker"]["positions"]] == [True, True]
    assert sorted(lot["id"] for lot in report["stores"][0]["lots"]) == [
        "etoro:910000001",
        "etoro:910000002",
    ]
    assert report["divergence"] == []
    assert as_text.exit_code == 0, as_text.output
    assert "etoro:910000001" in as_text.output
    assert " foreign " not in as_text.output
    assert "ours" in as_text.output


def test_etoro_adopt_books_an_unbooked_pid_not_netted_by_a_sibling_pid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B1: a fold lot on pid A must not hide an unbooked broker pid B (same symbol)."""
    ledger, config_path = _etoro_env(
        tmp_path,
        monkeypatch,
        _EtoroAdoptSpec(
            symbols=("AAPL",),
            mappings=(("AAPL", "3000"), ("TSLA", "3006")),
        ),
    )
    scope = _config_scope(config_path, "etoro")
    ledger.adopt_executions(
        scope,
        (
            AdoptRow(
                symbol="AAPL",
                lot_key="etoro:910000999",
                side="BUY",
                qty=1.5,
                price=100.0,
                cash_delta=-150.0,
                execution_id="seed-etoro:910000999",
            ),
        ),
    )
    status, body = _etoro_fixture("portfolio_with_positions.json")
    with respx.mock(assert_all_called=False) as router:
        router.get(_ETORO_PORTFOLIO).mock(
            side_effect=lambda _request: Response(status, json=body)
        )
        result = CliRunner().invoke(
            live_cli.live_adopt, [config_path, "--adapter", "etoro"]
        )
    assert result.exit_code == 0, result.output
    assert "adopt-etoro:910000001" in result.output
    assert "etoro:910000001" in result.output
    assert "AAPL already owned" not in result.output


def test_etoro_two_pids_on_one_symbol_are_skipped_never_netted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q-A: several pids on one symbol are SKIPPED with a named reason, zero rows."""
    ledger, config_path = _etoro_env(
        tmp_path,
        monkeypatch,
        _EtoroAdoptSpec(
            symbols=("BTC@etoro",),
            mappings=(("BTC@etoro", "100000"),),
        ),
    )
    status, body = _etoro_fixture("portfolio_executed_positions.json")
    with respx.mock(assert_all_called=False) as router:
        router.get(_ETORO_PORTFOLIO).mock(
            side_effect=lambda _request: Response(status, json=body)
        )
        result = CliRunner().invoke(
            live_cli.live_adopt, [config_path, "--adapter", "etoro"]
        )
    assert result.exit_code == 0, result.output
    assert "skipped BTC@etoro held as 2 lots" in result.output
    assert "never netted" in result.output
    assert "nothing to adopt" in result.output
    assert "adopt-etoro:" not in result.output
    assert ledger.executions_count_of(_config_scope(config_path, "etoro")) == 0


def test_etoro_adopt_rerun_on_the_same_scope_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second identical ``--yes`` plans nothing and never double-books."""
    ledger, config_path = _etoro_env(
        tmp_path,
        monkeypatch,
        _EtoroAdoptSpec(
            symbols=("AAPL", "TSLA"),
            mappings=(("AAPL", "3000"), ("TSLA", "3006")),
        ),
    )
    scope = _config_scope(config_path, "etoro")
    status, body = _etoro_fixture("portfolio_with_positions.json")
    with respx.mock(assert_all_called=False) as router:
        router.get(_ETORO_PORTFOLIO).mock(
            side_effect=lambda _request: Response(status, json=body)
        )
        first = CliRunner().invoke(
            live_cli.live_adopt, [config_path, "--adapter", "etoro", "--yes"]
        )
        second = CliRunner().invoke(
            live_cli.live_adopt, [config_path, "--adapter", "etoro", "--yes"]
        )
    assert first.exit_code == 0, first.output
    assert second.exit_code == 0, second.output
    assert "already owned" in second.output
    assert "nothing to adopt" in second.output
    assert ledger.executions_count_of(scope) == 2
    assert ledger.cash_of(scope) == pytest.approx(49270.0)


def test_etoro_adopt_resized_replan_collides_and_never_double_books(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same pid at a new size raises AdoptConflictError and rolls back."""
    ledger, config_path = _etoro_env(
        tmp_path,
        monkeypatch,
        _EtoroAdoptSpec(
            symbols=("AAPL", "TSLA"),
            mappings=(("AAPL", "3000"), ("TSLA", "3006")),
        ),
    )
    scope = _config_scope(config_path, "etoro")
    first_status, first_body = _etoro_fixture("portfolio_equity_executed.json")
    second_status, second_body = _etoro_fixture("portfolio_with_positions.json")
    replies = iter(
        [
            Response(first_status, json=first_body),
            Response(second_status, json=second_body),
        ]
    )
    with respx.mock(assert_all_called=False) as router:
        router.get(_ETORO_PORTFOLIO).mock(side_effect=lambda _request: next(replies))
        first = CliRunner().invoke(
            live_cli.live_adopt, [config_path, "--adapter", "etoro", "--yes"]
        )
        assert first.exit_code == 0, first.output
        cash_after_first = ledger.cash_of(scope)
        second = CliRunner().invoke(
            live_cli.live_adopt, [config_path, "--adapter", "etoro", "--yes"]
        )
    assert second.exit_code == 1
    assert "adopt-etoro:910000001" in second.stderr
    assert "already booked" in second.stderr
    assert ledger.executions_count_of(scope) == 1
    assert ledger.cash_of(scope) == pytest.approx(cash_after_first)


def test_etoro_adopt_holds_the_lease_across_the_broker_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The eToro lease spans the portfolio read, and a plan-only run writes nothing."""
    ledger, config_path = _etoro_env(
        tmp_path,
        monkeypatch,
        _EtoroAdoptSpec(
            symbols=("AAPL", "TSLA"),
            mappings=(("AAPL", "3000"), ("TSLA", "3006")),
        ),
    )
    scope = _config_scope(config_path, "etoro")
    status, body = _etoro_fixture("portfolio_with_positions.json")
    lease_states: list[str] = []

    def guarded(_request: object) -> Response:
        try:
            with ledger.cycle_lease(scope):
                lease_states.append("free")
        except CycleInProgressError:
            lease_states.append("held")
        return Response(status, json=body)

    with respx.mock(assert_all_called=False) as router:
        route = router.get(_ETORO_PORTFOLIO).mock(side_effect=guarded)
        result = CliRunner().invoke(
            live_cli.live_adopt, [config_path, "--adapter", "etoro"]
        )
    assert result.exit_code == 0, result.output
    assert route.call_count == 1
    assert lease_states == ["held"]
    assert ledger.executions_count_of(scope) == 0
    assert ledger.strategies_of(scope) == ()


def test_etoro_adopt_plan_only_resolves_an_unmapped_id_without_writing_a_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plan-only eToro run writes NO broker_symbol row (wave-1 dry contract)."""
    ledger, config_path = _etoro_env(
        tmp_path,
        monkeypatch,
        _EtoroAdoptSpec(
            symbols=("SPY",),
            mappings=(),
            data_symbols=("SPY",),
        ),
    )
    p_status, p_body = _etoro_fixture("portfolio_equity_executed.json")
    i_status, i_body = _etoro_fixture("instruments.json")
    with respx.mock(assert_all_called=False) as router:
        router.get(_ETORO_PORTFOLIO).mock(
            side_effect=lambda _request: Response(p_status, json=p_body)
        )
        router.get(_ETORO_INSTRUMENTS).mock(
            side_effect=lambda _request: Response(i_status, json=i_body)
        )
        result = CliRunner().invoke(
            live_cli.live_adopt, [config_path, "--adapter", "etoro"]
        )
    assert result.exit_code == 0, result.output
    assert "SPY" in result.output
    conn = sqlite3.connect(tmp_path / "data.sqlite")
    try:
        rows = conn.execute(
            "SELECT broker, ticker, broker_id FROM broker_symbol"
        ).fetchall()
    finally:
        conn.close()
    assert rows == []
    assert ledger.executions_count_of(_config_scope(config_path, "etoro")) == 0


def test_ibkr_adoption_still_mints_adopt_conid_and_writes_conid_position_id(
    book: SqliteLedger,
) -> None:
    """Regression: IBKR's execution_id and position_id stay ``adopt-<conid>`` / ``<conid>``."""
    plan = plan_adoption(
        AdoptionRequest(
            scope=_SCOPE,
            universe=_UNIVERSE,
            positions=(_pos("MU", 9939, 2.0),),
            owned_by_key={},
            owned_lots={},
            cash=0.0,
        )
    )
    (row,) = plan.rows
    assert (row.execution_id, row.lot_key) == ("adopt-9939", "9939")
    book.adopt_executions(_SCOPE, plan.rows)
    (stored,) = book.executions_of(_SCOPE)
    assert (stored.execution_id, stored.position_id) == ("adopt-9939", "9939")
    assert book.ownership_of(_SCOPE).lot_ids == frozenset({"9939"})
