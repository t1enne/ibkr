"""Critical-path tests for ``ibkr live adopt`` — the book-repair plan and its write.
Nothing about rendering is pinned here. What is:"""

from __future__ import annotations

import json
import os
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import cast

import httpx
import pandas as pd
import pytest
import respx
from click.testing import CliRunner, Result

from src.bot.registry import write_pid_row
from src.live import cli as live_cli
from src.live.adopt import (
    AdoptionRequest,
    AdoptPlan,
    AdoptRow,
    BookPosition,
    LotOwner,
    Side,
    plan_adoption,
)
from src.live.book import ExpectedLot, adapter_ownership, net_by_lot
from src.live.cli import _config_scope
from src.live.lease import CycleInProgressError
from src.live.ledger import AdoptConflictError, SqliteLedger
from src.live.ports import LifeStamp
from src.live.tests.env import (
    ETORO_PORTFOLIO,
    DataSeed,
    LivePaths,
    broker_symbol_rows,
    etoro_fixture,
    etoro_read,
    held_bot_lock,
    ibkr_routes,
    payload,
    seed_data_db,
    write_strategy_config,
)
from src.live.tests.ledgers import SeedSpec, seed_strategy

_TS: pd.Timestamp = cast("pd.Timestamp", pd.Timestamp("2024-06-03T15:00:00Z"))

_SCOPE = "ibkr_adopt_aaaa1111"

_UNIVERSE = frozenset({"MPWR", "MU", "SNAP"})

#: What the captured IBKR snapshot's two rows move: MU BUY 2@100 (-200) + SNAP
#: SELL 606@20 (+12120) = +11920.
_PLANNED_DELTA = -200.0 + 12120.0


def _pos(symbol: str, conid: int, qty: float) -> BookPosition:
    """One broker position as the planner sees it (qty SIGNED; key = ``str(conid)``)."""
    return BookPosition(key=str(conid), symbol=symbol, signed_qty=qty, avg_cost=100.0)


@dataclass(frozen=True)
class _Owned:
    """One lot our fold already books: its key, signed size and owning scope."""

    key: str
    qty: float
    scope: str = _SCOPE


@dataclass(frozen=True)
class _PlanSpec:
    """One adoption plan's inputs: the broker positions, our fold and the cash."""

    positions: tuple[BookPosition, ...]
    owned: tuple[_Owned, ...] = ()
    cash: float = 0.0
    universe: frozenset[str] = _UNIVERSE
    scope: str = _SCOPE


def _plan(spec: _PlanSpec) -> AdoptPlan:
    """The planner over *spec*, with both ownership maps derived from one fold."""
    return plan_adoption(
        AdoptionRequest(
            scope=spec.scope,
            universe=spec.universe,
            positions=spec.positions,
            owned_by_key={o.key: o.qty for o in spec.owned},
            owned_lots={
                o.key: (LotOwner(scope=o.scope, qty=o.qty),) for o in spec.owned
            },
            cash=spec.cash,
        )
    )


def _rows(*specs: tuple[str, object, Side, float, float]) -> tuple[AdoptRow, ...]:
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
    plan = _plan(
        _PlanSpec(
            positions=(_pos("MPWR", 11, -3.0),),
            owned=(_Owned("11", -1.0),),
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
        100.0,
    )
    assert row.cash_delta == pytest.approx(200.0)  # a SELL credits
    assert row.execution_id == "adopt-11"
    assert plan.cash_before == 48554.5
    assert plan.cash_after == pytest.approx(48754.5)


@pytest.mark.parametrize(
    ("position", "owned", "skipped"),
    [
        (_pos("SNAP", 21, -606.0), (_Owned("21", -606.0),), "SNAP already owned"),
        (
            _pos("SNAP", 21, -606.0),
            (_Owned("21", -606.0, "ibkr_other_bbbb2222"),),
            "SNAP already owned",
        ),
        (_pos("TSLA", 31, 4.0), (), "TSLA not in universe"),
    ],
    ids=["owned", "owned-by-another-scope", "not-in-universe"],
)
def test_an_owned_or_foreign_symbol_is_skipped(
    position: BookPosition, owned: tuple[_Owned, ...], skipped: str
) -> None:
    """An exactly-owned symbol is a no-op, never a second lot; a foreign one is never adopted."""
    plan = _plan(_PlanSpec(positions=(position,), owned=owned, cash=1000.0))
    assert plan.rows == ()
    assert plan.skipped == (skipped,)
    assert plan.cash_after == 1000.0


@dataclass(frozen=True)
class _PlanCase:
    """One planner expectation: the inputs, the rows booked and the skips named."""

    name: str
    spec: _PlanSpec
    rows: tuple[tuple[str, str, str, float, float], ...] = ()
    skipped: tuple[str, ...] = ()
    cash_after: float | None = None


_PLAN_CASES = (
    _PlanCase(
        "buy-residual-debits",
        _PlanSpec(positions=(_pos("MU", 41, 2.0),), cash=5000.0),
        rows=(("41", "adopt-41", "BUY", 2.0, -200.0),),
        cash_after=4800.0,
    ),
    _PlanCase(
        "same-sign-residual-adopts",
        _PlanSpec(
            positions=(_pos("MU", 41, 3.0),),
            owned=(_Owned("41", 1.0),),
            cash=1000.0,
        ),
        rows=(("41", "adopt-41", "BUY", 2.0, -200.0),),
        cash_after=800.0,
    ),
    _PlanCase(
        "multi-lot-symbol-skipped",
        _PlanSpec(positions=(_pos("MU", 41, 2.0), _pos("MU", 42, 3.0))),
        skipped=("MU held as 2 lots — multi-lot symbols are skipped, never netted",),
        cash_after=0.0,
    ),
    _PlanCase(
        "other-scope-other-size-skipped",
        _PlanSpec(
            positions=(_pos("MPWR", 11, -46.0),),
            owned=(_Owned("11", -51.0, "ibkr_entropy_85e504ae"),),
        ),
        skipped=("MPWR held by ibkr_entropy_85e504ae (-51)",),
        cash_after=0.0,
    ),
    _PlanCase(
        "same-scope-shortfall-adopts",
        _PlanSpec(positions=(_pos("SNAP", 21, 4.0),), owned=(_Owned("21", 1.0),)),
        rows=(("21", "adopt-21", "BUY", 3.0, -300.0),),
    ),
    _PlanCase(
        "unbooked-pid-not-netted-by-sibling",
        _PlanSpec(
            scope="etoro_cfg",
            universe=frozenset({"BTC@etoro"}),
            positions=(
                BookPosition(
                    key="etoro:222", symbol="BTC@etoro", signed_qty=2.0, avg_cost=100.0
                ),
            ),
            owned=(_Owned("etoro:111", 2.0, "etoro_cfg"),),
            cash=1000.0,
        ),
        rows=(("etoro:222", "adopt-etoro:222", "BUY", 2.0, -200.0),),
    ),
)


@pytest.mark.parametrize("case", _PLAN_CASES, ids=lambda case: case.name)
def test_the_plan_books_only_the_residual_and_skips_what_it_cannot(
    case: _PlanCase,
) -> None:
    """``broker - our fold`` per lot key: the sign picks the side, the skip names why not.

    A sum spanning two lots of one symbol, or a lot another scope holds at another
    size, would invent a position the strategy never entered — skip, never book.
    """
    plan = _plan(case.spec)
    assert (
        tuple(
            (row.lot_key, row.execution_id, row.side, row.qty, row.cash_delta)
            for row in plan.rows
        )
        == case.rows
    )
    assert plan.skipped == case.skipped
    if case.cash_after is not None:
        assert plan.cash_after == pytest.approx(case.cash_after)


# --- (b) the ledger write: idempotent, and loud on a re-size ------------------


@pytest.fixture()
def book(live_env: LivePaths) -> SqliteLedger:
    """A migrated live book on the env-resolved temp file, with the cash seed."""
    ledger = SqliteLedger(live_env.live_db)
    seed_strategy(ledger, SeedSpec(_SCOPE, 50000.0, "audit", "adopt_strat"))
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


# --- (c) the ownership scan: every scope, right sign, adapter-filtered ---------


def test_the_ownership_scan_covers_every_ibkr_scope_and_no_foreign_id(
    book: SqliteLedger,
) -> None:
    """Two IBKR scopes, one OPEN lot each, plus a foreign eToro pid."""
    book.adopt_executions("ibkr_alpha_aaaa1111", _rows(("MU", 41, "BUY", 5.0, 100.0)))
    book.adopt_executions("ibkr_beta_bbbb2222", _rows(("SNAP", 51, "SELL", 6.0, 50.0)))
    book.adopt_executions(
        "etoro_beta_bbbb2222", _rows(("AAPL", "etoro:910000001", "BUY", 1.5, 100.0))
    )
    owned = adapter_ownership(book, "ibkr", book.scopes_of_store())
    assert net_by_lot(owned) == {"41": 5.0, "51": -6.0}
    assert sorted(owned.by_lot) == ["41", "51"]
    # The same walk yields the lots the broker MUST show, so an empty broker read
    # can be refused instead of planned from.
    assert owned.expected == (
        ExpectedLot(scope="ibkr_alpha_aaaa1111", symbol="MU"),
        ExpectedLot(scope="ibkr_beta_bbbb2222", symbol="SNAP"),
    )
    plan = _plan(
        _PlanSpec(
            positions=(_pos("MU", 41, 5.0), _pos("SNAP", 51, -6.0)),
            owned=(
                _Owned("41", 5.0, "ibkr_alpha_aaaa1111"),
                _Owned("51", -6.0, "ibkr_beta_bbbb2222"),
            ),
        )
    )
    assert plan.rows == ()
    assert plan.skipped == ("MU already owned", "SNAP already owned")


# --- (d) the CLI posture: dry by default, refuse a live bot -------------------


@dataclass(frozen=True)
class _Wired:
    """The temp live book + config the IBKR adopt CLI drives."""

    ledger: SqliteLedger
    config_path: str
    env: LivePaths


@pytest.fixture()
def wired(live_env: LivePaths) -> _Wired:
    """A temp book and a config whose symbols are the captured snapshot's."""
    config = write_strategy_config(live_env.root, symbols=["MPWR", "MU", "SNAP"])
    return _Wired(
        ledger=SqliteLedger(live_env.live_db), config_path=config, env=live_env
    )


@contextmanager
def _ibkr_book(
    *,
    positions: tuple[Mapping[str, object], ...] | None = None,
) -> Generator[respx.MockRouter]:
    """respx serving the captured IBKR snapshot at the real gateway routes."""
    rows = (
        cast(
            "tuple[Mapping[str, object], ...]", payload("ibkr_adopt.json", "positions")
        )
        if positions is None
        else positions
    )
    with respx.mock(assert_all_called=False) as router:
        ibkr_routes(router, rows)
        yield router


def _adopt(config_path: str, *args: str, adapter: str = "ibkr") -> Result:
    """``live adopt`` (dry by default) against *adapter*'s broker."""
    return CliRunner().invoke(
        live_cli.live_adopt, [config_path, "--adapter", adapter, *args]
    )


def _scope(config_path: str) -> str:
    return _config_scope(config_path, "ibkr")


def test_with_yes_the_plan_lands_and_seeds_a_fresh_scope(wired: _Wired) -> None:
    """``--yes`` is what writes; a re-minted scope seeds the config's capital."""
    scope = _scope(wired.config_path)
    assert wired.ledger.strategies_of(scope) == ()  # the re-minted-scope premise

    with _ibkr_book():
        result = _adopt(wired.config_path, "--yes")

    assert result.exit_code == 0, result.output
    assert wired.ledger.executions_count_of(scope) == 2
    assert sorted(row.symbol for row in wired.ledger.executions_of(scope)) == [
        "MU",
        "SNAP",
    ]
    assert wired.ledger.initial_capital_of(scope) == pytest.approx(50000.0)
    sunk = sum(row.cash_delta for row in wired.ledger.executions_of(scope))
    assert wired.ledger.cash_of(scope) == pytest.approx(50000.0 + sunk)
    assert sunk == pytest.approx(_PLANNED_DELTA)


def test_a_live_bot_refuses_the_adoption(wired: _Wired) -> None:
    """A running cycle must never have its book mutated under it."""
    scope = _scope(wired.config_path)
    write_pid_row(wired.env.live_db, LifeStamp(scope, 4242, _TS), wired.config_path)
    with held_bot_lock(wired.env.live_db, scope), _ibkr_book():
        result = _adopt(wired.config_path, "--yes")
    assert result.exit_code == 1
    assert wired.ledger.executions_count_of(scope) == 0


def test_a_cycle_holding_the_lease_refuses_the_adoption(wired: _Wired) -> None:
    """A lease held by an in-flight cycle must refuse BEFORE the broker read."""
    scope = _scope(wired.config_path)
    with wired.ledger.cycle_lease(scope), _ibkr_book() as router:
        result = _adopt(wired.config_path, "--yes")
        reads = len(router.calls)
    assert result.exit_code == 1
    # The lease spans the probe, the READ and the write. A lease narrowed to wrap
    # only the write still exits 1 with 0 fills (the write refuses too) — so the
    # broker being consulted at all is what reddens this test: the read ran before
    # the lock was confirmed, and a cycle could mutate the book in between.
    assert reads == 0
    assert wired.ledger.executions_count_of(scope) == 0


def test_a_locked_database_is_a_refusal_not_a_traceback(wired: _Wired) -> None:
    """A book that cannot be written is the SAME refusal as a held lease: exit 1."""
    os.chmod(wired.env.live_db, 0o444)
    try:
        with _ibkr_book():
            result = _adopt(wired.config_path, "--yes")
    finally:
        os.chmod(wired.env.live_db, 0o644)
    assert result.exit_code == 1


def test_adopt_on_a_shared_account_plans_only_the_residual(wired: _Wired) -> None:
    """R: the shared account's sibling lots are owned; only OUR residual is planned."""
    wired.ledger.adopt_executions(
        "ibkr_sibling_bbbb2222", _rows(("SNAP", 12, "SELL", 606.0, 20.0))
    )
    wired.ledger.adopt_executions("sim_other", _rows(("MU", 11, "BUY", 2.0, 100.0)))

    with _ibkr_book():
        result = _adopt(wired.config_path)

    assert result.exit_code == 0, result.output
    assert "adopt-11" in result.output
    assert "adopt-12" not in result.output
    assert "skipped SNAP already owned" in result.output
    assert wired.ledger.executions_count_of(_scope(wired.config_path)) == 0


def test_an_unreadable_scope_is_warned_about_not_silently_dropped(
    wired: _Wired,
) -> None:
    """A dropped scope reads as unowned — the direction that permits double-booking."""
    wired.ledger.adopt_executions("junk", _rows(("MU", 41, "BUY", 5.0, 100.0)))
    with _ibkr_book():
        result = _adopt(wired.config_path)
    assert result.exit_code == 0, result.output
    assert "junk" in result.stderr


# --- (e) the cash seed: a re-minted scope starts from the config's capital ----
#
# A strategy-intent edit changes the config hash, so the scope is re-minted with
# NO `live_strategy` row. Planning from `cash_of`'s 0.0 default would then book
# fills onto a 0.00 base and, on `--yes`, seed a book whose base is permanently
# zero (`ensure_strategy` seeds on the FIRST write and never resets). The base is
# therefore `initial_capital_of(scope) or cfg.initial_capital`.


def test_yes_keeps_an_existing_scope_seed_and_never_re_seeds(wired: _Wired) -> None:
    """An existing book's seed WINS over the config's: never silently re-based."""
    scope = _scope(wired.config_path)
    seed_strategy(wired.ledger, SeedSpec(scope, 40000.0, "audit", "adopt_strat"))

    with _ibkr_book():
        result = _adopt(wired.config_path, "--yes")

    assert result.exit_code == 0, result.output
    # The config says 50000; the stored row must keep its original 40000.
    assert wired.ledger.initial_capital_of(scope) == pytest.approx(40000.0)
    sunk = sum(row.cash_delta for row in wired.ledger.executions_of(scope))
    assert wired.ledger.cash_of(scope) == pytest.approx(40000.0 + sunk)


def test_dry_run_plans_from_the_config_seed_and_writes_nothing(wired: _Wired) -> None:
    """The plan uses the config's seed and writes NOTHING, not even the row."""
    scope = _scope(wired.config_path)

    with _ibkr_book():
        result = _adopt(wired.config_path)

    assert result.exit_code == 0, result.output
    assert wired.ledger.executions_count_of(scope) == 0
    assert wired.ledger.strategies_of(scope) == ()  # not even the strategy row
    assert wired.ledger.initial_capital_of(scope) == 0.0


# --- (f) eToro adoption: fixture-driven, pid-keyed, single-read caveat --------

_MAPPED = (("AAPL", "3000"), ("TSLA", "3006"))


@dataclass(frozen=True)
class _EtoroSeed:
    """The eToro adopt fixture: config symbols, broker mappings, data symbols."""

    symbols: tuple[str, ...] = ("AAPL", "TSLA")
    mappings: tuple[tuple[str, str], ...] = _MAPPED
    data_symbols: tuple[tuple[str, str], ...] = ()


def _etoro_setup(env: LivePaths, seed: _EtoroSeed = _EtoroSeed()) -> str:
    """Seed the eToro data DB for *seed*; return the config path."""
    seed_data_db(
        env.data_db, DataSeed(symbols=seed.data_symbols, mappings=seed.mappings)
    )
    return write_strategy_config(env.root, symbols=list(seed.symbols))


def test_etoro_adopt_dry_plan_uses_pid_keys_and_writes_nothing(
    etoro_env: LivePaths,
) -> None:
    """Dry plan: pid-keyed rows, entry cash deltas, the single-read caveat, no writes."""
    config_path = _etoro_setup(etoro_env)
    ledger = SqliteLedger(etoro_env.live_db)
    with etoro_read("portfolio_with_positions.json") as router:
        result = _adopt(config_path, adapter="etoro")
        assert router.calls.call_count == 1
    assert result.exit_code == 0, result.output
    assert "adopt-etoro:910000001" in result.output
    assert "etoro:910000001" in result.output
    scope = _config_scope(config_path, "etoro")
    assert ledger.executions_count_of(scope) == 0
    assert ledger.strategies_of(scope) == ()


def test_etoro_adopt_yes_writes_the_fold_and_pf_reports_the_lots_as_owned(
    etoro_env: LivePaths,
) -> None:
    """``--yes`` writes pid-keyed fills; ``live pf`` then pairs them as owner=ours."""
    config_path = _etoro_setup(etoro_env)
    ledger = SqliteLedger(etoro_env.live_db)
    scope = _config_scope(config_path, "etoro")
    with etoro_read("portfolio_with_positions.json"):
        adopted = _adopt(config_path, "--yes", adapter="etoro")
    assert adopted.exit_code == 0, adopted.output
    fills = ledger.executions_of(scope)
    assert sorted((f.execution_id, f.position_id) for f in fills) == [
        ("adopt-etoro:910000001", "etoro:910000001"),
        ("adopt-etoro:910000002", "etoro:910000002"),
    ]
    assert ledger.cash_of(scope) == pytest.approx(49270.0)
    with etoro_read("portfolio_with_positions.json", rates="rates.json"):
        as_json = CliRunner().invoke(
            live_cli.live_pf, [config_path, "--adapter", "etoro", "-F", "json"]
        )
    assert as_json.exit_code == 0, as_json.output
    report = json.loads(as_json.output)
    assert [lot["owned"] for lot in report["broker"]["positions"]] == [True, True]
    assert sorted(lot["id"] for lot in report["stores"][0]["lots"]) == [
        "etoro:910000001",
        "etoro:910000002",
    ]
    assert report["divergence"] == []


def test_etoro_adopt_books_an_unbooked_pid_not_netted_by_a_sibling_pid(
    etoro_env: LivePaths,
) -> None:
    """B1: a fold lot on pid A must not hide an unbooked broker pid B (same symbol)."""
    config_path = _etoro_setup(etoro_env, _EtoroSeed(symbols=("AAPL",)))
    ledger = SqliteLedger(etoro_env.live_db)
    scope = _config_scope(config_path, "etoro")
    ledger.adopt_executions(
        scope, _rows(("AAPL", "etoro:910000999", "BUY", 1.5, 100.0))
    )
    with etoro_read("portfolio_with_positions.json"):
        result = _adopt(config_path, adapter="etoro")
    assert result.exit_code == 0, result.output
    assert "adopt-etoro:910000001" in result.output
    assert "AAPL already owned" not in result.output


def test_etoro_two_pids_on_one_symbol_are_skipped_never_netted(
    etoro_env: LivePaths,
) -> None:
    """Q-A: several pids on one symbol are SKIPPED with a named reason, zero rows."""
    config_path = _etoro_setup(
        etoro_env,
        _EtoroSeed(symbols=("BTC@etoro",), mappings=(("BTC@etoro", "100000"),)),
    )
    ledger = SqliteLedger(etoro_env.live_db)
    with etoro_read("portfolio_executed_positions.json"):
        result = _adopt(config_path, adapter="etoro")
    assert result.exit_code == 0, result.output
    assert "skipped BTC@etoro held as 2 lots" in result.output
    assert "adopt-etoro:" not in result.output
    assert ledger.executions_count_of(_config_scope(config_path, "etoro")) == 0


def test_etoro_adopt_resized_replan_collides_and_never_double_books(
    etoro_env: LivePaths,
) -> None:
    """The same pid at a new size raises AdoptConflictError and rolls back."""
    config_path = _etoro_setup(etoro_env)
    ledger = SqliteLedger(etoro_env.live_db)
    scope = _config_scope(config_path, "etoro")
    first_status, first_body = etoro_fixture("portfolio_equity_executed.json")
    second_status, second_body = etoro_fixture("portfolio_with_positions.json")
    replies = iter(
        [
            httpx.Response(first_status, json=first_body),
            httpx.Response(second_status, json=second_body),
        ]
    )
    with respx.mock(assert_all_called=False) as router:
        router.get(ETORO_PORTFOLIO).mock(side_effect=lambda _request: next(replies))
        first = _adopt(config_path, "--yes", adapter="etoro")
        assert first.exit_code == 0, first.output
        cash_after_first = ledger.cash_of(scope)
        second = _adopt(config_path, "--yes", adapter="etoro")
    assert second.exit_code == 1
    assert "adopt-etoro:910000001" in second.stderr
    assert "already booked" in second.stderr
    assert ledger.executions_count_of(scope) == 1
    assert ledger.cash_of(scope) == pytest.approx(cash_after_first)


def test_etoro_adopt_holds_the_lease_across_the_broker_read(
    etoro_env: LivePaths,
) -> None:
    """The eToro lease spans the portfolio read, and a plan-only run writes nothing."""
    config_path = _etoro_setup(etoro_env)
    ledger = SqliteLedger(etoro_env.live_db)
    scope = _config_scope(config_path, "etoro")
    status, body = etoro_fixture("portfolio_with_positions.json")
    lease_states: list[str] = []

    def guarded(_request: object) -> httpx.Response:
        try:
            with ledger.cycle_lease(scope):
                lease_states.append("free")
        except CycleInProgressError:
            lease_states.append("held")
        return httpx.Response(status, json=body)

    with respx.mock(assert_all_called=False) as router:
        route = router.get(ETORO_PORTFOLIO).mock(side_effect=guarded)
        result = _adopt(config_path, adapter="etoro")
    assert result.exit_code == 0, result.output
    assert route.call_count == 1
    assert lease_states == ["held"]
    assert ledger.executions_count_of(scope) == 0
    assert ledger.strategies_of(scope) == ()


def test_etoro_adopt_plan_only_resolves_an_unmapped_id_without_writing_a_mapping(
    etoro_env: LivePaths,
) -> None:
    """A plan-only eToro run writes NO broker_symbol row (wave-1 dry contract)."""
    config_path = _etoro_setup(
        etoro_env,
        _EtoroSeed(symbols=("SPY",), mappings=(), data_symbols=(("SPY", "SMART"),)),
    )
    ledger = SqliteLedger(etoro_env.live_db)
    with etoro_read("portfolio_equity_executed.json", instruments="instruments.json"):
        result = _adopt(config_path, adapter="etoro")
    assert result.exit_code == 0, result.output
    assert "SPY" in result.output
    assert broker_symbol_rows(etoro_env.data_db) == []
    assert ledger.executions_count_of(_config_scope(config_path, "etoro")) == 0
