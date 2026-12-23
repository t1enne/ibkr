"""Filename scope: pure derivation, adapter separation, intent guard, migrate-scope."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from src.bot.liveness import bot_pid_path
from src.live.adapters.ibkr.trades import StrategyBook, reconcile
from src.live.adapters.sim.store import SimBook, SimBookStore, resolve_sim_book_path
from src.live.cli import live_group
from src.live.cycle import intent_guard
from src.live.ledger import BookSave, SqliteLedger
from src.live.scope import filename_scope, parse_scope, scope_of
from src.live.tests.env import LivePaths
from src.live.tests.ledgers import SeedSpec, live_ledger, seed_strategy
from src.live.tests.test_ledger import _EXEC, _exec
from src.live.types import IntentGuardRequest


def test_scope_ignores_config_content(tmp_path: Path) -> None:
    """Same path, any content -> same scope (edits never re-mint)."""
    path = tmp_path / "my_strat.json"
    path.write_text("{}")
    before = filename_scope(str(path), "sim")
    path.write_text('{"symbols": ["ZZZ"], "warmup": "9y"}')
    assert filename_scope(str(path), "sim") == before == "sim_my_strat"


@dataclass(frozen=True)
class _ScopeCase:
    """One filename-scope derivation: the relative path, the adapter, the scope."""

    sub: str
    adapter: str
    expected: str


@pytest.mark.parametrize(
    "case",
    [
        _ScopeCase("strat.json", "ibkr", "ibkr_strat"),
        _ScopeCase("strat.json", "sim", "sim_strat"),
        _ScopeCase("one/strat.json", "sim", "sim_strat"),
        _ScopeCase("two/strat.json", "sim", "sim_strat"),
        _ScopeCase("My Strat!.json", "sim", "sim_my-strat"),
        _ScopeCase("!!!.json", "sim", "sim_config"),
    ],
    ids=["ibkr", "sim", "dir-one", "dir-two", "odd-chars", "empty-stem"],
)
def test_filename_scope_is_the_adapter_plus_the_sanitized_stem(
    tmp_path: Path, case: _ScopeCase
) -> None:
    """Cat 5: the scope is ``<adapter>_<stem>``; the stem is the whole identity.

    Adapters never share a scope, two directories collide on one stem (the stated
    assumption), and an odd filename slugs into the scope charset.
    """
    assert filename_scope(str(tmp_path / case.sub), case.adapter) == case.expected


def test_legacy_hash_scope_still_parses() -> None:
    """Pre-filename books parse as legacy (migrate-scope --from names them)."""
    parts = parse_scope("ibkr_momentum_deadbeef")
    assert parts is not None
    assert (parts.adapter, parts.config_name, parts.instance) == (
        "ibkr",
        "momentum",
        "deadbeef",
    )
    assert scope_of(parts) == "ibkr_momentum_deadbeef"
    current = parse_scope("sim_my_strat")
    assert current is not None
    assert (current.config_name, current.instance) == ("my_strat", "")


REMOVED = IntentGuardRequest(
    "oldhash", "newhash", True, removed_symbols=("MSFT",), accept=True
)


def test_intent_guard_over_existing_audit_hash() -> None:
    """Cats 1/2: changed+exposed refuses; accept/flat proceeds; removed refuses."""

    cases = (
        (IntentGuardRequest("oldhash", "newhash", True), True),
        (IntentGuardRequest("oldhash", "newhash", True, accept=True), False),
        (IntentGuardRequest("oldhash", "newhash", False), False),
        (IntentGuardRequest("samehash", "samehash", True), False),
        (IntentGuardRequest(None, "newhash", True), False),
        (REMOVED, True),
    )
    for request, refuses in cases:
        assert (intent_guard(request) is not None) is refuses, request
    removed = intent_guard(REMOVED)
    assert removed is not None and removed.stranded_symbols == ("MSFT",)


def test_move_scope_preserves_fills_and_refuses_reused_source(tmp_path: Path) -> None:
    """Cats 3/6: fills move byte-count-identical; source rows are gone after."""
    ledger = live_ledger(tmp_path / "live.db")
    _seed_legacy(ledger)

    moved, strategies = ledger.move_scope(_LEGACY, "ibkr_strat")
    assert (moved, strategies) == (2, 1)
    assert ledger.executions_count_of("ibkr_strat") == 2
    assert ledger.executions_count_of(_LEGACY) == 0
    assert ledger.audit_hash_of("ibkr_strat") == "hash1"
    with pytest.raises(ValueError, match="no strategy row"):
        ledger.move_scope(_LEGACY, "ibkr_other")
    with pytest.raises(ValueError, match="already holds fills"):
        # Destination (here: itself) already holds fills — never merge folds.
        ledger.move_scope("ibkr_strat", "ibkr_strat")


# --- migrate-scope: a real ledger, a real pid row, a real sim entry ---------

_LEGACY = "ibkr_old_deadbeef"
_CURRENT = "ibkr_old"


def _seed_legacy(ledger: SqliteLedger) -> None:
    """One legacy scope holding two fills, a strategy row and a bot pid row."""
    seed_strategy(ledger, SeedSpec(_LEGACY, 100_000.0, "hash1", "strat"))
    executions = (
        _exec("e1", replace(_EXEC, scope=_LEGACY)),
        _exec("e2", replace(_EXEC, scope=_LEGACY)),
    )
    book, _ = reconcile(_LEGACY, executions, StrategyBook())
    ledger.save_book(
        BookSave(
            scope=_LEGACY,
            book=book,
            executions=executions,
            initial_capital=100_000.0,
        )
    )


def _seed_bot_row(db: Path, text: str = '{"scope": "ibkr_old_deadbeef"}') -> Path:
    """Write the legacy scope's pid row file; return its path."""
    path = Path(bot_pid_path(db, _LEGACY))
    path.write_text(text)
    return path


def _migrate(*args: str) -> Result:
    return CliRunner().invoke(
        live_group, ["migrate-scope", "--from", _LEGACY, "--to", _CURRENT, *args]
    )


def test_migrate_scope_moves_the_fold_and_renames_both_files(
    live_env: LivePaths,
) -> None:
    """Cat 6: the confirmed move carries the fills, the pid row and the sim entry."""
    ledger = SqliteLedger(live_env.live_db)
    _seed_legacy(ledger)
    pid_row = _seed_bot_row(live_env.live_db)
    SimBookStore(resolve_sim_book_path()).write(
        _LEGACY, SimBook(account="SIM", positions=({"position_id": "L1"},))
    )

    result = _migrate("--yes")

    assert result.exit_code == 0, result.output
    assert ledger.executions_count_of(_CURRENT) == 2
    assert ledger.executions_count_of(_LEGACY) == 0
    assert not pid_row.exists()
    moved_row = json.loads(Path(bot_pid_path(live_env.live_db, _CURRENT)).read_text())
    assert moved_row["scope"] == _CURRENT
    store = SimBookStore(resolve_sim_book_path())
    assert store.read(_CURRENT).positions == ({"position_id": "L1"},)


def test_migrate_scope_plan_moves_nothing(live_env: LivePaths) -> None:
    """Cat 6: plan mode writes no row and renames nothing."""
    ledger = SqliteLedger(live_env.live_db)
    _seed_legacy(ledger)
    pid_row = _seed_bot_row(live_env.live_db)

    result = _migrate()

    assert result.exit_code == 0, result.output
    assert ledger.executions_count_of(_CURRENT) == 0
    assert ledger.executions_count_of(_LEGACY) == 2
    assert pid_row.exists()


def test_migrate_scope_is_refused_while_a_cycle_holds_the_lease(
    live_env: LivePaths,
) -> None:
    """Cat 6: the move holds BOTH scopes' leases, so a cycle in flight refuses it."""
    ledger = SqliteLedger(live_env.live_db)
    _seed_legacy(ledger)
    with ledger.cycle_lease(_LEGACY):
        result = _migrate("--yes")

    assert result.exit_code == 1, result.output
    assert ledger.executions_count_of(_LEGACY) == 2


def test_migrate_scope_rename_failure_is_loud_not_swallowed(
    live_env: LivePaths,
) -> None:
    """Cat 6: rename failure exits nonzero, names it, says the move committed."""
    ledger = SqliteLedger(live_env.live_db)
    _seed_legacy(ledger)
    _seed_bot_row(live_env.live_db, "{not json")

    result = _migrate("--yes")

    assert result.exit_code == 1
    assert ledger.executions_count_of(_CURRENT) == 2
