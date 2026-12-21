"""Filename scope: pure derivation, adapter separation, guard, migrate-scope.

Categories (AGENTS.md ``src/live`` eligibility): identity/scope (5), exit
contract (2), money/book (3), durability (6). What is pinned:

* scope = ``<adapter>_<filename_stem>`` regardless of config CONTENT — edits
  (intent or friction) never re-mint (cat 5);
* adapters never share a scope (cat 5);
* same stem in different directories collides — the stated assumption, no
  disambiguation machinery (cat 5);
* legacy ``<adapter>_<name>_<8hex>`` scopes still parse (migrate only);
* the exposed-intent guard diffs hashes against the existing
  ``live_strategy.strategy_id`` audit field — removed symbols refuse
  unconditionally (cats 1/2);
* ``move_scope`` preserves fill counts exactly and refuses a reused source
  (cats 3/6).

Methodology: pure calls plus one temp-sqlite ledger round-trip. No rendering,
no mock-wiring assertions.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest
from click.testing import CliRunner

from src.live.adapters.ibkr.trades import StrategyBook, reconcile
from src.live.cli import live_group
from src.live.cycle import intent_guard
from src.live.ledger import BookSave, StrategySeed
from src.live.scope import filename_scope, parse_scope, scope_of
from src.live.tests.ledgers import live_ledger
from src.live.tests.test_ledger import _EXEC, _exec
from src.live.types import IntentGuardRequest


def test_scope_ignores_config_content(tmp_path: Path) -> None:
    """Same path, any content → same scope (edits never re-mint)."""
    path = tmp_path / "my_strat.json"
    path.write_text("{}")
    before = filename_scope(str(path), "sim")
    path.write_text('{"symbols": ["ZZZ"], "warmup": "9y"}')
    assert filename_scope(str(path), "sim") == before == "sim_my_strat"


def test_adapter_prefix_separates_scopes(tmp_path: Path) -> None:
    """Cat 5: ibkr and sim on the same file never share a scope."""
    path = str(tmp_path / "strat.json")
    assert filename_scope(path, "ibkr") == "ibkr_strat"
    assert filename_scope(path, "sim") == "sim_strat"


def test_same_stem_different_directories_collide(tmp_path: Path) -> None:
    """Stated assumption: stem identity is the whole identity (no disambiguation)."""
    a = filename_scope(str(tmp_path / "one" / "strat.json"), "sim")
    b = filename_scope(str(tmp_path / "two" / "strat.json"), "sim")
    assert a == b == "sim_strat"


def test_stem_sanitized_to_scope_charset(tmp_path: Path) -> None:
    """Odd filenames slug into the scope charset; empty falls back to config."""
    assert filename_scope(str(tmp_path / "My Strat!.json"), "sim") == "sim_my-strat"
    assert filename_scope(str(tmp_path / "!!!.json"), "sim") == "sim_config"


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


def test_intent_guard_over_existing_audit_hash() -> None:
    """Cats 1/2: changed+exposed refuses; accept/flat proceeds; removed refuses."""

    def _guard(request: IntentGuardRequest):
        return intent_guard(request)

    assert (
        _guard(
            IntentGuardRequest(
                existing_hash="oldhash", new_hash="newhash", exposed=True
            )
        )
        is not None
    )
    assert (
        _guard(
            IntentGuardRequest(
                existing_hash="oldhash",
                new_hash="newhash",
                exposed=True,
                accept=True,
            )
        )
        is None
    )
    assert (
        _guard(
            IntentGuardRequest(
                existing_hash="oldhash", new_hash="newhash", exposed=False
            )
        )
        is None
    )
    assert (
        _guard(
            IntentGuardRequest(
                existing_hash="samehash", new_hash="samehash", exposed=True
            )
        )
        is None
    )
    assert (
        _guard(IntentGuardRequest(existing_hash=None, new_hash="newhash", exposed=True))
        is None
    )
    refused = _guard(
        IntentGuardRequest(
            existing_hash="oldhash",
            new_hash="newhash",
            exposed=True,
            removed_symbols=("MSFT",),
            accept=True,
        )
    )
    assert refused is not None
    assert refused.stranded_symbols == ("MSFT",)


def test_move_scope_preserves_fills_and_refuses_reused_source(tmp_path: Path) -> None:
    """Cats 3/6: fills move byte-count-identical; source rows are gone after."""
    ledger = live_ledger(tmp_path / "live.db")
    ledger.ensure_strategy(
        StrategySeed(
            strategy_id="hash1",
            scope="ibkr_old_deadbeef",
            name="strat",
            initial_capital=100_000.0,
        )
    )
    ex1, ex2 = (
        _exec("e1", replace(_EXEC, scope="ibkr_old_deadbeef")),
        _exec("e2", replace(_EXEC, scope="ibkr_old_deadbeef")),
    )
    book, _ = reconcile("ibkr_old_deadbeef", (ex1, ex2), StrategyBook())
    ledger.save_book(
        BookSave(
            scope="ibkr_old_deadbeef",
            book=book,
            executions=(ex1, ex2),
            initial_capital=100_000.0,
        )
    )

    moved, strategies = ledger.move_scope("ibkr_old_deadbeef", "ibkr_strat")
    assert (moved, strategies) == (2, 1)
    assert ledger.executions_count_of("ibkr_strat") == 2
    assert ledger.executions_count_of("ibkr_old_deadbeef") == 0
    assert ledger.audit_hash_of("ibkr_strat") == "hash1"
    with pytest.raises(ValueError, match="no strategy row"):
        ledger.move_scope("ibkr_old_deadbeef", "ibkr_other")
    with pytest.raises(ValueError, match="already holds fills"):
        # Destination (here: itself) already holds fills — never merge folds.
        ledger.move_scope("ibkr_strat", "ibkr_strat")


class _MigrateFakeLedger:
    """Records lease order + held leases at move time (cat 6 evidence)."""

    def __init__(self) -> None:
        self.held: list[str] = []
        self.taken: list[str] = []
        self.held_at_move: list[str] = []
        self.moved = False

    @contextmanager
    def cycle_lease(self, scope: str = "") -> Generator[None]:
        self.taken.append(scope)
        self.held.append(scope)
        try:
            yield None
        finally:
            self.held.remove(scope)

    def executions_count_of(self, scope: str) -> int:
        return 2

    def move_scope(self, source: str, target: str) -> tuple[int, int]:
        self.held_at_move = list(self.held)
        self.moved = True
        return (2, 1)


class _MigrateFakeRegistry:
    def probe(self, scope: str) -> None:
        return None


def _install_migrate_fakes(
    monkeypatch: pytest.MonkeyPatch, ledger: _MigrateFakeLedger
) -> list[str]:
    renames: list[str] = []
    monkeypatch.setattr("src.live.cli.SqliteLedger", lambda *a, **k: ledger)
    monkeypatch.setattr(
        "src.live.cli.BotRegistry", lambda *a, **k: _MigrateFakeRegistry()
    )
    monkeypatch.setattr(
        "src.live.cli._rename_bot_row", lambda s, t: renames.append("bot")
    )
    monkeypatch.setattr(
        "src.live.cli._rename_sim_entry", lambda s, t: renames.append("sim")
    )
    return renames


def test_migrate_scope_lease_held_sorted_during_move(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cat 6: both leases held (sorted order) around probe+move; renames run."""
    ledger = _MigrateFakeLedger()
    renames = _install_migrate_fakes(monkeypatch, ledger)
    result = CliRunner().invoke(
        live_group,
        ["migrate-scope", "--from", "ibkr_old_deadbeef", "--to", "ibkr_old", "--yes"],
    )
    assert result.exit_code == 0, result.output
    assert ledger.taken == ["ibkr_old", "ibkr_old_deadbeef"]  # sorted, fixed order
    assert ledger.held_at_move == ["ibkr_old", "ibkr_old_deadbeef"]
    assert renames == ["bot", "sim"]


def test_migrate_scope_plan_takes_no_lease(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cat 6: dry/plan mode takes no lease and moves nothing."""
    ledger = _MigrateFakeLedger()
    _install_migrate_fakes(monkeypatch, ledger)
    result = CliRunner().invoke(
        live_group,
        ["migrate-scope", "--from", "ibkr_old_deadbeef", "--to", "ibkr_old"],
    )
    assert result.exit_code == 0, result.output
    assert "plan:" in result.output and "dry run" in result.output
    assert ledger.taken == [] and not ledger.moved


def test_migrate_scope_rename_failure_is_loud_not_swallowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cat 6: rename failure exits nonzero, names it, says the move committed."""
    ledger = _MigrateFakeLedger()
    _install_migrate_fakes(monkeypatch, ledger)

    def boom(source: str, target: str) -> None:
        raise RuntimeError(f"rename bot pid row {source} -> {target} failed: boom")

    monkeypatch.setattr("src.live.cli._rename_bot_row", boom)
    result = CliRunner().invoke(
        live_group,
        ["migrate-scope", "--from", "ibkr_old_deadbeef", "--to", "ibkr_old", "--yes"],
    )
    assert result.exit_code == 1
    assert "rename bot pid row" in result.output
    assert "already committed" in result.output
    assert ledger.moved is True
