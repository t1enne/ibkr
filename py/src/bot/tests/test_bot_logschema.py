"""Critical-path tests for the bot log: exit codes, rotation, scope identity; payload fixtures live in ``src/live/adapters/ibkr/tests/fixtures/``."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd
import pytest
import respx
from click.testing import CliRunner

from src.bot.cli import bot_group, load_scope
from src.bot.journal import FileJournal, rotate
from src.bot.logs import FollowStart, follow
from src.bot.logschema import Level, LogLine
from src.bot.loop import BotOptions, LoopRequest, run_loop
from src.bot.registry import BotRegistry
from src.bot.targets import TargetOptions, name_of, resolve_targets
from src.bot.tests.support import bot_registry, env_vars, mini_cfg, write_config
from src.live.adapters.ibkr.tests.conftest import (
    BASE,
    SUBMIT,
    BrokerCase,
    FakeExposure,
    broker,
    failure,
    open_intent,
    response,
)
from src.live.cycle import CycleOutcome
from src.live.ports import LifeStamp
from src.live.types import LiveConfig

OPEN_ORDERS = f"{BASE}iserver/account/orders"
TRADES = f"{BASE}iserver/account/trades"
POSITIONS = f"{BASE}portfolio/DU452563/positions/0"


class RecordingJournal:
    """A ``Journal`` double that records every emitted line (no file at all)."""

    def __init__(self) -> None:
        self.lines: list[LogLine] = []

    def emit(self, level: Level, event: str, fields: Mapping[str, str]) -> None:
        extra = {"scope": "sim_x", "pid": "1", **fields}
        stamp = pd.Timestamp("2026-01-01T00:00:00Z")
        assert isinstance(stamp, pd.Timestamp)
        self.lines.append(LogLine(stamp, level, event, extra))

    def events(self) -> list[str]:
        return [line.event for line in self.lines]

    def codes(self, event: str) -> list[str]:
        return [line.fields["code"] for line in self.lines if line.event == event]


@dataclass
class ScriptedCycle:
    """The ``RunCycleFn`` seam: replays scripted codes and counts its calls."""

    codes: Sequence[int]
    calls: int = 0

    def __call__(self, config_path: str, max_age_days: int) -> CycleOutcome:
        self.calls += 1
        index = min(self.calls - 1, len(self.codes) - 1)
        return CycleOutcome(
            exit_code=self.codes[index],
            report=None,
            scope="",
        )


class _NeverSpawner:
    """A ``BotSpawner`` that fails the test if anything is actually spawned."""

    def spawn(self, argv: Sequence[str], log_path: Path) -> int:
        raise AssertionError("a dry run must never spawn")


# --- §2 exit codes: a log failure never changes the cycle's code ------------


def _noop_sync(cfg: LiveConfig, *, today) -> None:
    del cfg, today


def test_log_write_failure_does_not_change_cycle_code(tmp_path: Path) -> None:
    """An unwritable log still exits 0 and stamps the pid row with 0."""
    scope = "sim_logfail_deadbeef"
    # A path whose parent is a FILE: mkdir/open must fail, deterministically.
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory")
    journal = FileJournal(path=blocker / "x.log", scope=scope, pid=1)
    request, registry = _request(tmp_path, scope=scope, journal=journal)

    assert run_loop(request) == 0
    row = registry.probe(scope)
    assert row is not None and row.exit_code == 0


def test_stop_observed_logged_then_exit_zero(tmp_path: Path) -> None:
    """A stop flag at the sleep point journals ``stop.observed`` and exits 0."""
    scope = "sim_stop_observed_deadbeef"
    journal = RecordingJournal()
    request, _ = _request(tmp_path, scope=scope, journal=journal)

    assert run_loop(request) == 0
    assert "stop.observed" in journal.events()
    assert journal.codes("bot.exit") == ["0"]


def test_transient_retries_exhaust_logs_terminal_code(tmp_path: Path) -> None:
    """Exhausted retries journal ``retries.exhausted`` and exit the last code."""
    scope = "sim_exhaust_deadbeef"
    journal = RecordingJournal()
    cycle = ScriptedCycle([1])  # always transient
    request, registry = _request(
        tmp_path,
        scope=scope,
        options=BotOptions(retries=1),  # first + 1 retry, then the bound bites
        run_cycle=cycle,
        sleep=lambda seconds: None,  # never writes the flag: run to the bound
        journal=journal,
    )

    assert run_loop(request) == 1
    assert cycle.calls == 2
    assert "retries.exhausted" in journal.events()
    assert journal.codes("bot.exit") == ["1"]
    # The line's code and the row's code are written from the same value.
    assert journal.codes("cycle.exit")[-1] == "1"
    row = registry.probe(scope)
    assert row is not None and row.exit_code == 1


def _request(tmp_path: Path, **overrides) -> tuple[LoopRequest, BotRegistry]:
    """A scripted LoopRequest plus the temp registry it writes to."""
    registry = bot_registry(tmp_path)
    scope = overrides.get("scope", "sim_x_deadbeef")

    def mark_stop(seconds: float) -> None:
        del seconds
        registry.stop_flag_path(scope).write_text("")

    base = LoopRequest(
        config_path="/cfg.json",
        cfg=mini_cfg(),
        scope=scope,
        registry=registry,
        options=BotOptions(retries=0),
        run_cycle=ScriptedCycle([0]),
        sync=_noop_sync,
        sleep=mark_stop,
    )
    return replace(base, **overrides), registry


# --- §6 durability: rotation bounds, and a follower survives it -------------


def test_rotation_keeps_n_files_and_follow_reopens(tmp_path: Path) -> None:
    """Rotation keeps ``keep`` generations, and ``follow`` continues on the fresh file."""
    path = tmp_path / "sim_x.log"
    journal = FileJournal(path=path, scope="sim_x", pid=1, max_bytes=80, keep=2)

    for index in range(12):
        journal.emit("INFO", "cycle.exit", {"n": str(index)})

    generations = sorted(p.name for p in tmp_path.iterdir())
    assert generations == ["sim_x.log", "sim_x.log.1", "sim_x.log.2"]
    # The bound is checked BEFORE an append, so the live file may exceed it by
    # at most one line — never by a whole generation's worth.
    assert path.stat().st_size < 80 + 200

    # A follower positioned at the live file's end must land on the REPLACEMENT
    # file, not the renamed generation: the inode is the evidence.
    offset = path.stat().st_size
    before_inode = path.stat().st_ino
    landed: list[int] = []
    marker = "INFO cycle.exit n=after-rotation"
    journal_after = FileJournal(path=path, scope="sim_x", pid=1, max_bytes=80, keep=2)

    def tick() -> str | None:
        if landed:
            return None
        # Force a rotation, then append exactly one recognisable line.
        path.write_bytes(b"x" * 200)
        landed.append(1)
        journal_after.emit("INFO", "cycle.exit", {"n": "after-rotation"})
        return ""

    seen = list(follow(FollowStart(path, offset), tick))

    rotated_inode = path.stat().st_ino
    assert rotated_inode != before_inode, "the rotation must replace the live file"
    # The follower yielded the post-rotation line: it is on the live inode, not
    # replaying the renamed generation it was holding.
    assert any(marker in line for line in seen), seen


def test_rotate_zero_disables_and_renames_instead_of_truncating(
    tmp_path: Path,
) -> None:
    """``max_bytes=0`` never rotates; a real rotation RENAMES the live file."""
    path = tmp_path / "a.log"
    path.write_bytes(b"x" * 500)

    rotate(path, max_bytes=0, keep=2)
    assert path.stat().st_size == 500
    assert not (tmp_path / "a.log.1").exists()

    rotate(path, max_bytes=100, keep=1)
    assert (tmp_path / "a.log.1").stat().st_size == 500
    # A follower then sees the live name appear from zero, rather than replaying
    # a copied-and-truncated file.
    assert not path.exists()


# --- §5 identity/scope: registry-row-first, never re-minted -----------------


def test_registry_row_owns_the_scope_for_read_only_commands(tmp_path: Path) -> None:
    registry = bot_registry(tmp_path)
    config = write_config(tmp_path / "cfg.json")
    _, scope = load_scope(config)
    registry.write_pid_record(LifeStamp(scope, 4242, pd.Timestamp.now()), config)
    Path(config).unlink()
    target = resolve_targets(
        registry,
        [name_of(config)],
        TargetOptions(mint=lambda _: pytest.fail("reminted")),
    )[0]
    assert target.scope == scope and target.from_registry
    runner = CliRunner()
    env = {
        "IBKR_LIVE_DB_PATH": str(tmp_path / "live.db"),
        "IBKR_BOT_RUNTIME_DIR": str(tmp_path / "runtime"),
    }
    with env_vars(**env):
        ls = runner.invoke(bot_group, ["ls", "-q", scope])
        inspected = runner.invoke(bot_group, ["inspect", scope])
        assert ls.exit_code == 0 and ls.output.strip() == scope
        assert inspected.exit_code == 0 and scope in inspected.output
        assert runner.invoke(bot_group, ["info"]).exit_code == 0


# --- §5 identity/scope: a re-mint is refused, never half-followed ----------


def test_start_refuses_a_row_whose_scope_is_not_the_filename_scope(
    tmp_path: Path,
) -> None:
    """A legacy hash-scope row over a config spawns NOTHING, exit 1."""
    from src.bot.cli import RestartRequest, StartRequest, restart_one, start_one
    from src.bot.targets import BotTarget

    registry = bot_registry(tmp_path)
    config = write_config(tmp_path / "cfg.json")
    _, minted = load_scope(config)
    original = f"{minted}_deadbeef"  # a pre-filename legacy hash scope
    fd = registry.acquire_lifetime(original)
    registry.write_pid_record(LifeStamp(original, 4242, pd.Timestamp.now()), config)
    rows_before = sorted(row.scope for row in registry.list_bots())
    target = BotTarget(config, original, True)
    start = StartRequest(registry, _NeverSpawner(), target)
    try:
        started = start_one(start)
        restarted = restart_one(RestartRequest(start, 0.1))
        dry = start_one(StartRequest(registry, _NeverSpawner(), target, dry_run=True))
        rows_after = sorted(row.scope for row in registry.list_bots())
    finally:
        os.close(fd)

    for outcome in (started, restarted, dry):
        assert not outcome.ok, outcome
    # No child under EITHER identity, and no new row: the only row is the old one.
    assert rows_after == rows_before == [original]
    assert not registry.stop_flag_path(minted).exists()


# --- §1/§2: the journal rides on the loop, never before a cycle -------------


@respx.mock
@pytest.mark.asyncio
async def test_order_safety_unchanged_by_journal(
    tmp_path: Path,
) -> None:
    """A failed working-orders read still POSTs nothing beside the live journal."""
    submit = respx.post(SUBMIT).mock(
        return_value=response("responses.json", "submit_accepted")
    )
    respx.get(OPEN_ORDERS).mock(
        return_value=response("responses.json", "unauth_error", status=500)
    )
    # The execution-window sweep runs BEFORE the working-orders read; the
    # positions route is the account read a bare ``place`` also makes.
    respx.get(TRADES).mock(return_value=response("responses.json", "empty_trades"))
    respx.get(POSITIONS).mock(return_value=response("responses.json", "empty_list"))
    registry = bot_registry(tmp_path)
    scope = "sim_ordersafety_deadbeef"

    with env_vars(IBKR_BOT_RUNTIME_DIR=str(tmp_path / "runtime")):
        error = failure(
            await broker(BrokerCase(exposure=FakeExposure())).place(open_intent())
        )
        code = run_loop(_request(tmp_path, scope=scope)[0])

    assert error.kind in {"transport", "auth", "rate_limit"}
    assert submit.call_count == 0  # fail CLOSED: nothing sent
    # The loop's journal really was on the path: it wrote this scope's file.
    assert code == 0
    assert "code=0" in registry.log_path(scope).read_text()
