"""Critical-path tests for bot M1 (registry + spawn), per plan §7."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from click.testing import CliRunner

from src.bot.cli import StartOutcome, StartRequest, bot_group, load_scope, start_one
from src.bot.registry import BotRegistry
from src.bot.spawn import (
    READY_TIMEOUT_S,
    ready_fd_of,
    run_config_of,
    wait_ready,
)
from src.bot.targets import BotTarget
from src.bot.tests.support import bot_registry, env_vars, write_config
from src.live.ports import LifeStamp


def _target(config_path: str) -> BotTarget:
    """A config path as a resolved target (``start``'s unit of work)."""
    return BotTarget(config_path, load_scope(config_path)[1], False)


# Module path root for the spawned child: ``src.bot.registry`` must import
# with cwd = repo root (``python -c`` puts cwd on sys.path[0]).
_REPO_ROOT = Path(__file__).resolve().parents[3]


class FakeChildSpawner:
    """In-process stand-in for a spawned bot: claim the lifetime lock (kept open,
    so the bot reads LIVE until the process ends), write the pid row, signal
    the ready pipe. Scopes in ``skip_scopes`` die before claiming.
    """

    def __init__(self, registry: BotRegistry) -> None:
        self.registry = registry
        self.calls = 0
        self.held_fds: list[int] = []
        self.skip_scopes: set[str] = set()

    def spawn(self, argv: Sequence[str], log_path: Path) -> int:
        self.calls += 1
        cfg = run_config_of(argv)
        assert cfg is not None
        _, scope = load_scope(cfg)
        if scope in self.skip_scopes:
            return os.getpid()  # die before claiming: never touch the pipe
        fd = self.registry.acquire_lifetime(scope)
        self.held_fds.append(fd)
        self.registry.write_pid_record(
            LifeStamp(scope, os.getpid(), pd.Timestamp.now()),
            str(Path(cfg).resolve()),
        )
        ready = ready_fd_of(argv)
        if ready is not None:
            # Write but do NOT close: in-process, closing would also close the
            # parent's copy of the write end (a real child has its own dup).
            os.write(ready, b"1")
        return os.getpid()


class NoReadySpawner:
    """A child that dies without ever writing the ready byte."""

    def __init__(self) -> None:
        self.calls = 0

    def spawn(self, argv: Sequence[str], log_path: Path) -> int:
        self.calls += 1
        return os.getpid()


# --- 1. concurrent double start spawns a scope once --------------------------


def test_concurrent_double_start_spawns_once(tmp_path: Path) -> None:
    config = write_config(tmp_path / "cfg.json")
    registry = bot_registry(tmp_path)
    spawner = FakeChildSpawner(registry)
    _, scope = load_scope(config)

    barrier = threading.Barrier(2)
    outcomes: list[StartOutcome] = []
    errors: list[BaseException] = []

    def run_start() -> None:
        barrier.wait()
        try:
            outcomes.append(start_one(StartRequest(registry, spawner, _target(config))))
        except BaseException as exc:  # surface thread failures instead of hanging  # noqa: BLE001  # surface a thread failure instead of hanging
            errors.append(exc)

    threads = [threading.Thread(target=run_start) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    for thread in threads:
        assert not thread.is_alive(), "a concurrent start hung"
    assert not errors

    assert spawner.calls == 1  # exactly ONE process ever spawned for the scope
    spawned = [o for o in outcomes if o.spawned]
    assert len(spawned) == 1 and spawned[0].ok
    assert any(o.ok for o in outcomes)
    assert all(not o.spawned or o.ok for o in outcomes)

    record = registry.probe(scope)
    assert record is not None and record.state == "live"


def test_double_start_loser_is_ok_false(tmp_path: Path) -> None:
    config = write_config(tmp_path / "cfg.json")
    registry = bot_registry(tmp_path)
    with registry.claim(load_scope(config)[1]):
        loser = start_one(
            StartRequest(registry, FakeChildSpawner(registry), _target(config))
        )
    assert loser.spawned is False and loser.ok is False


def test_start_is_idempotent_after_live(tmp_path: Path) -> None:
    config = write_config(tmp_path / "cfg.json")
    registry = bot_registry(tmp_path)
    spawner = FakeChildSpawner(registry)
    request = StartRequest(registry, spawner, _target(config))
    try:
        first = start_one(request)
        second = start_one(request)
    finally:
        for fd in spawner.held_fds:
            os.close(fd)

    assert first.ok
    assert second.ok
    assert spawner.calls == 1  # a second start must NOT spawn a second process


# --- 1b. failed-claim path: reported, no live row, and BOUNDED (no 60 s hang) ---


def test_start_failed_claim_is_reported_and_bounded(tmp_path: Path) -> None:
    config = write_config(tmp_path / "cfg.json")
    scope = load_scope(config)[1]
    registry = bot_registry(tmp_path)
    spawner = NoReadySpawner()

    started = time.monotonic()
    outcome = start_one(StartRequest(registry, spawner, _target(config)))
    elapsed = time.monotonic() - started

    assert not outcome.ok, outcome
    assert elapsed < 5.0, f"dead child was not bounded: {elapsed:.1f}s"
    record = registry.probe(scope)
    assert record is None or record.state != "live"


# --- 1c. isolation: one bad sibling never aborts the good bot ---------------


def test_start_isolation_bad_sibling_spares_good_bot(tmp_path: Path) -> None:
    good_cfg = write_config(tmp_path / "good.json", name="bot_good")
    bad_cfg = write_config(tmp_path / "bad.json", name="bot_bad")
    good_scope = load_scope(good_cfg)[1]
    bad_scope = load_scope(bad_cfg)[1]
    assert good_scope != bad_scope

    registry = bot_registry(tmp_path)
    spawner = FakeChildSpawner(registry)
    spawner.skip_scopes.add(bad_scope)
    try:
        bad = start_one(StartRequest(registry, spawner, _target(bad_cfg)))
        good = start_one(StartRequest(registry, spawner, _target(good_cfg)))
        good_row = registry.probe(good_scope)
        bad_row = registry.probe(bad_scope)
    finally:
        for fd in spawner.held_fds:
            os.close(fd)

    assert not bad.ok
    assert good.ok
    assert spawner.calls == 2  # failure never prevented the sibling spawn
    assert good_row is not None and good_row.state == "live"
    assert bad_row is None or bad_row.state != "live"


# --- 2. a released lock (dead child) reads exited/stale, never live ----------


_CHILD_SCRIPT = """
import os, sys, time
import pandas as pd
from src.bot.registry import BotRegistry
from src.live.ports import LifeStamp

db, runtime, scope, config_path, ready_fd = sys.argv[1:]
registry = BotRegistry(db, runtime)
registry.acquire_lifetime(scope)
started_at = pd.Timestamp.now()
life = LifeStamp(scope, os.getpid(), started_at)
registry.write_pid_record(life, config_path)
os.write(int(ready_fd), b"1")
os.close(int(ready_fd))
flag = registry.stop_flag_path(scope)
while not flag.exists():
    time.sleep(0.02)
registry.record_exit_code(life, 0)
"""


def _spawn_lock_holding_child(
    registry: BotRegistry, scope: str, config_path: str
) -> tuple[subprocess.Popen[bytes], int]:
    """Spawn a REAL child that holds the scope lock and signals ready."""
    read_fd, write_fd = os.pipe()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            _CHILD_SCRIPT,
            str(registry.db),
            str(registry.runtime),
            scope,
            str(Path(config_path).resolve()),
            str(write_fd),
        ],
        pass_fds=(write_fd,),
        cwd=str(_REPO_ROOT),
    )
    os.close(write_fd)
    return proc, read_fd


def test_released_lock_reads_exited_and_stale(tmp_path: Path) -> None:
    registry = bot_registry(tmp_path)
    config = write_config(tmp_path / "cfg.json")
    _, scope = load_scope(config)

    # clean stop: child sees the stop flag, stamps exit 0, releases the lock
    proc, read_fd = _spawn_lock_holding_child(registry, scope, config)
    assert wait_ready(read_fd, READY_TIMEOUT_S), "child never signalled readiness"
    os.close(read_fd)

    record = registry.probe(scope)
    assert record is not None and record.state == "live" and record.pid == proc.pid

    registry.stop_flag_path(scope).write_text("")
    assert proc.wait(timeout=15) == 0
    record = registry.probe(scope)
    assert record is not None
    assert record.state == "exited"
    assert record.exit_code == 0

    # crash: SIGKILL drops the flock, no exit code is ever recorded -> stale
    registry.stop_flag_path(scope).unlink()
    proc2, read_fd2 = _spawn_lock_holding_child(registry, scope, config)
    assert wait_ready(read_fd2, READY_TIMEOUT_S), (
        "second child never signalled readiness"
    )
    os.close(read_fd2)

    record = registry.probe(scope)
    assert record is not None and record.state == "live"  # alive right after the claim

    os.kill(proc2.pid, signal.SIGKILL)
    proc2.wait(timeout=15)
    record = registry.probe(scope)
    assert record is not None
    assert record.state == "stale"
    assert record.exit_code is None


# --- 6. --dry-run spawns nothing and writes no registry row ------------------


def test_start_dry_run_writes_nothing(tmp_path: Path) -> None:
    config = write_config(tmp_path / "cfg.json")
    runner = CliRunner()
    before = {p.name for p in tmp_path.iterdir()}

    with env_vars(
        IBKR_LIVE_DB_PATH=str(tmp_path / "live.db"),
        IBKR_BOT_RUNTIME_DIR=str(tmp_path / "runtime"),
    ):
        result = runner.invoke(bot_group, ["start", config, "--dry-run"])

    assert result.exit_code == 0, result.output
    after = {p.name for p in tmp_path.iterdir()}
    assert before == after  # no pid row, no lock file, no log: the dir did not move
