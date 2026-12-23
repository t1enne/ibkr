"""Critical-path tests for ``bot restart``, scope resolution and ``bot logs``."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from src.bot.cli import (
    RestartRequest,
    StartRequest,
    bot_group,
    load_scope,
    restart_one,
    start_one,
)
from src.bot.logs import FollowStart, follow
from src.bot.registry import BotRegistry
from src.bot.spawn import adapter_flag_of, ready_fd_of, run_config_of
from src.bot.targets import BotTarget
from src.bot.tests.support import bot_registry, env_vars, write_config
from src.config import read_live_config
from src.live.options import LiveOptionOverrides, LiveOptions, merge_live_options
from src.live.ports import LifeStamp

#: How often the fake bot re-reads its stop flag (the loop's sleep point).
_POLL_SECONDS = 0.02


def _live_options(adapter: str) -> LiveOptions:
    return merge_live_options(
        LiveOptionOverrides(adapter=adapter), read_live_config(), LiveOptions()
    )


def _seed_row(registry: BotRegistry, scope: str, config_path: str) -> None:
    started_at = pd.Timestamp(0)
    assert isinstance(started_at, pd.Timestamp)
    registry.write_pid_record(LifeStamp(scope, 4242, started_at), config_path)


def _seed_log(registry: BotRegistry, scope: str, lines: int) -> Path:
    path = registry.log_path(scope)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join("cycle exit 0\n" for _ in range(lines)))
    return path


class _StopAwareSpawner:
    """An in-process spawned bot that honours ``bot stop``."""

    def __init__(self, registry: BotRegistry) -> None:
        self.registry = registry
        self.calls = 0
        self.held: dict[str, int] = {}
        self._stop = threading.Event()

    def observe_stop(self) -> None:
        while not self._stop.is_set():
            for scope, fd in list(self.held.items()):
                flag = self.registry.stop_flag_path(scope)
                if flag.exists():
                    flag.unlink()
                    os.close(fd)
                    del self.held[scope]
            self._stop.wait(_POLL_SECONDS)

    def spawn(self, argv: Sequence[str], log_path: Path) -> int:
        del log_path
        self.calls += 1
        cfg = run_config_of(argv)
        assert cfg is not None
        adapter = adapter_flag_of(argv)
        assert adapter is not None, "child argv must carry its resolved --adapter"
        _, scope = load_scope(cfg, _live_options(adapter))
        assert scope not in self.held, "a second bot spawned over a live one"
        pid = os.getpid() + self.calls
        self.held[scope] = self.registry.acquire_lifetime(scope)
        self.registry.write_pid_record(
            LifeStamp(scope, pid, pd.Timestamp.now()),
            str(Path(cfg).resolve()),
        )
        ready = ready_fd_of(argv)
        if ready is not None:
            os.write(ready, b"1")
        return pid


@contextmanager
def _watching(spawner: _StopAwareSpawner) -> Generator[None]:
    """Run the stop watcher beside the block; a hung watcher fails the test."""
    thread = threading.Thread(target=spawner.observe_stop, daemon=True)
    thread.start()
    try:
        yield
    finally:
        spawner._stop.set()
        thread.join(timeout=30)
        assert not thread.is_alive(), "stop watcher hung"


def _drain(spawner: _StopAwareSpawner) -> None:
    for fd in spawner.held.values():
        os.close(fd)
    spawner.held.clear()


@pytest.fixture()
def env(tmp_path: Path):
    with env_vars(
        IBKR_LIVE_DB_PATH=str(tmp_path / "live.db"),
        IBKR_BOT_RUNTIME_DIR=str(tmp_path / "runtime"),
    ):
        yield


@pytest.fixture()
def runner(env) -> CliRunner:
    return CliRunner()


# --- restart ----------------------------------------------------------------


@pytest.mark.slow
def test_restart_live_bot_stops_then_respawns_with_new_identity(
    tmp_path: Path,
) -> None:
    """Pins stop-then-spawn: a live bot's restart yields a NEW pid/started_at."""
    registry = bot_registry(tmp_path)
    spawner = _StopAwareSpawner(registry)
    config = write_config(tmp_path / "cfg.json")
    _, scope = load_scope(config)
    start = StartRequest(registry, spawner, BotTarget(config, scope, False))
    try:
        assert start_one(start).ok
        before = registry.probe(scope)
        assert before is not None and before.state == "live"

        with _watching(spawner):
            outcome = restart_one(RestartRequest(start, 10.0))

        assert outcome.ok
        assert spawner.calls == 2  # the old bot AND its replacement
        after = registry.probe(scope)
        assert after is not None and after.state == "live"
        assert after.pid != before.pid
        assert after.started_at > before.started_at
    finally:
        _drain(spawner)


def test_restart_still_live_bot_is_never_replaced_and_exits_1(
    tmp_path: Path, runner: CliRunner
) -> None:
    """Pins never-force-kill: a bot ignoring the stop is reported, exit 1."""
    registry = bot_registry(tmp_path)
    config = write_config(tmp_path / "cfg.json")
    _, scope = load_scope(config)
    registry.write_pid_record(LifeStamp(scope, 4242, pd.Timestamp.now()), config)
    fd = registry.acquire_lifetime(scope)
    try:
        result = runner.invoke(bot_group, ["restart", config, "--wait", "0.2"])
        after = registry.probe(scope)
    finally:
        os.close(fd)

    assert result.exit_code == 1, result.output
    assert after is not None and after.state == "live" and after.pid == 4242


def test_restart_dead_bot_is_plain_start(tmp_path: Path) -> None:
    """Pins that a restart of an exited bot starts it without a stop first."""
    registry = bot_registry(tmp_path)
    spawner = _StopAwareSpawner(registry)
    config = write_config(tmp_path / "cfg.json")
    _, scope = load_scope(config)
    start = StartRequest(registry, spawner, BotTarget(config, scope, False))
    try:
        assert start_one(start).ok
        _drain(spawner)  # the bot exits on its own
        dead = registry.probe(scope)
        assert dead is not None and dead.state != "live"

        outcome = restart_one(RestartRequest(start, 1.0))

        assert outcome.ok
        live = registry.probe(scope)
        assert live is not None and live.state == "live"
        assert live.pid != dead.pid
    finally:
        _drain(spawner)


@pytest.mark.slow
def test_restart_all_covers_every_row_and_isolates_a_missing_config(
    tmp_path: Path,
) -> None:
    """Pins per-row restart: a vanished config path fails only that row."""
    registry = bot_registry(tmp_path)
    spawner = _StopAwareSpawner(registry)
    keep = write_config(tmp_path / "keep.json", name="bot_keep")
    gone = write_config(tmp_path / "gone.json", name="bot_gone")
    keep_scope = load_scope(keep)[1]
    gone_scope = load_scope(gone)[1]
    assert keep_scope != gone_scope

    def request(cfg: str, scope: str) -> StartRequest:
        return StartRequest(registry, spawner, BotTarget(cfg, scope, True))

    try:
        assert start_one(request(keep, keep_scope)).ok
        assert start_one(request(gone, gone_scope)).ok
        keep_before = registry.probe(keep_scope)
        assert keep_before is not None and keep_before.state == "live"
        gone_before = registry.probe(gone_scope)
        assert gone_before is not None
        Path(gone).unlink()

        with _watching(spawner):
            keep_after = restart_one(RestartRequest(request(keep, keep_scope), 10.0))
            gone_after = restart_one(RestartRequest(request(gone, gone_scope), 1.0))

        assert keep_after.ok
        assert not gone_after.ok
        keep_row = registry.probe(keep_scope)
        assert keep_row is not None and keep_row.state == "live"
        assert keep_row.pid != keep_before.pid
        gone_row = registry.probe(gone_scope)
        assert gone_row is not None and gone_row.pid == gone_before.pid
    finally:
        _drain(spawner)


def test_restart_dry_run_spawns_nothing_and_writes_nothing(
    tmp_path: Path, runner: CliRunner
) -> None:
    """Pins dry-run purity: no spawn, no stop flag, no new file anywhere."""
    registry = bot_registry(tmp_path)
    config = write_config(tmp_path / "cfg.json")
    _, scope = load_scope(config)
    _seed_row(registry, scope, config)

    before = {p.name for p in tmp_path.iterdir()}
    result = runner.invoke(bot_group, ["restart", config, "--dry-run"])
    after = {p.name for p in tmp_path.iterdir()}

    assert result.exit_code == 0, result.output
    assert before == after
    assert not registry.stop_flag_path(scope).exists()


# --- adapter scope resolution ----------------------------------------------


def test_start_dry_run_mints_one_scope_per_adapter(
    tmp_path: Path, runner: CliRunner
) -> None:
    config = write_config(tmp_path / "bot_test.json", name="bot_test")
    registry = bot_registry(tmp_path)
    for adapter in ("etoro", "ibkr", "sim"):
        result = runner.invoke(
            bot_group, ["start", config, "--adapter", adapter, "--dry-run"]
        )
        assert result.exit_code == 0, result.output
        assert f"{adapter}_bot_test" in result.output
        assert registry.probe(f"{adapter}_bot_test") is None


def test_row_from_another_adapter_does_not_satisfy_adapter_flag(
    tmp_path: Path, runner: CliRunner
) -> None:
    """An eToro row never satisfies ``--adapter sim``; the sim scope is minted."""
    config = write_config(tmp_path / "bot_test.json", name="bot_test")
    registry = bot_registry(tmp_path)
    etoro_scope = load_scope(config, _live_options("etoro"))[1]
    _seed_row(registry, etoro_scope, config)

    result = runner.invoke(
        bot_group, ["start", config, "--adapter", "sim", "--dry-run"]
    )

    assert result.exit_code == 0, result.output
    assert "sim_bot_test" in result.output
    assert etoro_scope not in result.output
    assert registry.probe(etoro_scope) is not None


@pytest.mark.parametrize("command", ["start", "restart"])
def test_bare_config_path_with_three_adapter_rows_is_a_usage_error(
    tmp_path: Path, runner: CliRunner, command: str
) -> None:
    config = write_config(tmp_path / "bot_test.json", name="bot_test")
    scopes = [load_scope(config, _live_options(a))[1] for a in ("etoro", "ibkr", "sim")]
    for scope in scopes:
        _seed_row(bot_registry(tmp_path), scope, config)
    result = runner.invoke(bot_group, [command, config, "--dry-run"])
    assert result.exit_code == 2 and "ambiguous" in result.output


def test_restart_all_mixed_adapter_rows_spawns_each_with_its_own_adapter(
    tmp_path: Path,
) -> None:
    registry = bot_registry(tmp_path)
    spawner = _StopAwareSpawner(registry)
    rows = []
    for adapter in ("sim", "etoro"):
        cfg = write_config(tmp_path / f"{adapter}_bot.json", name=f"bot_{adapter}")
        rows.append((cfg, load_scope(cfg, _live_options(adapter))[1]))
    try:
        outcomes = [
            restart_one(
                RestartRequest(
                    StartRequest(registry, spawner, BotTarget(c, s, True)), 1.0
                )
            )
            for c, s in rows
        ]
        assert [o.ok for o in outcomes] == [True, True] and spawner.calls == 2
    finally:
        _drain(spawner)


# --- logs -------------------------------------------------------------------


def test_logs_since_and_level_filter_the_parsed_line(
    tmp_path: Path, runner: CliRunner
) -> None:
    """``--since``/``--level`` filter structured lines; legacy lines bypass both."""
    config = write_config(tmp_path / "cfg.json")
    registry = bot_registry(tmp_path)
    _, scope = load_scope(config)
    path = registry.log_path(scope)
    path.parent.mkdir(parents=True, exist_ok=True)
    stale = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=2)).floor("s")
    fresh = pd.Timestamp.now(tz="UTC").floor("s")
    path.write_text(
        f"{stale.strftime('%Y-%m-%dT%H:%M:%SZ')} INFO cycle.exit code=0\n"
        f"{fresh.strftime('%Y-%m-%dT%H:%M:%SZ')} DEBUG cycle.exit code=0\n"
        f"{fresh.strftime('%Y-%m-%dT%H:%M:%SZ')} WARN sync.fail err=x\n"
        "2026-99-99T00:00:00Z INFO cycle.exit code=0\n"
        "cycle exit 3\n"
    )

    by_level = runner.invoke(bot_group, ["logs", config, "--level", "INFO"])
    by_since = runner.invoke(bot_group, ["logs", config, "--since", "1h"])

    assert by_level.exit_code == 0, by_level.output
    assert "DEBUG" not in by_level.output
    assert "2026-99-99" in by_level.output
    assert "sync.fail" in by_level.output and "cycle exit 3" in by_level.output
    assert by_since.exit_code == 0, by_since.output
    assert by_since.output.count("cycle.exit") == 2
    assert "sync.fail" in by_since.output and "cycle exit 3" in by_since.output


@pytest.mark.parametrize("command", ["restart", "logs"])
def test_missing_targets_is_a_usage_error(runner: CliRunner, command: str) -> None:
    """Pins the shared usage contract: no configs and no ``--all`` is exit 2."""
    result = runner.invoke(bot_group, [command])
    assert result.exit_code == 2


@pytest.mark.parametrize("case", [("2", 2), ("all", 5), ("9", 5)], ids=str)
def test_logs_tail_window_keeps_the_last_lines(
    tmp_path: Path, env, case: tuple[str, int]
) -> None:
    """``--tail N`` keeps the last N lines; ``all`` and N > size give the file."""
    tail, want = case
    config = write_config(tmp_path / "cfg.json")
    _, scope = load_scope(config)
    _seed_log(bot_registry(tmp_path), scope, 5)
    result = CliRunner().invoke(bot_group, ["logs", config, "--tail", tail])
    emitted = [line for line in result.output.splitlines() if line]
    assert result.exit_code == 0, result.output
    assert len(emitted) == want and emitted[-1] == "cycle exit 0"


def test_logs_missing_log_is_reported_and_fails_only_when_all_miss(
    tmp_path: Path, runner: CliRunner
) -> None:
    """Pins the missing-log rule, that ``--all`` reaches unnamed rows, and that
    reading never mutates the log."""
    registry = bot_registry(tmp_path)
    present = write_config(tmp_path / "present.json", name="bot_present")
    absent = write_config(tmp_path / "absent.json", name="bot_absent")
    present_scope = load_scope(present)[1]
    absent_scope = load_scope(absent)[1]
    _seed_row(registry, present_scope, present)
    _seed_row(registry, absent_scope, absent)
    log = _seed_log(registry, present_scope, 3)
    before = log.read_bytes()

    partial = runner.invoke(bot_group, ["logs", present, absent])
    all_rows = runner.invoke(bot_group, ["logs", "--all"])
    only_missing = runner.invoke(bot_group, ["logs", absent])

    assert partial.exit_code == 0, partial.output
    assert "cycle exit 0" in partial.output
    assert all_rows.exit_code == 0, all_rows.output
    assert "cycle exit 0" in all_rows.output
    assert only_missing.exit_code == 1, only_missing.output
    assert log.read_bytes() == before, "logs only read"


def test_follow_reopens_on_append_and_truncate(tmp_path: Path) -> None:
    """Pins ``follow``: appended line yielded, truncated log re-read from zero."""
    plain = tmp_path / "plain.log"
    plain.write_text("cycle exit 0\n")
    seeded = len(b"cycle exit 0\n")

    def once(write: Callable[[], None]) -> Callable[[], str | None]:
        polls: list[int] = []

        def tick() -> str | None:
            polls.append(1)
            if len(polls) == 1:
                write()
                return ""
            return None

        return tick

    def append() -> None:
        with plain.open("a") as handle:
            handle.write("cycle exit 1\n")

    assert list(follow(FollowStart(plain, seeded), tick=once(append))) == [
        "cycle exit 1"
    ]

    rotated = tmp_path / "rotated.log"
    rotated.write_text("old line one\nold line two\n")

    def truncate() -> None:
        rotated.write_text("new line\n")

    assert list(
        follow(FollowStart(rotated, rotated.stat().st_size), tick=once(truncate))
    ) == ["new line"]
