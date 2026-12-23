"""Critical-path tests for the bot loop: ordering, retries, stop and cadence."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import cast

import pandas as pd
import pytest
from click.testing import CliRunner

from src.bot.cli import bot_group, load_scope
from src.bot.loop import (
    BotOptions,
    Cadence,
    LoopRequest,
    aligns_to_grid,
    derive_cadence,
    next_aligned_wake,
    run_loop,
)
from src.bot.registry import BotRegistry
from src.bot.stop import StopOutcome, StopRequest, stop_one
from src.bot.tests.support import bot_registry, env_vars, mini_cfg, write_config
from src.live.cycle import CycleOutcome
from src.live.ports import LifeStamp
from src.live.types import LiveConfig

SCOPE = "sim_bot_loop_deadbeef"
_SESSION_DAY = "2026-12-21"


class CycleCounter:
    def __init__(
        self,
        codes: Sequence[int],
        *,
        scope: str = "",
        wake_at: pd.Timestamp | None = None,
    ) -> None:
        self.codes = list(codes)
        self.calls = 0
        self.scope = scope
        self.wake_at = wake_at

    def __call__(self, config_path: str, max_age_days: int) -> CycleOutcome:
        self.calls += 1
        index = self.calls - 1
        code = self.codes[index] if index < len(self.codes) else self.codes[-1]
        return CycleOutcome(
            exit_code=code, report=None, scope=self.scope, wake_at=self.wake_at
        )


class TimedStopOnSleep:
    """Stop flag raised after ``stop_at`` slept seconds; a ``clock`` also moves."""

    def __init__(self, flag: Path, stop_at: float = 0.0, clock=None) -> None:
        self.flag = flag
        self.stop_at = stop_at
        self.clock = clock
        self.calls: list[float] = []
        self.total = 0.0

    def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)
        if self.clock is not None:
            self.clock.advance(seconds)
        self.total += seconds
        if self.total >= self.stop_at - 1e-9:
            self.flag.write_text("")


class CountingSync:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, cfg: LiveConfig, *, today) -> None:
        self.calls += 1


def _raising(error: Exception):
    def sync(cfg: LiveConfig, *, today) -> None:
        del cfg, today
        raise error

    return sync


def _noop_sleep(seconds: float) -> None:
    del seconds


class ProbeOnSleep:
    def __init__(self, registry: BotRegistry, scope: str, stop: Path) -> None:
        self.registry = registry
        self.scope = scope
        self.stop = stop
        self.sampled: list[int | None] = []

    def __call__(self, seconds: float) -> None:
        del seconds
        row = self.registry.probe(self.scope)
        assert row is not None
        self.sampled.append(row.exit_code)
        self.stop.write_text("")


def _request(tmp_path: Path, **overrides) -> LoopRequest:
    """LoopRequest with every seam filled by a default; overrides win by field."""
    registry = overrides.get("registry") or bot_registry(tmp_path)
    scope = overrides.get("scope", SCOPE)
    base = LoopRequest(
        config_path="/cfg.json",
        cfg=mini_cfg(),
        scope=scope,
        registry=registry,
        options=BotOptions(retries=0),
        run_cycle=CycleCounter([0]),
        sync=CountingSync(),
        sleep=TimedStopOnSleep(registry.stop_flag_path(scope)),
    )
    return replace(base, **overrides)


def test_pre_cycle_sync_runs_before_the_cycle(tmp_path: Path) -> None:
    cycle, sync = CycleCounter([0]), CountingSync()
    request = _request(tmp_path, run_cycle=cycle, sync=sync)
    assert run_loop(request) == 0 and sync.calls == 1 and cycle.calls == 1


def test_no_sync_skips_the_pre_cycle_sync(tmp_path: Path) -> None:
    cycle, sync = CycleCounter([0]), CountingSync()
    request = _request(
        tmp_path,
        options=BotOptions(no_sync=True, retries=0),
        run_cycle=cycle,
        sync=sync,
    )
    assert run_loop(request) == 0 and sync.calls == 0 and cycle.calls == 1


@pytest.mark.parametrize(
    "error", [RuntimeError("sync blew up"), TimeoutError("deadline")]
)
def test_sync_failure_never_invokes_cycle(tmp_path: Path, error: Exception) -> None:
    cycle = CycleCounter([0])
    request = _request(
        tmp_path, run_cycle=cycle, sync=_raising(error), sleep=_noop_sleep
    )
    assert run_loop(request) == 1 and cycle.calls == 0


@pytest.mark.slow
def test_exit_1_retries_up_to_bound_then_exits_1(tmp_path: Path) -> None:
    cycle = CycleCounter([1])
    request = _request(
        tmp_path, options=BotOptions(retries=2), run_cycle=cycle, sleep=_noop_sleep
    )
    assert run_loop(request) == 1 and cycle.calls == 3


@pytest.mark.parametrize("terminal", [2, 3])
def test_terminal_exit_returns_immediately(tmp_path: Path, terminal: int) -> None:
    cycle = CycleCounter([terminal])
    request = _request(tmp_path, options=BotOptions(retries=5), run_cycle=cycle)
    assert run_loop(request) == terminal and cycle.calls == 1


def test_cycle_scope_mismatch_is_terminal_exit_1(tmp_path: Path) -> None:
    cycle = CycleCounter([0], scope="sim_other_12345678")
    request = _request(tmp_path, options=BotOptions(retries=5), run_cycle=cycle)
    assert run_loop(request) == 1 and cycle.calls == 1


def test_each_cycle_stamps_the_pid_row_while_live(tmp_path: Path) -> None:
    registry = bot_registry(tmp_path)
    sleeper = ProbeOnSleep(registry, SCOPE, registry.stop_flag_path(SCOPE))
    request = _request(
        tmp_path,
        registry=registry,
        options=BotOptions(retries=3),
        run_cycle=CycleCounter([1]),
        sleep=sleeper,
    )
    assert run_loop(request) == 0
    assert sleeper.sampled == [1]
    final = registry.probe(SCOPE)
    assert final is not None and final.exit_code == 0


def test_sibling_exit_leaves_other_record_untouched(tmp_path: Path) -> None:
    registry = bot_registry(tmp_path)
    sibling, victim = "sim_bot_a_11111111", "sim_bot_b_22222222"
    started = pd.Timestamp.now()
    for scope in (sibling, victim):
        registry.write_pid_record(LifeStamp(scope, 4242, started), f"/{scope}.json")
    request = _request(
        tmp_path,
        config_path=f"/{sibling}.json",
        scope=sibling,
        registry=registry,
        run_cycle=CycleCounter([3]),
    )
    assert run_loop(request) == 3
    sibling_row = registry.probe(sibling)
    assert sibling_row is not None and sibling_row.exit_code == 3
    victim_row = registry.probe(victim)
    assert victim_row is not None and victim_row.exit_code is None
    assert victim_row.pid == 4242 and victim_row.state == "stale"


_STOPPER = """
import os, sys
import pandas as pd
from src.bot.registry import BotRegistry
from src.bot.stop import StopRequest, stop_one
from src.live.ports import LifeStamp

db, runtime, scope, config = sys.argv[1:]
registry = BotRegistry(db, runtime)
registry.write_pid_record(LifeStamp(scope, os.getpid(), pd.Timestamp.now()), config)
outcome = stop_one(registry, StopRequest(scope, wait=True, timeout_s=1.0))
assert outcome.stopped and not outcome.still_live, outcome
"""


@pytest.mark.slow
def test_stop_writes_flag_and_never_signals(tmp_path: Path) -> None:
    db, runtime = tmp_path / "live.db", tmp_path / "runtime"
    config = write_config(tmp_path / "cfg.json")
    scope = load_scope(config)[1]
    registry = BotRegistry(db, runtime)
    proc = subprocess.run(
        [sys.executable, "-c", _STOPPER, str(db), str(runtime), scope, config],
        cwd=str(Path(__file__).resolve().parents[3]),
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, "stop signalled its own live process"
    assert registry.stop_flag_path(scope).exists()


@pytest.mark.slow
def test_stop_reports_still_live_on_timeout(tmp_path: Path) -> None:
    registry = bot_registry(tmp_path)
    fd = registry.acquire_lifetime(SCOPE)
    try:
        registry.write_pid_record(
            LifeStamp(SCOPE, 4242, pd.Timestamp.now()), "/cfg.json"
        )
        outcome = stop_one(registry, StopRequest(SCOPE, wait=True, timeout_s=0.3))
    finally:
        os.close(fd)
    assert isinstance(outcome, StopOutcome)
    assert registry.stop_flag_path(SCOPE).exists()
    assert outcome.still_live and not outcome.stopped


def test_stop_cli_writes_flag_while_the_lock_is_held(tmp_path: Path) -> None:
    config = write_config(tmp_path / "cfg.json")
    scope = load_scope(config)[1]
    registry = BotRegistry(tmp_path / "live.db", tmp_path / "runtime")
    registry.write_pid_record(LifeStamp(scope, 4242, pd.Timestamp.now()), config)
    fd = registry.acquire_lifetime(scope)
    try:
        with env_vars(
            IBKR_LIVE_DB_PATH=str(tmp_path / "live.db"),
            IBKR_BOT_RUNTIME_DIR=str(tmp_path / "runtime"),
        ):
            result = CliRunner().invoke(bot_group, ["stop", config, "--no-wait"])
    finally:
        os.close(fd)
    assert result.exit_code == 0, result.output
    assert registry.stop_flag_path(scope).exists()


def test_cadence_defaults_overrides_and_bad_bars() -> None:
    default = derive_cadence("1d", interval=None, max_age=None)
    assert isinstance(default, Cadence)
    assert (default.interval_s, default.max_age_days) == (86_400, 2)
    assert derive_cadence("1h", interval=None, max_age=None).max_age_days == 1
    assert derive_cadence("1m", interval=None, max_age=None).max_age_days == 1
    explicit = derive_cadence("1d", interval=60, max_age=9)
    assert (explicit.interval_s, explicit.max_age_days) == (60, 9)
    assert derive_cadence("1w", interval=3600, max_age=3).max_age_days == 3
    for bad in ("tick", "1M", "0m"):
        with pytest.raises(ValueError):
            derive_cadence(bad, interval=None, max_age=None)
    with pytest.raises(ValueError):
        derive_cadence("1d", interval=0, max_age=None)
    with pytest.raises(ValueError):
        derive_cadence("1d", interval=-5, max_age=None)


@pytest.mark.parametrize(
    ("options", "wake_offset_s"),
    [
        (BotOptions(retries=0), 12),
        (BotOptions(interval=12, retries=0), 3600),
        (BotOptions(interval=12, retries=0), -60),
    ],
)
def test_deferred_wake_is_clamped_to_cadence(
    tmp_path: Path, options: BotOptions, wake_offset_s: int
) -> None:
    now = cast("pd.Timestamp", pd.Timestamp("2026-12-19 00:03", tz="UTC"))
    registry = bot_registry(tmp_path)
    sleeper = TimedStopOnSleep(registry.stop_flag_path(SCOPE), 12.0)
    cycle = CycleCounter(
        [0],
        scope=SCOPE,
        wake_at=cast("pd.Timestamp", now + pd.Timedelta(seconds=wake_offset_s)),
    )
    request = _request(
        tmp_path,
        registry=registry,
        options=options,
        run_cycle=cycle,
        sleep=sleeper,
        now=lambda: now,
    )
    assert run_loop(request) == 0 and sleeper.calls == [5.0, 5.0, 2.0]
    assert cycle.calls == 1


class AdvancingClock:
    def __init__(self, start: str) -> None:
        self.at = cast("pd.Timestamp", pd.Timestamp(start, tz="UTC"))

    def now(self) -> pd.Timestamp:
        return self.at

    def advance(self, seconds: float) -> None:
        self.at = cast("pd.Timestamp", self.at + pd.Timedelta(seconds=seconds))


class ClockedCycle:
    def __init__(self, clock: AdvancingClock) -> None:
        self.clock = clock
        self.times: list[pd.Timestamp] = []

    def __call__(self, config_path: str, max_age_days: int) -> CycleOutcome:
        self.times.append(self.clock.now())
        return CycleOutcome(exit_code=0, report=None, scope="", wake_at=None)


@pytest.mark.parametrize(
    ("now_s", "interval_s", "want_s"),
    [
        ("2026-12-21 14:47", 1800, "2026-12-21 15:00"),
        ("2026-12-21 15:00:00", 1800, "2026-12-21 15:30"),
        ("2026-12-21 14:47", 3600, "2026-12-21 15:30"),
    ],
)
def test_aligned_wake_uses_the_session_grid_not_the_epoch(
    now_s: str, interval_s: int, want_s: str
) -> None:
    got = next_aligned_wake(
        cast("pd.Timestamp", pd.Timestamp(now_s, tz="UTC")), interval_s
    )
    assert got == pd.Timestamp(want_s, tz="UTC")


def test_aligns_to_grid_only_for_intraday_without_an_override() -> None:
    intraday = mini_cfg(bars="30m")
    assert aligns_to_grid(intraday, BotOptions()) is True
    assert aligns_to_grid(intraday, BotOptions(interval=1800)) is False
    assert aligns_to_grid(mini_cfg(bars="1d"), BotOptions()) is False


def test_first_cycle_waits_for_the_next_grid_boundary(tmp_path: Path) -> None:
    clock = AdvancingClock(f"{_SESSION_DAY} 14:47")
    registry = bot_registry(tmp_path)
    cycle = ClockedCycle(clock)
    sleeper = TimedStopOnSleep(registry.stop_flag_path(SCOPE), 790.0, clock)
    request = _request(
        tmp_path,
        cfg=mini_cfg(bars="30m"),
        registry=registry,
        run_cycle=cycle,
        sleep=sleeper,
        now=clock.now,
    )
    assert run_loop(request) == 0
    assert cycle.times == [pd.Timestamp(f"{_SESSION_DAY} 15:00", tz="UTC")]
