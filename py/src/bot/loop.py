"""The bot loop — sync, cycle, sleep, repeat (plan §5).

One DETACHED resident process per config: it claims its scope lock for life,
then loops ``sync -> cycle -> sleep``. Every step fails closed — most
importantly, a failed sync never reaches the cycle, so a bot can never trade a
stale tail.

A bar-derived intraday cadence is session-grid aligned: the next cycle starts on
the next session-anchored boundary (14:30, 15:00, … UTC for ``30m``) rather than
one interval AFTER the previous cycle finished, so cycle duration never drifts
the start time later. An explicit ``--interval`` and daily/weekly bars keep the
plain after-cycle interval sleep.

Seams keep the loop testable without sleeping, spawning, downloading or
reaching IBKR: ``SleepFn`` (the stop flag is polled only BETWEEN sleep chunks,
never mid-cycle), ``SyncFn`` (the candle refresh) and ``RunCycleFn`` (one live
cycle, returning its exit code). Retry policy: ``0`` continues, ``1`` is
retried up to a bounded count, ``2``/``3`` stop the bot immediately (``3`` needs
an operator). One bot's exit never aborts its siblings.

``Journal`` is the bot's own log seam (plan §3): every lifecycle fact is one
structured line, and the cycle's exit code is journaled BEFORE the pid row takes
the same value, so ``ls`` and ``logs`` can never disagree about it.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import date
from functools import partial
from typing import Literal, Protocol, cast

import pandas as pd

from src.bot.journal import Journal, build_journal
from src.bot.registry import BotRegistry
from src.bot.sync import SyncFn, SyncSettings, sync_cfg
from src.data.xcal import get_xcal
from src.live.cycle import CycleOutcome
from src.live.ports import LifeStamp
from src.live.types import LiveConfig

#: Exit code for a transient failure (stale data, gateway, config) — retried.
EXIT_TRANSIENT = 1

#: How long one sleep chunk runs before the stop flag is re-read. Bounds how
#: long ``bot stop`` must wait past the current cycle to be observed.
_STOP_POLL_SECONDS = 5.0

#: Floor on a deferred wake so a past/clock-skewed next-open can never spin.
_MIN_DEFERRED_SLEEP_SECONDS = 1.0

#: Seconds in one day — the unit the cadence and staleness defaults share.
_SECONDS_PER_DAY = 86_400

#: Nanoseconds in one second — the grid arithmetic works in exact integers so a
#: wake landing exactly ON a boundary rolls forward instead of firing twice.
_NS_PER_SECOND = 1_000_000_000

#: ``"1h"``/``"30m"``/``"1d"``/``"1w"`` with a LOWER-CASE unit; the case is
#: matched as-is so ``"1M"``/``"1H"`` fail closed instead of silently resolving
#: to a minute/hour cadence.
_BAR_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([a-z]+)\s*$")

#: Calendar seconds per bar unit (``m`` = minute; upper-case units are errors).
_UNIT_SECONDS = {"m": 60.0, "h": 3_600.0, "d": 86_400.0, "w": 604_800.0}


class SleepFn(Protocol):
    """The cadence sleep; tests fake it, production uses ``time.sleep``."""

    def __call__(self, seconds: float) -> None: ...


class RunCycleFn(Protocol):
    """One live cycle for a config; returns the cycle outcome (§6).

    ``max_age_days`` is retained for seam compatibility; the production
    implementation derives staleness through the ONE ``effective_max_age``
    rule inside the cycle instead of accepting a per-tick override.
    """

    def __call__(self, config_path: str, max_age_days: int) -> CycleOutcome: ...


class ScopeMismatchError(RuntimeError):
    """A cycle traded a scope other than the bot's held scope (terminal)."""


@dataclass(frozen=True)
class BotOptions:
    """The cadence/retry knobs ``bot start`` passes to its child (§2)."""

    interval: int | None = None  # --interval; None => derive from bars[0]
    max_age: int | None = None  # --max-age; None => 2x cadence, clamped >= 1
    no_sync: bool = False
    retries: int = 1
    allow_oth: bool = False  # --allow-oth; broker may auto-confirm off-hours
    accept_intent_change: bool = False  # --accept-intent-change; exposed guard override


@dataclass(frozen=True)
class Cadence:
    """The derived cadence: seconds to sleep and days before data is stale."""

    interval_s: int
    max_age_days: int


@dataclass(frozen=True)
class _Life:
    """One bot's identity plus the injected seams — everything ``_tick`` needs.

    ``stamp`` is the identity proof ``record_exit_code`` demands, so a
    per-cycle stamp can never clobber a newer life's row.
    """

    config_path: str
    stamp: LifeStamp
    cfg: LiveConfig
    options: BotOptions
    cadence: Cadence
    run_cycle: RunCycleFn
    sync: SyncFn
    sleep: SleepFn
    today: Callable[[], date]
    journal: Journal
    now: Callable[[], pd.Timestamp]
    # Per-tick config reload; ``None`` keeps the startup cfg for the bot's
    # life (the test seam). Production passes a loader so ONE load per tick
    # feeds sync derivation, cadence and the cycle — no stale-cfg split.
    load_cfg: Callable[[str], LiveConfig] | None = None


def bar_seconds(bar: str) -> int:
    """Calendar seconds one *bar* spans (``"1d"`` -> a day, ``"1h"`` -> an hour).

    The cadence default: a daily strategy runs daily. A bar size with no
    calendar unit is a config error rather than a silent guess, and so is a
    ZERO span (``"0m"``): it would resolve to a zero-second cadence and a hot
    loop that never sleeps (M2 residual).
    """
    match = _BAR_RE.match(bar)
    if match is None or match.group(2) not in _UNIT_SECONDS:
        raise ValueError(f"cannot derive a cadence from bar {bar!r}")
    seconds = int(float(match.group(1)) * _UNIT_SECONDS[match.group(2)])
    if seconds <= 0:
        raise ValueError(f"bar {bar!r} spans no time; a cadence must be positive")
    return seconds


def derive_cadence(bar: str, *, interval: int | None, max_age: int | None) -> Cadence:
    """The loop's cadence from ``bars[0]`` and any explicit overrides (§2).

    Default interval is one bar. Default ``max_age_days`` is twice that cadence
    in days, clamped ``>= 1``: a weekend must not trip the gate, and ``<= 0``
    can never silently disable it (D14). An explicit flag always wins.
    """
    default_interval = bar_seconds(bar)
    interval_s = interval if interval is not None else default_interval
    # An explicit --interval of 0 (or less) is a hot loop with no sleep, not a
    # cadence: reject it rather than busy-cycle against the gateway.
    if interval_s <= 0:
        raise ValueError(f"interval {interval_s} is not a positive cadence")
    if max_age is not None:
        return Cadence(interval_s, max_age)
    cadence_days = default_interval / _SECONDS_PER_DAY
    return Cadence(interval_s, max(1, int(2 * cadence_days)))


def aligns_to_grid(cfg: LiveConfig, options: BotOptions) -> bool:
    """Whether this bot's cadence sits on a session-anchored intraday grid.

    Only a bar-derived cadence (no ``--interval`` override) shorter than a day
    is grid-aligned: cycles must START on the session grid. An explicit interval
    is the operator's own cadence, and a daily/weekly bar has no intraday grid,
    so both keep the plain after-cycle interval sleep.
    """
    return options.interval is None and bar_seconds(cfg.bars[0]) < _SECONDS_PER_DAY


def _as_utc(moment: pd.Timestamp) -> pd.Timestamp:
    """*moment* as an aware UTC timestamp (a naive value is taken as UTC)."""
    if moment.tzinfo is None:
        return moment.tz_localize("UTC")
    return moment.tz_convert("UTC")


def _utc_timestamp(nanoseconds: int) -> pd.Timestamp:
    """A UTC timestamp from epoch nanoseconds, cast past pandas' ``NaT`` union."""
    return cast("pd.Timestamp", pd.Timestamp(nanoseconds, tz="UTC"))


def _session_anchor(moment: pd.Timestamp, market: str | None) -> pd.Timestamp:
    """The most recent session open at or before *moment*, aware UTC.

    Falls back to the UTC epoch when the calendar cannot answer (a date outside
    its range, or a venue with no calendar): the caller still wakes on a fixed
    grid, one boundary after *moment*, rather than raising inside the sleep path.
    """
    try:
        anchor = get_xcal(market).previous_open(moment)
    except Exception:  # noqa: BLE001  # out-of-range date -> epoch grid, never a crash
        return _utc_timestamp(0)
    return _as_utc(anchor)


def next_aligned_wake(
    now: pd.Timestamp, interval_s: int, market: str | None = None
) -> pd.Timestamp:
    """The first *interval_s* grid boundary strictly AFTER *now*, aware UTC.

    The grid is anchored on the most recent session open, not on the epoch: a
    1h cadence wakes at 14:30, 15:30, … UTC (the US open plus whole hours), so a
    cycle's own duration never pushes the next start later. Exact nanosecond
    floor arithmetic means *now* sitting exactly on a boundary rolls forward to
    the next one instead of returning the same instant.
    """
    assert interval_s > 0, "a grid interval must be positive"
    moment = _as_utc(now)
    anchor = _session_anchor(moment, market)
    step_ns = interval_s * _NS_PER_SECOND
    # Floor the elapsed grid steps then add one: the ID of the NEXT boundary.
    steps = (moment.value - anchor.value) // step_ns + 1
    # Built from epoch nanoseconds, not Timedelta arithmetic: a Timedelta sum can
    # type as NaT and this path must never carry a missing instant.
    return _utc_timestamp(anchor.value + steps * step_ns)


def _default_sleep(seconds: float) -> None:
    """Production sleep — the one place the loop touches the wall clock."""
    time.sleep(seconds)


def _utc_now() -> pd.Timestamp:
    """Production UTC clock for the deferred-wake calculation."""
    return pd.Timestamp.now(tz="UTC")


@dataclass(frozen=True)
class LoopRequest:
    """Everything one resident loop run needs — the ONE input of ``run_loop``.

    Bundles the identity (config path, scope, cfg, options), the registry and
    every injectable seam, so the loop's signature stays a single payload and a
    test fakes only what it exercises.
    """

    config_path: str
    cfg: LiveConfig
    scope: str
    registry: BotRegistry
    options: BotOptions
    run_cycle: RunCycleFn
    sync: SyncFn = sync_cfg
    sleep: SleepFn = _default_sleep
    today: Callable[[], date] = date.today
    on_ready: Callable[[], None] | None = None
    journal: Journal | None = None
    load_cfg: Callable[[str], LiveConfig] | None = None
    now: Callable[[], pd.Timestamp] = _utc_now


def run_loop(request: LoopRequest) -> int:
    """The resident loop for one bot; returns the process exit code (§5).

    Derive the cadence, claim the scope lock for life, then loop
    ``sync -> cycle -> record -> sleep``. ``request.on_ready`` fires once the
    lock and pid row exist — the spawn handshake's ready signal (§4.1).
    ``request.journal`` is the bot's own log, built for the scope's file when
    absent.
    """
    cadence = derive_cadence(
        request.cfg.bars[0],
        interval=request.options.interval,
        max_age=request.options.max_age,
    )
    with request.registry.hold_lifetime(request.scope):
        stamp = LifeStamp(
            scope=request.scope, pid=os.getpid(), started_at=pd.Timestamp.now()
        )
        log = (
            request.journal
            if request.journal is not None
            else _journal_for(stamp, request.registry)
        )
        # Bind the bot's journal into the real sync's skip line; an injected
        # fake (any other ``SyncFn``) is left untouched.
        sync: SyncFn = (
            partial(sync_cfg, settings=SyncSettings(journal=log))
            if request.sync is sync_cfg
            else request.sync
        )
        request.registry.write_pid_record(stamp, request.config_path)
        if request.on_ready is not None:
            request.on_ready()
        life = _Life(
            config_path=request.config_path,
            stamp=stamp,
            cfg=request.cfg,
            options=request.options,
            cadence=cadence,
            run_cycle=request.run_cycle,
            sync=sync,
            sleep=request.sleep,
            today=request.today,
            journal=log,
            now=request.now,
            load_cfg=request.load_cfg,
        )
        log.emit("INFO", "start.ready", {"config": request.config_path})
        code = _loop_body(request.registry, life)
        log.emit("INFO", "bot.exit", {"code": str(code)})
        request.registry.record_exit_code(stamp, code)
        return code


def _journal_for(stamp: LifeStamp, registry: BotRegistry) -> Journal:
    """The scope's file journal, with the environment's bounds and level.

    Delegates to ``build_journal`` rather than constructing a ``FileJournal``:
    the dataclass defaults are NOT the operator's settings, and building it
    directly silently ignored ``IBKR_BOT_LOG_MAX_BYTES``/``_KEEP``/``_LEVEL``.
    """
    return build_journal(stamp, registry)


def _loop_body(registry: BotRegistry, life: _Life) -> int:
    """Wait -> sync -> cycle -> stamp until a stop flag or terminal code.

    A grid-aligned bot's first wait lands on the next session boundary (journaled
    as ``align.wait``); every later wait takes the same path. The exit code lands
    on the pid row EVERY cycle, not only at exit, so ``bot status`` reads a live
    bot's most recent outcome. ``1`` is retried up to the bound; ``2``/``3`` are
    terminal.
    """
    failures = 0
    cycle = 0
    wake_at: pd.Timestamp | None = None
    while True:
        initial = cycle == 0
        # An unaligned bot starts its first cycle immediately; every other wait
        # (including an aligned bot's first) goes through ``_wait``.
        if (not initial or aligns_to_grid(life.cfg, life.options)) and _wait(
            _WaitSpec(registry, life, wake_at, initial)
        ):
            life.journal.emit("INFO", "stop.observed", {})
            return 0
        cycle += 1
        started = time.monotonic()
        try:
            code, life, wake_at = _tick(life)
        except ScopeMismatchError as exc:
            life.journal.emit("ERROR", "scope.mismatch", {"err": str(exc)})
            return EXIT_TRANSIENT
        failure_of = _outcome_of(code, failures, life.options.retries)
        life.journal.emit("INFO", "cycle.exit", _cycle_fields(cycle, code, started))
        if failure_of == "exhausted":
            life.journal.emit(
                "WARN", "retries.exhausted", {"failures": str(failures + 1)}
            )
        # Journal FIRST, pid row second: both carry the same code, so ``ls``
        # (the row) and ``logs`` (the line) cannot report different outcomes.
        registry.record_exit_code(life.stamp, code)
        if failure_of in {"exhausted", "terminal"}:
            return code
        failures = failures + 1 if code == EXIT_TRANSIENT else 0


def _tick(life: _Life) -> tuple[int, _Life, pd.Timestamp | None]:
    """One sync-then-cycle pass; a failed sync returns 1 WITHOUT the cycle.

    The candle DB is an IBKR-sourced DATA layer whatever adapter places the
    orders, so every scope syncs unless ``--no-sync``. Reloads the config
    first when a loader is wired: the fresh cfg drives sync, cadence
    derivation and the cycle, and the returned life carries them into the
    sleep. After the cycle, the outcome's scope must equal the
    held scope — a mismatch raises :class:`ScopeMismatchError` (terminal
    exit 1, journaled by the caller): the cycle derives its scope from the
    same (adapter, path) the bot claimed, so a mismatch means the identity
    moved under the lock and no further tick may trade.
    """
    if life.load_cfg is not None:
        cfg = life.load_cfg(life.config_path)
        cadence = derive_cadence(
            cfg.bars[0], interval=life.options.interval, max_age=life.options.max_age
        )
        life = replace(life, cfg=cfg, cadence=cadence)
    if not life.options.no_sync:
        try:
            life.sync(life.cfg, today=life.today())
        except Exception as exc:  # sync raise/timeout => exit 1, never a cycle  # noqa: BLE001  # any sync failure is transient; journalled not raised
            life.journal.emit("WARN", "sync.fail", {"err": str(exc)})
            return EXIT_TRANSIENT, life, None
    outcome = life.run_cycle(life.config_path, life.cadence.max_age_days)
    if outcome.scope and outcome.scope != life.stamp.scope:
        raise ScopeMismatchError(
            f"cycle traded scope {outcome.scope!r}, bot holds {life.stamp.scope!r}"
        )
    return outcome.exit_code, life, outcome.wake_at


def _poll_sleep(registry: BotRegistry, life: _Life, seconds: float) -> bool:
    """Sleep *seconds* in stop-poll chunks; True when a stop flag was seen."""
    remaining = seconds
    while remaining > 0.0:
        chunk = min(remaining, _STOP_POLL_SECONDS)
        life.sleep(chunk)
        if registry.stop_flag_path(life.stamp.scope).exists():
            return True
        remaining -= chunk
    return False


@dataclass(frozen=True)
class _WaitSpec:
    """Everything one wait needs: registry, life, deferred wake and announce."""

    registry: BotRegistry
    life: _Life
    wake_at: pd.Timestamp | None = None
    announce: bool = False


def _wait(spec: _WaitSpec) -> bool:
    """Wait for the next cycle in stop-poll chunks; True on a stop flag.

    A grid-aligned intraday cadence waits until the next session-grid boundary
    (so cycle duration never drifts the start time); everything else sleeps one
    whole interval. ``announce`` journals the initial aligned boundary as
    ``align.wait``. A pending next session open (``wake_at``) shortens either
    shape, floored so a skewed or already-past open can never make the loop
    spin. The flag is read ONLY between chunks, never inside a cycle: no live
    cycle is interrupted between placement and ``_persist``.
    """
    life = spec.life
    now = life.now()
    if aligns_to_grid(life.cfg, life.options):
        target = next_aligned_wake(now, life.cadence.interval_s, life.cfg.exchange)
        if spec.announce:
            life.journal.emit("INFO", "align.wait", {"at": target.isoformat()})
        seconds = max(0.0, (target - now).total_seconds())
    else:
        seconds = float(life.cadence.interval_s)
    if spec.wake_at is not None:
        remaining = (spec.wake_at - now).total_seconds()
        if remaining > 0.0:
            seconds = min(seconds, max(_MIN_DEFERRED_SLEEP_SECONDS, remaining))
    return _poll_sleep(spec.registry, life, seconds)


type _Transition = Literal["continue", "exhausted", "terminal"]


def _outcome_of(code: int, failures: int, retries: int) -> _Transition:
    """What one cycle's code means for the loop: carry on, retry, or exit.

    ``0`` continues, ``1`` is retried until the bound is spent (the code after
    this failing cycle's increment), and anything else is terminal — ``2``/``3``
    must exit immediately, and an unknown code fails CLOSED rather than looping
    on it forever.
    """
    if code == 0:
        return "continue"
    if code != EXIT_TRANSIENT:
        return "terminal"
    return "exhausted" if failures + 1 > retries else "continue"


def _cycle_fields(cycle: int, code: int, started: float) -> dict[str, str]:
    """The ``cycle.exit`` field set: the counter, the code and the duration."""
    return {
        "n": str(cycle),
        "code": str(code),
        "dur": f"{time.monotonic() - started:.1f}s",
    }


__all__ = [
    "EXIT_TRANSIENT",
    "BotOptions",
    "Cadence",
    "Journal",
    "LoopRequest",
    "RunCycleFn",
    "SleepFn",
    "aligns_to_grid",
    "bar_seconds",
    "derive_cadence",
    "next_aligned_wake",
    "run_loop",
]
