"""Supervise the Hermes-managed IBKR bots: gateway supervisor + bot scopes.

First ensures the Client Portal gateway supervisor (``ibkr gw start``) is
running — spawned detached when missing (stdio to
``runtime/pass_screens/gw-supervisor.log``) — because nothing else starts it
now the daily pass-screens cron is gone. The gateway supervisor itself owns
the stale-bounce + Playwright login.

Then it reads the bot registry with ``ibkr bot ls -F json`` and acts per
expected scope (adapter x config stem under strats/pass): a live row is left
alone, a crashed row is restarted, and an unsafe cycle (exit 3) is never
auto-restarted. Silence on stdout/stderr means the gateway supervisor was
running and every expected scope was live.
"""

from __future__ import annotations

import json
import os
import subprocess
from enum import Enum
from pathlib import Path
from typing import Final, TypedDict

ADAPTERS: Final[tuple[str, ...]] = ("etoro", "ibkr", "sim")
BOT_CMD: Final[tuple[str, ...]] = ("uv", "run", "ibkr", "bot")
UNSAFE_EXIT_CODE: Final[int] = 3
RESTARTABLE_EXIT_CODES: Final[frozenset[int]] = frozenset({0, 1})
LIVE_STATE: Final[str] = "live"
KNOWN_STATES: Final[frozenset[str]] = frozenset({LIVE_STATE, "exited", "stale"})
#: The gateway supervisor (``ibkr gw start``) a detached process writes here.
GW_PIDFILE: Final[Path] = Path("runtime/pass_screens/gw-supervisor.pid")
GW_LOG: Final[Path] = Path("runtime/pass_screens/gw-supervisor.log")


class BotRow(TypedDict):
    """The fields of a ``bot ls`` row this script acts on."""

    scope: str
    state: str
    exit_code: int | None


class Action(Enum):
    """What the supervisor does with one expected scope."""

    OK = "ok"
    RESTART = "restart"
    ALERT_UNSAFE = "alert_unsafe"
    ALERT_UNKNOWN = "alert_unknown"


def _alert(message: str) -> None:
    # STDOUT on purpose: the Hermes no_agent cron job delivers only stdout, so
    # an alert written to stderr would never reach the operator.
    print(f"ALERT {message}")


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _find_gateway_supervisor(repo_root: Path) -> int | None:
    """Pid of a live ``ibkr gw start`` supervisor, or ``None``.

    Checks the recorded pidfile first, then scans ``/proc`` cmdlines for the
    ``uv run ibkr gw start`` pair (the pidfile survives a crashed supervisor,
    so a stale pid must fall through to the scan). Own/parent pids are skipped.
    """
    pidfile = repo_root / GW_PIDFILE
    try:
        pid = int(pidfile.read_text().strip())
        os.kill(pid, 0)
        return pid
    except (ValueError, OSError):
        pass
    self_pids = {os.getpid(), os.getppid()}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid in self_pids:
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        parts = [p.decode(errors="ignore") for p in raw.split(b"\0") if p]
        if (
            "gw" in parts
            and "start" in parts
            and any("ibkr" in p or p.endswith("main.py") for p in parts)
        ):
            return pid
    return None


def _ensure_gateway_supervisor(repo_root: Path) -> None:
    """Spawn ``ibkr gw start`` detached when no supervisor is running.

    Silent when one is alive; one stdout line when it (re)starts, so the
    no_agent cron delivers it. The supervisor owns the stale-bounce + login
    (``ensure_gateway_session``); this only makes sure a supervisor exists.
    """
    if _find_gateway_supervisor(repo_root) is not None:
        return
    log_path = repo_root / GW_LOG
    pidfile = repo_root / GW_PIDFILE
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as out:
        proc = subprocess.Popen(
            ["uv", "run", "ibkr", "gw", "start"],
            cwd=repo_root,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    pidfile.write_text(str(proc.pid))
    print(f"GW supervisor started pid={proc.pid} log={log_path}")


def _stems(repo_root: Path) -> tuple[str, ...]:
    paths = sorted((repo_root / "strats" / "pass").glob("*.json"))
    if not paths:
        raise ValueError(f"no strats/pass/*.json under {repo_root}")
    return tuple(path.stem for path in paths)


def _row_from(item: object) -> BotRow:
    if not isinstance(item, dict):
        raise TypeError("bot ls row is not an object")
    scope = item.get("scope")
    state = item.get("state")
    exit_code = item.get("exit_code")
    if not isinstance(scope, str) or not isinstance(state, str):
        raise TypeError("bot ls row lacks string scope/state")
    if exit_code is not None and not isinstance(exit_code, int):
        raise TypeError(f"bot ls row {scope} has non-integer exit_code")
    return BotRow(scope=scope, state=state, exit_code=exit_code)


def _parse_rows(stdout: str) -> dict[str, BotRow]:
    parsed: object = json.loads(stdout)
    if not isinstance(parsed, list):
        raise TypeError("bot ls JSON is not a list")
    rows: dict[str, BotRow] = {}
    for item in parsed:
        row = _row_from(item)
        rows[row["scope"]] = row
    return rows


def _decide(row: BotRow | None) -> Action:
    # Missing row is a dead scope: treat it exactly like a crashed one.
    if row is None:
        return Action.RESTART
    state = row["state"]
    if state not in KNOWN_STATES:
        raise ValueError(f"unknown bot state {state!r}")
    if state == LIVE_STATE:
        return Action.OK
    code = row["exit_code"]
    if code == UNSAFE_EXIT_CODE:
        return Action.ALERT_UNSAFE
    if code is None or code in RESTARTABLE_EXIT_CODES:
        return Action.RESTART
    return Action.ALERT_UNKNOWN


def _fmt_code(exit_code: int | None) -> str:
    return "none" if exit_code is None else str(exit_code)


def _restart(
    repo_root: Path,
    adapter: str,
    stem: str,
    scope: str,
    exit_code: int | None,
) -> bool:
    proc = subprocess.run(
        [*BOT_CMD, "start", "--adapter", adapter, f"strats/pass/{stem}.json"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    summary = " ".join(proc.stdout.split())
    if proc.returncode != 0:
        detail = summary or " ".join(proc.stderr.split())
        _alert(f"{scope} restart failed rc={proc.returncode}: {detail}")
        return False
    print(f"RESTARTED {scope} exit={_fmt_code(exit_code)} -> {summary}")
    return True


def _handle(
    repo_root: Path,
    adapter: str,
    stem: str,
    row: BotRow | None,
) -> bool:
    scope = f"{adapter}_{stem}"
    action = _decide(row)
    if action is Action.OK:
        return True
    if action is Action.RESTART:
        code = None if row is None else row["exit_code"]
        return _restart(repo_root, adapter, stem, scope, code)
    if action is Action.ALERT_UNSAFE:
        log_glob = repo_root / "runtime" / f"{scope.replace('_', '-')}-*.log"
        _alert(
            f"{scope} unsafe-cycle exit={UNSAFE_EXIT_CODE}"
            f" refused auto-restart log={log_glob}"
            f" (read: ibkr bot logs {scope})"
        )
        return True
    code = None if row is None else row["exit_code"]
    _alert(f"{scope} unexpected exit={_fmt_code(code)} refused auto-restart")
    return True


def _read_rows(repo_root: Path) -> dict[str, BotRow]:
    proc = subprocess.run(
        [*BOT_CMD, "ls", "-F", "json"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    # `bot ls` exits with the worst live exit code, yet still prints valid JSON.
    if not proc.stdout.strip():
        raise ValueError(f"ibkr bot ls printed nothing (rc={proc.returncode})")
    return _parse_rows(proc.stdout)


def main() -> int:
    repo_root = _repo_root()
    _ensure_gateway_supervisor(repo_root)
    try:
        stems = _stems(repo_root)
        rows = _read_rows(repo_root)
    except (ValueError, TypeError) as exc:
        _alert(str(exc))
        return 1
    failed = False
    for adapter in ADAPTERS:
        for stem in stems:
            scope = f"{adapter}_{stem}"
            if not _handle(repo_root, adapter, stem, rows.get(scope)):
                failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
