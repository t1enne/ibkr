"""Supervise the Hermes-managed IBKR bots: gateway supervisor + bot scopes.

First ensures the Client Portal gateway supervisor (``ibkr gw start``) is
running — spawned detached when missing (stdio to
``runtime/pass_screens/gw-supervisor.log``) — because nothing else starts it
now the daily pass-screens cron is gone. The gateway supervisor itself owns
the stale-bounce + Playwright login.

Then it reads the bot registry with ``ibkr bot ls -F json`` and acts per
expected scope (adapter x config stem under strats/pass):

- a live row is left alone and its supervisor state is cleared;
- a crashed row (exit 0/1/None) is restarted, unless it has been restarted
  ``MAX_RESTARTS`` times inside ``RESTART_WINDOW`` with no live bot in
  between — then it is quarantined as a crash loop (no restart, one alert);
- an unsafe cycle (exit 3) is ONLY restarted when a fresh account read proves
  the book clean:
  - a structural broker refusal in the log (no trading permission / KID) is
    permanent — alert once, never self-heal;
  - otherwise ``live pf --adapter … --all -F json`` must show no divergence,
    no ACTIVE working order, no queued open order and no unowned lot before
    the scope is restarted ONCE per event (a second exit 3 goes to the
    operator);
  - a dirty/unknown book is refused with one alert.

Alerts are deduped per scope/event through
``runtime/pass_screens/supervisor-state.json`` so the same condition does not
re-notify on every 20-minute tick. Silence on stdout/stderr means the gateway
supervisor was running and every expected scope was live.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import zlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Final, TypedDict

ADAPTERS: Final[tuple[str, ...]] = ("etoro", "ibkr", "sim")
BOT_CMD: Final[tuple[str, ...]] = ("uv", "run", "ibkr", "bot")
PF_CMD: Final[tuple[str, ...]] = ("uv", "run", "ibkr", "live", "pf")
UNSAFE_EXIT_CODE: Final[int] = 3
RESTARTABLE_EXIT_CODES: Final[frozenset[int]] = frozenset({0, 1})
LIVE_STATE: Final[str] = "live"
KNOWN_STATES: Final[frozenset[str]] = frozenset({LIVE_STATE, "exited", "stale"})
#: The gateway supervisor (``ibkr gw start``) a detached process writes here.
GW_PIDFILE: Final[Path] = Path("runtime/pass_screens/gw-supervisor.pid")
GW_LOG: Final[Path] = Path("runtime/pass_screens/gw-supervisor.log")
#: Supervisor memory: alert dedupe, restart history, self-heal/quarantine flags.
STATE_FILE: Final[Path] = Path("runtime/pass_screens/supervisor-state.json")
#: A scope restarted this many times inside the window with no live sighting is
#: a crash loop (sim_momo crashed instantly after every start).
MAX_RESTARTS: Final[int] = 3
RESTART_WINDOW: Final[timedelta] = timedelta(minutes=90)
#: Broker refusals that repeat on every restart: never self-heal these.
STRUCTURAL_MARKERS: Final[tuple[str, ...]] = (
    "No Trading Permission",
    "Customer Ineligible",
    "Key Information Document",
)
#: Order statuses that no longer expose the book (a cancelled order is not a
#: working order — ibkr keeps Cancelled rows in the working-orders list).
TERMINAL_ORDER_STATUSES: Final[frozenset[str]] = frozenset(
    {"Cancelled", "ApiCancelled", "Filled", "Inactive"}
)
LOG_TAIL_BYTES: Final[int] = 65_536
PF_TIMEOUT_S: Final[int] = 120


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


@dataclass(frozen=True)
class _ScopeTarget:
    """The repo root and bot identity for one supervised scope."""

    repo_root: Path
    adapter: str
    stem: str
    scope: str


@dataclass(frozen=True)
class _SupervisorRun:
    """Mutable supervisor state and per-tick caches shared across scopes."""

    state: dict[str, Any]
    now: datetime
    pf_cache: dict[str, tuple[bool, str]]


def _target(repo_root: Path, adapter: str, stem: str) -> _ScopeTarget:
    """Build the identity of one expected ``adapter_stem`` scope."""
    return _ScopeTarget(
        repo_root=repo_root, adapter=adapter, stem=stem, scope=f"{adapter}_{stem}"
    )


def _alert(message: str) -> None:
    # STDOUT on purpose: the Hermes no_agent cron job delivers only stdout, so
    # an alert written to stderr would never reach the operator.
    print(f"🚨 ALERT — {message}")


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
    except ValueError, OSError:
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
    print(f"✅ GW supervisor started — pid {proc.pid} · log {log_path}")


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


def _scope_tag(scope: str) -> str:
    """Mirror ``src.exec.refs.scope_tag`` (kept stdlib-only in this script)."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "-", scope).strip("-").lower() or "scope"
    return f"{cleaned}-{zlib.crc32(scope.encode('utf-8')):08x}"


def _stop_flag_path(repo_root: Path, scope: str) -> Path:
    """The ``bot stop`` flag path (mirror ``bot_stop_flag_path``)."""
    env = os.environ.get("IBKR_LIVE_DB_PATH")
    db = Path(env) if env else repo_root.parent / "data" / "live.db"
    return Path(f"{db}.{_scope_tag(scope)}.bot.stop")


# ---------------------------------------------------------------------------
# Supervisor memory (dedupe / crash loop / self-heal quarantine)
# ---------------------------------------------------------------------------


def _new_entry() -> dict[str, Any]:
    return {
        "alert": None,
        "restarts": [],
        "self_heal_at": None,
        "quarantined": False,
    }


def _ensure_entry(state: dict[str, Any], scope: str) -> dict[str, Any]:
    """The existing state entry for *scope*, creating it when absent."""
    scopes: dict[str, Any] = state.setdefault("scopes", {})
    entry = scopes.get(scope)
    if not isinstance(entry, dict):
        entry = _new_entry()
    scopes[scope] = entry
    assert entry is not None, scope
    return entry


def _load_state(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text())
    except OSError, ValueError:
        return {"scopes": {}}
    if not isinstance(raw, dict) or not isinstance(raw.get("scopes"), dict):
        return {"scopes": {}}
    return raw


def _save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def _iso(ts: datetime) -> str:
    return ts.isoformat()


def _parse_ts(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _recent_restarts(entry: dict[str, Any], now: datetime) -> list[datetime]:
    """Restart stamps inside ``RESTART_WINDOW``, oldest first."""
    out: list[datetime] = []
    raw = entry.get("restarts")
    if not isinstance(raw, list):
        return out
    for item in raw:
        ts = _parse_ts(item)
        if ts is not None and now - ts <= RESTART_WINDOW:
            out.append(ts)
    out.sort()
    return out


def _alert_once(entry: dict[str, Any], key: str, message: str) -> None:
    """Print ``ALERT`` only when this scope's alert key changed."""
    if entry.get("alert") == key:
        return
    entry["alert"] = key
    _alert(message)


# ---------------------------------------------------------------------------
# Exit-3 book truth: structural refusal + clean-book verdict
# ---------------------------------------------------------------------------


def _log_tail(repo_root: Path, scope: str) -> str:
    """Last ``LOG_TAIL_BYTES`` of the scope's newest bot log, or ``""``."""
    pattern = f"{scope.replace('_', '-')}-*.log"
    paths = sorted(
        (repo_root / "runtime").glob(pattern),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not paths:
        return ""
    path = paths[0]
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            fh.seek(max(0, size - LOG_TAIL_BYTES))
            return fh.read().decode("utf-8", errors="ignore")
    except OSError:
        return ""


def _structural_refusal(tail: str) -> str | None:
    """The broker-refusal marker in a log tail, or ``None``."""
    lowered = tail.lower()
    for marker in STRUCTURAL_MARKERS:
        if marker.lower() in lowered:
            return marker
    return None


def _clean_book_verdict(doc: object) -> tuple[bool, str]:
    """Judge a ``live pf --all -F json`` document: clean enough to restart?

    Clean means: no divergence, stable snapshot, no ACTIVE working orders
    (terminal rows like Cancelled do not count), no queued open order, and no
    unowned broker lot. Any open lot owned by a scope is fine — the cycle can
    reconcile it.
    """
    if not isinstance(doc, dict):
        return False, "book-read-failed: shape"
    divergence = doc.get("divergence")
    if divergence:
        return False, f"divergence: {str(divergence)[:80]}"
    broker = doc.get("broker")
    raw_brokers = broker if isinstance(broker, list) else [broker]
    brokers: list[dict[str, object]] = []
    for item in raw_brokers:
        if not isinstance(item, dict):
            return False, "book-read-failed: broker shape"
        brokers.append(item)
    if not brokers:
        return False, "book-read-failed: broker shape"
    for read in brokers:
        verdict = _clean_read_verdict(read)
        if verdict[0] is False:
            return verdict
    return True, "clean"


def _clean_read_verdict(broker: dict[str, object]) -> tuple[bool, str]:
    """One broker read's clean verdict (a sim pf document carries several)."""
    if broker.get("snapshot_unstable") is not None:
        return False, "snapshot-unstable"
    working = broker.get("working_orders") or []
    if not isinstance(working, list):
        return False, "book-read-failed: working_orders shape"
    for order in working:
        if not isinstance(order, dict):
            continue
        status = str(order.get("status", ""))
        if status not in TERMINAL_ORDER_STATUSES:
            symbol = order.get("symbol", "?")
            return False, f"working order {symbol} {status or '?'}"
    warnings = broker.get("warnings") or []
    if isinstance(warnings, list) and any(
        "queued open order" in str(w) for w in warnings
    ):
        return False, "queued open order"
    positions = broker.get("positions") or []
    if isinstance(positions, list):
        for lot in positions:
            if isinstance(lot, dict) and not lot.get("owned", False):
                return False, f"unowned lot {lot.get('symbol', '?')}"
    return True, "clean"


def _probe_book_clean(repo_root: Path, adapter: str) -> tuple[bool, str]:
    """Run the read-only pf report for *adapter* and apply the clean verdict."""
    try:
        proc = subprocess.run(
            [*PF_CMD, "--adapter", adapter, "--all", "-F", "json"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
            timeout=PF_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return False, "book-read-timeout"
    except OSError:
        return False, "book-read-failed"
    if proc.returncode != 0:
        err = next((ln.strip() for ln in proc.stderr.splitlines() if ln.strip()), "")
        return False, f"book-read-failed rc={proc.returncode}: {err[:120]}"
    try:
        doc: object = json.loads(proc.stdout)
    except ValueError:
        return False, "book-read-failed: bad json"
    return _clean_book_verdict(doc)


# ---------------------------------------------------------------------------
# Act on one scope
# ---------------------------------------------------------------------------


def _restart(target: _ScopeTarget) -> tuple[bool, str]:
    """Run ``bot start``; return (ok, detail). The caller prints the outcome."""
    proc = subprocess.run(
        [
            *BOT_CMD,
            "start",
            "--adapter",
            target.adapter,
            f"strats/pass/{target.stem}.json",
            "-F",
            "json",
        ],
        cwd=target.repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    detail = _start_message(proc.stdout)
    if proc.returncode != 0:
        detail = detail or " ".join(proc.stderr.split())
        return False, f"rc={proc.returncode}: {detail}"
    return True, detail or "started"


def _start_message(stdout: str) -> str:
    """The ``bot start -F json`` RESULT message (``live (pid N)`` etc.)."""
    try:
        outcomes: object = json.loads(stdout)
    except ValueError:
        return " ".join(stdout.split())
    if not isinstance(outcomes, list) or not outcomes:
        return ""
    first = outcomes[0]
    if not isinstance(first, dict):
        return ""
    return str(first.get("message") or "").strip()


def _handle_restart(
    target: _ScopeTarget,
    row: BotRow | None,
    run: _SupervisorRun,
) -> bool:
    scope = target.scope
    adapter = target.adapter
    stem = target.stem
    entry = _ensure_entry(run.state, scope)
    if entry.get("quarantined"):
        _alert_once(
            entry,
            "crash-loop",
            f"{scope} · crash loop quarantined — restarts refused until it is"
            f" started live (ibkr bot start strats/pass/{stem}.json"
            f" --adapter {adapter})",
        )
        return True
    restarts = _recent_restarts(entry, run.now)
    if len(restarts) >= MAX_RESTARTS:
        entry["quarantined"] = True
        entry["restarts"] = [_iso(ts) for ts in restarts]
        log_glob = target.repo_root / "runtime" / f"{scope.replace('_', '-')}-*.log"
        _alert_once(
            entry,
            "crash-loop",
            f"{scope} · crash loop: {len(restarts)} restarts in"
            f" {int(RESTART_WINDOW.total_seconds() // 60)}m with no live bot"
            f" — refusing further restarts · log {log_glob}",
        )
        return True
    code = None if row is None else row["exit_code"]
    ok, detail = _restart(target)
    if not ok:
        _alert_once(entry, "restart-failed", f"{scope} · restart failed: {detail}")
        return False
    print(f"🔄 RESTARTED — {scope} · exit {_fmt_code(code)} → {detail}")
    restarts.append(run.now)
    entry["restarts"] = [_iso(ts) for ts in restarts]
    entry["alert"] = None
    return True


def _handle_unsafe(target: _ScopeTarget, run: _SupervisorRun) -> bool:
    scope = target.scope
    adapter = target.adapter
    entry = _ensure_entry(run.state, scope)
    log_glob = target.repo_root / "runtime" / f"{scope.replace('_', '-')}-*.log"
    tail = _log_tail(target.repo_root, scope)
    marker = _structural_refusal(tail)
    if marker is not None:
        _alert_once(
            entry,
            f"unsafe:structural:{marker}",
            f"{scope} · unsafe cycle (exit {UNSAFE_EXIT_CODE}) · auto-restart refused"
            f" (structural refusal: {marker}) · log {log_glob}",
        )
        return True
    pf_cache = run.pf_cache
    if adapter not in pf_cache:
        pf_cache[adapter] = _probe_book_clean(target.repo_root, adapter)
    clean, reason = pf_cache[adapter]
    healed_at = _parse_ts(entry.get("self_heal_at"))
    if clean and healed_at is None:
        ok, detail = _restart(target)
        if not ok:
            _alert_once(
                entry,
                "unsafe:self-heal-restart-failed",
                f"{scope} · self-heal restart failed: {detail}",
            )
            return False
        entry["self_heal_at"] = _iso(run.now)
        entry["alert"] = None
        print(
            f"🩹 SELF-HEALED — {scope} · exit {UNSAFE_EXIT_CODE} · book clean → {detail}"
        )
        return True
    if clean:
        _alert_once(
            entry,
            "unsafe:self-heal-failed",
            f"{scope} · unsafe cycle (exit {UNSAFE_EXIT_CODE}) · self-heal already"
            f" attempted at {entry.get('self_heal_at')} — still unsafe, manual"
            f" decision required · log {log_glob}",
        )
        return True
    _alert_once(
        entry,
        "unsafe:blocked",
        f"{scope} · unsafe cycle (exit {UNSAFE_EXIT_CODE}) · auto-restart refused"
        f" (book not clean: {reason}) · log {log_glob}",
    )
    return True


def _handle(
    target: _ScopeTarget,
    row: BotRow | None,
    run: _SupervisorRun,
) -> bool:
    scope = target.scope
    if _stop_flag_path(target.repo_root, scope).exists():
        # Operator stopped this scope on purpose (``bot stop``): leave it alone
        # — no alert, no restart — until ``bot start`` clears the flag.
        state = run.state
        scopes: dict[str, Any] = state.setdefault("scopes", {})
        scopes.pop(scope, None)
        return True
    action = _decide(row)
    if action is Action.OK:
        state = run.state
        scopes: dict[str, Any] = state.setdefault("scopes", {})
        scopes.pop(scope, None)
        return True
    entry = _ensure_entry(run.state, scope)
    if action is Action.RESTART:
        return _handle_restart(target, row, run)
    if action is Action.ALERT_UNSAFE:
        return _handle_unsafe(target, run)
    code = None if row is None else row["exit_code"]
    _alert_once(
        entry,
        f"unknown:{_fmt_code(code)}",
        f"{scope} · unexpected exit {_fmt_code(code)} · auto-restart refused",
    )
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
    now = datetime.now(UTC)
    _ensure_gateway_supervisor(repo_root)
    state = _load_state(repo_root / STATE_FILE)
    try:
        stems = _stems(repo_root)
        rows = _read_rows(repo_root)
    except (ValueError, TypeError) as exc:
        _alert(str(exc))
        return 1
    failed = False
    run = _SupervisorRun(state=state, now=now, pf_cache={})
    for adapter in ADAPTERS:
        for stem in stems:
            target = _target(repo_root, adapter, stem)
            if not _handle(target, rows.get(target.scope), run):
                failed = True
    _save_state(repo_root / STATE_FILE, state)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
