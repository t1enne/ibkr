#!/usr/bin/env python3
"""Daily pass-strategy screen runner.

Flow:
  1. Ensure the Client Portal Gateway is up + authenticated (starts the
     ``ibkr gw start`` supervisor detached if it is not already running, then
     waits for an authenticated /tickle session).
  2. Refresh candles via the repo-root ``sync_market_data.py``.
  3. Run ``ibkr bt screen`` for every config in ``strats/pass/*.json``.

Scheduled daily at 10:00 via cron. Writes no report files — every result is
printed to stdout and nothing is persisted.
"""

from __future__ import annotations

import asyncio
import fcntl
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PY_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PY_DIR.parent
sys.path.insert(0, str(PY_DIR))

from src.data.ibkr.client import IbkrClient  # noqa: E402
from src.data.ibkr.sync import tickle_auth  # noqa: E402

UV = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
LOG_ROOT = PY_DIR / "runtime" / "pass_screens"
GW_LOG = LOG_ROOT / "gw-supervisor.log"
GW_PIDFILE = LOG_ROOT / "gw-supervisor.pid"
LOCK_FILE = LOG_ROOT / "run.lock"

GW_WAIT_TIMEOUT = int(os.environ.get("GW_WAIT_TIMEOUT", "300"))
GW_POLL_INTERVAL = 3


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


async def _probe_auth() -> bool:
    client = IbkrClient()
    try:
        return await tickle_auth(client)
    finally:
        await client.aclose()


def gateway_authenticated() -> bool:
    try:
        return asyncio.run(_probe_auth())
    except Exception as exc:  # gateway down / connection refused
        log(f"gateway probe failed: {exc}")
        return False


def find_supervisor_pid() -> int | None:
    """Find a live ``ibkr gw start`` process (or our recorded supervisor pid)."""
    if GW_PIDFILE.exists():
        try:
            pid = int(GW_PIDFILE.read_text().strip())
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


def ensure_gateway() -> None:
    # Always keep the supervisor alive, even if the session happens to be
    # authenticated right now: the sync below can run for many minutes and the
    # Client Portal session idles out without the /tickle keepalive.
    pid = find_supervisor_pid()
    if pid is None:
        LOG_ROOT.mkdir(parents=True, exist_ok=True)
        log("starting `ibkr gw start` supervisor")
        with GW_LOG.open("ab") as gw_out:
            proc = subprocess.Popen(
                [UV, "run", "ibkr", "gw", "start"],
                cwd=str(PY_DIR),
                stdin=subprocess.DEVNULL,
                stdout=gw_out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        GW_PIDFILE.write_text(str(proc.pid))
        log(f"gateway supervisor pid={proc.pid}, log={GW_LOG}")
    else:
        log(f"gateway supervisor already running (pid={pid})")

    deadline = time.time() + GW_WAIT_TIMEOUT
    while time.time() < deadline:
        if gateway_authenticated():
            log("gateway authenticated")
            return
        if find_supervisor_pid() is None:
            break
        time.sleep(GW_POLL_INTERVAL)

    tail = ""
    if GW_LOG.exists():
        lines = GW_LOG.read_text(errors="replace").splitlines()[-20:]
        tail = "\n" + "\n".join(lines)
    raise RuntimeError(
        f"gateway did not become authenticated within {GW_WAIT_TIMEOUT}s.{tail}"
    )


def run_logged(cmd: list[str]) -> int:
    log("$ " + " ".join(cmd))
    proc = subprocess.Popen(
        cmd,
        cwd=str(PY_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    return proc.wait()


def main() -> int:
    LOG_ROOT.mkdir(parents=True, exist_ok=True)

    lock_fh = LOCK_FILE.open("w")
    try:
        fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("another pass-screens run is already in progress — exiting")
        return 0

    try:
        ensure_gateway()
    except Exception as exc:
        log(f"ERROR: gateway bring-up failed: {exc}")
        return 1

    if os.environ.get("SKIP_SYNC") == "1":
        log("SKIP_SYNC=1 — skipping candle sync")
    else:
        sync_rc = run_logged(
            [UV, "run", "python", str(REPO_ROOT / "sync_market_data.py")],
        )
        if sync_rc != 0:
            log(f"ERROR: sync_market_data.py failed (exit {sync_rc})")
            return 1
        log("candle sync complete")

    configs = sorted((PY_DIR / "strats" / "pass").glob("*.json"))
    if not configs:
        log("ERROR: no strat configs found in strats/pass/")
        return 1

    ok: list[str] = []
    failed: list[str] = []
    for cfg in configs:
        log(f"--- bt screen: {cfg.name} ---")
        rc = run_logged([UV, "run", "ibkr", "bt", "screen", str(cfg)])
        if rc == 0:
            ok.append(cfg.name)
        else:
            failed.append(cfg.name)
            log(f"ERROR: bt screen failed for {cfg.name} (exit {rc})")

    log(
        f"Summary: {len(ok)}/{len(configs)} screens OK"
        + (f", failed: {', '.join(failed)}" if failed else "")
    )
    log("done")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
