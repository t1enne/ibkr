"""Gateway bring-up + login session for the IBKR gateway.

This module owns one thing: making the gateway reachable and authenticated
(container up when needed, then the Playwright login when the session is
unauthenticated). Candle sync, symbol discovery and any ``data dl`` shelling
live elsewhere (``src/data/dl.py``; the cron shim drives the CLI).

The bring-up is ``ensure_gateway_session``, which raises a typed
``GatewayStartError`` rather than exiting — the caller owns the exit code.
``ibkr gw start`` awaits it in-process on its first cycle and then supervises
the session (see ``src/gw/supervise.py``), so the gateway lifecycle needs no
sibling script.
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

from src.data.ibkr.client import IbkrClient, IbkrError, is_authenticated
from src.data.ibkr.login import TradingMode, login_from_env

# ── Config ────────────────────────────────────────────────────────────────
PY_DIR = Path(__file__).resolve().parents[3]  # .../py
ROOT = PY_DIR.parent  # repo root
ENV_PATH = PY_DIR / ".env"
#: Compose file for the gateway stack (podman-compose's default filename,
#: kept so existing tooling and docs pointing at it stay valid).
COMPOSE_FILE = ROOT / "docker-compose.yml"
GATEWAY_TIMEOUT = 180  # seconds to wait for the healthcheck after up -d
#: A running container older than this that reports an unauthenticated session
#: is bounced before logging in: its IBKR session state is presumed wedged.
STALE_AFTER_SECONDS = 3600

#: Go's ``time.String()`` ends with a zone *name* (``... +0000 UTC``) that
#: ``datetime.fromisoformat`` rejects; the numeric offset before it is enough.
_GO_ZONE_NAME = re.compile(r"\s+[A-Z]{2,5}$")


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", file=sys.stderr)


def run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    log("=> " + " ".join(cmd))
    return subprocess.run(cmd, check=True, text=True)


class SessionClient(Protocol):
    """The slice of ``IbkrClient`` the session bring-up needs (fakeable)."""

    async def tickle(self) -> dict[str, object]:
        """Probe the session; the body is the gateway's auth payload."""
        ...

    async def aclose(self) -> None:
        """Release the client's connection pool."""
        ...


async def tickle_auth(client: SessionClient) -> bool:
    """True if the gateway is up AND reports an authenticated session.

    ``is_authenticated`` accepts both gateway shapes (the flat ``authenticated``
    of /iserver/auth/status and the nested ``iserver.authStatus.authenticated``
    of /tickle) and requires a strict JSON ``true``.
    """
    try:
        body = await client.tickle()
    except IbkrError:
        return False
    return is_authenticated(body)


async def gw_responding(client: SessionClient) -> bool:
    """True if the endpoint answers at all (unauthenticated gateway returns 401)."""
    try:
        await client.tickle()
        return True
    except IbkrError as exc:
        return exc.kind == "auth"  # 401 = server up, just unauthenticated


#: What the bring-up had to do. ``ready``: nothing. ``started``: the container
#: came up. ``logged-in``: the Playwright login ran.
GatewayAction = Literal["ready", "started", "logged-in"]


class GatewayStartError(RuntimeError):
    """The gateway could not be made reachable/authenticated.

    Typed rather than raised as ``SystemExit`` so the CLI caller owns the exit
    code (``ibkr gw start`` turns it into a ``ClickException``). Nothing here
    touches the account, the ledger or an order.
    """


def _compose_cmd(*subcommand: str) -> list[str]:
    """``podman compose`` argv for the gateway stack.

    ``podman compose`` delegates to podman-compose, which has no
    ``--project-directory``/``--ansi never`` (the docker spellings): the
    compose file is named with an absolute ``-f`` instead (podman-compose
    resolves a relative ``-f`` against the wrong directory), and ``--no-ansi``
    is its spelling of never-ansi.
    """
    return [
        "podman",
        "compose",
        "--no-ansi",
        "-f",
        str(COMPOSE_FILE),
        *subcommand,
    ]


def _gateway_status() -> str | None:
    """Status column of the ``gateway`` container from ``podman ps``, else ``None``.

    Parses the single ``podman ps`` call once so the bring-up can ask both
    "is it up?" and "is it healthy?" without shelling out twice.
    """
    ps = subprocess.run(
        [
            "podman",
            "ps",
            "--filter",
            "name=^gateway$",
            "--format",
            "{{.Names}} {{.Status}}",
        ],
        capture_output=True,
        check=False,
        text=True,
    ).stdout
    for line in ps.splitlines():
        name, _, status = line.strip().partition(" ")
        if name == "gateway":
            return status.strip()
    return None


def _container_up() -> bool:
    """True when the ``gateway`` container exists and podman calls it ``Up ...``.

    Deliberately independent of health: an ``Up 8 days (unhealthy)`` container
    is still a running container, and the stale-session rule must bounce it
    rather than ``compose up -d`` a second copy on top of it.
    """
    status = _gateway_status()
    return status is not None and status.startswith("Up")


def _container_healthy() -> bool:
    """True when ``podman ps`` reports the ``gateway`` container ``(healthy)``.

    The exact ``(healthy)`` suffix matters: a substring check also matches
    ``(unhealthy)``. Health is *not* the bounce gate (that is ``_container_up``);
    it is reported separately so a caller can tell a wedged-from-boot container
    from a merely unauthenticated one.
    """
    status = _gateway_status()
    return status is not None and status.endswith("(healthy)")


def _parse_started_at(raw: str) -> datetime | None:
    """Parse podman's ``StartedAt`` into an aware datetime, else ``None``.

    ``podman inspect`` emits Go's RFC3339Nano, which Python 3.14's
    ``fromisoformat`` already accepts (nanoseconds, ``Z``, colonless offset);
    only the trailing zone name of Go's ``time.String()`` form is dropped here.
    """
    text = _GO_ZONE_NAME.sub("", raw.strip())
    if not text:
        return None
    try:
        started = datetime.fromisoformat(text)
    except ValueError:
        return None
    if started.tzinfo is None:  # naive: podman always stamps UTC
        return started.replace(tzinfo=UTC)
    return started


def _container_age_seconds() -> float | None:
    """Age in seconds of the ``gateway`` container, or ``None`` if unknown.

    Read from ``podman inspect``'s ``State.StartedAt``: a long-lived container
    can stay ``(healthy)`` while its IBKR session has silently expired, and the
    age is what tells the bring-up a bounce is due. Any podman or parse failure
    yields ``None`` (the age is advisory, never fatal).
    """
    try:
        state = subprocess.run(
            ["podman", "inspect", "gateway", "--format", "{{json .State}}"],
            capture_output=True,
            check=True,
            text=True,
        ).stdout
    except OSError, subprocess.CalledProcessError:
        return None
    try:
        parsed = json.loads(state)
    except json.JSONDecodeError:
        return None
    started_at = parsed.get("StartedAt") if isinstance(parsed, dict) else None
    if not isinstance(started_at, str):
        return None
    started = _parse_started_at(started_at)
    if started is None:
        return None
    return (datetime.now(UTC) - started).total_seconds()


def _compose_up() -> None:
    """Start the compose stack detached (the one place `-d` is spelled)."""
    run(_compose_cmd("up", "-d"))


def compose_restart() -> None:
    """Bounce the gateway container (the daily IBKR session reset).

    ``podman compose restart`` re-launches the running container in place; the
    caller (``ibkr gw start``) re-runs ``ensure_gateway_session`` afterwards to
    wait for it and re-log the session in.
    """
    run(_compose_cmd("restart"))


def compose_down() -> None:
    """Tear the gateway stack down (``ibkr gw stop``)."""
    run(_compose_cmd("down"))


def _bounce_stale() -> None:
    """Restart the gateway container, wrapping podman failures as a typed error."""
    try:
        compose_restart()
    except (subprocess.CalledProcessError, OSError) as exc:
        raise GatewayStartError(f"podman compose restart failed: {exc}") from exc


async def _wait_until_reachable(
    client: SessionClient,
    timeout: int,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """Poll until the gateway answers (401 counts) or fail after *timeout*s."""
    waited = 0
    while waited < timeout and not await gw_responding(client):
        await sleep(2)
        waited += 2
    if not await gw_responding(client):
        raise GatewayStartError(f"Gateway did not become reachable within {timeout}s.")


@dataclass(frozen=True)
class GatewaySessionOptions:
    """Timeout, env path and injected session ports for one bring-up."""

    timeout: int = GATEWAY_TIMEOUT
    env_path: Path | str = ENV_PATH
    make_client: Callable[[], SessionClient] = IbkrClient
    login: Callable[..., Awaitable[None]] = login_from_env
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep


async def ensure_gateway_session(
    mode: TradingMode | None = None,
    *,
    options: GatewaySessionOptions = GatewaySessionOptions(),
) -> GatewayAction:
    """Bring the gateway up and log the session in when it is unauthenticated.

    An already-up + authenticated gateway is left alone (an ``(unhealthy)``
    status is never a reason to bounce an authenticated session). An up but
    unauthenticated container older than ``STALE_AFTER_SECONDS`` is restarted
    first (a long-lived container's session state is presumed wedged); a fresh
    or unknown-age one is left running and logged in directly. Only a container
    that is *not* up (stopped or absent) is started with ``podman compose up
    -d``. Either way the gateway is polled until it answers, and the Playwright
    login runs when ``/tickle`` still reports an unauthenticated session.
    ``mode`` is the session the login should open — a live caller passes its
    config's ``mode`` so a ``paper`` config never opens the LIVE session;
    ``None`` falls back to the environment's ``TRADING_MODE``.

    Raises ``GatewayStartError`` instead of ``sys.exit``: the caller owns the exit
    code. Account-side state is never touched.
    """
    client = options.make_client()
    try:
        try:
            up = _container_up()
        except OSError as exc:  # no podman binary on the host
            raise GatewayStartError(f"podman unavailable: {exc}") from exc
        if up:
            if await tickle_auth(client):
                log("Gateway up + authenticated — nothing to start/login.")
                return "ready"
            age = _container_age_seconds()
            if age is not None and age > STALE_AFTER_SECONDS:
                log(
                    f"Gateway up {age / STALE_AFTER_SECONDS:.1f}h and unauthenticated"
                    " — restarting the container."
                )
                _bounce_stale()
            # Fresh or unknown age: leave the running container alone and log in.
        else:
            log("Gateway not up — podman compose up -d.")
            try:
                _compose_up()
            except (subprocess.CalledProcessError, OSError) as exc:
                raise GatewayStartError(f"podman compose up failed: {exc}") from exc

        # ``asyncio.sleep`` (not ``time.sleep``) so the coroutine yields instead of
        # blocking the loop it runs on.
        await _wait_until_reachable(client, options.timeout, options.sleep)

        if await tickle_auth(client):
            log("Gateway authenticated after start — skipping login.")
            return "started"

        log("No authenticated session — running the Playwright login.")
        # ``login_from_env`` is a coroutine: AWAIT it. Calling ``asyncio.run`` here
        # would nest event loops inside this running loop and raise RuntimeError.
        await options.login(mode=mode, env_path=options.env_path)
        await options.sleep(5)
        if not await tickle_auth(client):
            await options.sleep(5)
            raise GatewayStartError(
                "Login ran but /tickle still reports unauthenticated."
            )
        log("Session authenticated after login.")
        return "logged-in"
    finally:
        await client.aclose()
