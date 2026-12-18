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
import subprocess
import sys
import time
from pathlib import Path
from typing import Literal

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


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", file=sys.stderr)


def run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    log("=> " + " ".join(cmd))
    return subprocess.run(cmd, check=True, text=True)


async def tickle_auth(client: IbkrClient) -> bool:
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


async def gw_responding(client: IbkrClient) -> bool:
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


def _container_healthy() -> bool:
    """True when ``podman ps`` reports the compose gateway container healthy."""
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
    ).stdout.strip()
    return "healthy" in ps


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


async def ensure_gateway_session(
    mode: TradingMode | None = None,
    *,
    timeout: int = GATEWAY_TIMEOUT,
    env_path: Path | str = ENV_PATH,
) -> GatewayAction:
    """Bring the gateway up and log the session in when it is unauthenticated.

    An already-healthy + authenticated gateway is left alone. Otherwise the
    container is started (when ``podman ps`` does not call it healthy) and polled
    until it answers, and the Playwright login runs when ``/tickle`` still reports
    an unauthenticated session. ``mode`` is the session the login should open — a
    live caller passes its config's ``mode`` so a ``paper`` config never opens the
    LIVE session; ``None`` falls back to the environment's ``TRADING_MODE``.

    Raises ``GatewayStartError`` instead of ``sys.exit``: the caller owns the exit
    code. Account-side state is never touched.
    """
    client = IbkrClient()
    try:
        try:
            healthy = _container_healthy()
        except OSError as exc:  # no podman binary on the host
            raise GatewayStartError(f"podman unavailable: {exc}") from exc
        if healthy and await tickle_auth(client):
            log("Gateway healthy + authenticated — nothing to start/login.")
            return "ready"

        if not healthy:
            log("Gateway not healthy — podman compose up -d.")
            try:
                _compose_up()
            except (subprocess.CalledProcessError, OSError) as exc:
                raise GatewayStartError(f"podman compose up failed: {exc}") from exc

        # Wait for the server to answer. ``asyncio.sleep`` (not ``time.sleep``) so
        # the coroutine yields instead of blocking the loop it runs on.
        waited = 0
        while waited < timeout and not await gw_responding(client):
            await asyncio.sleep(2)
            waited += 2
        if not await gw_responding(client):
            raise GatewayStartError(
                f"Gateway did not become reachable within {timeout}s."
            )

        if await tickle_auth(client):
            log("Gateway authenticated after start — skipping login.")
            return "started"

        log("No authenticated session — running the Playwright login.")
        # ``login_from_env`` is a coroutine: AWAIT it. Calling ``asyncio.run`` here
        # would nest event loops inside this running loop and raise RuntimeError.
        await login_from_env(mode=mode, env_path=env_path)
        await asyncio.sleep(5)
        if not await tickle_auth(client):
            await asyncio.sleep(5)
            raise GatewayStartError(
                "Login ran but /tickle still reports unauthenticated."
            )
        log("Session authenticated after login.")
        return "logged-in"
    finally:
        await client.aclose()
