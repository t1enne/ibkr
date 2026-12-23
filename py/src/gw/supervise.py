"""Gateway supervisor for ``ibkr gw start``.

Keeps the Client Portal Gateway up, logged in, and fresh as a foreground
process — cron/tmux/systemd schedules it; there is no daemon. Startup reuses
``ensure_gateway_session`` (compose up + Playwright login when the session is
unauthenticated), then the loop pokes ``/tickle`` on an interval so the Client
Portal session does not idle out, and bounces the container + re-logs in every
24h because IBKR expires the session daily.

The container itself keeps running (``restart: unless-stopped``) when this
process is interrupted; ``ibkr gw stop`` tears the stack down.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from src.data.ibkr.client import IbkrClient
from src.data.ibkr.login import TradingMode
from src.data.ibkr.sync import (
    ENV_PATH,
    GatewayAction,
    GatewaySessionOptions,
    GatewayStartError,
    SessionClient,
    compose_restart,
    ensure_gateway_session,
    log,
    tickle_auth,
)

#: How often the supervisor pokes /tickle to keep the session alive.
TICKLE_SECONDS = 60
#: IBKR expires the Client Portal session daily; bounce + re-login on this cadence.
RESTART_SECONDS = 24 * 60 * 60
#: Backoff after a failed bring-up before retrying it.
RETRY_SECONDS = 60


@dataclass(frozen=True)
class SuperviseConfig:
    """Cadence and loop bounds for one :func:`supervise_gateway` run.

    One frozen bundle instead of five loose knobs: the supervisor and its
    tickle window read the same values, and the defaults are the production
    cadence (a CLI invocation only ever passes ``mode``).
    """

    env_path: Path | str = ENV_PATH
    tickle_seconds: int = TICKLE_SECONDS
    restart_seconds: int = RESTART_SECONDS
    cycles: int | None = None
    retry_seconds: int = RETRY_SECONDS


@dataclass(frozen=True)
class SupervisePorts:
    """The supervisor's injected ports: client, bring-up, bounce and sleep."""

    make_client: Callable[[], SessionClient] = IbkrClient
    ensure: Callable[..., Awaitable[GatewayAction]] = ensure_gateway_session
    bounce: Callable[[], None] = compose_restart
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep


async def _tickle_window(client: SessionClient, config: SuperviseConfig) -> bool:
    """Tickle every *tickle_seconds* until *restart_seconds* elapses.

    Returns True when the whole window elapsed (time for the daily bounce),
    False when /tickle stopped reporting an authenticated session mid-window
    (the supervising loop re-brings the gateway up instead of bouncing it).
    ``restart_seconds <= 0`` falls through to True immediately.
    """
    waited = 0
    while waited < config.restart_seconds:
        if config.tickle_seconds <= 0:
            break
        await asyncio.sleep(config.tickle_seconds)
        waited += config.tickle_seconds
        if not await tickle_auth(client):
            return False
    return True


async def supervise_gateway(
    mode: TradingMode | None = None,
    config: SuperviseConfig = SuperviseConfig(),
    ports: SupervisePorts = SupervisePorts(),
) -> None:
    """Supervise the gateway: bring up + login, then tickle / bounce to stay fresh.

    Each cycle logs the session in, tickles on *config.tickle_seconds* for
    *config.restart_seconds*, then bounces the container for the fresh daily
    session. A /tickle that stops authenticating mid-window returns early so the
    next cycle re-establishes the session without a bounce. A bring-up that fails
    (:class:`~src.data.ibkr.sync.GatewayStartError`) is logged, backed off
    *config.retry_seconds*, and retried — a gateway that stays down must not kill
    the supervisor; only a successful cycle counts toward ``config.cycles``.
    ``config.cycles`` caps the loop (tests); ``None`` runs forever.
    ``KeyboardInterrupt`` and ``CancelledError`` still propagate.
    """
    client = ports.make_client()
    options = GatewaySessionOptions(env_path=config.env_path)
    done = 0
    try:
        while config.cycles is None or done < config.cycles:
            try:
                await ports.ensure(mode, options=options)
            except GatewayStartError as exc:
                log(
                    f"gateway bring-up failed: {exc} — "
                    f"retrying in {config.retry_seconds}s."
                )
                await ports.sleep(config.retry_seconds)
                continue
            if await _tickle_window(client, config):
                log("24h window elapsed — bouncing the gateway for a fresh session.")
                ports.bounce()
            done += 1
    finally:
        await client.aclose()
