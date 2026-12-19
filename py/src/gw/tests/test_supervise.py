"""``supervise_gateway`` retry loop, offline.

Pins the failure policy: a ``GatewayStartError`` from the bring-up is logged,
backed off and retried — it neither exits the supervisor nor consumes a
completed cycle — and ``KeyboardInterrupt`` still propagates. ``cycles=None``
must keep looping (verified by interrupting it after a fixed number of
attempts, so the test terminates).

Methodology: fake the two edges (``IbkrClient`` and ``ensure_gateway_session``)
plus ``compose_restart`` and ``asyncio.sleep``; zero-length windows keep the
cycle instant.
"""

from __future__ import annotations

import asyncio

import pytest

from src.data.ibkr.login import TradingMode
from src.data.ibkr.sync import GatewayAction, GatewayStartError
from src.gw import supervise
from src.gw.supervise import supervise_gateway


class _FakeClient:
    """Stand-in ``IbkrClient``; the zero-length window never tickles it."""

    def __init__(self) -> None:
        self.closed = False

    async def tickle(self) -> dict[str, object]:
        return {"authenticated": True}

    async def aclose(self) -> None:
        self.closed = True


def _patch_edges(
    monkeypatch: pytest.MonkeyPatch, outcomes: list[str]
) -> tuple[list[str], _FakeClient]:
    """Wire fakes; return the bring-up attempts list and the fake client."""
    attempts: list[str] = []
    client = _FakeClient()

    async def fake_ensure(
        mode: TradingMode | None = None, *, env_path: object = None
    ) -> GatewayAction:
        attempts.append("attempt")
        outcome = outcomes[len(attempts) - 1]
        if outcome == "fail":
            raise GatewayStartError("gateway down")
        if outcome == "interrupt":
            raise KeyboardInterrupt
        return "started"

    async def no_sleep(seconds: float) -> None:
        return None

    def no_restart() -> None:
        return None

    monkeypatch.setattr(supervise, "IbkrClient", lambda: client)
    monkeypatch.setattr(supervise, "ensure_gateway_session", fake_ensure)
    monkeypatch.setattr(supervise, "compose_restart", no_restart)
    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    return attempts, client


@pytest.mark.asyncio
async def test_supervisor_retries_after_bring_up_failure_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts, _ = _patch_edges(monkeypatch, ["fail", "ok"])

    await supervise_gateway(
        cycles=1,
        tickle_seconds=0,
        restart_seconds=0,
        retry_seconds=0,
    )

    # The failed attempt did not end the run and did not consume the one cycle.
    assert len(attempts) == 2


@pytest.mark.asyncio
async def test_supervisor_forever_loop_keeps_retrying_until_interrupted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts, _ = _patch_edges(monkeypatch, ["fail", "fail", "interrupt"])

    with pytest.raises(KeyboardInterrupt):
        await supervise_gateway(
            cycles=None,
            tickle_seconds=0,
            restart_seconds=0,
            retry_seconds=0,
        )

    assert len(attempts) == 3


@pytest.mark.asyncio
async def test_keyboard_interrupt_propagates_and_closes_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts, client = _patch_edges(monkeypatch, ["interrupt"])

    with pytest.raises(KeyboardInterrupt):
        await supervise_gateway(
            cycles=1,
            tickle_seconds=0,
            restart_seconds=0,
            retry_seconds=0,
        )

    assert len(attempts) == 1
    assert client.closed
