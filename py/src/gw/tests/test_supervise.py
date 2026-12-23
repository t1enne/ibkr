"""``supervise_gateway`` retry loop, offline."""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.data.ibkr.sync import GatewayAction, GatewayStartError
from src.gw.supervise import SuperviseConfig, SupervisePorts, supervise_gateway


class _FakeClient:
    def __init__(self) -> None:
        self.closed = False

    async def tickle(self) -> dict[str, object]:
        return {"authenticated": True}

    async def aclose(self) -> None:
        self.closed = True


_ONE_CYCLE = SuperviseConfig(
    cycles=1, tickle_seconds=0, restart_seconds=0, retry_seconds=0
)


def _ports(outcomes: list[str]) -> tuple[list[str], _FakeClient, SupervisePorts]:
    attempts: list[str] = []
    client = _FakeClient()

    async def fake_ensure(
        mode: object = None, *, options: object = None
    ) -> GatewayAction:
        del mode, options
        attempts.append("attempt")
        outcome = outcomes[len(attempts) - 1]
        if outcome == "fail":
            raise GatewayStartError("gateway down")
        if outcome == "interrupt":
            raise KeyboardInterrupt
        return "started"

    async def no_sleep(seconds: float) -> None:
        del seconds

    def no_restart() -> None:
        return None

    ports = SupervisePorts(
        make_client=lambda: client,
        ensure=fake_ensure,
        bounce=no_restart,
        sleep=no_sleep,
    )
    return attempts, client, ports


@pytest.mark.asyncio
async def test_supervisor_retries_after_bring_up_failure_then_succeeds() -> None:
    attempts, _, ports = _ports(["fail", "ok"])

    await supervise_gateway(config=_ONE_CYCLE, ports=ports)

    assert len(attempts) == 2


@pytest.mark.asyncio
async def test_supervisor_forever_loop_keeps_retrying_until_interrupted() -> None:
    attempts, _, ports = _ports(["fail", "fail", "interrupt"])

    with pytest.raises(KeyboardInterrupt):
        await supervise_gateway(config=replace(_ONE_CYCLE, cycles=None), ports=ports)

    assert len(attempts) == 3


@pytest.mark.asyncio
async def test_keyboard_interrupt_propagates_and_closes_client() -> None:
    attempts, client, ports = _ports(["interrupt"])

    with pytest.raises(KeyboardInterrupt):
        await supervise_gateway(config=_ONE_CYCLE, ports=ports)

    assert len(attempts) == 1
    assert client.closed
