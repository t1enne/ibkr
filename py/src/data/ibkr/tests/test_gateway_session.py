"""``ensure_gateway_session`` bring-up policy, offline."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from src.data.ibkr.sync import (
    GatewaySessionOptions,
    GatewayStartError,
    ensure_gateway_session,
)
from src.data.tests.support import env_vars

HEALTHY_PS = "gateway Up 8 days (healthy)\n"
UNHEALTHY_PS = "gateway Up 8 days (unhealthy)\n"
STOPPED_PS = "gateway Exited (0) 2 hours ago\n"

_PODMAN_SCRIPT = """#!__PYTHON__
import json, os, sys
state_path = os.environ["FAKE_PODMAN_STATE"]
log_path = os.environ.get("FAKE_PODMAN_LOG", "")
state = json.load(open(state_path))
args = sys.argv[1:]

def event(name):
    if log_path:
        with open(log_path, "a") as handle:
            handle.write(name + "\\n")

if args[:1] == ["ps"]:
    sys.stdout.write(state.get("ps", ""))
    sys.exit(0)
if args[:1] == ["inspect"]:
    if state.get("inspect_error"):
        sys.exit(125)
    sys.stdout.write(json.dumps({"StartedAt": state.get("started_at", "")}))
    sys.exit(0)
if args[:2] == ["compose", "--no-ansi"]:
    sub = args[4:]
    name = "compose_restart" if sub[:1] == ["restart"] else "compose_up"
    event(name)
    if state.get("fail_compose"):
        sys.exit(1)
    if name == "compose_restart" and state.get("auth_after_restart"):
        state["authenticated"] = True
        json.dump(state, open(state_path, "w"))
    sys.exit(0)
sys.exit(2)
"""


class _Client:
    def __init__(self, state_path: Path) -> None:
        self._state_path = state_path
        self.closed = False

    async def tickle(self) -> dict[str, object]:
        state = json.loads(self._state_path.read_text())
        return {"authenticated": bool(state["authenticated"])}

    async def aclose(self) -> None:
        self.closed = True


@dataclass(frozen=True)
class _GatewayCase:
    ps: str
    started_at: str
    authenticated: bool
    auth_after_restart: bool = False
    fail_compose: bool = False
    inspect_error: bool = False


@dataclass(frozen=True)
class _Harness:
    state: Path
    log: Path

    def configure(self, case: _GatewayCase) -> None:
        self.state.write_text(json.dumps(asdict(case)))
        self.log.unlink(missing_ok=True)

    def events(self) -> list[str]:
        if not self.log.exists():
            return []
        return [line for line in self.log.read_text().splitlines() if line]

    async def _login(self, mode: object = None, **kwargs: object) -> None:
        del mode, kwargs
        with self.log.open("a") as handle:
            handle.write("login\n")
        state = json.loads(self.state.read_text())
        state["authenticated"] = True
        self.state.write_text(json.dumps(state))

    async def _no_sleep(self, seconds: float) -> None:
        del seconds

    def options(self, client: _Client) -> GatewaySessionOptions:
        return GatewaySessionOptions(
            make_client=lambda: client,
            login=self._login,
            sleep=self._no_sleep,
        )

    async def ensure(self, case: _GatewayCase) -> tuple[str, _Client]:
        """Configure the fake container, then run the bring-up on it."""
        self.configure(case)
        client = _Client(self.state)
        action = await ensure_gateway_session(options=self.options(client))
        return action, client


@pytest.fixture()
def podman(tmp_path: Path) -> Iterator[_Harness]:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    script = bindir / "podman"
    script.write_text(_PODMAN_SCRIPT.replace("__PYTHON__", sys.executable))
    script.chmod(0o755)
    state = tmp_path / "state.json"
    log = tmp_path / "events.log"
    with env_vars(
        PATH=f"{bindir}:{os.environ.get('PATH', '')}",
        FAKE_PODMAN_STATE=str(state),
        FAKE_PODMAN_LOG=str(log),
    ):
        yield _Harness(state, log)


def _started_ago(**delta: float) -> str:
    moment = datetime.now(UTC) - timedelta(**delta)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.123456789Z")


def _go_time_ago(**delta: float) -> str:
    moment = datetime.now(UTC) - timedelta(**delta)
    return moment.strftime("%Y-%m-%d %H:%M:%S.123456789 +0000 UTC")


@pytest.mark.parametrize("ps", [HEALTHY_PS, UNHEALTHY_PS], ids=["healthy", "unhealthy"])
@pytest.mark.parametrize("started_at", [_started_ago(hours=2), _go_time_ago(hours=2)])
@pytest.mark.asyncio
async def test_stale_unauthenticated_container_restarts_before_login(
    podman: _Harness, ps: str, started_at: str
) -> None:
    """Both age formats parse; healthy OR unhealthy, stale means bounce first."""
    action, client = await podman.ensure(
        _GatewayCase(ps, started_at, authenticated=False)
    )

    assert action == "logged-in"
    assert podman.events() == ["compose_restart", "login"]
    assert client.closed


@pytest.mark.asyncio
async def test_stale_restart_that_authenticates_returns_started(
    podman: _Harness,
) -> None:
    action, _ = await podman.ensure(
        _GatewayCase(
            HEALTHY_PS,
            _started_ago(hours=2),
            authenticated=False,
            auth_after_restart=True,
        )
    )

    assert action == "started"
    assert podman.events() == ["compose_restart"]


@pytest.mark.parametrize(
    "case",
    [
        _GatewayCase(HEALTHY_PS, _started_ago(minutes=10), authenticated=False),
        _GatewayCase(HEALTHY_PS, "", authenticated=False, inspect_error=True),
        _GatewayCase(HEALTHY_PS, "not a timestamp", authenticated=False),
    ],
    ids=["fresh", "inspect-failed", "unparseable-age"],
)
@pytest.mark.asyncio
async def test_fresh_or_unknown_age_logs_in_without_restart(
    podman: _Harness, case: _GatewayCase
) -> None:
    action, _ = await podman.ensure(case)

    assert action == "logged-in"
    assert podman.events() == ["login"]


@pytest.mark.asyncio
async def test_stopped_container_is_started_not_restarted(podman: _Harness) -> None:
    action, _ = await podman.ensure(
        _GatewayCase(STOPPED_PS, _started_ago(hours=8), False)
    )

    assert action == "logged-in"
    assert podman.events() == ["compose_up", "login"]


@pytest.mark.parametrize("ps", [HEALTHY_PS, UNHEALTHY_PS])
@pytest.mark.asyncio
async def test_authenticated_container_is_left_alone(podman: _Harness, ps: str) -> None:
    action, client = await podman.ensure(
        _GatewayCase(ps, _started_ago(hours=8), authenticated=True)
    )

    assert action == "ready"
    assert podman.events() == []
    assert client.closed


@pytest.mark.asyncio
async def test_restart_failure_is_a_typed_gateway_error(podman: _Harness) -> None:
    podman.configure(
        _GatewayCase(
            HEALTHY_PS,
            _started_ago(hours=2),
            authenticated=False,
            fail_compose=True,
        )
    )
    client = _Client(podman.state)

    with pytest.raises(GatewayStartError, match="compose restart"):
        await ensure_gateway_session(options=podman.options(client))
    assert podman.events() == ["compose_restart"]
    assert client.closed
