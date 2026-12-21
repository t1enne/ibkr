"""``ensure_gateway_session`` bring-up policy, offline.

Pins the stale-container rule (a container that is *up* — healthy or not —
longer than ``STALE_AFTER_SECONDS`` whose session is unauthenticated is
restarted BEFORE the Playwright login, a fresh or unknown-age one is logged in
directly, an authenticated one is never touched, and a stopped container is
brought up with ``compose up -d`` instead of restarted), the exact
``(healthy)``/``Up`` status matches, and ``_container_age_seconds``'
swallow-everything-on-podman-error contract.

Methodology: ``subprocess.run`` is replaced with a table keyed by argv so the
real ``podman ps``/``inspect``/``compose`` parsing and the real bring-up
sequence run; only the edges are faked (process spawn, ``IbkrClient``'s
``/tickle``, ``login_from_env``). An event list records the side-effect order.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import pytest

from src.data.ibkr import sync
from src.data.ibkr.sync import (
    GatewayStartError,
    _container_age_seconds,
    _container_healthy,
    _container_up,
    ensure_gateway_session,
)

HEALTHY_PS = "gateway Up 8 days (healthy)\n"
UNHEALTHY_PS = "gateway Up 8 days (unhealthy)\n"
STOPPED_PS = "gateway Exited (0) 2 hours ago\n"


class _FakeGateway:
    """Stand-in ``IbkrClient``: scripted ``/tickle`` auth state."""

    def __init__(self, authenticated: bool) -> None:
        self.authenticated = authenticated
        self.closed = False

    async def tickle(self) -> dict[str, object]:
        return {"authenticated": self.authenticated}

    async def aclose(self) -> None:
        self.closed = True


def _started_ago(**delta: float) -> str:
    """Go RFC3339Nano ``StartedAt`` for a moment *delta* before now."""
    moment = datetime.now(UTC) - timedelta(**delta)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.123456789Z")


def _proc(cmd: list[str], stdout: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")


@dataclass(frozen=True)
class _GatewayCase:
    """Faked gateway-process state for one bring-up scenario."""

    ps: str
    started_at: str | Exception
    authenticated: bool
    authenticated_after_restart: bool = False


def _wire(
    monkeypatch: pytest.MonkeyPatch,
    case: _GatewayCase,
) -> tuple[list[str], _FakeGateway]:
    """Fake the process spawn / client / login edges; return (events, gateway)."""
    events: list[str] = []
    gateway = _FakeGateway(case.authenticated)

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["podman", "ps"]:
            return _proc(cmd, case.ps)
        if cmd[:2] == ["podman", "inspect"]:
            if isinstance(case.started_at, Exception):
                raise case.started_at
            return _proc(cmd, json.dumps({"StartedAt": case.started_at}))
        if cmd[:3] == ["podman", "compose", "--no-ansi"] and cmd[5:6] == ["restart"]:
            events.append("compose_restart")
            if case.authenticated_after_restart:
                gateway.authenticated = True
            return _proc(cmd)
        if cmd[:3] == ["podman", "compose", "--no-ansi"] and cmd[5:7] == ["up", "-d"]:
            events.append("compose_up")
            return _proc(cmd)
        raise AssertionError(f"unexpected command: {cmd}")

    async def fake_login(mode: object = None, **kwargs: object) -> None:
        events.append("login")
        gateway.authenticated = True

    async def no_sleep(seconds: float) -> None:
        return None

    monkeypatch.setattr(sync.subprocess, "run", fake_run)
    monkeypatch.setattr(sync, "IbkrClient", lambda: gateway)
    monkeypatch.setattr(sync, "login_from_env", fake_login)
    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    return events, gateway


@pytest.mark.asyncio
async def test_stale_unauthenticated_container_restarts_before_login(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events, gateway = _wire(
        monkeypatch,
        _GatewayCase(
            ps=HEALTHY_PS,
            started_at=_started_ago(hours=2),
            authenticated=False,
        ),
    )

    action = await ensure_gateway_session()

    assert action == "logged-in"
    assert events == ["compose_restart", "login"]
    assert gateway.closed


@pytest.mark.asyncio
async def test_stale_restart_that_authenticates_returns_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events, _ = _wire(
        monkeypatch,
        _GatewayCase(
            ps=HEALTHY_PS,
            started_at=_started_ago(hours=2),
            authenticated=False,
            authenticated_after_restart=True,
        ),
    )

    action = await ensure_gateway_session()

    assert action == "started"
    assert events == ["compose_restart"]


@pytest.mark.asyncio
async def test_fresh_unauthenticated_container_logs_in_without_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events, _ = _wire(
        monkeypatch,
        _GatewayCase(
            ps=HEALTHY_PS,
            started_at=_started_ago(minutes=10),
            authenticated=False,
        ),
    )

    action = await ensure_gateway_session()

    assert action == "logged-in"
    assert events == ["login"]


@pytest.mark.asyncio
async def test_authenticated_old_container_is_left_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events, _ = _wire(
        monkeypatch,
        _GatewayCase(
            ps=HEALTHY_PS,
            started_at=_started_ago(hours=8),
            authenticated=True,
        ),
    )

    action = await ensure_gateway_session()

    assert action == "ready"
    assert events == []


@pytest.mark.asyncio
async def test_healthy_unauthenticated_unknown_age_logs_in_directly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events, _ = _wire(
        monkeypatch,
        _GatewayCase(
            ps=HEALTHY_PS,
            started_at=OSError("podman inspect exploded"),
            authenticated=False,
        ),
    )

    action = await ensure_gateway_session()

    assert action == "logged-in"
    assert events == ["login"]


@pytest.mark.asyncio
async def test_stale_unhealthy_container_is_restarted_not_re_upped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``Up 8 days (unhealthy)`` is still *up*: bounce it, never compose up a twin."""
    events, _ = _wire(
        monkeypatch,
        _GatewayCase(
            ps=UNHEALTHY_PS,
            started_at=_started_ago(hours=8),
            authenticated=False,
        ),
    )

    action = await ensure_gateway_session()

    assert action == "logged-in"
    assert events == ["compose_restart", "login"]


@pytest.mark.asyncio
async def test_unhealthy_but_authenticated_container_is_left_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events, _ = _wire(
        monkeypatch,
        _GatewayCase(
            ps=UNHEALTHY_PS,
            started_at=_started_ago(hours=8),
            authenticated=True,
        ),
    )

    action = await ensure_gateway_session()

    assert action == "ready"
    assert events == []


@pytest.mark.asyncio
async def test_stopped_container_is_started_not_restarted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only an *up* container can be stale-bounced; a dead one is started."""
    events, _ = _wire(
        monkeypatch,
        _GatewayCase(
            ps=STOPPED_PS,
            started_at=_started_ago(hours=8),
            authenticated=False,
        ),
    )

    action = await ensure_gateway_session()

    assert action == "logged-in"
    assert events == ["compose_up", "login"]


@pytest.mark.asyncio
async def test_restart_failure_is_a_typed_gateway_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events, gateway = _wire(
        monkeypatch,
        _GatewayCase(
            ps=HEALTHY_PS,
            started_at=_started_ago(hours=2),
            authenticated=False,
        ),
    )

    def failing_run(
        cmd: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["podman", "ps"]:
            return _proc(cmd, HEALTHY_PS)
        if cmd[:2] == ["podman", "inspect"]:
            return _proc(cmd, json.dumps({"StartedAt": _started_ago(hours=2)}))
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(sync.subprocess, "run", failing_run)

    with pytest.raises(GatewayStartError, match="compose restart"):
        await ensure_gateway_session()
    assert events == []
    assert gateway.closed


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("gateway Up 8 days (healthy)", True),
        ("gateway Up 8 days (unhealthy)", False),
        ("gateway Up 8 days", False),
        ("gateway Exited (0) 2 hours ago", False),
        ("", False),
    ],
)
def test_container_healthy_matches_the_exact_healthy_token(
    monkeypatch: pytest.MonkeyPatch, status: str, expected: bool
) -> None:
    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return _proc(cmd, status)

    monkeypatch.setattr(sync.subprocess, "run", fake_run)

    assert _container_healthy() is expected


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("gateway Up 8 days (healthy)", True),
        ("gateway Up 8 days (unhealthy)", True),
        ("gateway Up 8 days", True),
        ("gateway Exited (0) 2 hours ago", False),
        ("", False),
    ],
)
def test_container_up_reads_the_up_prefix_only(
    monkeypatch: pytest.MonkeyPatch, status: str, expected: bool
) -> None:
    """Up-ness ignores health: an unhealthy-but-running container is still up."""

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return _proc(cmd, status)

    monkeypatch.setattr(sync.subprocess, "run", fake_run)

    assert _container_up() is expected


@pytest.mark.parametrize(
    ("stdout", "raises"),
    [
        (None, OSError("no podman binary")),
        (None, subprocess.CalledProcessError(125, ["podman", "inspect"])),
        ("not json", None),
        ("{}", None),
        (json.dumps({"StartedAt": "not a timestamp"}), None),
    ],
)
def test_container_age_is_none_on_podman_or_parse_failure(
    monkeypatch: pytest.MonkeyPatch, stdout: str | None, raises: Exception | None
) -> None:
    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if raises is not None:
            raise raises
        assert stdout is not None
        return _proc(cmd, stdout)

    monkeypatch.setattr(sync.subprocess, "run", fake_run)

    assert _container_age_seconds() is None


@pytest.mark.parametrize(
    "started_at",
    [
        _started_ago(hours=2),
        (datetime.now(UTC) - timedelta(hours=2)).strftime(
            "%Y-%m-%d %H:%M:%S.123456789 +0000 UTC"
        ),
    ],
)
def test_container_age_reads_rfc3339nano_and_go_time_string(
    monkeypatch: pytest.MonkeyPatch, started_at: str
) -> None:
    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return _proc(cmd, json.dumps({"StartedAt": started_at}))

    monkeypatch.setattr(sync.subprocess, "run", fake_run)

    age = _container_age_seconds()
    assert age is not None
    assert 7100 < age < 7300
