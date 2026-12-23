"""``IbkrClient`` happy-path parse and timeout propagation, offline."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx

from src.data.ibkr.client import IbkrClient, IbkrClientConfig

BASE = "https://localhost:5000/v1/api/"
_FIXTURES = Path(__file__).parent / "fixtures"


def _response(key: str) -> httpx.Response:
    body = json.loads((_FIXTURES / "responses.json").read_text())[key]
    return httpx.Response(200, json=body)


def _client() -> IbkrClient:
    return IbkrClient(IbkrClientConfig(base_url=BASE, account="DU1234567"))


@respx.mock
@pytest.mark.asyncio
async def test_happy_path_parses_each_endpoint() -> None:
    respx.get(f"{BASE}iserver/auth/status").mock(return_value=_response("auth_status"))
    respx.get(f"{BASE}tickle").mock(return_value=_response("tickle"))
    respx.get(f"{BASE}iserver/accounts").mock(return_value=_response("accounts"))
    respx.get(f"{BASE}portfolio/DU1234567/summary").mock(
        return_value=_response("portfolio_summary")
    )
    respx.get(f"{BASE}portfolio/DU1234567/positions/0").mock(
        return_value=_response("positions")
    )
    respx.get(f"{BASE}iserver/account/trades").mock(return_value=_response("trades"))

    client = _client()
    assert (await client.auth_status())["authenticated"] is True
    assert (await client.tickle())["session"] == "abc"
    assert await client.accounts() == ["DU1234567"]
    assert await client.portfolio_summary() == {"netliquidation": {"amount": 1}}
    assert await client.positions() == [{"conid": 265598}]
    assert await client.trades() == [{"execution_id": "e1"}]


def test_timeouts_reach_both_generated_clients() -> None:
    """A wedged gateway must fail as a transport error, not hang forever."""
    client = IbkrClient(
        IbkrClientConfig(base_url=BASE, account="DU1234567", timeout=7.5)
    )

    assert client.timeout_s == 7.5
    assert client.http.timeout.read == 7.5
    assert client.rest._timeout == httpx.Timeout(7.5)
    assert client.history_timeout_s > client.timeout_s
    assert client.history_rest._timeout == httpx.Timeout(client.history_timeout_s)
