"""Test the chunk loop's throttling branch in ``_fetch_candles_iterative``."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import httpx
import pytest
import respx

from src.data.ibkr.candles import (
    CHUNK_THROTTLE_ATTEMPTS,
    _fetch_candles_iterative,
)
from src.data.types import CandleDict, CandleRequest, CandleSinks, CandleWindow

_FROM = datetime(2019, 11, 1)
_TO = datetime(2026, 11, 1)
_HISTORY = r".*/iserver/marketdata/history.*"
_FIXTURES = Path(__file__).parent / "fixtures"
_OLDEST_TS = 1569888000000  # before _FROM, so one successful chunk ends the walk


def _candle_response() -> httpx.Response:
    body = json.loads((_FIXTURES / "history.json").read_text())["single"]
    return httpx.Response(200, json=body)


async def _no_sleep(_seconds: float) -> None:
    return None


async def _run() -> list[CandleDict]:
    return await _fetch_candles_iterative(
        CandleRequest(1, "A2A.MI", CandleWindow(_FROM, _TO, "1h")),
        CandleSinks(),
        sleep=_no_sleep,
    )


@respx.mock
@pytest.mark.asyncio
@pytest.mark.parametrize("status", [429, 503])
async def test_throttled_status_retries_same_window_and_succeeds(status: int) -> None:
    """A throttle is transient: back off, retry, and return the candles."""
    route = respx.get(url__regex=_HISTORY).mock(
        side_effect=[
            httpx.Response(status),
            httpx.Response(status),
            _candle_response(),
        ]
    )

    candles = await _run()

    assert route.call_count == 3
    assert [c["timestamp"] for c in candles] == [_OLDEST_TS]


@respx.mock
@pytest.mark.asyncio
async def test_persistent_throttle_fails_the_symbol() -> None:
    """Bounded retries: a gateway that never lets up must not sleep forever."""
    route = respx.get(url__regex=_HISTORY).mock(return_value=httpx.Response(429))

    with pytest.raises(Exception, match="throttled"):
        await _run()

    assert route.call_count == CHUNK_THROTTLE_ATTEMPTS + 1
