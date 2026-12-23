"""``data dl`` addresses SERIES, never conids."""

from __future__ import annotations

from datetime import datetime

import pytest

from src.data import dl as dl_mod
from src.data.types import CandleWindow, ISymbol


def _gaps() -> list[tuple[datetime, datetime]]:
    return [(datetime(2024, 1, 1), datetime(2024, 1, 2))]


@pytest.mark.asyncio
async def test_fetch_outcomes_are_keyed_by_series_key():
    """One entry per series, and a failed fetch stays ``None`` under its key."""
    started: dict[str, object] = {}

    async def _batch(requests, _sinks):
        started["conids"] = [request.conid for request in requests]
        return {1: _gaps(), 2: None}

    symbols = [
        ISymbol(conid=1, ticker="ENI.MI", market="BVME", currency="EUR"),
        ISymbol(conid=2, ticker="AAPL", market="SMART", currency="USD"),
    ]

    fetched = await dl_mod._get_candles(
        symbols,
        CandleWindow(datetime(2024, 1, 1), datetime(2024, 1, 2)),
        dl_mod._CandleFetch(batch=_batch),
    )

    assert fetched == {"ENI.MI": _gaps(), "AAPL": None}
    assert started["conids"] == [1, 2]
