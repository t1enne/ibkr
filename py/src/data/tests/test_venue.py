"""Series keys and the venue vocabulary."""

from __future__ import annotations

import pytest

from src.data.ibkr.lookup import US_EXCHANGES
from src.data.venue import (
    MARKET_CALENDARS,
    SUFFIX_VENUES,
    US_VENUES,
    VENUE_SUFFIXES,
    UnmappedVenueError,
    bare_ticker,
    calendar_code,
    series_key,
    try_series_key,
    venue_for_key,
    venue_of,
)


def test_series_key_derivation_and_idempotence() -> None:
    assert series_key("AAPL", "SMART") == "AAPL"
    assert series_key("AAPL", "NASDAQ") == "AAPL"
    assert series_key("AAPL", None) == "AAPL"
    assert series_key("GATE_VIX", "GATE") == "GATE_VIX"
    assert series_key("JJC", "VALUE") == "JJC"
    assert series_key("ENI", "BVME") == "ENI.MI"
    assert series_key("AI", "SBF") == "AI.PA"
    assert series_key("SAP", "IBIS") == "SAP.DE"
    for ticker, venue in (("ENI.MI", "BVME"), ("AI.PA", "SBF"), ("AAPL", "SMART")):
        assert series_key(series_key(ticker, venue), venue) == series_key(ticker, venue)
    assert series_key("ENI.PA", "BVME") == "ENI.PA"
    assert series_key("BRK.B", "SMART") == "BRK.B"


def test_unmapped_empty_and_aliases() -> None:
    with pytest.raises(UnmappedVenueError, match="TSX"):
        series_key("SHOP", "TSX")
    assert try_series_key("SHOP", "TSX") is None
    with pytest.raises(ValueError, match="ticker"):
        series_key("   ", "SMART")
    assert series_key("ENI", "BVME") == series_key("ENI", "MIL") == "ENI.MI"
    assert venue_of("ENI.MI") == "MI" and venue_of("BRK.B") is None
    assert bare_ticker("ENI.MI") == "ENI" and bare_ticker("BRK.B") == "BRK.B"


def test_vocabulary_and_calendars_are_consistent() -> None:
    assert set(VENUE_SUFFIXES) <= set(MARKET_CALENDARS)
    assert set(SUFFIX_VENUES) == set(VENUE_SUFFIXES.values())
    assert US_EXCHANGES <= US_VENUES
    assert calendar_code("BVME") == "XMIL"
    assert calendar_code("MEXI") == "XMEX"
    assert calendar_code(None) == "XNYS"
    assert series_key("VWCE", "IBIS2") == "VWCE.DE"
    assert series_key("SWDA", "LSEETF") == "SWDA.L"
    assert calendar_code("IBIS2") == "XETR" and calendar_code("LSEETF") == "XLON"
    assert venue_for_key("ENI.MI", "BVME") == "BVME"
    assert venue_for_key("ENI", "BVME") == "BVME"
    assert venue_for_key("ENI.PA", "BVME") == "SBF"
    assert venue_for_key("SAP.DE", "BVME") == "IBIS"
    assert venue_for_key("AAPL", None) is None
    assert venue_for_key("BRK.B", "SMART") == "SMART"
