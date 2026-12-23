"""Venue filtering of gateway secdef candidates."""

from __future__ import annotations

from typing import Any, cast

import pytest
from ib_rest_api_client.models import SecdefSearchResponseItem

from src.data.ibkr.lookup import listing_exchange, select_listings


def _item(**kwargs: Any) -> SecdefSearchResponseItem:
    return cast(SecdefSearchResponseItem, type("Item", (), kwargs)())


@pytest.mark.parametrize(
    ("kwargs", "want"),
    [
        ({"description": "BVME", "company_header": "ENI SPA - BVME"}, "BVME"),
        ({"description": None, "company_header": "ENI SPA (BVME)"}, "BVME"),
        ({"description": None, "company_header": "ENI SPA - BVME"}, "BVME"),
        ({"description": None, "company_header": None}, None),
    ],
)
def test_listing_exchange_reads_the_venue_from_either_row_shape(kwargs, want) -> None:
    assert listing_exchange(_item(**kwargs)) == want


_US = _item(description="NYSE", company_header="GENERALI - NYSE", sections=None)
_BVME = _item(description="BVME", company_header="GENERALI - BVME", sections=None)
_NAMED_FOREIGN = _item(
    description="VALUE", company_header="ENI SPA - VALUE", sections=["STK"]
)


@pytest.mark.parametrize(
    ("rows", "venue", "want"),
    [
        ([_US, _BVME], "bvme", (_BVME,)),
        ([_US], "BVME", ()),
        ([_US, _BVME], None, (_US,)),
        ([_NAMED_FOREIGN], None, ()),
    ],
    ids=["keeps-match", "empty-on-miss", "us-fallback", "named-foreign"],
)
def test_venue_filter(rows, venue, want) -> None:
    assert select_listings(rows, venue) == want


def test_venue_filter_accepts_a_venue_alias_with_the_same_suffix():
    # The gateway serves Xetra ETFs under IBIS2 and London ETFs under LSEETF
    # while the series key only carries the shared suffix — the alias must match
    # or every ETF on those venues is unresolvable.
    xetra_etf = _item(
        description="IBIS2", company_header="VANG FTSE AW - IBIS2", sections=None
    )
    london_etf = _item(
        description="LSEETF", company_header="ISHARES CORE - LSEETF", sections=None
    )
    frankfurt = _item(description="FWB", company_header="SAP - FWB", sections=None)

    assert select_listings([xetra_etf], "IBIS") == (xetra_etf,)
    assert select_listings([london_etf], "LSE") == (london_etf,)
    assert select_listings([frankfurt], "IBIS") == (frankfurt,)
    # A different suffix family still refuses.
    assert select_listings([xetra_etf], "LSE") == ()
