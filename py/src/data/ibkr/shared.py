"""Contract lookup helpers — routed through the one gateway client.

Historically this module held its OWN module-level ``httpx.AsyncClient`` (plus an
``ib_rest_api_client.Client``) with a hardcoded base url — a second client with
its own policy next to the one in ``candles.py``. Both now come from
``src.data.ibkr.client.default_client()``: one base url, one verify policy, one
error mapping.

:func:`get_contract_info` is the ONLY path that inserts a ``symbol`` row, so it
is where the series-key invariants are enforced: a venue with no suffix rule and
a key already owned by another contract are both refused rather than stored. A
second listing under one key would leave its calendar, its currency and its bars
ambiguous, and nothing downstream could tell which one won.

**The two tables answer two questions.** ``symbol`` says "this series key is a
listing on this venue" and holds NO broker id; ``broker_symbol`` says "this
broker's instrument id names that series". A write therefore records BOTH: the
series row here, then the id through
:func:`src.db.models.broker_symbol.record_broker_id` — one transaction, so a
symbol can never exist with its contract id missing.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from src.data.ibkr.client import IbkrError, default_client
from src.data.ticker import normalise
from src.data.types import ISymbol, SymbolSchema, db, isymbol_from_row
from src.data.venue import require_keyable, series_key
from src.db.models.broker_symbol import (
    broker_id_for,
    record_broker_id,
    ticker_for_broker_id,
)
from src.db.types import MappingClaim

#: ``source`` spelling for a mapping learned from a gateway search (the seed tool
#: validates the same shape: ``search:<YYYY-MM-DD>``).
_SOURCE = "search"


def _today() -> str:
    """The UTC date stamped into a search-derived mapping's ``source``."""
    return datetime.now(UTC).date().isoformat()


async def fetch_contract_info(conid: int) -> dict[str, Any]:
    ep = f"iserver/contract/{conid}/info"
    try:
        return await default_client().get(ep)
    except IbkrError as e:
        raise ValueError(f"Failed call to {ep}: {e}") from e


async def get_contract_info(
    conid: int,
    market: str | None = None,
    ticker: str | None = None,
) -> ISymbol:
    """Resolve *conid* to its series row, fetching and persisting on miss.

    The reverse lookup is ``broker_symbol``: an instrument id already bound to a
    series key is a read, so an idempotent re-download never pays for a contract
    info call.

    *market* is the venue the caller resolved the conid FOR (a universe's
    ``exchange``). It is stored in preference to the contract's own ``exchange``
    field, which reports the routing venue (``SMART``) and so never says where a
    non-US stock actually lists — that column drives the trading calendar, and
    ``SMART`` would silently mean New York.

    *ticker* overrides the label stored in the row, so a caller that names its
    symbols by series key (a universe listing ``ENI.MI``, or a broker-qualified
    ``BTC@ibkr``) keeps that name and the row stays findable by the string its
    own config uses. The stored value is normalised through
    :func:`src.data.venue.series_key`, so ``ENI`` on ``BVME`` and ``ENI.MI`` on
    ``BVME`` land on the same key, and a qualified label keeps its qualifier.

    Raises:
        ValueError: the label is a malformed ticker, or the derived key already
            belongs to a different contract.
        UnmappedVenueError: the venue has no series-key suffix rule.
    """
    known = ticker_for_broker_id(conid)
    if known is not None:
        row = SymbolSchema.get_or_none(SymbolSchema.ticker == known)
        if row is not None:
            return isymbol_from_row(row, str(conid))

    require_keyable(market)
    cinfo = await fetch_contract_info(conid)

    venue = (market or cinfo["exchange"]).strip().upper()
    key = series_key(normalise(ticker or cinfo["symbol"]), venue)

    owner = SymbolSchema.get_or_none(SymbolSchema.ticker == key)
    if owner is not None:
        raise ValueError(
            f"series key {key} already belongs to conid {broker_id_for(key)} "
            f"(venue {owner.market}); refusing to point it at conid {conid}"
        )

    with db.atomic():
        SymbolSchema.create(
            ticker=key,
            name=cinfo.get("company_name"),
            market=venue,
            currency=cinfo["currency"],
        )
        record_broker_id(key, MappingClaim(conid, f"{_SOURCE}:{_today()}"))
    return ISymbol(
        conid=int(conid),
        ticker=key,
        market=venue,
        currency=cinfo["currency"],
        name=cinfo.get("company_name"),
    )


__all__ = ["fetch_contract_info", "get_contract_info"]
