"""Per-adapter capability table — one pure lookup for every adapter gate.

Every place the live path used to ask ``adapter == "ibkr"`` is a question about
what the backend can honestly do. This module answers those questions once, as
a frozen value per :type:`AdapterName`, so a new adapter fails typecheck until
its row exists (no default arm) and a gate is never re-derived at a call site.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, assert_never

from src.live.scope import AdapterName
from src.shared.brokers import BrokerName

#: The same union ``AdapterName`` flattens (``BrokerName`` plus synthetic sim),
#: spelled so typecheck can narrow it: ``get_args`` on an unpacked Literal is
#: opaque to ty, and an exhaustive match needs the literal members.
type _AdapterNames = BrokerName | Literal["sim"]


@dataclass(frozen=True)
class AdapterCapabilities:
    """What one adapter's backend can honestly do (the gates, named once).

    ``requires_gateway``: a cycle builds the IBKR Client Portal session client.
    ``cancel_by_ref``: ``live cancel --order-ref`` can resolve a ref to an order.
    ``adoptable``: ``live adopt`` can repair this book from the broker positions.
    ``pf_broker_read``: ``live pf`` has an account-book reader for this adapter.
    ``pf_working_orders``: that read supplies real working orders (OPEN-state).
    ``pf_marks``: that read carries a live mark, not merely the entry price.
    ``pf_cash_divergence``: broker cash is this scope's cash (divergence oracle).
    ``honours_allow_oth``: ``--allow-oth`` changes this adapter's placement gate.
    ``honours_sync``: ``--sync``/bot pre-cycle sync can download this tape.
    ``book_lot_key``: the lot id space (``"conid"`` on IBKR, ``"pid"`` eToro).
    """

    name: AdapterName
    requires_gateway: bool
    cancel_by_ref: bool
    adoptable: bool
    pf_broker_read: bool
    pf_working_orders: bool
    pf_marks: bool
    pf_cash_divergence: bool
    honours_allow_oth: bool
    honours_sync: bool
    book_lot_key: Literal["conid", "pid"]


#: IBKR: gateway session, client cOID ref, conid-keyed book, broker-exact book.
#: ``pf_cash_divergence`` is False because the account's cash is shared by every
#: strategy and is not comparable to one scope's store cash (pinned by test_pf).
_IBKR = AdapterCapabilities(
    name="ibkr",
    requires_gateway=True,
    cancel_by_ref=True,
    adoptable=True,
    pf_broker_read=True,
    pf_working_orders=True,
    pf_marks=True,
    pf_cash_divergence=False,
    honours_allow_oth=True,
    honours_sync=True,
    book_lot_key="conid",
)

#: eToro: stateless API-key auth, pid-keyed lots, no client ref/candle tape.
#: ``adoptable`` is a single demo-portfolio read and ``pf_marks`` a live mid from
#: ``rates()``; working orders stay capped (queued rows carry no client ref).
_ETORO = AdapterCapabilities(
    name="etoro",
    requires_gateway=False,
    cancel_by_ref=False,
    adoptable=True,
    pf_broker_read=True,
    pf_working_orders=False,
    pf_marks=True,
    pf_cash_divergence=False,
    honours_allow_oth=False,
    honours_sync=False,
    book_lot_key="pid",
)

#: Sim: the JSON account book is the scope's own book (cash divergence is real);
#: it has no gateway, no client ref, no adoptable broker book and a conid-keyed
#: fill fold (synthetic conids from the symbol).
_SIM = AdapterCapabilities(
    name="sim",
    requires_gateway=False,
    cancel_by_ref=False,
    adoptable=False,
    pf_broker_read=True,
    pf_working_orders=False,
    pf_marks=True,
    pf_cash_divergence=True,
    honours_allow_oth=False,
    honours_sync=True,
    book_lot_key="conid",
)


def capabilities_of(name: AdapterName) -> AdapterCapabilities:
    """The capability row for *name*; exhaustive over :type:`AdapterName`.

    Closed by :func:`typing.assert_never` rather than a default arm, so adding
    an adapter name without its capability row is a type error, not a silent
    fallback to some other adapter's gates.
    """
    known: _AdapterNames = name
    match known:
        case "ibkr":
            return _IBKR
        case "etoro":
            return _ETORO
        case "sim":
            return _SIM
        case _:
            assert_never(known)


def skipped_sync_warning(name: AdapterName) -> str:
    """The ONE warning line a skipped pre-cycle sync emits (live + bot share it).

    An adapter without candle sync (eToro) must never look like a silent no-op:
    the tape is NOT refreshed, and the staleness gate still fails closed on it.
    """
    return (
        f"adapter {name!r} does not honour candle sync; the tape was NOT "
        "synced — the staleness gate still applies"
    )


__all__ = ["AdapterCapabilities", "capabilities_of", "skipped_sync_warning"]
