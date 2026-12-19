"""Per-adapter capability table — one pure lookup for every adapter gate.

Every place the live path used to ask ``adapter == "ibkr"`` is a question about
what the backend can honestly do. This module answers those questions once, as
a frozen value per :type:`AdapterName`, so a new adapter fails typecheck until
its row exists (no default arm) and a gate is never re-derived at a call site.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, assert_never

from src.live.book import BookOwnership, ownership_table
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
    ``honours_allow_oth``: ``--allow-oth`` changes this adapter's placement gate
    (IBKR auto-confirms the off-hours prompt; eToro accepts a queued/resting
    order as PENDING; sim ignores it).
    ``book_ownership``: how this adapter's scope book relates to the account book.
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
    book_ownership: BookOwnership


#: IBKR: gateway session, client cOID ref, fold-derived book, broker-exact book.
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
    book_ownership=ownership_table("ibkr"),
)

#: eToro: stateless API-key auth, pid-keyed account book, no client ref.
#: ``adoptable`` is a single demo-portfolio read and ``pf_marks`` a live mid from
#: ``rates()``; working orders stay capped (queued rows carry no client ref).
#: ``honours_allow_oth`` is True: off-hours placement is sent and a closed-market
#: queued order is reported as an accepted PENDING outcome (no fill claimed).
_ETORO = AdapterCapabilities(
    name="etoro",
    requires_gateway=False,
    cancel_by_ref=False,
    adoptable=True,
    pf_broker_read=True,
    pf_working_orders=False,
    pf_marks=True,
    pf_cash_divergence=False,
    honours_allow_oth=True,
    book_ownership=ownership_table("etoro"),
)

#: Sim: the JSON account book is the scope's own book (cash divergence is real);
#: it has no gateway, no client ref and no adoptable broker book.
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
    book_ownership=ownership_table("sim"),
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


__all__ = ["AdapterCapabilities", "capabilities_of"]
