"""Pure adoption plan — repair a scope's fill fold from the broker's positions.

A position placed before this fold had a record (or before a ``live rm``/scope
reset) is INVISIBLE to the strategy: ``live pf`` reports the broker lot as "not
in our store" and ``reconcile`` refuses to close a lot it does not own, so the
strategy can never exit it. Adoption books the missing half: for each broker
position the scope's own fills do not account for, it plans ONE opening fill of
the residual size at the position's average cost.

This is BOOK REPAIR ONLY — a plan of rows to write, nothing else. It places no
order, opens no session, reads no file and touches no database; the CLI reads the
broker and the store, :meth:`src.live.ledger.SqliteLedger.adopt_executions`
applies the rows in one transaction.

Two known limits, stated here because the plan cannot recover what the broker no
longer serves:

- the ORIGINAL fill instant is unknown (the trades feed is a short window), so
  the adopted row is stamped at the adoption instant, and
- the commission is not reconstructed (it is booked as zero).

A PARTIAL residual (the broker holds more than we booked) reuses the WHOLE
position's average cost, so its price and cash delta are an estimate.

An adopted row reconstructs an OPENING fill, so it is only planned when the
residual's side is the side the broker holds. An OPPOSING residual — the broker
LONG 3 while our store books LONG 10, so ``3 - 10 = -7`` — is SKIPPED with both
numbers named instead of booking a phantom SELL of a lot the account does not
have (which ``reconcile`` would later "close" with a real order).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from src.live.adapters.ibkr.mapping import IbkrPosition

#: The side label a residual reduces to; the stored row's ``side`` column.
Side = Literal["BUY", "SELL"]

#: Residual below which a symbol counts as fully booked (float summation noise).
_EPS = 1e-9


@dataclass(frozen=True)
class AdoptRow:
    """One opening fill to write into the scope's fold (a value, not a row).

    ``qty`` is ABSOLUTE and ``side`` carries the sign, exactly like a stored
    ``live_execution`` row; ``execution_id`` is derived from the conid so a
    re-planned adoption of the same position collides with the first one instead
    of booking it twice.
    """

    symbol: str
    conid: int
    side: Side
    qty: float
    price: float
    cash_delta: float
    execution_id: str


@dataclass(frozen=True)
class ConidOwner:
    """One scope's OPEN lot on a conid: whose it is, and its SIGNED size.

    Carried into the planner because the residual arithmetic alone cannot tell
    WHOSE lot is short: a per-symbol net summed across scopes will happily invent
    a lot for this scope out of another scope's over-booking.
    """

    scope: str
    qty: float


@dataclass(frozen=True)
class AdoptPlan:
    """What adoption would write for one scope, plus what it deliberately skips.

    ``skipped`` carries ``"<SYMBOL> <reason>"`` so a refusal to adopt is visible
    instead of silent: a symbol the config does not trade, one the store already
    books, one the broker reports twice, one ANOTHER scope already has an open lot
    on at any size (two scopes on one conid is itself a double-booking), or one
    whose residual would book the side the broker does NOT hold.
    """

    scope: str
    rows: tuple[AdoptRow, ...]
    skipped: tuple[str, ...]
    cash_before: float
    cash_after: float


def plan_adoption(
    *,
    scope: str,
    universe: frozenset[str],
    positions: Sequence[IbkrPosition],
    owned_net: Mapping[str, float],
    owned_conids: Mapping[int, tuple[ConidOwner, ...]],
    cash: float,
) -> AdoptPlan:
    """The adoption rows *scope* needs to match the broker's *positions* (pure).

    *universe* is the config's tradeable symbols and *owned_net* the signed net of
    every OPEN lot our store holds per symbol across ALL scopes — both in the SAME
    symbol space as *positions* (the caller translates broker symbols to series
    keys once, so this module never mints a second translation). *owned_conids* is
    the per-conid half of the same scan: which scope holds an open lot on which
    conid, and at what signed size.

    Per symbol: ``residual = broker signed net - owned_net``. A residual of zero is
    skipped as already owned (hence never double-booked onto a scope that already
    holds the lot); a symbol outside *universe* is skipped so a foreign instrument
    is never adopted. Anything else becomes one fill of ``abs(residual)`` at the
    position's ``avg_cost``, with ``cash_delta = -residual * price`` (a BUY debits,
    a SELL credits) — UNLESS another scope already has an open lot on that very
    conid, at ANY size, in which case the conid is skipped: a summed residual
    cannot say whose lot is short, and two scopes on one conid is itself a
    double-booking.

    The row's SIDE is also checked against the broker's own position: a residual
    whose sign opposes the signed qty the broker holds (``MU 3`` at the broker
    against ``MU 10`` in our store gives ``-7`` → a SELL of a broker-LONG lot) is
    skipped with both numbers named, because an adopted row reconstructs an
    OPENING fill and must book the side the account actually holds.
    """
    grouped = _by_symbol(positions)
    rows: list[AdoptRow] = []
    skipped: list[str] = []
    for symbol in sorted(grouped):
        group = grouped[symbol]
        if symbol not in universe:
            skipped.append(f"{symbol} not in universe")
            continue
        if len(group) > 1:
            # Several lots of one symbol cannot be adopted at one conid, and
            # summing them would book the residual twice: refuse, by hand.
            skipped.append(f"{symbol} {len(group)} broker positions for one symbol")
            continue
        position = group[0]
        residual = position.qty - owned_net.get(symbol, 0.0)
        if abs(residual) < _EPS:
            skipped.append(f"{symbol} already owned")
            continue
        foreign = _foreign_owners(position.conid, scope, owned_conids)
        if foreign:
            skipped.append(f"{symbol} held by {foreign}")
            continue
        if residual * position.qty < 0:
            # An adopted row is an OPENING fill, so its side MUST be the side the
            # broker holds: booking a SELL against a broker-LONG conid invents a
            # lot the account never had, which `reconcile` would later close with
            # a real order. Skip (not refuse): one bad symbol must not block the
            # repair of the rest, and the operator decides by hand.
            skipped.append(f"{symbol} {_opposed(position, residual)}")
            continue
        rows.append(_row(symbol, position, residual))
    return AdoptPlan(
        scope=scope,
        rows=tuple(rows),
        skipped=tuple(skipped),
        cash_before=cash,
        cash_after=cash + sum(row.cash_delta for row in rows),
    )


def _foreign_owners(
    conid: int, scope: str, owned_conids: Mapping[int, tuple[ConidOwner, ...]]
) -> str:
    """The OTHER scopes' open lots on *conid* as ``"<scope> (<signed qty>)"``, or ``""``.

    A residual is computed from a net SUMMED across scopes, so it cannot say whose
    lot is short: real evidence books LRCX short 51 in one scope while the broker
    holds 46, and the +5 residual would become a phantom BUY of a lot this scope
    never entered (which ``reconcile`` would then close with a real order).
    A conid open in THIS scope stays adoptable: a flip inside our own fold is a
    legitimate repair.
    """
    return ", ".join(
        f"{owner.scope} ({owner.qty:g})"
        for owner in owned_conids.get(conid, ())
        if owner.scope != scope
    )


def _opposed(position: IbkrPosition, residual: float) -> str:
    """Why a residual cannot be booked: the side it implies, and the broker's own.

    Names BOTH numbers, because the operator's next step is a hand check of which
    of the two books is wrong — the broker never moved, or our fold lost a fill.
    """
    side: Side = "BUY" if residual > 0 else "SELL"
    return (
        f"would book {side} {abs(residual):g} but the broker holds "
        f"{position.qty:+g} — verify by hand"
    )


def _row(symbol: str, position: IbkrPosition, residual: float) -> AdoptRow:
    """One residual as the opening fill it implies (see the module docstring).

    ``price`` is the position's average cost, which for a partial residual is the
    whole position's average — an estimate, not the original fill price.
    """
    side: Side = "BUY" if residual > 0 else "SELL"
    price = position.avg_cost
    return AdoptRow(
        symbol=symbol,
        conid=position.conid,
        side=side,
        qty=abs(residual),
        price=price,
        cash_delta=-residual * price,
        execution_id=f"adopt-{position.conid}",
    )


def _by_symbol(positions: Sequence[IbkrPosition]) -> dict[str, list[IbkrPosition]]:
    """Positions grouped by their (upper-cased) symbol, to spot a doubled symbol."""
    grouped: dict[str, list[IbkrPosition]] = {}
    for position in positions:
        grouped.setdefault(position.symbol.strip().upper(), []).append(position)
    return grouped


__all__ = ["AdoptPlan", "AdoptRow", "ConidOwner", "Side", "plan_adoption"]
