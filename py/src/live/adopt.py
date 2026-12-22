"""Pure adoption plan — repair a scope's fill fold from the broker's positions.

A position placed before this fold had a record (or before a ``live rm``/scope
reset) is INVISIBLE to the strategy: ``live pf`` reports the broker lot as
foreign and ``reconcile`` refuses to close a lot it does not own, so the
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

A symbol the broker reports as MORE THAN ONE LOT is SKIPPED with a named reason,
never NETTED: eToro holds per-trade lots (several pids can share one symbol), and
summing them would book a residual that names no real lot.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from src.live.rounding import round2

#: The side label a residual reduces to; the stored row's ``side`` column.
Side = Literal["BUY", "SELL"]

#: Residual below which a symbol counts as fully booked (float summation noise).
_EPS = 1e-9


@dataclass(frozen=True)
class BookPosition:
    """One broker position in the planner's neutral, adapter-agnostic shape.

    ``key`` is the adapter's DURABLE LOT KEY — ``str(conid)`` on IBKR,
    ``etoro:<pid>`` on eToro — the same id the fill fold stores in
    ``position_id``, so an adopted row's ``position_id`` matches the id the
    adapter's own fills use. ``signed_qty`` carries a short as negative and
    ``avg_cost`` is the position's average entry price.
    """

    key: str
    symbol: str
    signed_qty: float
    avg_cost: float


@dataclass(frozen=True)
class AdoptRow:
    """One opening fill to write into the scope's fold (a value, not a row).

    ``qty`` is ABSOLUTE and ``side`` carries the sign, exactly like a stored
    ``live_execution`` row; ``execution_id`` is derived from the lot key so a
    re-planned adoption of the same position collides with the first one instead
    of booking it twice. ``lot_key`` is what the ledger writes as ``position_id``.
    """

    symbol: str
    lot_key: str
    side: Side
    qty: float
    price: float
    cash_delta: float
    execution_id: str


@dataclass(frozen=True)
class LotOwner:
    """One scope's OPEN lot on a broker lot key: whose it is, and its SIGNED size.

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
    books, one the broker reports as several lots, one ANOTHER scope already has
    an open lot on at any size (two scopes on one lot key is itself a
    double-booking), or one whose residual would book the side the broker does
    NOT hold.
    """

    scope: str
    rows: tuple[AdoptRow, ...]
    skipped: tuple[str, ...]
    cash_before: float
    cash_after: float


@dataclass(frozen=True)
class AdoptionRequest:
    """The broker-vs-book evidence one adoption plan is computed from.

    ``scope`` is the scope being adopted into; ``universe`` the config's
    tradeable symbols (normalised); ``positions`` the broker's positions in the
    planner's symbol space; ``owned_by_key``/``owned_lots`` the signed open size
    and owner tuples per DURABLE LOT KEY across scopes on the same adapter (one
    scan, the SAME symbol space as ``positions``); ``cash`` the scope's cash
    before adoption.
    """

    scope: str
    universe: frozenset[str]
    positions: Sequence[BookPosition]
    owned_by_key: Mapping[str, float]
    owned_lots: Mapping[str, tuple[LotOwner, ...]]
    cash: float


def plan_adoption(request: AdoptionRequest) -> AdoptPlan:
    """The adoption rows *request.scope* needs to match the broker's positions (pure).

    A residual is per LOT KEY — ``broker signed qty - owned_by_key[position.key]``
    — so an unbooked lot is never netted away by a sibling key of the same symbol.
    A zero residual is skipped as already owned (that lot key is booked at that
    size); a symbol outside the universe is skipped; a symbol the broker reports
    as several lots is skipped, never netted (per-trade lots name no single lot
    key). Anything else becomes one fill of ``abs(residual)`` at the position's
    ``avg_cost`` with ``cash_delta = -residual * price`` — UNLESS another scope
    already has an open lot on that lot key at ANY size: a summed residual cannot
    say whose lot is short, and two scopes on one lot key is a double-booking.

    The row's SIDE is also checked against the broker's own position: an opposing
    residual (``MU 3`` at the broker against ``MU 10`` in our store gives ``-7``)
    is skipped with both numbers named, because an adopted row is an OPENING fill
    and must book the side the account actually holds.
    """
    scope, positions = request.scope, request.positions
    owned_by_key, owned_lots = request.owned_by_key, request.owned_lots
    grouped = _by_symbol(positions)
    allowed = frozenset(normalise_symbol(symbol) for symbol in request.universe)
    rows: list[AdoptRow] = []
    skipped: list[str] = []
    for symbol in sorted(grouped):
        group = grouped[symbol]
        if symbol not in allowed:
            skipped.append(f"{symbol} not in universe")
            continue
        if len(group) > 1:
            # Per-trade lots cannot be summed onto one lot key: refuse, by hand.
            skipped.append(
                f"{symbol} held as {len(group)} lots — multi-lot symbols are "
                "skipped, never netted"
            )
            continue
        position = group[0]
        residual = position.signed_qty - owned_by_key.get(position.key, 0.0)
        if abs(residual) < _EPS:
            skipped.append(f"{symbol} already owned")
            continue
        foreign = _foreign_owners(position.key, scope, owned_lots)
        if foreign:
            skipped.append(f"{symbol} held by {foreign}")
            continue
        if residual * position.signed_qty < 0:
            # An adopted row is an OPENING fill, so its side MUST be the side the
            # broker holds: booking a SELL against a broker-LONG lot invents a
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
        cash_before=request.cash,
        cash_after=request.cash + sum(row.cash_delta for row in rows),
    )


def normalise_symbol(symbol: str) -> str:
    """Upper-case the base while preserving a broker qualifier (``BTC@etoro``).

    A plain ``.upper()`` would fold the qualifier and miss the configured series
    key (``BTC@etoro``), and dropping it would merge two brokers' tapes.
    """
    base, sep, qualifier = symbol.strip().partition("@")
    return f"{base.upper()}@{qualifier}" if sep else base.upper()


def _foreign_owners(
    lot_key: str, scope: str, owned_lots: Mapping[str, tuple[LotOwner, ...]]
) -> str:
    """The OTHER scopes' open lots on *lot_key* as ``"<scope> (<signed qty>)"``, or ``""``.

    A residual is computed from a net SUMMED across scopes, so it cannot say whose
    lot is short: real evidence books LRCX short 51 in one scope while the broker
    holds 46, and the +5 residual would become a phantom BUY of a lot this scope
    never entered (which ``reconcile`` would then close with a real order).
    A lot open in THIS scope stays adoptable: a flip inside our own fold is a
    legitimate repair.
    """
    return ", ".join(
        f"{owner.scope} ({round2(owner.qty):g})"
        for owner in owned_lots.get(lot_key, ())
        if owner.scope != scope
    )


def _opposed(position: BookPosition, residual: float) -> str:
    """Why a residual cannot be booked: the side it implies, and the broker's own.

    Names BOTH numbers, because the operator's next step is a hand check of which
    of the two books is wrong — the broker never moved, or our fold lost a fill.
    """
    side: Side = "BUY" if residual > 0 else "SELL"
    return (
        f"would book {side} {round2(abs(residual)):g} but the broker holds "
        f"{round2(position.signed_qty):+g} — verify by hand"
    )


def _row(symbol: str, position: BookPosition, residual: float) -> AdoptRow:
    """One residual as the opening fill it implies (see the module docstring).

    ``price`` is the position's average cost, which for a partial residual is the
    whole position's average — an estimate, not the original fill price.
    """
    side: Side = "BUY" if residual > 0 else "SELL"
    price = position.avg_cost
    return AdoptRow(
        symbol=symbol,
        lot_key=position.key,
        side=side,
        qty=abs(residual),
        price=price,
        cash_delta=-residual * price,
        execution_id=f"adopt-{position.key}",
    )


def _by_symbol(
    positions: Sequence[BookPosition],
) -> dict[str, list[BookPosition]]:
    """Positions grouped by their normalised symbol, to spot a doubled symbol."""
    grouped: dict[str, list[BookPosition]] = {}
    for position in positions:
        grouped.setdefault(normalise_symbol(position.symbol), []).append(position)
    return grouped


__all__ = [
    "AdoptPlan",
    "AdoptRow",
    "AdoptionRequest",
    "BookPosition",
    "LotOwner",
    "Side",
    "normalise_symbol",
    "plan_adoption",
]
