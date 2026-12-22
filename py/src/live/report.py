"""What one live cycle reports — the shape the CLI renders and exits on.

Pure value types and predicates over them: no I/O, no pipeline import. The cycle
(``src.live.pipeline``) builds a :class:`CycleReport`; the CLI renders it and
derives its exit code from :meth:`CycleReport.is_unsafe`. Keeping the unsafe
predicate and the report in ONE module means the exit code and the printed
document cannot drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.bt.state import ActionType, PortfolioState
from src.bt.strategies.types import REPAIR_TAG_PREFIX, SURFACE_TAG_PREFIX
from src.live.divergence import Divergence
from src.live.identity import OrderOutcome
from src.live.pure import OrderResult
from src.live.types import (
    MODELLED_COST,
    CostProvenance,
    FeedError,
    LiveSignal,
    OrderIntent,
)


@dataclass(frozen=True)
class VenueSkip:
    """One intent left unplaced because its venue was closed at the cycle's as_of."""

    intent: OrderIntent
    market: str | None
    next_open: pd.Timestamp | None
    reason: str


@dataclass(frozen=True)
class CycleReport:
    """The full outcome of one cycle: what we saw, decided, placed, book start."""

    as_of: pd.Timestamp
    signals: tuple[LiveSignal, ...]
    intents: tuple[OrderIntent, ...]
    results: tuple[OrderResult, ...]
    portfolio_before: PortfolioState
    #: Which source produced this run's cost figures. Defaults to the all-modelled
    #: sim provenance; the CLI sets the broker-exact book for IBKR.
    cost: CostProvenance = MODELLED_COST
    #: A cohort-level placement failure: the broker refused the WHOLE cohort before
    #: any per-order result existed, so ``results`` may be empty while the orders'
    #: true state is unknown. ``None`` when placement produced per-order results.
    placement_error: FeedError | None = None
    #: A failed cycle-start ``resync`` (an unreadable open-orders feed). Without
    #: this, a HOLD cycle with no intents reports a clean "0 orders" while every
    #: OPEN intent was never re-checked. ``None`` when resync succeeded.
    resync_error: FeedError | None = None
    #: Every lot our fill fold and the account book disagree on. Our book is
    #: ``book_from_executions`` (append-only, engine-owned); the account's is what
    #: the adapter READ. A manual edit, an untracked entry or a lot we booked that
    #: the account lacks lands here — the operator resolves it, the engine never
    #: silently re-sizes onto the account's number.
    divergences: tuple[Divergence, ...] = ()
    #: Advisory findings the broker read reported (a malformed feed row, a scope
    #: book that disagrees with the account's own net). NEVER unsafe: a shared
    #: account legitimately moves a conid this scope does not own, so a warning
    #: must not fail a cycle — it is for the operator's eyes, not the exit code.
    warnings: tuple[str, ...] = ()
    #: Intents skipped because their symbol's venue was closed at ``as_of``.
    #: Safe by construction: nothing was submitted and the next open re-mints it.
    skipped: tuple[VenueSkip, ...] = ()
    #: Surfaces left half-open this cycle — split surface open legs or failed
    #: repairs. Unsafe: one leg of a two-leg book is naked.
    half_open: tuple[str, ...] = ()

    def is_unsafe(self) -> bool:
        """Whether this cycle failed to safely do its job (the exit-code predicate).

        The ONE definition of "unsafe", so the CLI's exit code cannot drift from
        the report it prints. A cycle is unsafe when placement or resync reported
        a cohort-level error, when the two books disagree on any lot, when any
        surface is left half-open, or when any order result is in a state that
        leaves the order's true disposition unknown or stuck (see
        :data:`_UNSAFE_OUTCOMES`). A clean cycle (``REJECTED``/``UNFILLED`` are
        terminal and honest, a ``PLACED``/``ADOPTED`` fill is settled, a
        ``PENDING`` accepted resting/queued order claims no fill) is safe.
        """
        if self.placement_error is not None or self.resync_error is not None:
            return True
        if self.divergences:
            return True
        if self.half_open:
            return True
        return any(result.outcome in _UNSAFE_OUTCOMES for result in self.results)


#: The order outcomes that mean the cycle did not safely reach a known state:
#: ``UNRESOLVED`` (a submit/confirm left "is it live?" unknown), ``WEDGED`` (an
#: OPEN record nothing could settle across ``WEDGED_CYCLES`` resyncs), ``TIMEOUT``
#: (still working at the deadline, not proven terminal), ``DIVERGENCE`` (a book
#: disagreement refused), ``UNFUNDED`` (a STRUCTURAL cohort drop that recurs every
#: cycle forever), ``UNPROTECTED`` (a protective bracket is not proven resting;
#: the lot is NAKED, and a repeated cycle repeats the exit-3 alarm). A
#: ``REJECTED`` open is genuine cash exhaustion for this bar and re-mints next
#: cycle, so it stays safe.
_UNSAFE_OUTCOMES: frozenset[OrderOutcome] = frozenset(
    {
        OrderOutcome.UNRESOLVED,
        OrderOutcome.WEDGED,
        OrderOutcome.TIMEOUT,
        OrderOutcome.DIVERGENCE,
        OrderOutcome.UNFUNDED,
        OrderOutcome.UNPROTECTED,
    }
)

#: Outcomes that prove an open leg LANDED. A surface group with at least one of
#: these and one missing leg (see ``_OPEN_IN_FLIGHT``) is half-open.
_OPENED_OUTCOMES: frozenset[OrderOutcome] = frozenset(
    {OrderOutcome.PLACED, OrderOutcome.ADOPTED}
)

#: Outcomes that leave an absent leg unresolved-but-not-failed: a resting order
#: or an unproven bracket is NOT a half-open book, and a repair still working is
#: not a failed repair.
_OPEN_IN_FLIGHT: frozenset[OrderOutcome] = frozenset(
    {OrderOutcome.PENDING, OrderOutcome.UNPROTECTED}
)


def _opened(result: OrderResult) -> bool:
    """True when *result* proves its open leg landed (``ok`` and placed/adopted)."""
    return result.ok and result.outcome in _OPENED_OUTCOMES


def half_open_surfaces(results: tuple[OrderResult, ...]) -> tuple[str, ...]:
    """Surfaces this cycle left half-open, in first-seen order, deduped.

    OPEN results only. A ``surface:<a>/<b>`` group is half-open when at least one
    leg OPENED and at least one is not open and not in flight (a ``PENDING`` or
    ``UNPROTECTED`` leg is not treated as missing). A failed heal repair
    (``repair:<held>`` for its missing symbol) is named ``<tag>-><symbol>``
    unless its outcome is placed, adopted, pending or unprotected.
    """
    opens = tuple(
        result
        for result in results
        if result.intent.action in (ActionType.long, ActionType.short)
    )
    groups: dict[str, list[OrderResult]] = {}
    for result in opens:
        tag = result.intent.tag
        if tag.startswith(SURFACE_TAG_PREFIX):
            groups.setdefault(tag, []).append(result)
    named: list[str] = []
    for tag, legs in groups.items():
        if any(_opened(leg) for leg in legs) and any(
            not _opened(leg) and leg.outcome not in _OPEN_IN_FLIGHT for leg in legs
        ):
            named.append(tag)
    for result in opens:
        tag = result.intent.tag
        if not tag.startswith(REPAIR_TAG_PREFIX):
            continue
        if _opened(result) or result.outcome in _OPEN_IN_FLIGHT:
            continue
        label = f"{tag}->{result.intent.symbol}"
        if label not in named:
            named.append(label)
    return tuple(named)


def skipped_wake_at(report: CycleReport) -> pd.Timestamp | None:
    """Earliest next session open over *report*'s venue-skipped intents."""
    opens = [skip.next_open for skip in report.skipped if skip.next_open is not None]
    return min(opens) if opens else None


def unsafe_outcomes(report: CycleReport) -> tuple[str, ...]:
    """What made *report* unsafe, in report order — the operator's suppression note.

    Derived from the report, never a fixed list, so the ``--allow-unsafe`` stderr
    note cannot claim something the cycle did not do: the cohort-level
    ``placement_error``/``resync_error`` kinds first (each prefixed so a kind
    cannot be mistaken for an order outcome), then every disagreement the
    divergence oracle found (named by lot, so the operator knows WHICH book to
    reconcile), then every half-open surface, then every distinct unsafe order
    outcome present. Empty exactly when :meth:`CycleReport.is_unsafe` is False.
    """
    named: list[str] = []
    if report.placement_error is not None:
        named.append(f"placement_error:{report.placement_error.kind}")
    if report.resync_error is not None:
        named.append(f"resync_error:{report.resync_error.kind}")
    for divergence in report.divergences:
        named.append(
            f"divergence:{divergence.symbol}:{divergence.position_id or '-'}"
            f":{divergence.kind}"
        )
    for tag in report.half_open:
        named.append(f"half_open:{tag}")
    for result in report.results:
        if result.outcome in _UNSAFE_OUTCOMES and result.outcome.value not in named:
            named.append(result.outcome.value)
    return tuple(named)
