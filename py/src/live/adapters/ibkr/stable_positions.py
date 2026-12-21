"""A STABLE broker position snapshot: two agreeing reads, or a typed refusal.

``/portfolio/{acct}/positions`` is served from a snapshot the gateway rebuilds on
its OWN cadence, so the first read after ``positions/invalidate`` (the cache-drop
POST) can come back EMPTY or PARTIAL while the account itself is not moving —
measured on the real account as 5, then 12, then 0 planned rows for the same 17
stable positions. A plan or a divergence verdict built on such a read books an
incomplete book, so a snapshot is trusted here only when TWO CONSECUTIVE reads
agree on the ``symbol -> signed qty`` map, within a small bound of attempts and a
short pause between them. Spending the bound is a REFUSAL
(:class:`UnstableSnapshot`), never a silent partial result.

Completeness is cross-checked against our own book, which is the only other
evidence of what the account must hold:

* a stable-but-EMPTY snapshot while ANY ``ibkr`` scope holds an OPEN lot is a
  refusal naming the scopes and symbols — those lots must exist at the broker, so
  an empty read means the read is broken (or the fold diverged): both need a
  human, not a plan;
* a NON-empty snapshot that omits a symbol our store holds open is a loud WARNING
  carried on the snapshot (a partial read or a real divergence), not a refusal:
  refusing here would block ``adopt`` at exactly the moment the store has a real
  disagreement to repair, and the under-adoption an omission produces is already
  visible to the operator.

Read-only: nothing here places, amends or cancels an order. The read, the cache
drop and the pause are all injected seams, so a test drives a sequence of reads
without a gateway and without sleeping.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass

import pandas as pd

from src.data.ibkr.client import IbkrError
from src.data.venue import bare_ticker
from src.live.adapters.ibkr.mapping import IbkrPosition, parse_positions
from src.live.book import ExpectedLot
from src.live.result import Err, Ok, Result

#: Consecutive reads that must agree before a snapshot may be trusted.
_STABLE_AGREEMENT = 2

#: Hard bound on the reads one lookup may spend finding that agreement.
STABLE_MAX_ATTEMPTS = 4

#: Ceiling a caller's own bound is CLAMPED to: the account is not moving, only the
#: snapshot is, so a bound of minutes' worth of reads buys nothing the agreement
#: rule does not already decide — it is just a hot retry loop against the gateway.
STABLE_ATTEMPTS_CEILING = 16

#: Pause between those reads. The ACCOUNT is not moving; the snapshot is.
STABLE_INTERVAL_S = 0.5

#: One read of the gateway's raw position rows.
ReadFn = Callable[[], Awaitable[Iterable[object]]]
#: The cache-drop POST (``positions/invalidate``).
InvalidateFn = Callable[[], Awaitable[None]]
#: The pause seam, so a test can drive a sequence without sleeping for real.
WaitFn = Callable[[float], Awaitable[None]]
#: The read-instant seam.
NowFn = Callable[[], pd.Timestamp]


@dataclass(frozen=True)
class StableSnapshot:
    """A verified position read: what it held, how many reads it took, and when.

    ``attempts`` is the read count the agreement landed on (never below two) and
    ``read_at`` the instant of the read it was accepted from — both are printed
    with a plan, so the evidence for a book repair is readable, not assumed.
    ``warnings`` carries the parser notes plus any symbol our store holds open
    that this snapshot omits (see the module docstring).
    """

    positions: tuple[IbkrPosition, ...]
    attempts: int
    read_at: pd.Timestamp
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class UnstableSnapshot:
    """The typed refusal: no snapshot may be trusted, so nothing may be planned.

    ``unverified`` is what the caller's store claimed and this read could not
    confirm (the lots a ``pf`` report must name instead of inventing a divergence).
    """

    attempts: int
    message: str
    unverified: tuple[ExpectedLot, ...]


@dataclass(frozen=True)
class StableReadOptions:
    """The stable-read knobs: seams, our claimed book, and the retry bound.

    ``invalidate`` is the gateway cache-drop; ``expected`` our open book in the
    store's spelling; ``wait``/``now`` are the pause and read-instant seams a
    test drives without sleeping; ``max_attempts``/``interval_s`` bound the
    agreement search.
    """

    invalidate: InvalidateFn | None = None
    expected: tuple[ExpectedLot, ...] = ()
    wait: WaitFn | None = None
    now: NowFn | None = None
    max_attempts: int = STABLE_MAX_ATTEMPTS
    interval_s: float = STABLE_INTERVAL_S


@dataclass(frozen=True)
class _ReadMeta:
    """One read attempt's agreement context: count, notes and read instant."""

    attempts: int
    notes: tuple[str, ...]
    read_at: pd.Timestamp


def signed_qty_map(positions: Iterable[IbkrPosition]) -> dict[str, float]:
    """``symbol -> signed qty``, summed over lots: the map stability is judged on."""
    out: dict[str, float] = {}
    for position in positions:
        key = _norm(position.symbol)
        out[key] = out.get(key, 0.0) + position.qty
    return out


async def read_stable_positions(
    read: ReadFn,
    options: StableReadOptions = StableReadOptions(),
) -> Result[StableSnapshot, UnstableSnapshot]:
    """Read until two consecutive reads agree on the symbol->qty map (see module).

    ``options.invalidate`` is called ONCE before the first read (the gateway's
    cache drop); its failure is a warning, never a blank result.
    ``options.expected`` is our own book, in the store's symbol spelling. Both
    ``options.wait`` and ``options.now`` are seams: a test injects a recorded
    pause and a fixed instant, so no test sleeps.

    Returns ``Ok`` only for a snapshot that may become a plan or a verdict, and
    ``Err`` for a refusal that names what it could not verify.

    Raises:
        ValueError: ``max_attempts`` below two — agreement is then impossible,
            which is a programmer error rather than a broker reading.
    """
    max_attempts = options.max_attempts
    if max_attempts < _STABLE_AGREEMENT:
        raise ValueError(
            f"max_attempts must be at least {_STABLE_AGREEMENT}: agreement needs "
            f"two reads, got {max_attempts}"
        )
    # Clamped, not honoured: an absurd bound would spend minutes pausing at the
    # gateway for a verdict the agreement rule reaches (or refuses) long before.
    max_attempts = min(max_attempts, STABLE_ATTEMPTS_CEILING)
    pause = options.wait if options.wait is not None else _sleep
    clock = options.now if options.now is not None else _utc_now
    notes = await _invalidated(options.invalidate)
    previous: dict[str, float] | None = None
    counts: list[int] = []
    for attempt in range(1, max_attempts + 1):
        positions, parse_warnings = parse_positions(await read())
        notes = _merged(notes, parse_warnings)
        seen = signed_qty_map(positions)
        counts.append(len(positions))
        if previous is not None and seen == previous:
            return _agreed(
                positions,
                options.expected,
                _ReadMeta(attempts=attempt, notes=notes, read_at=clock()),
            )
        previous = seen
        if attempt < max_attempts:
            await pause(options.interval_s)
    return Err(_unstable(max_attempts, counts, options.expected))


def _agreed(
    positions: tuple[IbkrPosition, ...],
    expected: tuple[ExpectedLot, ...],
    meta: _ReadMeta,
) -> Result[StableSnapshot, UnstableSnapshot]:
    """Judge a two-read agreement: empty against our book, or a trusted snapshot."""
    if not positions:
        if expected:
            return Err(
                UnstableSnapshot(
                    attempts=meta.attempts,
                    message=_empty_message(meta.attempts, expected),
                    unverified=expected,
                )
            )
        # Nothing at the broker and nothing claimed of it: a genuine flat book.
        return Ok(
            StableSnapshot(
                positions=(),
                attempts=meta.attempts,
                read_at=meta.read_at,
                warnings=meta.notes,
            )
        )
    return Ok(
        StableSnapshot(
            positions=positions,
            attempts=meta.attempts,
            read_at=meta.read_at,
            warnings=_merged(meta.notes, _omitted_warnings(positions, expected)),
        )
    )


async def _invalidated(invalidate: InvalidateFn | None) -> tuple[str, ...]:
    """Discard the gateway's cached book once; a failure is a warning, not a blank."""
    if invalidate is None:
        return ()
    try:
        await invalidate()
    except IbkrError as exc:
        return (f"positions refresh: {exc}; marks may be cached",)
    return ()


async def _sleep(interval_s: float) -> None:
    """The real pause between reads (the ``wait`` seam's default)."""
    await asyncio.sleep(interval_s)


def _utc_now() -> pd.Timestamp:
    """The real read instant (the ``now`` seam's default)."""
    return pd.Timestamp.now(tz="UTC")


def _norm(symbol: str) -> str:
    """One symbol in the comparison space: upper-cased, venue suffix dropped."""
    return bare_ticker(symbol.strip().upper())


def _merged(notes: tuple[str, ...], extra: tuple[str, ...]) -> tuple[str, ...]:
    """*notes* plus the notes of *extra* it does not already carry, in order.

    Each read of one lookup re-parses the same rows, so the parser's notes repeat;
    a report must not print the same warning once per attempt.
    """
    out = list(notes)
    for note in extra:
        if note not in out:
            out.append(note)
    return tuple(out)


def _omitted_warnings(
    positions: tuple[IbkrPosition, ...], expected: tuple[ExpectedLot, ...]
) -> tuple[str, ...]:
    """One warning per store symbol this snapshot does NOT show (loud, not fatal)."""
    present = set(signed_qty_map(positions))
    missing: dict[str, list[str]] = {}
    for lot in expected:
        if _norm(lot.symbol) in present:
            continue
        missing.setdefault(lot.symbol, []).append(lot.scope)
    return tuple(
        f"unverified {symbol}: our store holds it OPEN in {', '.join(scopes)} but the "
        "stable snapshot omits it — a partial read or a real divergence, check by hand"
        for symbol, scopes in missing.items()
    )


def _expected_text(expected: tuple[ExpectedLot, ...]) -> str:
    """Our claimed lots as ``"<symbol> (<scope>)"``, or a truthful "none"."""
    if not expected:
        return "none (our store holds no open ibkr lot)"
    return ", ".join(f"{lot.symbol} ({lot.scope})" for lot in expected)


def _empty_message(attempts: int, expected: tuple[ExpectedLot, ...]) -> str:
    """Why a stable-but-empty snapshot is refused while our book holds open lots."""
    return (
        f"EMPTY position snapshot on {attempts} agreeing reads, but our store holds "
        f"OPEN lots the broker must show: {_expected_text(expected)} — a partial "
        "read or a diverged fold; refusing rather than planning from a book that "
        "omits them"
    )


def _unstable(
    attempts: int, counts: list[int], expected: tuple[ExpectedLot, ...]
) -> UnstableSnapshot:
    """The bound was spent without agreement: name the counts and what is unverified."""
    seen = ", ".join(str(count) for count in counts)
    return UnstableSnapshot(
        attempts=attempts,
        unverified=expected,
        message=(
            f"NO stable position snapshot after {attempts} reads (row counts {seen}): "
            "the account's book changed between reads, so nothing is verified; "
            f"unverified: {_expected_text(expected)}"
        ),
    )


__all__ = [
    "ExpectedLot",
    "InvalidateFn",
    "ReadFn",
    "StableReadOptions",
    "StableSnapshot",
    "UnstableSnapshot",
    "read_stable_positions",
    "signed_qty_map",
]
