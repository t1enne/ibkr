"""Momentum/breadth divergence pair, plus the seven pair books that ride it.

Intent: the momentum leg's z against the bench, minus the bench's z against the
breadth leg, measures how far leadership has run ahead of the average stock.
Hold while that spread is wide, close when it mean-reverts. The books are
sector/asset dispersion pairs on the same z machinery: a ``d`` book rebuilds the
divergence against the bench, a ``zc`` book trades a plain ratio z.

Invariants:
- Signals read completed daily buckets only. A ragged or unusable grid yields no
  signal for that bar — never a guessed one, and each book answers only for its
  own legs. One episode per surface: a cap exit arms the re-entry lock, and only
  a revert releases it.
- Cash is bounded STRUCTURALLY, never by introspection: the pair has first claim
  (holds or filling => no book opens), then at most
  ``_CASH_CEILING / (2 * book_leg * size_cap)`` books run at once, and a book's
  exit never frees its slot on the bar it fires. The construction assert is the
  cash WORST CASE (every slot at full conviction), not a typical bar.
- Book size is conviction-scaled, ``book_leg * clamp(|sig| / book_entry, 1, size_cap)``
  on BOTH legs so the pair stays dollar-neutral, and never below flat (floor 1).
  ``size_cap`` defaults to 1.0, so a config that does not ask for it is unchanged
  and every existing config stays legal. The pair is NOT conviction-sized: it has
  first claim on cash, and ``2 * _LEG_SIZE * size_cap > _CASH_CEILING`` for any
  ``size_cap > 1.0556`` — it keeps flat 0.45 legs.
- A book is ``(a, b, mode)`` and nothing else. Tilt / entry / cap were hand-set
  one-offs across seven books — fitted degrees of freedom, not mechanisms — so
  they are gone on purpose. Measure that cost against the research run.
- A bench-trend sleeve (long the bench on a z extreme, chandelier exit) was
  measured as a negative risk-adjusted trade and removed: it closed 6.3% of the
  book-PnL gap while costing -0.12 full-window Sharpe. Its params are listed in
  ``_REMOVED_PARAMS`` so a stale config refuses rather than no-ops.
- The UCITS wip config (``strats/wip/momo_breadth_div.json``; QDVA.DE/EWSP.L
  legs) requires ``--max-gap off`` — illiquid voids (EWSP 19d, SXLB gaps) trip
  the default gap check; its data starts 2019-09-11 (EQQQ 1h), hence
  ``trading_start`` 2019-09-12. The US pass config needs no such flag.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Literal, cast

import numpy as np

from src.bt.strategies._pair_repair import RepairRequest, emit_repair, half_open_held
from src.bt.strategies.dsl import StrategyContext, strategy
from src.bt.strategies.types import (
    SURFACE_TAG_PREFIX,
    CloseSpec,
    OrderSpec,
    StrategyParams,
)

STRATEGY_TYPE = "momo_breadth_div"

# Structural constants of the researched edge — deliberately NOT params.
_Z_WINDOW = 60  # rolling z window, completed daily buckets
_MAX_HOLD = 20  # pair staleness cap, completed daily buckets since entry
_REVERT = 0.0  # spread below which a surface is closed / the lock released
_LEG_SIZE = 0.45  # per pair leg; the two legs are the whole pair
_CASH_CEILING = 0.95  # gross the book may commit at once
_CONVICTION_FLOOR = 1.0  # a book never sizes below its flat book_leg

# Pair-leg defaults are the UCITS universe (QDVA.DE momentum / EWSP.L
# breadth); the US config overrides them with SPMO/RSP (see Params). The
# legs are universe-dependent, so they are params, not structural constants:
# hard-coding one universe's legs silently mis-trades the other.
_DEFAULT_MOMO_SYM = "QDVA.DE"
_DEFAULT_BREADTH_SYM = "EWSP.L"
_PAIR_LABEL = "momo-breadth divergence"

_MODES: frozenset[str] = frozenset({"d", "zc"})

#: The module's ENTIRE cross-bar memory sits under this one ``ctx.shared`` key.
_STATE_KEY = "momo_breadth_div.state"

#: Params this module no longer reads. A config still carrying one would be a
#: silent no-op, so ``Params.from_dict`` refuses it instead of dropping it.
_REMOVED_PARAMS: tuple[str, ...] = (
    "pair_books",
    "book_slots",
    "book_max_hold",
    "spy_z_entry",
    "vix_gate_threshold",
    "sig_exit",
    "win_ext_days",
    "sleeve_entry",
)


@dataclass(frozen=True)
class Book:
    """One pair book as plain config data: long ``a`` against short ``b``.

    ``mode`` is not a knob but it cannot go: a ``"d"`` book rebuilds the
    divergence against the bench, a ``"zc"`` book trades the plain ratio z, so
    dropping it would change which signal four of the seven trade.
    """

    a: str
    b: str
    mode: Literal["d", "zc"]


def _coerce_books(raw: object, p: Params) -> tuple[Book, ...]:
    """Coerce config rows (``["a", "b", "mode"]``) to frozen Books, LOUD.

    The engine holds ONE position per symbol, so a repeated or colliding symbol
    would make two surfaces fight over one engine book: refused before any trade.
    """
    assert isinstance(raw, (list, tuple)), f"books must be rows, got {raw!r}"
    reserved = sorted({p.momo_sym, p.breadth_sym, p.bench})
    seen: set[str] = set()
    books: list[Book] = []
    for row in raw:
        if isinstance(row, Book):
            a, b, mode = row.a, row.b, row.mode
        else:
            assert isinstance(row, (list, tuple)) and len(row) == 3, (
                f"book row {row!r} must be exactly [a, b, mode]"
            )
            a, b, mode = row
        assert isinstance(a, str) and isinstance(b, str) and a and b, (
            f"book row {row!r}: both legs must be non-empty symbols"
        )
        assert a != b, f"book {a}/{b}: the two legs must differ"
        assert isinstance(mode, str) and mode in _MODES, (
            f"book {a}/{b}: unknown mode {mode!r}, want {sorted(_MODES)}"
        )
        for sym in (a, b):
            assert sym not in reserved, f"{sym!r} collides with {reserved}"
            assert sym not in seen, f"book symbol {sym!r} appears in two books"
            seen.add(sym)
        books.append(Book(a=a, b=b, mode=cast('Literal["d", "zc"]', mode)))
    return tuple(books)


@dataclass(frozen=True)
class _OpenRequest:
    """One surface's open order: its legs, per-leg size, reason and bucket."""

    legs: tuple[str, ...]
    size: float
    reason: str
    bucket: int


@dataclass(frozen=True)
class _ManageRequest:
    """One holding surface's exit check: its legs, label, signal and caps."""

    legs: tuple[str, ...]
    label: str
    sig: float
    cap: int
    bucket: int


@dataclass(frozen=True)
class _HalfOpen:
    """A half-open surface's heal inputs: its manage request and held leg."""

    req: _ManageRequest
    held_leg: str


@dataclass(frozen=True)
class _BookRequest:
    """One book's bar inputs: book, signal, params, bucket and block flag."""

    book: Book
    sig: float
    p: Params
    bucket: int
    blocked: bool


@dataclass(frozen=True)
class Params(StrategyParams):
    """Eight knobs: the pair's four, the books' three, and the book set.

    ``momo_sym``/``breadth_sym`` are params (not structural constants) because
    the pair legs are universe-dependent: SPMO/RSP for the US universe,
    QDVA.DE/EWSP.L for UCITS. Defaults keep the committed UCITS config's
    behaviour unchanged.
    """

    #: Divergence must exceed this to open the pair OR a book. Sweep via ``bt sweep``.
    entry_d: float = 1.0
    #: Momentum leg of the pair (long). Universe-dependent; see class docstring.
    momo_sym: str = _DEFAULT_MOMO_SYM
    #: Breadth leg of the pair (short). Universe-dependent; see class docstring.
    breadth_sym: str = _DEFAULT_BREADTH_SYM
    #: Ratio bench: both z-scores are built against it, and it is never traded.
    bench: str = "SPY"
    #: Fraction of capital per book leg; both legs get it. Sweep via ``bt sweep``.
    book_leg: float = 0.15
    #: Book staleness cap in completed daily buckets. Sweep via ``bt sweep``.
    book_cap: int = 20
    #: The books' own entry threshold; None (default) inherits ``entry_d``.
    #: Separate because a book's spread and the pair's d are not the same scale.
    book_entry: float | None = None
    #: The books, in admission order. Empty keeps the whole book step dead.
    books: tuple[Book, ...] = ()
    #: Conviction multiplier ceiling: 1.0 = flat legs (neutral, the old book).
    #: Applied to BOTH legs as ``clamp(|sig| / book_entry, 1.0, size_cap)``.
    size_cap: float = 1.0

    def __post_init__(self) -> None:
        assert (
            isinstance(self.bench, str)
            and self.bench != ""
            and self.bench == self.bench.upper()
        ), f"bench must be a non-empty uppercase symbol, got {self.bench!r}"
        assert (
            isinstance(self.momo_sym, str)
            and self.momo_sym != ""
            and self.momo_sym == self.momo_sym.upper()
        ), f"momo_sym must be a non-empty uppercase symbol, got {self.momo_sym!r}"
        assert (
            isinstance(self.breadth_sym, str)
            and self.breadth_sym != ""
            and self.breadth_sym == self.breadth_sym.upper()
        ), f"breadth_sym must be a non-empty uppercase symbol, got {self.breadth_sym!r}"
        assert self.momo_sym != self.breadth_sym, "pair legs must differ"
        assert self.bench not in (self.momo_sym, self.breadth_sym), (
            f"bench {self.bench!r} is a pair leg"
        )
        assert self.entry_d > 0.0, f"entry_d must be positive, got {self.entry_d!r}"
        assert self.book_leg > 0.0, f"book_leg must be positive, got {self.book_leg!r}"
        assert self.book_cap >= 1, f"book_cap needs a bucket, got {self.book_cap!r}"
        assert self.book_entry is None or self.book_entry > 0.0, (
            f"book_entry must be None or positive, got {self.book_entry!r}"
        )
        assert self.size_cap >= 1.0, (
            f"size_cap must be >= 1 (never size below flat), got {self.size_cap!r}"
        )
        # Config JSON hands us raw rows; coerce to the frozen tuple, then validate.
        object.__setattr__(
            self,
            "books",
            _coerce_books(self.books, self),
        )
        # ``_slots`` IS the floor of that expression, so this cannot fail — assert
        # it anyway: a bad edit here must die at construction, not mid-run. The
        # 1e-12 tolerance absorbs binary float error (0.4 * 1.1875 = 0.47500003).
        gross = 2 * self.book_leg * self.size_cap * _slots(self)
        assert gross <= _CASH_CEILING + 1e-12, (
            f"book slots commit {gross} over {_CASH_CEILING}"
        )

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> Params:
        """Reject a config still carrying a param this module stopped reading."""
        stale = sorted(k for k in _REMOVED_PARAMS if k in d)
        assert not stale, (
            f"removed params {stale} are no longer read — books are plain "
            "[a, b, mode] rows (no tilt / entry / cap) and the sleeve is gone"
        )
        return super().from_dict(dict(d))


def _slots(p: Params) -> int:
    """Concurrent books the all-flat cash ceiling funds, capped by the book set.

    Uses the worst-case leg (``book_leg * size_cap``), so a full-conviction
    cohort can never over-commit the shared cash scale.
    """
    return min(
        math.floor(_CASH_CEILING / (2.0 * p.book_leg * p.size_cap)), len(p.books)
    )


def _book_entry(p: Params) -> float:
    """The books' entry threshold: their own when configured, else the pair's."""
    return p.entry_d if p.book_entry is None else p.book_entry


def _conviction_size(p: Params, sig: float) -> float:
    """A book's per-leg equity fraction, scaled by how far past entry it is.

    ``|sig|`` comes only from completed daily buckets at or before the cursor
    (see ``_resolve``), and ``|sig| / book_entry`` is the same ratio the entry
    test reads — no extra window, no second estimator. The 1.0 floor keeps a
    just-qualified book at flat size rather than at zero.
    """
    ratio = abs(sig) / _book_entry(p)
    return p.book_leg * min(max(ratio, _CONVICTION_FLOOR), p.size_cap)


# ---------------------------------------------------------------------------
# Cross-bar state: ONE frozen container under ONE ctx.shared key.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Signals:
    """This bar's signals, stamped with the daily grids they were read from.

    ``day`` is the cursor date the ``stamp`` was read on: daily grids are
    midnight-stamped, so the completed-daily counts cannot move inside one
    calendar day, and a repeated ``day`` skips the per-symbol length scan.
    """

    stamp: tuple[int, ...] = ()
    day: str | None = None
    pair: float | None = None
    books: tuple[float | None, ...] = ()  # index-aligned with Params.books


@dataclass(frozen=True)
class SurfaceState:
    """One surface's memory: its entry bucket (None = flat) and its re-entry lock."""

    entry_bucket: int | None = None
    #: Re-entry lock: armed by an exit, released only by a revert.
    lock: bool = False


@dataclass(frozen=True)
class State:
    """The module's entire cross-bar memory."""

    signal: Signals = Signals()
    pair: SurfaceState = SurfaceState()
    books: tuple[SurfaceState, ...] = ()  # index-aligned with Params.books


def _load(ctx: StrategyContext, p: Params) -> State:
    """The run's state, with one book slot per configured book.

    A slot is addressed by INDEX, so a stale length would let one book wear
    another's episode — rebind on the first bar, refuse to proceed otherwise.
    """
    st = ctx.shared.get(_STATE_KEY)
    state = st if isinstance(st, State) else State()
    assert not state.books or len(state.books) == len(p.books), (
        f"restored state carries {len(state.books)} book slots for {len(p.books)} "
        "configured books — the index alignment invariant is broken"
    )
    if len(state.books) == len(p.books):
        return state
    return replace(state, books=(SurfaceState(),) * len(p.books))


def _save(ctx: StrategyContext, st: State) -> None:
    """Replace the whole container — a window reset is a single miss."""
    ctx.shared[_STATE_KEY] = st


# ---------------------------------------------------------------------------
# Signals: completed daily buckets only, ragged input yields no signal.
# ---------------------------------------------------------------------------


def _closes(ctx: StrategyContext, sym: str) -> np.ndarray:
    """A symbol's completed daily closes, the z functions' only input."""
    return ctx.ohlcv(sym, "1d").close.to_array()


def _z_tail(a: np.ndarray, b: np.ndarray) -> float | None:
    """z-score of the ratio ``a / b`` over the last window, or None.

    Each side is sliced BEFORE dividing (a shared offset raises ``operands could
    not be broadcast`` on ragged input) and the tails are paired from the END, so
    a late-inception leg lines up on the same calendar days instead of sliding
    onto its neighbour's. A leg shorter than the window has no tail to pair and
    refuses to signal. Population std (numpy default): the threshold is
    structural, so ddof shifts scale, never the edge's sign.
    """
    if len(a) < _Z_WINDOW or len(b) < _Z_WINDOW:
        return None
    ratio = a[-_Z_WINDOW:] / b[-_Z_WINDOW:]
    if not bool(np.isfinite(ratio).all()):
        return None
    std = float(ratio.std())
    if std <= 0.0:
        return None
    return float((ratio[-1] - float(ratio.mean())) / std)


def _divergence(ctx: StrategyContext, p: Params, benched: np.ndarray) -> float | None:
    """The pair's d = z(momentum/bench) - z(bench/breadth), or None.

    Fail-closed: the two z tails are only comparable when all three grids carry
    the same completed-bucket count, so a mismatch trades nothing. Only the pair
    pays this price — a book answers for its own legs. ``benched`` is the bench
    closes already read once for this bucket.
    """
    momo, breadth = (_closes(ctx, sym) for sym in (p.momo_sym, p.breadth_sym))
    if not len(momo) == len(benched) == len(breadth):
        return None
    z_momo = _z_tail(momo, benched)
    z_breadth = _z_tail(benched, breadth)
    if z_momo is None or z_breadth is None:
        return None
    return z_momo - z_breadth


def _book_signal(ctx: StrategyContext, book: Book, benched: np.ndarray) -> float | None:
    """One book's spread: ``zc`` = z(a/b); ``d`` = z(a/bench) - z(bench/b), or None.

    Same window and fail-closed posture as the pair, applied to the book's OWN
    legs: a short or non-finite read refuses this book's bar and nothing else's.
    ``benched`` is the bench closes already read once for this bucket.
    """
    a_closes, b_closes = (_closes(ctx, sym) for sym in (book.a, book.b))
    if book.mode == "zc":
        return _z_tail(a_closes, b_closes)
    z_a = _z_tail(a_closes, benched)
    z_b = _z_tail(benched, b_closes)
    if z_a is None or z_b is None:
        return None
    return z_a - z_b


def _watched(p: Params) -> tuple[str, ...]:
    """Every daily grid the signals read: the pair's three first, then each book's."""
    return (
        p.momo_sym,
        p.bench,
        p.breadth_sym,
        *(sym for b in p.books for sym in (b.a, b.b)),
    )


def _bucket(stamp: tuple[int, ...]) -> int:
    """The pair's completed-bucket clock: the shortest of its OWN three grids."""
    assert len(stamp) >= 3, f"stamp {stamp!r} is missing the pair grids"
    return min(stamp[0], stamp[1], stamp[2])


def _bar_day(ctx: StrategyContext) -> str:
    """The cursor's calendar date, the only input the daily grids move on.

    Daily grids are midnight-stamped, so the completed-daily counts are constant
    for every base bar inside one date; the date changing at midnight is the one
    point a stamp can move, so repeating a date skips the per-symbol scan.
    """
    return str(ctx.timestamp.date())


def _resolve(ctx: StrategyContext, p: Params, prev: Signals) -> Signals:
    """This bar's signals, rebuilt only when a watched daily grid moved.

    One stamp for the whole module: a z over the completed daily buckets cannot
    move intraday, so hourly bars reuse the cache while the cursor's date is
    unchanged. The bench closes are read once per rebuilt bucket and shared by
    the pair and every book. A book whose own read fails caches ``None`` = do
    not trade.
    """
    day = _bar_day(ctx)
    if prev.day == day:
        return prev
    stamp = tuple(len(ctx.ohlcv(sym, "1d").close) for sym in _watched(p))
    if stamp == prev.stamp:
        return replace(prev, day=day)
    benched = _closes(ctx, p.bench)
    return Signals(
        stamp=stamp,
        day=day,
        pair=_divergence(ctx, p, benched),
        books=tuple(_book_signal(ctx, book, benched) for book in p.books),
    )


# ---------------------------------------------------------------------------
# Exits: two pure rules, each returning a close reason or None to hold.
# ---------------------------------------------------------------------------


def _revert_exit(label: str, sig: float) -> str | None:
    """Close once the spread crosses back below the revert level."""
    if sig < _REVERT:
        return f"{label} revert sig={sig:.2f}"
    return None


def _stale_exit(label: str, elapsed: int, cap: int) -> str | None:
    """Close at the staleness cap of completed buckets since entry."""
    if elapsed >= cap:
        return f"{label} staleness cap ({elapsed} daily buckets since entry)"
    return None


# ---------------------------------------------------------------------------
# Orders and the one lifecycle shared by the pair and every book.
# ---------------------------------------------------------------------------


def _held(ctx: StrategyContext, book: Book) -> bool:
    """Either book leg shows an engine position — the book is the truth."""
    return ctx.position(book.a) is not None or ctx.position(book.b) is not None


def _pending(ctx: StrategyContext, legs: tuple[str, ...]) -> bool:
    """An order was emitted but its fill has not landed yet — the engine's own
    pending bucket, never a strategy flag: a leg fills at the next open of its OWN
    (possibly sparse) grid, so the gap can outlive the bar that emitted it.
    """
    return any(sym in ctx.state.pending_signals for sym in legs)


def _busy(ctx: StrategyContext, book: Book) -> bool:
    """The book occupies cash: either leg holds, or an order is still in flight."""
    return _held(ctx, book) or _pending(ctx, (book.a, book.b))


def _pair_legs(p: Params) -> tuple[str, str]:
    """The pair's two legs (long momentum, short breadth), in trade order."""
    return (p.momo_sym, p.breadth_sym)


def _pair_held(ctx: StrategyContext, legs: tuple[str, str]) -> bool:
    """Either pair leg shows an engine position."""
    return any(ctx.position(sym) is not None for sym in legs)


def _pair_busy(ctx: StrategyContext, legs: tuple[str, str]) -> bool:
    """The pair owns the cash: it holds, or its fill has not landed yet."""
    return _pair_held(ctx, legs) or _pending(ctx, legs)


def _books_busy(ctx: StrategyContext, p: Params) -> int:
    """How many books hold cash — i.e. occupy a slot."""
    return sum(1 for book in p.books if _busy(ctx, book))


def _shut(ctx: StrategyContext, legs: tuple[str, ...], reason: str) -> None:
    """Close both legs under one shared reason string."""
    for sym in legs:
        ctx.close(sym, CloseSpec(reason=reason))


def _open(ctx: StrategyContext, req: _OpenRequest) -> SurfaceState:
    """Open both legs at one share and stamp the episode's entry bucket."""
    assert len(req.legs) == 2, f"a surface trades exactly two legs, got {req.legs!r}"
    tag = f"{SURFACE_TAG_PREFIX}{req.legs[0]}/{req.legs[1]}"
    ctx.long(
        req.legs[0],
        OrderSpec(size=req.size, reason=req.reason, size_mode="equity", tag=tag),
    )
    ctx.short(
        req.legs[1],
        OrderSpec(size=req.size, reason=req.reason, size_mode="equity", tag=tag),
    )
    return SurfaceState(entry_bucket=req.bucket)


def _exit_decision(st: SurfaceState, req: _ManageRequest) -> tuple[str, bool] | None:
    """The exit a holding surface fires this bar: ``(reason, arms_lock)`` or None.

    Revert goes first and never arms the lock; the staleness cap runs only when
    the entry bucket is known (a seeded book's age is unknown) and arms it.
    """
    reason = _revert_exit(req.label, req.sig)
    if reason is not None:
        return (reason, False)
    if st.entry_bucket is None:
        return None
    reason = _stale_exit(req.label, req.bucket - st.entry_bucket, req.cap)
    if reason is None:
        return None
    return (reason, True)


def _manage(
    ctx: StrategyContext,
    st: SurfaceState,
    req: _ManageRequest,
) -> SurfaceState:
    """One HOLDING surface's bar: revert first, then the staleness cap.

    A surface that holds while its state says flat was already on the book when
    this run was seeded (the live path seeds the strategy with the lots the
    broker holds; cross-bar state is fresh every cycle/window). Its entry age is
    unknown, so only the revert rule applies — never age it out on this run's
    clock.
    """
    decision = _exit_decision(st, req)
    if decision is None:
        return st
    reason, arms_lock = decision
    _shut(ctx, req.legs, reason)
    if not arms_lock:
        return st
    # A cap exit arms the re-entry lock. The episode itself survives the close:
    # the fill lands next bar, and only a NEW entry rewrites the anchor.
    return replace(st, lock=True)


def _heal_half_open(
    ctx: StrategyContext,
    st: SurfaceState,
    heal: _HalfOpen,
) -> SurfaceState:
    """One half-open surface's bar: exit if one fired, else re-emit the missing leg.

    A half-open surface must never just HOLD: the missing leg would never be
    re-emitted. An exit that fires closes the held leg through ``_manage``
    (never heal a surface being closed); otherwise emit only the missing leg,
    unless its order is already in flight.
    """
    req = heal.req
    if _exit_decision(st, req) is not None:
        return _manage(ctx, st, req)
    missing = req.legs[1] if heal.held_leg == req.legs[0] else req.legs[0]
    if not _pending(ctx, (missing,)):
        emit_repair(ctx, RepairRequest(req.legs, heal.held_leg, req.label))
    return st


# ---------------------------------------------------------------------------
# The two steps, in the module's fixed priority order: pair, then books.
# ---------------------------------------------------------------------------


def _step_pair(ctx: StrategyContext, st: State, bucket: int) -> State:
    """Advance the canonical pair: manage the open episode, else gate a new one."""
    p: Params = ctx.params
    d = st.signal.pair
    if d is None:
        return st
    legs = _pair_legs(p)
    if _pair_held(ctx, legs):
        req = _ManageRequest(legs, _PAIR_LABEL, d, _MAX_HOLD, bucket)
        held = half_open_held(ctx, legs)
        if held is not None:
            return replace(st, pair=_heal_half_open(ctx, st.pair, _HalfOpen(req, held)))
        return replace(st, pair=_manage(ctx, st.pair, req))
    # Flat: a revert releases the lock; nothing else does.
    flat = replace(st.pair, lock=st.pair.lock and d >= _REVERT)
    # Cash non-overlap from the pair's side: no book may hold while it opens.
    busy = _pair_busy(ctx, legs) or _books_busy(ctx, p) > 0
    if not d > p.entry_d or flat.lock or busy:
        return replace(st, pair=flat)
    return replace(
        st,
        pair=_open(
            ctx, _OpenRequest(legs, _LEG_SIZE, f"{_PAIR_LABEL} d={d:.2f}", bucket)
        ),
    )


def _admit_order(p: Params, signals: Signals, flat: tuple[int, ...]) -> tuple[int, ...]:
    """The flat, qualified books by DECREASING conviction, ties in config order.

    Conviction is ``|sig| / book_entry`` — the exact ratio ``_conviction_size``
    already scales by, so ranking asks for no second estimator and no new knob.
    """
    entry = _book_entry(p)
    return tuple(
        sorted(flat, key=lambda i: (-abs(cast(float, signals.books[i])) / entry, i))
    )


def _resolve_book(
    ctx: StrategyContext,
    st: SurfaceState,
    bar: _BookRequest,
) -> tuple[SurfaceState, bool]:
    """One book's bar: manage a held surface, else gate a flat entry.

    Returns its next state and whether it is a qualified flat entry (admission
    ranks those). A half-open surface heals via ``_heal_half_open`` and is
    NEVER admitted as flat.
    """
    book, sig, p, bucket, blocked = (
        bar.book,
        bar.sig,
        bar.p,
        bar.bucket,
        bar.blocked,
    )
    legs = (book.a, book.b)
    label = f"book {legs[0]}/{legs[1]}"
    if _held(ctx, book):
        req = _ManageRequest(legs, label, sig, p.book_cap, bucket)
        held = half_open_held(ctx, legs)
        if held is not None:
            return (_heal_half_open(ctx, st, _HalfOpen(req, held)), False)
        return (_manage(ctx, st, req), False)
    if _pending(ctx, legs):  # still filling (or closing): not flat yet
        return (st, False)
    # Flat: a revert releases the lock; nothing else does.
    flat = replace(st, lock=st.lock and sig >= _REVERT)
    qualified = sig > _book_entry(p) and not flat.lock and not blocked
    return (flat, qualified)


def _step_books(ctx: StrategyContext, st: State, bucket: int) -> State:
    """Advance every configured book: manage what holds, then admit the strongest.

    Cash is bounded by STRUCTURE: the pair is checked first, then at most
    ``_slots`` books run. Admission ranks this bar's flat, qualified books by
    conviction and takes the top ``free = slots - busy``; a tie falls back to
    config order. An exit never frees its slot on the bar it fires — it still
    occupies the cash.
    """
    p: Params = ctx.params
    assert len(st.books) == len(p.books) == len(st.signal.books), (
        f"{len(st.books)} slots / {len(p.books)} books / {len(st.signal.books)} "
        "signals — index alignment is broken"
    )
    # The pair entered THIS bucket cannot be seen as a position or a pending
    # order yet, so its entry bucket is the third tell.
    blocked = _pair_busy(ctx, _pair_legs(p)) or st.pair.entry_bucket == bucket
    free = _slots(p) - _books_busy(ctx, p)
    states = list(st.books)
    qualified: list[int] = []
    for i, book in enumerate(p.books):
        sig = st.signal.books[i]
        if sig is None:  # this book's own grids say nothing on this bar
            continue
        states[i], ok = _resolve_book(
            ctx, states[i], _BookRequest(book, sig, p, bucket, blocked)
        )
        if ok:
            qualified.append(i)
    # Rank only once every surface's bar is resolved: a book closed THIS bar
    # still holds cash, so ``free`` was measured before any admission.
    for i in _admit_order(p, st.signal, tuple(qualified))[: max(free, 0)]:
        book = p.books[i]
        sig = cast(float, st.signal.books[i])
        label = f"book {book.a}/{book.b}"
        states[i] = _open(
            ctx,
            _OpenRequest(
                (book.a, book.b),
                _conviction_size(p, sig),
                f"{label} ({book.mode}) sig={sig:.2f} entry",
                bucket,
            ),
        )
    return replace(st, books=tuple(states))


@strategy(stateful=True)
def on_candle(ctx: StrategyContext) -> None:
    """One bar: load state -> resolve signals -> pair -> books -> save."""
    p: Params = ctx.params
    if ctx.phase == "warmup":
        return
    st = _load(ctx, p)
    st = replace(st, signal=_resolve(ctx, p, st.signal))
    bucket = _bucket(st.signal.stamp)
    st = _step_pair(ctx, st, bucket)
    st = _step_books(ctx, st, bucket)
    _save(ctx, st)
