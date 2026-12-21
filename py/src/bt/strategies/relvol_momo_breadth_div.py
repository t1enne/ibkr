"""Relative-volatility momo/breadth divergence pair, plus its seven books.

Archetype: Arbitrage (relative-value spread mean reversion). The original
``momo_breadth_div`` z-scored close RATIOS; this sibling replaces every close
ratio with an ATR%-ratio -- a relative-volatility spread -- and keeps the
pair/books STRUCTURE: long ``a`` / short ``b`` legs, spread-revert exit on the
vol-ratio signal, staleness cap, re-entry lock, conviction sizing, structural
cash ceiling.

Signal: ``sig = z(atr_pct(a) / atr_pct(b))`` over ``z_window`` completed daily
buckets; a ``d`` book rebuilds the divergence ``z(a/bench) - z(bench/b)`` on
ATR% ratios, exactly as the original rebuilt it on closes. ATR% is plain ATR
over close: close only normalizes a range into a percent, it is a volatility
read, not a direction input.

VIX risk gate: a structural condition of pair/book ADMISSION/SIZING -- a
continuous score on the VIX percentile rank (de-risk as rank rises). VIX never
sets direction, only how much of an admitted pair/book is taken.

Per-name implied volatility does not exist in the local data (no options
chain, no IV column); ATR% is the documented BACKWARD-LOOKING proxy for IV
rank/ratio -- a range measure, not forward implied vol. ATR% ratios are
dimensionless and carry no price level.

Invariants:
- Signals read completed daily buckets only. A ragged or unusable grid yields no
  signal for that bar -- never a guessed one, and each book answers only for its
  own legs. One episode per surface: a cap exit arms the re-entry lock, and only
  a revert releases it.
- Cash is bounded STRUCTURALLY: the pair has first claim (holds or filling =>
  no book opens), then at most ``_CASH_CEILING / (2 * book_leg * size_cap)``
  books run at once. The VIX score only de-risks (<= 1.0), so it can never
  exceed that ceiling. A book's exit never frees its slot on the bar it fires.
- Book size is conviction-scaled on BOTH legs so the pair stays dollar-neutral;
  the pair itself keeps flat legs and first claim on cash.
- A book is ``(a, b, mode)`` and nothing else; books are data, not knobs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal, cast

import numpy as np

from src.bt.strategies.dsl import StrategyContext, strategy
from src.bt.strategies.types import CloseSpec, OrderSpec, StrategyParams

STRATEGY_TYPE = "relvol_momo_breadth_div"

# Structural constants of the researched structure -- deliberately NOT params.
_ATR_PERIOD = 14  # plain ATR window, completed daily buckets
_MAX_HOLD = 20  # pair staleness cap, completed daily buckets since entry
_REVERT = 0.0  # spread below which a surface is closed / the lock released
_LEG_SIZE = 0.45  # per pair leg; the two legs are the whole pair
_CASH_CEILING = 0.95  # gross the book may commit at once
_CONVICTION_FLOOR = 1.0  # a book never sizes below its flat book_leg

#: Continuous VIX-rank de-risking score: full size at the low-rank end,
#: ``_VIX_FLOOR`` at the high-rank end. Sizing only, never direction.
_VIX_WIN = 250
_VIX_DERISK = 0.6
_VIX_FLOOR = 0.4

# Pair-leg defaults are the UCITS universe (QDVA.DE momentum / EWSP.L
# breadth); the US config overrides them with SPMO/RSP (see Params). The
# legs are universe-dependent, so they are params, not structural constants.
_DEFAULT_MOMO_SYM = "QDVA.DE"
_DEFAULT_BREADTH_SYM = "EWSP.L"
_PAIR_LABEL = "relvol momo-breadth divergence"

_MODES: frozenset[str] = frozenset({"d", "zc"})

#: The module's ENTIRE cross-bar memory sits under this one ``ctx.shared`` key.
_STATE_KEY = "relvol_momo_breadth_div.state"


@dataclass(frozen=True)
class Book:
    """One pair book as plain config data: long ``a`` against short ``b``.

    ``mode`` is not a knob: a ``"d"`` book rebuilds the divergence against the
    bench, a ``"zc"`` book trades the plain ATR% ratio z.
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
class _BarStep:
    """This bar's bucket clock and VIX de-risking score."""

    bucket: int
    vix: float


@dataclass(frozen=True)
class Params(StrategyParams):
    """Pair and book knobs; the books themselves are data rows."""

    #: Vol-ratio divergence must exceed this to open the pair OR a book.
    entry_d: float = 1.0
    #: Rolling z window, in completed daily buckets.
    z_window: int = 60
    #: Momentum leg of the pair (long). Universe-dependent; see module docstring.
    momo_sym: str = _DEFAULT_MOMO_SYM
    #: Breadth leg of the pair (short). Universe-dependent; see module docstring.
    breadth_sym: str = _DEFAULT_BREADTH_SYM
    #: Ratio bench: both z-scores are built against it, and it is never traded.
    bench: str = "SPY"
    #: Fraction of capital per book leg; both legs get it.
    book_leg: float = 0.15
    #: Book staleness cap in completed daily buckets.
    book_cap: int = 20
    #: The books, in admission order. Empty keeps the whole book step dead.
    books: tuple[Book, ...] = ()
    #: Conviction multiplier ceiling: 1.0 = flat legs.
    size_cap: float = 1.0

    def __post_init__(self) -> None:
        for name, sym in (
            ("bench", self.bench),
            ("momo_sym", self.momo_sym),
            ("breadth_sym", self.breadth_sym),
        ):
            assert isinstance(sym, str) and sym != "" and sym == sym.upper(), (
                f"{name} must be a non-empty uppercase symbol, got {sym!r}"
            )
        assert self.momo_sym != self.breadth_sym, "pair legs must differ"
        assert self.bench not in (self.momo_sym, self.breadth_sym), (
            f"bench {self.bench!r} is a pair leg"
        )
        assert self.entry_d > 0.0, f"entry_d must be positive, got {self.entry_d!r}"
        assert self.z_window >= 2, f"z_window needs >= 2 buckets, got {self.z_window!r}"
        assert self.book_leg > 0.0, f"book_leg must be positive, got {self.book_leg!r}"
        assert self.book_cap >= 1, f"book_cap needs a bucket, got {self.book_cap!r}"
        assert self.size_cap >= 1.0, (
            f"size_cap must be >= 1 (never size below flat), got {self.size_cap!r}"
        )
        # Config JSON hands us raw rows; coerce to the frozen tuple, then validate.
        object.__setattr__(
            self,
            "books",
            _coerce_books(self.books, self),
        )
        # ``_slots`` IS the floor of that expression, so this cannot fail -- assert
        # it anyway: a bad edit here must die at construction, not mid-run.
        gross = 2 * self.book_leg * self.size_cap * _slots(self)
        assert gross <= _CASH_CEILING + 1e-12, (
            f"book slots commit {gross} over {_CASH_CEILING}"
        )


def _slots(p: Params) -> int:
    """Concurrent books the all-flat cash ceiling funds, capped by the book set."""
    return min(
        math.floor(_CASH_CEILING / (2.0 * p.book_leg * p.size_cap)), len(p.books)
    )


def _conviction_size(p: Params, sig: float) -> float:
    """A book's per-leg equity fraction, scaled by how far past entry it is.

    ``|sig|`` comes only from completed daily buckets at or before the cursor;
    ``|sig| / entry_d`` is the same ratio the entry test reads.
    """
    ratio = abs(sig) / p.entry_d
    return p.book_leg * min(max(ratio, _CONVICTION_FLOOR), p.size_cap)


def _vix_score(ctx: StrategyContext) -> float:
    """Continuous VIX-rank de-risking score in ``[_VIX_FLOOR, 1.0]``.

    Admission/sizing only -- never direction. A cursor with no prior print is
    neutral, never a guessed regime.
    """
    try:
        rank = ctx.macro.vix.rank(_VIX_WIN)
    except IndexError:
        return 1.0
    return float(np.clip(1.0 - _VIX_DERISK * rank, _VIX_FLOOR, 1.0))


# ---------------------------------------------------------------------------
# Cross-bar state: ONE frozen container under ONE ctx.shared key.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Signals:
    """This bar's signals, stamped with the daily grids they were read from."""

    stamp: tuple[int, ...] = ()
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
    another's episode -- rebind on the first bar, refuse to proceed otherwise.
    """
    st = ctx.shared.get(_STATE_KEY)
    state = st if isinstance(st, State) else State()
    assert not state.books or len(state.books) == len(p.books), (
        f"restored state carries {len(state.books)} book slots for {len(p.books)} "
        "configured books -- the index alignment invariant is broken"
    )
    if len(state.books) == len(p.books):
        return state
    return replace(state, books=(SurfaceState(),) * len(p.books))


def _save(ctx: StrategyContext, st: State) -> None:
    """Replace the whole container -- a window reset is a single miss."""
    ctx.shared[_STATE_KEY] = st


# ---------------------------------------------------------------------------
# Signals: completed daily buckets only, ragged input yields no signal.
# ---------------------------------------------------------------------------


def _atr_pct(ctx: StrategyContext, sym: str) -> np.ndarray:
    """Completed daily ATR% (plain ATR / close) -- the signal's only input.

    Close normalizes the range into a percent, so the ratio of two ATR%s is a
    pure relative-volatility ratio with no price level. Head NaNs from the ATR
    warm-up stay NaN; the z-tail fails closed on them.
    """
    close = ctx.ohlcv(sym, "1d").close.to_array()
    atr = ctx.ta.plain_atr(sym, _ATR_PERIOD, interval="1d").to_array()
    n = min(close.size, atr.size)
    if n == 0:
        return np.empty(0)
    px = close[:n]
    out = atr[:n] / px
    out[~np.isfinite(out) | (px <= 0.0)] = np.nan
    return out


def _z_tail(a: np.ndarray, b: np.ndarray, window: int) -> float | None:
    """z-score of the ratio ``a / b`` over the last window, or None.

    Each side is sliced BEFORE dividing (ragged input cannot broadcast) and the
    tails are paired from the END, so a late-inception leg lines up on the same
    calendar days. A leg shorter than the window refuses to signal. Population
    std (numpy default).
    """
    if len(a) < window or len(b) < window:
        return None
    ratio = a[-window:] / b[-window:]
    if not bool(np.isfinite(ratio).all()):
        return None
    std = float(ratio.std())
    if std <= 0.0:
        return None
    return float((ratio[-1] - float(ratio.mean())) / std)


def _divergence(ctx: StrategyContext, p: Params) -> float | None:
    """The pair's d = z(atr_momo/atr_bench) - z(atr_bench/atr_breadth), or None.

    Fail-closed: the two z tails are only comparable when all three grids carry
    the same completed-bucket count. Only the pair pays this price -- a book
    answers for its own legs.
    """
    momo, benched, breadth = (
        _atr_pct(ctx, sym) for sym in (p.momo_sym, p.bench, p.breadth_sym)
    )
    if not len(momo) == len(benched) == len(breadth):
        return None
    z_momo = _z_tail(momo, benched, p.z_window)
    z_breadth = _z_tail(benched, breadth, p.z_window)
    if z_momo is None or z_breadth is None:
        return None
    return z_momo - z_breadth


def _book_signal(ctx: StrategyContext, p: Params, book: Book) -> float | None:
    """One book's spread: ``zc`` = z(a/b); ``d`` = z(a/bench) - z(bench/b), or None.

    Same window and fail-closed posture as the pair, applied to the book's OWN
    legs: a short or non-finite read refuses this book's bar and nothing else's.
    """
    a_pct, b_pct = (_atr_pct(ctx, sym) for sym in (book.a, book.b))
    if book.mode == "zc":
        return _z_tail(a_pct, b_pct, p.z_window)
    benched = _atr_pct(ctx, p.bench)
    z_a = _z_tail(a_pct, benched, p.z_window)
    z_b = _z_tail(benched, b_pct, p.z_window)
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


def _resolve(ctx: StrategyContext, p: Params, prev: Signals) -> Signals:
    """This bar's signals, rebuilt only when a watched daily grid moved.

    One stamp for the whole module: a z over the last ``z_window`` completed
    buckets cannot move intraday, so hourly bars reuse the cache. A book whose
    own read fails caches ``None`` = do not trade.
    """
    stamp = tuple(len(ctx.ohlcv(sym, "1d").close) for sym in _watched(p))
    if stamp == prev.stamp:
        return prev
    return Signals(
        stamp=stamp,
        pair=_divergence(ctx, p),
        books=tuple(_book_signal(ctx, p, book) for book in p.books),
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
    """Either book leg shows an engine position -- the book is the truth."""
    return ctx.position(book.a) is not None or ctx.position(book.b) is not None


def _pending(ctx: StrategyContext, legs: tuple[str, ...]) -> bool:
    """An order was emitted but its fill has not landed yet."""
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
    """How many books hold cash -- i.e. occupy a slot."""
    return sum(1 for book in p.books if _busy(ctx, book))


def _shut(ctx: StrategyContext, legs: tuple[str, ...], reason: str) -> None:
    """Close both legs under one shared reason string."""
    for sym in legs:
        ctx.close(sym, CloseSpec(reason=reason))


def _open(ctx: StrategyContext, req: _OpenRequest) -> SurfaceState:
    """Open both legs at one share and stamp the episode's entry bucket."""
    assert len(req.legs) == 2, f"a surface trades exactly two legs, got {req.legs!r}"
    ctx.long(
        req.legs[0],
        OrderSpec(size=req.size, reason=req.reason, size_mode="equity"),
    )
    ctx.short(
        req.legs[1],
        OrderSpec(size=req.size, reason=req.reason, size_mode="equity"),
    )
    return SurfaceState(entry_bucket=req.bucket)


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
    reason = _revert_exit(req.label, req.sig)
    if reason is not None:
        _shut(ctx, req.legs, reason)
        return st
    if st.entry_bucket is None:
        return st
    reason = _stale_exit(req.label, req.bucket - st.entry_bucket, req.cap)
    if reason is None:
        return st
    _shut(ctx, req.legs, reason)
    # A cap exit arms the re-entry lock. The episode itself survives the close:
    # the fill lands next bar, and only a NEW entry rewrites the anchor.
    return replace(st, lock=True)


# ---------------------------------------------------------------------------
# The two steps, in the module's fixed priority order: pair, then books.
# ---------------------------------------------------------------------------


def _step_pair(ctx: StrategyContext, st: State, step: _BarStep) -> State:
    """Advance the canonical pair: manage the open episode, else gate a new one."""
    p: Params = ctx.params
    d = st.signal.pair
    if d is None:
        return st
    legs = _pair_legs(p)
    if _pair_held(ctx, legs):
        return replace(
            st,
            pair=_manage(
                ctx,
                st.pair,
                _ManageRequest(legs, _PAIR_LABEL, d, _MAX_HOLD, step.bucket),
            ),
        )
    # Flat: a revert releases the lock; nothing else does.
    flat = replace(st.pair, lock=st.pair.lock and d >= _REVERT)
    # Cash non-overlap from the pair's side: no book may hold while it opens.
    busy = _pair_busy(ctx, legs) or _books_busy(ctx, p) > 0
    if not d > p.entry_d or flat.lock or busy:
        return replace(st, pair=flat)
    return replace(
        st,
        pair=_open(
            ctx,
            _OpenRequest(
                legs,
                _LEG_SIZE * step.vix,
                f"{_PAIR_LABEL} d={d:.2f} vix={step.vix:.2f}",
                step.bucket,
            ),
        ),
    )


def _admit_order(p: Params, signals: Signals, flat: tuple[int, ...]) -> tuple[int, ...]:
    """The flat, qualified books by DECREASING conviction, ties in config order.

    Conviction is ``|sig| / entry_d`` -- the exact ratio ``_conviction_size``
    already scales by, so ranking asks for no second estimator and no new knob.
    """
    return tuple(
        sorted(
            flat,
            key=lambda i: (-abs(cast(float, signals.books[i])) / p.entry_d, i),
        )
    )


def _step_books(ctx: StrategyContext, st: State, step: _BarStep) -> State:
    """Advance every configured book: manage what holds, then admit the strongest.

    Cash is bounded by STRUCTURE: the pair is checked first, then at most
    ``_slots`` books run. Admission ranks this bar's flat, qualified books by
    conviction and takes the top ``free = slots - busy``; a tie falls back to
    config order. An exit never frees its slot on the bar it fires.
    """
    p: Params = ctx.params
    assert len(st.books) == len(p.books) == len(st.signal.books), (
        f"{len(st.books)} slots / {len(p.books)} books / {len(st.signal.books)} "
        "signals -- index alignment is broken"
    )
    # The pair entered THIS bucket cannot be seen as a position or a pending
    # order yet, so its entry bucket is the third tell.
    blocked = _pair_busy(ctx, _pair_legs(p)) or st.pair.entry_bucket == step.bucket
    free = _slots(p) - _books_busy(ctx, p)
    states = list(st.books)
    qualified: list[int] = []
    for i, book in enumerate(p.books):
        sig = st.signal.books[i]
        if sig is None:  # this book's own grids say nothing on this bar
            continue
        legs = (book.a, book.b)
        label = f"book {legs[0]}/{legs[1]}"
        if _held(ctx, book):
            states[i] = _manage(
                ctx,
                states[i],
                _ManageRequest(legs, label, sig, p.book_cap, step.bucket),
            )
            continue
        if _pending(ctx, legs):  # still filling (or closing): not flat yet
            continue
        # Flat: a revert releases the lock; nothing else does.
        flat = replace(states[i], lock=states[i].lock and sig >= _REVERT)
        states[i] = flat
        if not sig > p.entry_d or flat.lock or blocked:
            continue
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
                _conviction_size(p, sig) * step.vix,
                f"{label} ({book.mode}) sig={sig:.2f} vix={step.vix:.2f} entry",
                step.bucket,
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
    vix = _vix_score(ctx)
    step = _BarStep(bucket, vix)
    st = _step_pair(ctx, st, step)
    st = _step_books(ctx, st, step)
    _save(ctx, st)
