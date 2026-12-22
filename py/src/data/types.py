"""Type definitions for the sync module.

All domain types are immutable — following FP principles:
data over control flow, make invalid states unrepresentable.

Types defined here:
  CandleDict     — TypedDict for OHLCV candle data (structural product type)
  UniverseConf   — frozen config loaded from universe .json
  SyncResult     — frozen result of a sync operation
  FetchPlan      — frozen per-symbol gap plan for dry-run
  CandleWindow   — frozen fetch/read window (from, to, bar, venue)
  CandleRequest  — frozen single-contract fetch request
  CandleSinks    — frozen chunk/row callbacks shared by candle fetches
  PreviewResult  — frozen result of a dry-run preview
  ISymbol        — dataclass mirroring SymbolSchema peewee model
  ICandle        — dataclass mirroring CandleSchema peewee model

The peewee models and the process-global ``db`` handle now live in :mod:`src.db`
(``symbol``/``candle`` have exactly one concrete target, so they no longer belong
to the ``src.data`` package's own initializer). Both are RE-EXPORTED here so that
existing ``from src.data.types import SymbolSchema, db`` keeps working unchanged.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from typing import TypedDict, cast

from src.db.connection import db
from src.db.models.candles import CandleSchema, SymbolSchema
from src.intervals import NATIVE_BAR

__all__ = [
    "CandleDict",
    "CandleRequest",
    "CandleSchema",
    "CandleSinks",
    "CandleWindow",
    "FetchPlan",
    "ICandle",
    "ISymbol",
    "PreviewResult",
    "SymbolFacts",
    "SymbolOutcome",
    "SymbolRequest",
    "SymbolSchema",
    "SyncResult",
    "UniverseConf",
    "db",
    "isymbol_from_row",
]


# ── Dataclass mirrors of ORM models ────────────────────────────


def isymbol_from_row(row: SymbolSchema, broker_id: str) -> ISymbol:
    """The in-memory symbol for *row*, labelled with its broker's instrument id.

    The single place a TEXT broker id becomes an ``int``: ``broker_symbol`` stores
    canonical decimal text and the IBKR history endpoint takes an integer. Every
    other caller keeps the text id as it found it.
    """
    return ISymbol(
        conid=int(broker_id),
        ticker=str(row.ticker),
        market=str(row.market),
        currency=str(row.currency),
        name=None if row.name is None else str(row.name),
        delisted_at=cast("int | None", row.delisted_at),
    )


@dataclass(frozen=True)
class SymbolFacts:
    """What the ``symbol`` row says about one series key."""

    key: str
    market: str | None
    delisted_at: int | None


@dataclass
class ISymbol:
    """The in-memory view of a ``symbol`` row plus its broker instrument id.

    ``ticker`` is the listing's SERIES KEY (see :mod:`src.data.venue` and
    :mod:`src.data.ticker`): the string a strategy names its price history by, and
    the one ``candle.ticker`` holds. ``market`` is the venue that key was derived
    for.

    ``conid`` is a BROKER id and NOT a ``symbol`` column: it is read from
    ``broker_symbol`` and cast to ``int`` at this edge. It is carried here because
    the IBKR history endpoint takes an integer contract id; nothing durable keys on
    it.
    """

    conid: int
    ticker: str
    market: str
    currency: str
    name: str | None = None
    delisted_at: int | None = None


@dataclass
class ICandle:
    """Dataclass matching CandleSchema Peewee model."""

    ticker: str
    timestamp: int
    open: float
    high: float
    low: float
    close: float
    volume: float


# ── Candle data ──────────────────────────────────────────────────


class CandleDict(TypedDict, total=True):
    """A single OHLCV candle from IBKR, ready for DB insertion.

    total=True means every key is required — invalid states
    (missing fields) are structurally impossible. There is no ``conid``: a candle
    row is keyed by the TAPE (``ticker``, ``timestamp``), and the contract id of a
    fetch travels beside the batch, never inside a row (see
    :func:`src.data.ibkr.candles._chunked_insert`).
    """

    ticker: str
    timestamp: int  # milliseconds since epoch
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass(frozen=True)
class CandleWindow:
    """A candle fetch/read window: bounds, bar size and (optionally) venue.

    ``None`` bounds mean an open-ended local read; a fetch resolves both before
    walking the range. ``market`` is the IBKR venue whose holiday calendar
    filters gap edges (``None`` falls back to the stored symbol venue).
    """

    from_datetime: datetime | None = None
    to_datetime: datetime | None = None
    bar: str = NATIVE_BAR
    market: str | None = None


@dataclass(frozen=True)
class CandleRequest:
    """One contract's candle fetch request.

    ``ticker`` is optional because the standalone ``candles`` entry can resolve
    it from the conid; batch callers already know the series key and pass it.
    """

    conid: int
    ticker: str | None
    window: CandleWindow
    force_fetch: bool = False


@dataclass(frozen=True)
class CandleSinks:
    """The two optional callbacks a candle fetch reports progress through."""

    on_chunk: Callable[[list[CandleDict]], None] | None = None
    on_rows: Callable[[int], None] | None = None


# ── Configuration ────────────────────────────────────────────────


@dataclass(frozen=True)
class UniverseConf:
    """Configuration loaded from universe .json.

    ``exchange`` is the IBKR venue code the tickers are listed on (``BVME`` for
    Borsa Italiana). It is what makes ticker resolution work outside the US: a
    bare ticker can be listed on several venues, and without this the lookup
    would only ever find the US one. ``None`` means the US path.

    Frozen — configuration is immutable after loading.
    """

    symbols: list[str]
    from_date: date | None = None
    to_date: date | None = None
    bar: str = NATIVE_BAR
    exchange: str | None = None


@dataclass(frozen=True)
class SymbolRequest:
    """A tickers-to-load request: the symbols plus the venue they live on."""

    tickers: tuple[str, ...]
    exchange: str | None = None


# ── Results ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class SyncResult:
    """Result of a sync_data operation.

    Immutable — a snapshot of what happened during the sync.
    """

    resolved: int  # How many tickers resolved successfully
    fetched: list[int]  # Conids whose fetch ran without raising
    gaps_found: int  # Gaps still missing across every symbol after the run
    symbols: tuple[SymbolOutcome, ...] = ()  # Per-symbol outcomes, input order
    unresolved: tuple[str, ...] = ()  # Tickers that never resolved to a conid

    @property
    def total_fetched(self) -> int:
        """Symbols whose fetch ran to completion (not ones that got new rows)."""
        return len(self.fetched)


@dataclass(frozen=True)
class SymbolOutcome:
    """Per-symbol result of a candle download.

    ``gaps`` is the count of merged ranges still missing AFTER the fetch (empty
    means the symbol is complete over the requested window); ``error`` is the
    failure reason, and is ``None`` for a symbol that never failed.
    """

    ticker: str
    conid: int
    gaps: tuple[tuple[datetime, datetime], ...] = ()
    error: str | None = None
    delisted_at: int | None = None

    @property
    def ok(self) -> bool:
        """True when the fetch did not raise."""
        return self.error is None


@dataclass(frozen=True)
class FetchPlan:
    """A plan for what gaps need to be fetched for a single symbol."""

    ticker: str
    conid: int
    gaps: list[tuple[datetime, datetime]]
    delisted_at: int | None = None


@dataclass(frozen=True)
class PreviewResult:
    """Result of a dry-run preview — shows what would be fetched.

    Immutable — pure description, no side effects performed.
    """

    resolved: int  # How many tickers resolved
    total_gaps: int  # Total number of gap segments across all symbols
    plans: list[FetchPlan]  # Per-symbol gap plans
