"""Type definitions for the sync module.

All domain types are immutable — following FP principles:
data over control flow, make invalid states unrepresentable.

Types defined here:
  CandleDict     — TypedDict for OHLCV candle data (structural product type)
  UniverseConf   — frozen config loaded from universe .json
  SyncResult     — frozen result of a sync operation
  FetchPlan      — frozen per-symbol gap plan for dry-run
  PreviewResult  — frozen result of a dry-run preview
  ProgressFn     — Protocol for progress callbacks (I/O boundary)
  ISymbol        — dataclass mirroring SymbolSchema peewee model
  ICandle        — dataclass mirroring CandleSchema peewee model

The peewee models and the process-global ``db`` handle now live in :mod:`src.db`
(``symbol``/``candle`` have exactly one concrete target, so they no longer belong
to the ``src.data`` package's own initializer). Both are RE-EXPORTED here so that
existing ``from src.data.types import SymbolSchema, db`` keeps working unchanged.
"""

from dataclasses import dataclass
from datetime import date, datetime
from typing import Optional, Protocol, TypedDict

from src.db.connection import db
from src.db.models.candles import CandleSchema, SymbolSchema

__all__ = [
    "CandleDict",
    "CandleSchema",
    "FetchPlan",
    "ICandle",
    "ISymbol",
    "PreviewResult",
    "ProgressFn",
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
    )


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
    name: Optional[str] = None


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
    from_date: Optional[date] = None
    to_date: Optional[date] = None
    bar: str = "1h"
    exchange: Optional[str] = None


@dataclass(frozen=True)
class SymbolRequest:
    """A tickers-to-load request: the symbols plus the venue they live on."""

    tickers: tuple[str, ...]
    exchange: Optional[str] = None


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
    error: Optional[str] = None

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


@dataclass(frozen=True)
class PreviewResult:
    """Result of a dry-run preview — shows what would be fetched.

    Immutable — pure description, no side effects performed.
    """

    resolved: int  # How many tickers resolved
    total_gaps: int  # Total number of gap segments across all symbols
    plans: list[FetchPlan]  # Per-symbol gap plans


# ── Callbacks (I/O boundary) ─────────────────────────────────────


class ProgressFn(Protocol):
    """Callback for sync progress updates.

    Executed at the I/O boundary — the core logic remains pure.
    """

    def __call__(self, status: str, current: int, total: int) -> None: ...
