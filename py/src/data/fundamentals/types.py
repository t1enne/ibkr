"""Request/value types for the SEC fundamentals ingest and PIT queries.

These are the frozen contracts shared by the fundamentals modules and their
callers: the filing window, one download request, the SEC fetch knobs, and the
snapshot reconstruction/row specifications.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import httpx
import pandas as pd

from src.data.fundamentals.schema import Form, Statement

__all__ = [
    "FilingIdentity",
    "FilingWindow",
    "FundamentalsDownloadRequest",
    "SecFetchConfig",
    "SnapshotQuery",
]


@dataclass(frozen=True)
class FilingWindow:
    """Inclusive ``filed`` date bounds for a fundamentals run (``None`` = open)."""

    from_date: date | None = None
    to_date: date | None = None


@dataclass(frozen=True)
class SecFetchConfig:
    """SEC HTTP/cache settings shared by the lookup and download entry points."""

    client: httpx.Client | None = None
    cache: str | Path | None = None
    refresh: bool = False
    batch_delay_s: float = 0.2


@dataclass(frozen=True)
class FundamentalsDownloadRequest:
    """One fundamentals ingest request: symbols, filing window, fetch knobs."""

    symbols: tuple[str, ...]
    window: FilingWindow = FilingWindow()
    fetch: SecFetchConfig = SecFetchConfig()


@dataclass(frozen=True)
class SnapshotQuery:
    """Which statement snapshot to reconstruct for one symbol and period."""

    ticker: str
    period: pd.Timestamp
    statement: Statement | None = None
    as_first: bool = True


@dataclass(frozen=True)
class FilingIdentity:
    """The natural key of one filing (ticker, span, filed, form)."""

    ticker: str
    period_start: pd.Timestamp | str
    period_end: pd.Timestamp | str
    filed: pd.Timestamp | str
    form: Form
