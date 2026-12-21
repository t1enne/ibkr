"""Data module — IBKR market data download, query, and resampling.

Public API surface:
  data_group          — CLI group (`data dl/query/preview`)
  download            — fetch historical candles from IBKR into the DB
  preview             — dry-run gap analysis (what would be downloaded)
  load_universe_config— load/validate a universe .json file
  query_candles       — read candles back from the local DB
  get_connection      — raw sqlite connection
  resample_*          — OHLCV resampling utilities
  * types             — domain types (ISymbol, SyncResult, ...)

Legacy alias: ``sync_data`` is kept for backward compatibility with
existing callers, delegating to ``download``.
"""

from src.data.cli import data_group
from src.data.db import get_connection, query_candles
from src.data.dl import DownloadRequest, download
from src.data.preview import preview
from src.data.resample import (
    ResampleOptions,
    resample_multiindex,
    resample_ohlcv,
)
from src.data.symbols import load_universe_config, resolve_symbols
from src.data.types import (
    CandleDict,
    CandleRequest,
    CandleSchema,
    CandleSinks,
    CandleWindow,
    FetchPlan,
    ISymbol,
    PreviewResult,
    SymbolSchema,
    SyncResult,
    UniverseConf,
)

# Backward-compatible alias — the download path now lives in the `dl` module.
sync_data = download


__all__ = [
    "CandleDict",
    "CandleRequest",
    "CandleSchema",
    "CandleSinks",
    "CandleWindow",
    "DownloadRequest",
    "FetchPlan",
    "ISymbol",
    "PreviewResult",
    "ResampleOptions",
    "SymbolSchema",
    "SyncResult",
    "UniverseConf",
    "data_group",
    "download",
    "get_connection",
    "load_universe_config",
    "preview",
    "query_candles",
    "resample_multiindex",
    "resample_ohlcv",
    "resolve_symbols",
    "sync_data",
]
