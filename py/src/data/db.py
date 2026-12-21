"""Candle reads — the one query this module still owns.

Connection handling and path resolution moved to :mod:`src.db` (``path`` +
``connection``). ``get_connection`` and ``_DEFAULT_DB_PATH`` are RE-EXPORTED here
so existing callers keep working; the path they resolve is now file-relative
instead of ``os.getcwd()``-dependent.
"""

from __future__ import annotations

from typing import cast

import pandas as pd

from src.data.resample import ResampleOptions, resample_ohlcv
from src.data.ticker import normalise
from src.data.types import CandleWindow
from src.db.connection import get_connection
from src.db.path import DEFAULT_DB_PATH

_DEFAULT_QUERY_WINDOW = CandleWindow()

#: Kept for back-compat with callers that read the private name from here.
_DB_PATH_ENV = "IBKR_DB_PATH"
_DEFAULT_DB_PATH = DEFAULT_DB_PATH

__all__ = ["get_connection", "query_candles"]


def query_candles(
    symbol: str,
    window: CandleWindow = _DEFAULT_QUERY_WINDOW,
    db_path: str | None = None,
) -> pd.DataFrame:
    """Load OHLCV candles for a symbol from the local database.

    Returns DataFrame with columns: symbol, open, high, low, close, volume,
    indexed by timestamp (DatetimeIndex).

    When ``window.bar`` is resampled, the window end is the forming clock: a
    bucket still open at that instant is dropped so it is not passed off as a
    completed bar. When ``window.to_datetime`` is ``None`` the query is
    open-ended and no clock is known, so every returned bucket is kept (the
    historical no-clock behavior).
    """
    con = get_connection(db_path)
    cur = con.cursor()
    start_ts = window.from_datetime
    end_ts = window.to_datetime
    bar = window.bar

    # The stored spelling comes from the grammar, never from SQL ``UPPER``: that
    # would fold a broker qualifier too (``BTC@ibkr`` -> ``BTC@IBKR``) and miss
    # the row. The value is a parameter, so no quoting is involved.
    key = normalise(symbol)
    _sd = int(start_ts.timestamp() * 1000) if start_ts else None
    _ed = int(end_ts.timestamp() * 1000) if end_ts else None

    from_clause = f"AND timestamp >= {_sd}" if _sd else ""
    to_clause = f"AND timestamp <= {_ed}" if _ed else ""

    # Query candle.ticker directly (unique index on (ticker, timestamp)) rather
    # than a join through the symbol table.
    q = f"""
        SELECT ticker AS symbol,
               timestamp,
               open, high, low, close, volume
        FROM candle
        WHERE ticker = ?
        {from_clause} {to_clause}
        ORDER BY timestamp ASC
    """
    rows = cur.execute(q, (key,)).fetchall()
    con.close()

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(
        rows,
        columns=["symbol", "timestamp", "open", "high", "low", "close", "volume"],
    )
    df["Date"] = pd.to_datetime(df["timestamp"], unit="ms")
    df = df.set_index("Date").drop(columns=["timestamp"])

    if bar != "1h":
        current_ts = (
            cast(pd.Timestamp, pd.Timestamp(end_ts)) if end_ts is not None else None
        )
        return resample_ohlcv(
            df, bar, ResampleOptions(completed_only=True, current_ts=current_ts)
        )

    return df
