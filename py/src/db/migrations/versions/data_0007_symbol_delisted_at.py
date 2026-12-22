"""``data_0007`` — ``symbol.delisted_at``: the tape's end stamp (ms epoch UTC).

Operator-only knowledge: nothing in a download or live cycle writes it (the
``broker_symbol.source`` precedent — a fact no fetch can observe). ``NULL``
means still listed. The column is only ever read by the fetch planner
(``src.data.ibkr.candles``); no candle row is deleted, clamped or hidden.

``up`` adds the column in place (not a table rebuild): it appears in no index,
key or CHECK, and ``ADD COLUMN`` avoids copying the whole ``symbol`` table on
a large file. Idempotent: no-op when absent (fresh baseline creates ``symbol``)
or already shaped (replay).

``down`` is None: the stamps are external operator knowledge, not derivable
from any other row, so dropping them is a loss, not an inverse.
"""

from __future__ import annotations

import peewee

from src.db.introspect import table_columns, table_exists

NAME = "data_0007_symbol_delisted_at"


def up(db: peewee.SqliteDatabase) -> None:
    """Add the nullable ``delisted_at`` stamp (ms epoch UTC) to ``symbol``."""
    if not table_exists(db, "symbol"):
        return
    if "delisted_at" in table_columns(db, "symbol"):
        return
    db.execute_sql("ALTER TABLE symbol ADD COLUMN delisted_at INTEGER")
