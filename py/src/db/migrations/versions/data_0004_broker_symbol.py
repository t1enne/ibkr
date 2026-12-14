"""``data_0004`` — ``broker_symbol``: the multi-broker mapping table.

Runs on fresh AND existing files (spec §D.3/D.5): on a fresh file the
baseline's ``create_tables(DATA_MODELS)`` already made the table and the
``IF NOT EXISTS`` create here is a no-op; on an existing file this creates
it. Indexes are ensured idempotently either way, then IBKR rows are
backfilled from ``symbol`` with a plain INSERT — the migration registry
guards re-runs, so no ``INSERT OR IGNORE`` is needed or permitted (a
conflict must fail loudly). No eToro rows are seeded here; the offline
seed tool owns those (spec §D.7). ``down`` is None (irreversible): rows are
reconstructible by re-running the seed tool / re-deriving from ``symbol``.
"""

from __future__ import annotations

from datetime import UTC, datetime

import peewee

from src.db.models.broker_symbol import (
    LEGACY_BROKER_SYMBOL_DDL,
    create_broker_symbol_table,
    ensure_broker_symbol_indexes,
)

NAME = "data_0004_broker_symbol"

_BACKFILL = (
    "INSERT INTO broker_symbol (broker, ticker, broker_id, updated_at, source) "
    "SELECT 'ibkr', UPPER(ticker), CAST(conid AS TEXT), ?, 'seed' FROM symbol"
)


def up(db: peewee.SqliteDatabase) -> None:
    """Create the table if absent, ensure indexes, backfill IBKR rows.

    The create uses the FROZEN pre-qualifier DDL (:data:`LEGACY_BROKER_SYMBOL_DDL`),
    which is the text this migration actually wrote on the operator's file: a file
    arriving here without the table must get that shape, not today's, or
    ``data_0005`` (which recognises the old shape by its CHECK text) would skip the
    rebuild and leave the two files with different ``sqlite_master`` text.
    """
    stamp = datetime.now(UTC).isoformat()
    create_broker_symbol_table(db, ddl=LEGACY_BROKER_SYMBOL_DDL)
    ensure_broker_symbol_indexes(db)
    db.execute_sql(_BACKFILL, (stamp,))
