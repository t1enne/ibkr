"""``broker_symbol`` — the multi-broker instrument mapping (data DB).

One row per ``(broker, ticker)``: the broker's opaque instrument id for a
series-key ticker, stored as canonical decimal TEXT. ``broker`` is plain TEXT
with no DB CHECK by design (spec §D.4): the sole vocabulary authority is
``BrokerName`` in ``src/live/scope.py`` — this leaf layer must not import it,
so the model stores the string and the offline seed tool validates spelling.
``updated_at``/``source`` answer when a row changed and from what evidence;
only the seed tool and ``data_0004`` write them, never a live cycle.

Indexes are separate from ``create_tables`` (fundamentals precedent): the
``(broker, broker_id)`` UNIQUE and the reverse-lookup ``ticker`` index are
ensured by :func:`ensure_broker_symbol_indexes`, called by ``data_0004``.
"""

from __future__ import annotations

import re

from peewee import CharField, Check, CompositeKey, Model, SqliteDatabase

from src.db.connection import db

#: ASCII decimal only. ``str.isdigit()`` also passes Unicode digits
#: (``'١٢٣'``, ``'²'``), which must never canonicalize into an instrument id.
_ASCII_DIGITS = re.compile(r"[0-9]+")

BROKER_ID_UNIQUE_INDEX = "broker_symbol_broker_id_unique"
TICKER_INDEX = "broker_symbol_ticker_idx"

_MODEL_DDL = (
    "CREATE TABLE IF NOT EXISTS broker_symbol ("
    "broker TEXT NOT NULL, ticker TEXT NOT NULL, "
    "broker_id TEXT NOT NULL, updated_at TEXT NOT NULL, source TEXT NOT NULL, "
    "CHECK (ticker = UPPER(ticker)), PRIMARY KEY (broker, ticker))"
)


def canonical_broker_id(value: object) -> str | None:
    """Canonical decimal string for an instrument id, or ``None`` if invalid.

    ASCII ``[0-9]+`` only (never ``isdigit()``), leading zeros stripped
    (``"0123" -> "123"``, all-zero -> ``"0"``); empty, signed, spaced, or
    scientific forms are rejected. Ints are accepted (never ``bool``).
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return str(value) if value >= 0 else None
    if not isinstance(value, str) or _ASCII_DIGITS.fullmatch(value) is None:
        return None
    return value.lstrip("0") or "0"


class BrokerSymbolSchema(Model):
    """One broker's instrument id for one series-key ticker."""

    broker = CharField()
    ticker = CharField(constraints=[Check("ticker = UPPER(ticker)")])
    broker_id = CharField()
    updated_at = CharField()
    source = CharField()

    class Meta:
        database = db
        table_name = "broker_symbol"
        primary_key = CompositeKey("broker", "ticker")


#: The model this module owns, for ``create_tables(DATA_MODELS)`` and migrations.
BROKER_SYMBOL_MODELS: tuple[type[Model], ...] = (BrokerSymbolSchema,)


def create_broker_symbol_table(db_conn: SqliteDatabase) -> None:
    """Create ``broker_symbol`` if absent — the ``data_0004`` half of the split.

    On a fresh file the baseline's ``create_tables(DATA_MODELS)`` already made
    the table, so ``IF NOT EXISTS`` is a no-op there; on an existing file this
    is the only creation path. Same columns/PK/CHECK as the peewee model.
    """
    db_conn.execute_sql(_MODEL_DDL)


def ensure_broker_symbol_indexes(db_conn: SqliteDatabase) -> None:
    """Ensure the UNIQUE ``(broker, broker_id)`` and ``ticker`` indexes.

    ``IF NOT EXISTS`` per index, so the call is idempotent on fresh and
    existing files alike. A conflicting pre-existing row makes the UNIQUE
    creation fail loudly — never silently kept (spec §D.5).
    """
    db_conn.execute_sql(
        f"CREATE UNIQUE INDEX IF NOT EXISTS {BROKER_ID_UNIQUE_INDEX} "
        "ON broker_symbol (broker, broker_id)"
    )
    db_conn.execute_sql(
        f"CREATE INDEX IF NOT EXISTS {TICKER_INDEX} ON broker_symbol (ticker)"
    )


__all__ = [
    "BROKER_ID_UNIQUE_INDEX",
    "BROKER_SYMBOL_MODELS",
    "TICKER_INDEX",
    "BrokerSymbolSchema",
    "canonical_broker_id",
    "create_broker_symbol_table",
    "ensure_broker_symbol_indexes",
]
