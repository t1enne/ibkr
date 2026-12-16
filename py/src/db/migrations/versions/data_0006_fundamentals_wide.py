"""``data_0006`` — reshape sparse fundamentals into one wide row per filing.

The sparse table holds one row per ``(ticker, statement, field, period span,
filed)``. This migration pivots it to one row per ``(ticker, statement, period
span, filed, form)`` filing with one nullable column per normalized field: the
copy is a single SQL ``INSERT ... SELECT`` with ``MAX(CASE WHEN field = ...)`` per
column (never a Python row loop — the real file holds hundreds of thousands of
rows). ``form`` is selected straight through and grouped on: one span+filed in
the real file can carry two forms, and both filings must survive.

``up`` is a no-op when the table is already wide (the fresh-file path, where
``data_0001``'s baseline builds the current model). It refuses before any write
when a sparse row names a field the wide shape does not own, so the pivot cannot
silently drop an unknown tag.

``down`` is a real lossless inverse: each non-NULL wide column is emitted as one
sparse field row with the same period/filed/form. A wide row with no non-NULL
field cannot be represented sparsely and is refused instead of dropped.
"""

from __future__ import annotations

import peewee

from src.db.introspect import table_columns, table_exists
from src.db.migrations.types import MigrationRefused
from src.db.models.fundamentals import (
    FIELD_COLUMNS_BY_STATEMENT,
    NATURAL_KEY_COLUMNS,
    NATURAL_KEY_DDL,
    NATURAL_KEY_INDEX,
    VALUE_COLUMNS,
)

NAME = "data_0006_fundamentals_wide"

_WIDE_COLUMNS = (*NATURAL_KEY_COLUMNS, *VALUE_COLUMNS)
_SPARSE_KEY_COLUMNS = (
    "ticker",
    "statement",
    "field",
    "period_start",
    "period_end",
    "filed",
    "form",
)
_SPARSE_INDEX_DDL = (
    f"CREATE UNIQUE INDEX IF NOT EXISTS {NATURAL_KEY_INDEX} "
    f"ON fundamental ({', '.join(_SPARSE_KEY_COLUMNS)})"
)


def _wide_ddl(table: str) -> str:
    value_columns = ", ".join(f"{column} REAL" for column in VALUE_COLUMNS)
    return (
        f"CREATE TABLE {table} ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "ticker TEXT NOT NULL, statement TEXT NOT NULL, "
        "period_start INTEGER NOT NULL, period_end INTEGER NOT NULL, "
        "filed INTEGER NOT NULL, form TEXT NOT NULL, "
        f"{value_columns})"
    )


def _sparse_ddl(table: str) -> str:
    return (
        f"CREATE TABLE {table} ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "ticker TEXT NOT NULL, statement TEXT NOT NULL, field TEXT NOT NULL, "
        "value REAL NOT NULL, period_start INTEGER NOT NULL, "
        "period_end INTEGER NOT NULL, filed INTEGER NOT NULL, "
        "form TEXT NOT NULL)"
    )


_PIVOT_SQL = (
    f"INSERT INTO fundamental__wide ({', '.join(_WIDE_COLUMNS)}) "
    f"SELECT {', '.join(NATURAL_KEY_COLUMNS)}, "
    + ", ".join(
        f"MAX(CASE WHEN field = '{column}' THEN value END)" for column in VALUE_COLUMNS
    )
    + f" FROM fundamental GROUP BY {', '.join(NATURAL_KEY_COLUMNS)}"
)

_UNPIVOT_SQL = (
    "INSERT INTO fundamental__sparse "
    "(ticker, statement, field, value, period_start, period_end, filed, form) "
    + " UNION ALL ".join(
        "SELECT ticker, statement, "
        f"'{column}', {column}, period_start, period_end, filed, form "
        f"FROM fundamental WHERE {column} IS NOT NULL"
        for column in VALUE_COLUMNS
    )
)


def up(db: peewee.SqliteDatabase) -> None:
    """Pivot the sparse table to one wide row per filing (no-op if already wide)."""
    if not table_exists(db, "fundamental"):
        return
    columns = table_columns(db, "fundamental")
    if "field" not in columns:
        return
    _require_known_fields(db)
    db.execute_sql(_wide_ddl("fundamental__wide"))
    db.execute_sql(_PIVOT_SQL)
    db.execute_sql("DROP TABLE fundamental")
    db.execute_sql("ALTER TABLE fundamental__wide RENAME TO fundamental")
    db.execute_sql(NATURAL_KEY_DDL)


def down(db: peewee.SqliteDatabase) -> None:
    """Unpivot each non-NULL wide column back to its own sparse row (lossless)."""
    if not table_exists(db, "fundamental"):
        return
    columns = table_columns(db, "fundamental")
    if "field" in columns:
        return
    if VALUE_COLUMNS[0] not in columns:
        raise MigrationRefused(
            "data_0006 cannot unpivot an unrecognised fundamental table shape; "
            "nothing has been written."
        )
    _require_representable_sparse(db)
    db.execute_sql(_sparse_ddl("fundamental__sparse"))
    db.execute_sql(_UNPIVOT_SQL)
    db.execute_sql("DROP TABLE fundamental")
    db.execute_sql("ALTER TABLE fundamental__sparse RENAME TO fundamental")
    db.execute_sql(_SPARSE_INDEX_DDL)


def _require_known_fields(db: peewee.SqliteDatabase) -> None:
    """Refuse before the pivot if a sparse row names a field with no wide column."""
    rows = db.execute_sql(
        "SELECT DISTINCT statement, field FROM fundamental"
    ).fetchall()
    unknown = sorted(
        (str(statement), str(field))
        for statement, field in rows
        if field is None
        or str(field) not in FIELD_COLUMNS_BY_STATEMENT.get(str(statement), ())
    )
    if not unknown:
        return
    named = ", ".join(f"{statement}.{field}" for statement, field in unknown[:20])
    more = len(unknown) - 20
    raise MigrationRefused(
        "data_0006 cannot pivot fundamental: "
        f"{len(unknown)} (statement, field) pair(s) are not normalized fields: "
        f"{named}"
        + (f" (+{more} more)" if more > 0 else "")
        + ". Fix those rows and re-run; nothing has been written."
    )


def _require_representable_sparse(db: peewee.SqliteDatabase) -> None:
    """Refuse to drop a wide row that has no non-NULL value column."""
    all_null = " AND ".join(f"{column} IS NULL" for column in VALUE_COLUMNS)
    row = db.execute_sql(
        f"SELECT COUNT(*) FROM fundamental WHERE {all_null}"
    ).fetchone()
    count = int(row[0]) if row is not None else 0
    if count:
        raise MigrationRefused(
            f"data_0006 cannot unpivot: {count} wide row(s) carry no non-NULL "
            "field, which the sparse shape cannot represent. Delete them and "
            "re-run; nothing has been written."
        )


__all__ = ["NAME", "down", "up"]
