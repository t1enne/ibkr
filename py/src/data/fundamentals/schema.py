"""Fundamentals schema — typed dataclasses, the sparse row, and the DB write path.

Storage is deliberately **wide fiscal rows**: one row per
``(ticker, statement, period span, filed, form)`` filing, with one nullable column
per normalized field (partial XBRL coverage leaves holes, not fabricated values).
The series is assembled from these rows at load time (see
:mod:`src.data.fundamentals.query`), which expands each wide row back into the
sparse :class:`FundamentalRow` domain rows, so the fiscal axis and the
as-first-stated PIT rule stay in the domain model.

The per-statement dataclasses are the normalized lumibot field surface. Every
field defaults to ``None`` so a statement with only some tags present is still
a valid snapshot (partial XBRL coverage is the norm, not an error).
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, fields
from typing import Literal

import pandas as pd
from peewee import SqliteDatabase

from src.data.ticker import normalise
from src.db.models.fundamentals import (
    FIELD_COLUMNS_BY_STATEMENT,
    NATURAL_KEY_COLUMNS,
    NATURAL_KEY_DDL,
    NATURAL_KEY_INDEX,
    VALUE_COLUMNS,
    FundamentalSchema,
    ensure_natural_key_index,
)

# ---------------------------------------------------------------------------
# normalized types
# ---------------------------------------------------------------------------

#: Which statement a snapshot/row belongs to (reconstruction target).
Statement = Literal["income", "balance", "cashflow"]

#: SEC form type. 10-Q is a quarter span, 10-K/20-F/40-F an annual span — the
#: pair disambiguates a cumulative YTD span from a standalone quarter.
Form = Literal["10-K", "10-Q", "20-F", "40-F", "8-K"]


@dataclass(frozen=True)
class Income:
    """Normalized income-statement snapshot (lumibot field names)."""

    revenue: float | None = None
    cost_of_revenue: float | None = None
    gross_profit: float | None = None
    operating_income: float | None = None
    net_income: float | None = None
    eps_basic: float | None = None
    eps_diluted: float | None = None


@dataclass(frozen=True)
class BalanceSheet:
    """Normalized balance-sheet snapshot (lumibot field names)."""

    assets: float | None = None
    current_assets: float | None = None
    cash: float | None = None
    liabilities: float | None = None
    current_liabilities: float | None = None
    debt: float | None = None
    equity: float | None = None
    shares_outstanding: float | None = None


@dataclass(frozen=True)
class CashFlow:
    """Normalized cash-flow snapshot (lumibot field names)."""

    operating_cash_flow: float | None = None
    #: Raw SEC sign as reported (capex is reported negative by US-GAAP filers).
    capex: float | None = None
    investing_cash_flow: float | None = None
    #: Derived ``operating_cash_flow - |capex|``; None unless both are present.
    free_cash_flow: float | None = None
    dividends_paid: float | None = None
    buybacks: float | None = None


#: Tagged union over the three statement snapshots. Dispatch by ``isinstance``
#: (see :func:`statement_of`) rather than a parallel discriminant field.
StatementSnapshot = Income | BalanceSheet | CashFlow


#: Snapshot classes by statement literal. Typed as ``type[StatementSnapshot]``
#: rather than bare ``type`` so ``fields()`` and construction stay checkable.
_SNAPSHOT_BY_STATEMENT: dict[Statement, type[StatementSnapshot]] = {
    "income": Income,
    "balance": BalanceSheet,
    "cashflow": CashFlow,
}

# The DB leaf owns the column names; the dataclasses must agree with it exactly
# (name and order), or the wide table and the domain surface have drifted.
for _statement, _snapshot_cls in _SNAPSHOT_BY_STATEMENT.items():
    assert (
        tuple(f.name for f in fields(_snapshot_cls))
        == FIELD_COLUMNS_BY_STATEMENT[_statement]
    )


def statement_of(snapshot: StatementSnapshot) -> Statement:
    """Statement literal for a snapshot (tagging via its concrete type)."""
    for name, cls in _SNAPSHOT_BY_STATEMENT.items():
        if type(snapshot) is cls:
            return name
    raise TypeError(f"unknown snapshot type {type(snapshot).__name__}")


def field_names(statement: Statement) -> frozenset[str]:
    """The valid attribute names for ``statement`` (row-field validation set)."""
    return frozenset(f.name for f in fields(_SNAPSHOT_BY_STATEMENT[statement]))


# ---------------------------------------------------------------------------
# the canonical sparse row
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FundamentalRow:
    """One filed value: a single field of a single fiscal period as filed.

    ``filed`` is the PIT anchor (publication date). Several rows can share a
    ``(ticker, statement, field, period_start, period_end)`` key — they are
    successive filings of the same period, and the earliest wins on the series
    curve (as-first-stated); the newest wins on ``.latest()``.
    """

    ticker: str
    statement: Statement
    field: str
    value: float
    period_start: pd.Timestamp  # fiscal span OPEN (XBRL start)
    period_end: pd.Timestamp  # fiscal span CLOSE (XBRL end)
    filed: pd.Timestamp  # PIT anchor (publication date)
    form: Form

    def period_key(self) -> tuple[str, str, str, pd.Timestamp, pd.Timestamp]:
        """Identity of the fiscal period+field this row states."""
        return (
            self.ticker,
            self.statement,
            self.field,
            self.period_start,
            self.period_end,
        )


# ---------------------------------------------------------------------------
# peewee model + write path
# ---------------------------------------------------------------------------

#: The peewee model and its natural-key constants live in :mod:`src.db.models`
#: (a table the migration framework cannot import is a table it cannot create,
#: index or migrate), and are re-exported here so the fundamentals package keeps
#: one import surface. The storage value type and the normalized statement
#: dataclasses above stay in this module.

# PIT dates are stored as epoch milliseconds (int), matching the existing
# ``candle.timestamp`` convention so both tables share one time encoding.
_MS_PER_DAY = 86_400_000

#: Columns of one wide storage row, in bind order.
_WIDE_COLUMNS: tuple[str, ...] = (*NATURAL_KEY_COLUMNS, *VALUE_COLUMNS)

#: Upsert one wide row: fill only NULL columns of an existing row so a later
#: field of the same filing merges in without clobbering stored values (or
#: overwriting a non-NULL value with the new row's NULLs). The WHERE clause makes
#: SQLite count only rows that actually gained a field, not no-op conflicts.
_INSERT_SQL = (
    f"INSERT INTO fundamental ({', '.join(_WIDE_COLUMNS)}) "
    f"VALUES ({', '.join('?' for _ in _WIDE_COLUMNS)}) "
    f"ON CONFLICT ({', '.join(NATURAL_KEY_COLUMNS)}) DO UPDATE SET "
    + ", ".join(
        f"{column} = COALESCE(fundamental.{column}, excluded.{column})"
        for column in VALUE_COLUMNS
    )
    + " WHERE "
    + " OR ".join(
        f"(excluded.{column} IS NOT NULL AND fundamental.{column} IS NULL)"
        for column in VALUE_COLUMNS
    )
)


def _default_conn() -> SqliteDatabase:
    """The DB the model is currently bound to.

    Reading the model's own binding (rather than the module-level ``db``
    constant) keeps one source of truth: a caller that rebinds the model — tests
    pointing at a temp file — gets reads and writes against the same target.
    """
    return FundamentalSchema._meta.database


def bootstrap(db_conn=None) -> None:
    """Create the wide ``fundamental`` table and its natural-key UNIQUE index.

    Mirrors the candle convention: schema is created explicitly rather than by
    an import side effect, so a read-only run over an existing DB never pays a
    schema write. ``db_conn`` (a :class:`SqliteDatabase`) overrides the module
    default, which is what tests and any non-default DB use.

    A pre-existing legacy sparse table is reshaped through ``data_0006`` here
    rather than left for the index step to collapse (the wide natural key would
    merge distinct fields). The index work is delegated to
    :func:`~src.db.models.fundamentals.ensure_natural_key_index` — the same call
    ``data_0001_baseline`` makes — so a table created by the migration and one
    created here cannot drift apart.
    """
    conn = db_conn if db_conn is not None else _default_conn()
    with _using(conn):
        conn.create_tables([FundamentalSchema])
        _reshape_legacy_if_needed(conn)
        ensure_natural_key_index(conn)


def _reshape_legacy_if_needed(conn: SqliteDatabase) -> None:
    """Run ``data_0006`` on a legacy sparse table (no-op on the wide shape)."""
    columns = {
        str(row[1]) for row in conn.execute_sql("PRAGMA table_info(fundamental)")
    }
    if "field" not in columns or VALUE_COLUMNS[0] in columns:
        return
    from src.db.migrations.versions import data_0006_fundamentals_wide

    # The pivot drops the source table after building the wide copy; without a
    # transaction a crash in between would leave the wide rows orphaned.
    with conn.atomic():
        data_0006_fundamentals_wide.up(conn)


@contextmanager
def _using(conn: SqliteDatabase):
    """Bind the model to ``conn`` for the duration of the block.

    The model has one module-level database (production), so a caller pointing
    at another DB must temporarily rebind and always restore — including on
    failure, hence a context manager rather than a try/finally repeated at each
    call site.
    """
    original = FundamentalSchema._meta.database
    original_schema = FundamentalSchema._schema._database
    FundamentalSchema._meta.database = conn
    FundamentalSchema._schema._database = conn
    try:
        yield conn
    finally:
        FundamentalSchema._meta.database = original
        FundamentalSchema._schema._database = original_schema


def _to_ms(ts: pd.Timestamp) -> int:
    return int(pd.Timestamp(ts).value // 1_000_000)


def _fold_rows(rows: Sequence[FundamentalRow]) -> list[tuple[object, ...]]:
    """Fold sparse field rows into wide rows keyed by the filing natural key.

    Several field rows of one filing become one row; a repeated field within the
    same key keeps the first value (matching the old per-field natural key where
    the first write won). A field must belong to its row's statement.
    """
    folded: dict[tuple[str, str, int, int, int, str], dict[str, object]] = {}
    for row in rows:
        ticker = normalise(row.ticker)
        fields_for_statement = FIELD_COLUMNS_BY_STATEMENT.get(row.statement)
        if fields_for_statement is None:
            raise ValueError(f"unknown fundamental statement {row.statement!r}")
        if row.field not in fields_for_statement:
            raise ValueError(
                f"{row.statement}.{row.field} is not a normalized field "
                f"(expected one of {', '.join(fields_for_statement)})"
            )
        period_start = _to_ms(row.period_start)
        period_end = _to_ms(row.period_end)
        filed = _to_ms(row.filed)
        key = (ticker, row.statement, period_start, period_end, filed, row.form)
        wide = folded.get(key)
        if wide is None:
            wide = {column: None for column in VALUE_COLUMNS}
            wide.update(
                ticker=ticker,
                statement=row.statement,
                period_start=period_start,
                period_end=period_end,
                filed=filed,
                form=row.form,
            )
            folded[key] = wide
        if wide[row.field] is None:
            wide[row.field] = row.value
    return [tuple(wide[column] for column in _WIDE_COLUMNS) for wide in folded.values()]


def insert_fundamentals(
    rows: Sequence[FundamentalRow],
    batch_size: int = 500,
    db_conn: SqliteDatabase | None = None,
) -> int:
    """Fold sparse field rows into wide rows and upsert them, idempotently.

    **Idempotent**: a wide row whose natural key
    (:data:`NATURAL_KEY_COLUMNS` — ticker/statement/period span/``filed``/``form``)
    is already present is merged, never duplicated. An incoming NULL never clobbers
    a stored non-NULL value, and an already-stored field keeps its first value;
    a later call adding a field the filing did not yet store fills that column.
    Restatements are preserved rather than collapsed: two filings of one fiscal
    period differ in ``filed``, so they are two distinct wide rows and both
    survive (the restatement *is* the data).

    Returns the number of wide storage rows inserted or newly merged, so an
    unchanged re-run returns 0 and a caller can tell a real ingest from a no-op.

    ``batch_size`` bounds each executemany batch (SQLite's variable limit), like
    the candle chunked insert. ``db_conn`` targets a non-default DB (tests).
    """
    payload = _fold_rows(rows)
    if not payload:
        return 0
    conn = db_conn if db_conn is not None else _default_conn()
    written = 0
    with _using(conn):
        for i in range(0, len(payload), batch_size):
            batch = payload[i : i + batch_size]
            with conn.atomic():
                written += _insert_batch(conn, batch)
    return written


def _insert_batch(conn: SqliteDatabase, batch: list[tuple[object, ...]]) -> int:
    """Upsert one folded batch; return how many rows changed."""
    cursor = conn.cursor()
    try:
        cursor.executemany(_INSERT_SQL, batch)
        changed = cursor.rowcount
    finally:
        cursor.close()
    return int(changed) if changed and changed > 0 else 0


__all__ = [
    "NATURAL_KEY_COLUMNS",
    "NATURAL_KEY_DDL",
    "NATURAL_KEY_INDEX",
    "BalanceSheet",
    "CashFlow",
    "Form",
    "FundamentalRow",
    "FundamentalSchema",
    "Income",
    "Statement",
    "StatementSnapshot",
    "bootstrap",
    "field_names",
    "insert_fundamentals",
    "statement_of",
]
