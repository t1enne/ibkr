"""Idempotency and natural-key tests for the wide fundamentals store.

The store must be safe to re-ingest: SEC filings are re-fetched routinely (a
new 10-K, a `dl` re-run, a cache miss), and every fact already present must be
ignored or merged rather than duplicated. A restatement must still survive — the
natural key includes ``filed`` precisely so two filings of the same fiscal
period are two distinct rows.

The natural key is
``(ticker, statement, period_start, period_end, filed, form)`` enforced by a
UNIQUE index, mirroring ``candle_ticker_timestamp_idx`` on the candle table
(which is what makes the candle insert idempotent). Several sparse field rows of
one filing fold into that single wide row; two forms on one span+filed stay two
rows because form is filing identity.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from peewee import SqliteDatabase

from src.data.fundamentals.query import load_stated
from src.data.fundamentals.schema import (
    NATURAL_KEY_COLUMNS,
    NATURAL_KEY_INDEX,
    FundamentalRow,
    FundamentalSchema,
    _using,
    bootstrap,
    insert_fundamentals,
)
from src.db.models.fundamentals import VALUE_COLUMNS
from src.utils import parse_timestamp


def ts(value: str) -> pd.Timestamp:
    """``pd.Timestamp`` narrowed past its ``NaTType`` union (repo convention)."""
    return parse_timestamp(value)


@pytest.fixture()
def conn(tmp_path: Path) -> SqliteDatabase:
    """A migrated, isolated fundamentals DB (never the production file)."""
    database = SqliteDatabase(str(tmp_path / "fund.db"))
    bootstrap(database)
    return database


def _row(value: float, filed: str, period_end: str = "2023-03-31") -> FundamentalRow:
    """Baseline income/net_income row; vary form or span with ``replace``."""
    return FundamentalRow(
        ticker="DEMO",
        statement="income",
        field="net_income",
        value=value,
        period_start=ts("2023-01-01"),
        period_end=ts(period_end),
        filed=ts(filed),
        form="10-Q",
    )


def _count(conn: SqliteDatabase) -> int:
    with _using(conn):
        return FundamentalSchema.select().count()


def _indexes(conn: SqliteDatabase) -> list[tuple[str, str]]:
    """``(name, sql)`` for every index on the fundamentals table."""
    rows = conn.execute_sql(
        "SELECT name, sql FROM sqlite_master "
        "WHERE type = 'index' AND tbl_name = 'fundamental'"
    ).fetchall()
    return [(str(name), str(sql)) for name, sql in rows]


def test_inserting_the_same_rows_twice_is_idempotent(conn: SqliteDatabase) -> None:
    """A re-ingest of unchanged data must write nothing and add no rows."""
    rows = [_row(10.0, "2023-05-01"), _row(20.0, "2023-08-01", period_end="2023-06-30")]

    assert insert_fundamentals(rows, db_conn=conn) == 2
    assert _count(conn) == 2

    assert insert_fundamentals(rows, db_conn=conn) == 0
    assert _count(conn) == 2

    # And a third pass is still a no-op (the guard is the index, not a one-shot).
    assert insert_fundamentals(rows, db_conn=conn) == 0
    assert _count(conn) == 2


def test_restatement_is_preserved_across_a_double_insert(conn: SqliteDatabase) -> None:
    """Two filings of one period differ by ``filed`` — both are real facts."""
    original = _row(10.0, "2023-11-06")
    restated = replace(_row(99.0, "2024-02-01"), form="10-K")

    assert insert_fundamentals([original, restated], db_conn=conn) == 2
    assert insert_fundamentals([original, restated], db_conn=conn) == 0

    assert _count(conn) == 2
    values = sorted(_values(conn))
    assert values == [10.0, 99.0]


def _values(conn: SqliteDatabase) -> list[float]:
    with _using(conn):
        return [
            float(record.net_income)
            for record in FundamentalSchema.select()
            if record.net_income is not None
        ]


def _create_legacy_sparse_table(database: SqliteDatabase) -> None:
    """The pre-0006 sparse shape: one row per (statement, field)."""
    database.execute_sql(
        "CREATE TABLE fundamental ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, ticker TEXT NOT NULL, "
        "statement TEXT NOT NULL, field TEXT NOT NULL, value REAL NOT NULL, "
        "period_start INTEGER NOT NULL, period_end INTEGER NOT NULL, "
        "filed INTEGER NOT NULL, form TEXT NOT NULL)"
    )


def _create_wide_table_without_index(database: SqliteDatabase) -> None:
    """A pre-existing wide table that predates the UNIQUE index."""
    value_columns = ", ".join(f"{column} REAL" for column in VALUE_COLUMNS)
    database.execute_sql(
        "CREATE TABLE fundamental ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, ticker TEXT NOT NULL, "
        "statement TEXT NOT NULL, period_start INTEGER NOT NULL, "
        "period_end INTEGER NOT NULL, filed INTEGER NOT NULL, "
        f"form TEXT NOT NULL, {value_columns})"
    )


def test_a_new_filing_of_a_known_period_is_still_inserted(conn: SqliteDatabase) -> None:
    """The natural key must not swallow genuinely new facts (a later restatement)."""
    assert insert_fundamentals([_row(10.0, "2023-11-06")], db_conn=conn) == 1
    assert (
        insert_fundamentals(
            [replace(_row(10.0, "2024-02-01"), form="10-K")], db_conn=conn
        )
        == 1
    )
    assert _count(conn) == 2


def test_duplicate_rows_within_one_batch_collapse(conn: SqliteDatabase) -> None:
    """A payload repeating a fact (multiple units/contexts) must not duplicate."""
    row = _row(10.0, "2023-05-01")
    written = insert_fundamentals([row, replace(row)], db_conn=conn)
    assert written == 1
    assert _count(conn) == 1


def test_identical_key_differing_only_in_value_collides(
    conn: SqliteDatabase,
) -> None:
    """Same period + same filed + same form is one fact; a new value is ignored."""
    assert insert_fundamentals([_row(10.0, "2023-05-01")], db_conn=conn) == 1
    assert insert_fundamentals([_row(11.0, "2023-05-01")], db_conn=conn) == 0
    assert _count(conn) == 1
    assert _values(conn) == [10.0]  # first write wins; the key is the identity


def test_same_span_filed_with_two_forms_keeps_both_rows(
    conn: SqliteDatabase,
) -> None:
    """Real filings put two forms on one span+filed; neither may overwrite the other."""
    assert insert_fundamentals([_row(10.0, "2023-05-01")], db_conn=conn) == 1
    assert (
        insert_fundamentals(
            [replace(_row(12.0, "2023-05-01"), form="10-K")], db_conn=conn
        )
        == 1
    )
    assert _count(conn) == 2
    with _using(conn):
        forms = sorted(str(r.form) for r in FundamentalSchema.select())
    assert forms == ["10-K", "10-Q"]


def test_bootstrap_creates_the_natural_key_index(conn: SqliteDatabase) -> None:
    """The UNIQUE index must actually land — it is what makes inserts idempotent."""
    indexes = dict(_indexes(conn))
    assert NATURAL_KEY_INDEX in indexes
    assert indexes[NATURAL_KEY_INDEX].upper().startswith("CREATE UNIQUE INDEX")
    for column in NATURAL_KEY_COLUMNS:
        assert column in indexes[NATURAL_KEY_INDEX]


def test_bootstrap_is_idempotent_and_leaves_one_index(tmp_path: Path) -> None:
    """Repeated bootstrap over an existing table must not duplicate the index."""
    database = SqliteDatabase(str(tmp_path / "twice.db"))
    bootstrap(database)
    bootstrap(database)
    bootstrap(database)

    names = [name for name, _ in _indexes(database)]
    assert names.count(NATURAL_KEY_INDEX) == 1


def test_bootstrap_upgrades_a_pre_existing_table_without_the_index(
    tmp_path: Path,
) -> None:
    """A table created before this change has no index; bootstrap must add it.

    ``create_tables`` does not ALTER an existing table, so the index has to be
    created separately for deployed DBs.
    """
    database = SqliteDatabase(str(tmp_path / "legacy.db"))
    _create_wide_table_without_index(database)
    assert _indexes(database) == []

    bootstrap(database)

    names = [name for name, _ in _indexes(database)]
    assert NATURAL_KEY_INDEX in names


def test_bootstrap_collapses_pre_existing_duplicate_keys(tmp_path: Path) -> None:
    """A table with duplicates predating the constraint must still be upgradable.

    Exact-duplicate natural keys (the rows the constraint now prevents) would
    make ``CREATE UNIQUE INDEX`` fail. They are collapsed to the first write,
    which is what the insert path itself would have kept — and what
    ``as_first_stated`` already resolved on read, so nothing observable changes.
    """
    database = SqliteDatabase(str(tmp_path / "dupes.db"))
    _create_wide_table_without_index(database)
    insert = (
        "INSERT INTO fundamental "
        "(ticker, statement, period_start, period_end, filed, form, net_income) "
        "VALUES ('DEMO', 'income', 0, 1, ?, '10-Q', ?)"
    )
    for value in (10.0, 10.0, 10.0):  # three ingests of one fact
        database.execute_sql(insert, (2, value))
    # A genuine restatement shares the period but differs in ``filed``.
    database.execute_sql(insert, (3, 99.0))
    assert database.execute_sql("SELECT COUNT(*) FROM fundamental").fetchone()[0] == 4

    bootstrap(database)

    rows = database.execute_sql(
        "SELECT net_income, filed FROM fundamental ORDER BY filed"
    ).fetchall()
    assert rows == [(10.0, 2), (99.0, 3)]  # dupes collapsed, restatement kept
    names = [name for name, _ in _indexes(database)]
    assert NATURAL_KEY_INDEX in names


def test_bootstrap_reshapes_a_legacy_sparse_table(tmp_path: Path) -> None:
    """bootstrap must leave a legacy sparse file as correct wide rows."""
    database = SqliteDatabase(str(tmp_path / "sparse.db"))
    _create_legacy_sparse_table(database)
    insert = (
        "INSERT INTO fundamental "
        "(ticker, statement, field, value, period_start, period_end, filed, form) "
        "VALUES ('DEMO', 'income', ?, ?, 0, 1, 2, ?)"
    )
    for field, value, form in (
        ("revenue", 100.0, "10-Q"),
        ("net_income", 10.0, "10-Q"),
        ("operating_income", 40.0, "8-K"),
    ):
        database.execute_sql(insert, (field, value, form))

    bootstrap(database)

    with _using(database):
        rows = sorted(
            (str(r.form), r.revenue, r.net_income, r.operating_income)
            for r in FundamentalSchema.select()
        )
    assert rows == [("10-Q", 100.0, 10.0, None), ("8-K", None, None, 40.0)]
    assert NATURAL_KEY_INDEX in [name for name, _ in _indexes(database)]


def test_load_stated_refuses_a_legacy_sparse_table_with_migrate_hint(
    tmp_path: Path,
) -> None:
    """A sparse file must not die on a missing wide column; name the fix."""
    database = SqliteDatabase(str(tmp_path / "sparse-read.db"))
    _create_legacy_sparse_table(database)
    database.execute_sql(
        "INSERT INTO fundamental "
        "(ticker, statement, field, value, period_start, period_end, filed, form) "
        "VALUES ('DEMO', 'income', 'revenue', 100.0, 0, 1, 2, '10-Q')"
    )

    with pytest.raises(RuntimeError, match="ibkr db migrate"):
        load_stated("DEMO", database)


def test_load_stated_on_an_unmigrated_db_reads_no_fundamentals(
    tmp_path: Path,
) -> None:
    """Missing table still reads as no fundamentals (backtest preamble contract)."""
    database = SqliteDatabase(str(tmp_path / "empty-read.db"))
    assert load_stated("DEMO", database) == ()


def test_bootstrap_on_an_empty_mismatched_table_is_a_no_op(tmp_path: Path) -> None:
    """Collapsing nothing must not error (the fresh-create path)."""
    database = SqliteDatabase(str(tmp_path / "empty.db"))
    bootstrap(database)
    bootstrap(database)
    assert _count(database) == 0
    assert [n for n, _ in _indexes(database)].count(NATURAL_KEY_INDEX) == 1


def test_the_unique_index_is_enforced_by_sqlite(conn: SqliteDatabase) -> None:
    """Belt-and-braces: SQLite itself rejects a direct duplicate natural key.

    Guards against the insert path silently succeeding because of a missing
    ``on_conflict_ignore`` — the constraint must be real at the DB level.
    """
    payload = {
        "ticker": "DEMO",
        "statement": "income",
        "period_start": 0,
        "period_end": 1,
        "filed": 2,
        "form": "10-Q",
        "net_income": 1.0,
    }
    with _using(conn):
        FundamentalSchema.insert(**payload).execute()
        with pytest.raises(Exception, match="UNIQUE"):
            FundamentalSchema.insert(**payload).execute()


def test_field_rows_of_one_filing_fold_into_one_row_and_merge(
    conn: SqliteDatabase,
) -> None:
    """Several fields of one filing share a row; a later call fills its blanks."""
    first = _row(10.0, "2023-05-01")  # net_income
    revenue = replace(first, field="revenue", value=100.0)
    assert insert_fundamentals([first, revenue], db_conn=conn) == 1
    assert _count(conn) == 1

    # A later call adding a different field of the SAME filing must merge into
    # the existing wide row (and not clobber the stored values with its NULLs).
    operating = replace(first, field="operating_income", value=40.0)
    assert insert_fundamentals([operating], db_conn=conn) == 1
    assert _count(conn) == 1

    with _using(conn):
        record = FundamentalSchema.get()
        assert (
            record.net_income,
            record.revenue,
            record.operating_income,
        ) == (10.0, 100.0, 40.0)


def test_wide_row_expands_back_to_one_row_per_stored_field(
    conn: SqliteDatabase,
) -> None:
    """The storage->domain mapping restores the sparse rows the PIT views expect."""
    first = _row(10.0, "2023-05-01")
    revenue = replace(first, field="revenue", value=100.0)
    insert_fundamentals([first, revenue], db_conn=conn)

    rows = load_stated("DEMO", conn)
    assert sorted((row.field, row.value) for row in rows) == [
        ("net_income", 10.0),
        ("revenue", 100.0),
    ]


pytestmark = pytest.mark.db
