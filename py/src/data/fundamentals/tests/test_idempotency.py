"""Idempotency and natural-key tests for the wide fundamentals store."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from peewee import SqliteDatabase

from src.data.fundamentals.query import load_stated
from src.data.fundamentals.schema import (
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
    return parse_timestamp(value)


@pytest.fixture()
def conn(tmp_path: Path) -> SqliteDatabase:
    database = SqliteDatabase(str(tmp_path / "fund.db"))
    bootstrap(database)
    return database


def _row(value: float, filed: str, period_end: str = "2023-03-31") -> FundamentalRow:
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


def _values(conn: SqliteDatabase) -> list[float]:
    with _using(conn):
        return [
            float(record.net_income)
            for record in FundamentalSchema.select()
            if record.net_income is not None
        ]


def _indexes(conn: SqliteDatabase) -> list[str]:
    rows = conn.execute_sql(
        "SELECT name FROM sqlite_master "
        "WHERE type = 'index' AND tbl_name = 'fundamental'"
    ).fetchall()
    return [str(name) for (name,) in rows]


def _create_legacy_sparse_table(database: SqliteDatabase) -> None:
    database.execute_sql(
        "CREATE TABLE fundamental ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, ticker TEXT NOT NULL, "
        "statement TEXT NOT NULL, field TEXT NOT NULL, value REAL NOT NULL, "
        "period_start INTEGER NOT NULL, period_end INTEGER NOT NULL, "
        "filed INTEGER NOT NULL, form TEXT NOT NULL)"
    )


def _create_wide_table_without_index(database: SqliteDatabase) -> None:
    value_columns = ", ".join(f"{column} REAL" for column in VALUE_COLUMNS)
    database.execute_sql(
        "CREATE TABLE fundamental ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, ticker TEXT NOT NULL, "
        "statement TEXT NOT NULL, period_start INTEGER NOT NULL, "
        "period_end INTEGER NOT NULL, filed INTEGER NOT NULL, "
        f"form TEXT NOT NULL, {value_columns})"
    )


def test_inserting_same_rows_twice_is_idempotent(conn: SqliteDatabase) -> None:
    rows = [_row(10.0, "2023-05-01"), _row(20.0, "2023-08-01", "2023-06-30")]
    assert insert_fundamentals(rows, db_conn=conn) == 2
    assert insert_fundamentals(rows, db_conn=conn) == 0
    assert insert_fundamentals(rows, db_conn=conn) == 0
    assert _count(conn) == 2


def test_restatement_is_preserved_across_double_insert(conn: SqliteDatabase) -> None:
    original = _row(10.0, "2023-11-06")
    restated = replace(_row(99.0, "2024-02-01"), form="10-K")
    assert insert_fundamentals([original, restated], db_conn=conn) == 2
    assert insert_fundamentals([original, restated], db_conn=conn) == 0
    assert _count(conn) == 2 and sorted(_values(conn)) == [10.0, 99.0]

    same_form = replace(_row(12.0, "2023-05-01"), form="10-K")
    assert insert_fundamentals([_row(10.0, "2023-05-01"), same_form], db_conn=conn) == 2
    assert insert_fundamentals([_row(11.0, "2023-05-01")], db_conn=conn) == 0


def test_duplicate_rows_within_one_batch_collapse(conn: SqliteDatabase) -> None:
    row = _row(10.0, "2023-05-01")
    assert insert_fundamentals([row, replace(row)], db_conn=conn) == 1
    assert _count(conn) == 1


def test_bootstrap_creates_and_keeps_one_natural_key_index(
    tmp_path: Path,
) -> None:
    database = SqliteDatabase(str(tmp_path / "twice.db"))
    bootstrap(database)
    bootstrap(database)
    bootstrap(database)
    assert _indexes(database).count(NATURAL_KEY_INDEX) == 1


def test_bootstrap_upgrades_a_pre_existing_table_without_the_index(
    tmp_path: Path,
) -> None:
    database = SqliteDatabase(str(tmp_path / "legacy.db"))
    _create_wide_table_without_index(database)
    assert _indexes(database) == []
    bootstrap(database)
    assert NATURAL_KEY_INDEX in _indexes(database)


def test_bootstrap_collapses_pre_existing_duplicate_keys(tmp_path: Path) -> None:
    database = SqliteDatabase(str(tmp_path / "dupes.db"))
    _create_wide_table_without_index(database)
    insert = (
        "INSERT INTO fundamental "
        "(ticker, statement, period_start, period_end, filed, form, net_income) "
        "VALUES ('DEMO', 'income', 0, 1, ?, '10-Q', ?)"
    )
    for value in (10.0, 10.0, 10.0):
        database.execute_sql(insert, (2, value))
    database.execute_sql(insert, (3, 99.0))

    bootstrap(database)

    rows = database.execute_sql(
        "SELECT net_income, filed FROM fundamental ORDER BY filed"
    ).fetchall()
    assert rows == [(10.0, 2), (99.0, 3)]
    assert NATURAL_KEY_INDEX in _indexes(database)


def test_bootstrap_reshapes_a_legacy_sparse_table(tmp_path: Path) -> None:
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
    assert NATURAL_KEY_INDEX in _indexes(database)


def test_load_stated_refuses_legacy_sparse_and_reads_unmigrated_as_empty(
    tmp_path: Path,
) -> None:
    sparse = SqliteDatabase(str(tmp_path / "sparse-read.db"))
    _create_legacy_sparse_table(sparse)
    sparse.execute_sql(
        "INSERT INTO fundamental "
        "(ticker, statement, field, value, period_start, period_end, filed, form) "
        "VALUES ('DEMO', 'income', 'revenue', 100.0, 0, 1, 2, '10-Q')"
    )
    with pytest.raises(RuntimeError, match="ibkr db migrate"):
        load_stated("DEMO", sparse)
    empty = SqliteDatabase(str(tmp_path / "empty-read.db"))
    assert load_stated("DEMO", empty) == ()


def test_field_rows_fold_into_one_row_merge_and_expand_back(
    conn: SqliteDatabase,
) -> None:
    first = _row(10.0, "2023-05-01")
    revenue = replace(first, field="revenue", value=100.0)
    assert insert_fundamentals([first, revenue], db_conn=conn) == 1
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
    assert sorted((r.field, r.value) for r in load_stated("DEMO", conn)) == [
        ("net_income", 10.0),
        ("operating_income", 40.0),
        ("revenue", 100.0),
    ]


def test_the_unique_index_is_enforced_by_sqlite(conn: SqliteDatabase) -> None:
    sql = (
        "INSERT INTO fundamental (ticker, statement, period_start, period_end, "
        "filed, form, net_income) VALUES ('DEMO', 'income', 0, 1, 2, '10-Q', 1.0)"
    )
    with pytest.raises(Exception, match="UNIQUE"):
        conn.execute_sql(sql)
        conn.execute_sql(sql)


pytestmark = pytest.mark.db
