"""``data_0006``: sparse fundamentals pivot to one wide row per filing.

Built on a temp sqlite seeded with the legacy sparse shape (one row per field),
the migration must merge the fields of one filing into a single wide row, keep a
restatement with a different ``filed`` as its own row, be a no-op when run again
on the wide shape, and unpivot losslessly on ``down``.
"""

from __future__ import annotations

import peewee
import pytest

from src.db.migrations.runner import run_down, run_pending
from src.db.migrations.types import Migration, MigrationRefused
from src.db.migrations.versions import data_0006_fundamentals_wide as m0006

pytestmark = pytest.mark.db

_ONLY_0006 = (Migration(name=m0006.NAME, up=m0006.up, down=m0006.down),)


def _seed_sparse(db: peewee.SqliteDatabase) -> None:
    """The pre-0006 sparse table with two fields of one filing + a restatement."""
    db.execute_sql(
        "CREATE TABLE fundamental ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, ticker TEXT NOT NULL, "
        "statement TEXT NOT NULL, field TEXT NOT NULL, value REAL NOT NULL, "
        "period_start INTEGER NOT NULL, period_end INTEGER NOT NULL, "
        "filed INTEGER NOT NULL, form TEXT NOT NULL)"
    )
    db.execute_sql(
        "CREATE UNIQUE INDEX fundamental_natural_key_idx "
        "ON fundamental (ticker, statement, field, period_start, period_end, filed)"
    )
    for field, value, filed, form in (
        ("revenue", 100.0, 2, "10-Q"),
        ("net_income", 10.0, 2, "10-Q"),
        ("net_income", 99.0, 3, "10-K"),
    ):
        db.execute_sql(
            "INSERT INTO fundamental "
            "(ticker, statement, field, value, period_start, period_end, filed, form) "
            "VALUES ('DEMO', 'income', ?, ?, 0, 1, ?, ?)",
            (field, value, filed, form),
        )


def _db(tmp_path) -> peewee.SqliteDatabase:
    return peewee.SqliteDatabase(str(tmp_path / "data.sqlite"))


def test_up_merges_sparse_fields_into_one_wide_row_per_filing(tmp_path) -> None:
    db = _db(tmp_path)
    _seed_sparse(db)

    assert run_pending(db, _ONLY_0006) == (m0006.NAME,)

    rows = db.execute_sql(
        "SELECT filed, revenue, net_income FROM fundamental ORDER BY filed"
    ).fetchall()
    assert rows == [(2, 100.0, 10.0), (3, None, 99.0)]


def test_up_is_a_no_op_on_an_already_wide_table(tmp_path) -> None:
    db = _db(tmp_path)
    _seed_sparse(db)
    m0006.up(db)
    before = db.execute_sql(
        "SELECT filed, form, revenue, net_income FROM fundamental ORDER BY filed"
    ).fetchall()

    m0006.up(db)

    after = db.execute_sql(
        "SELECT filed, form, revenue, net_income FROM fundamental ORDER BY filed"
    ).fetchall()
    assert after == before


def test_up_refuses_an_unknown_sparse_pair_before_any_write(tmp_path) -> None:
    """An unnormalized tag must not be silently dropped by the pivot."""
    db = _db(tmp_path)
    _seed_sparse(db)
    db.execute_sql(
        "INSERT INTO fundamental "
        "(ticker, statement, field, value, period_start, period_end, filed, form) "
        "VALUES ('DEMO', 'income', 'bogus_tag', 1.0, 0, 1, 2, '10-Q')"
    )
    before = db.execute_sql(
        "SELECT ticker, statement, field, value, period_start, period_end, filed, form "
        "FROM fundamental ORDER BY id"
    ).fetchall()

    with pytest.raises(MigrationRefused, match="income\\.bogus_tag"):
        run_pending(db, _ONLY_0006)

    assert (
        db.execute_sql(
            "SELECT ticker, statement, field, value, period_start, period_end, filed, form "
            "FROM fundamental ORDER BY id"
        ).fetchall()
        == before
    )
    tables = {
        str(row[0])
        for row in db.execute_sql(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    }
    assert "fundamental__wide" not in tables


def test_multi_form_conflict_on_one_filing_produces_two_wide_rows(tmp_path) -> None:
    """Same span+filed in two forms is two filings; MAX(form) silently lost one."""
    db = _db(tmp_path)
    _seed_sparse(db)
    db.execute_sql(
        "INSERT INTO fundamental "
        "(ticker, statement, field, value, period_start, period_end, filed, form) "
        "VALUES ('DEMO', 'income', 'operating_income', 40.0, 0, 1, 2, '8-K')"
    )

    assert run_pending(db, _ONLY_0006) == (m0006.NAME,)

    rows = db.execute_sql(
        "SELECT form, revenue, net_income, operating_income FROM fundamental "
        "WHERE filed = 2 ORDER BY form"
    ).fetchall()
    assert rows == [
        ("10-Q", 100.0, 10.0, None),
        ("8-K", None, None, 40.0),
    ]


def test_up_down_round_trip_is_exact_including_form(tmp_path) -> None:
    """Every sparse fact (span, filed, form, value) survives up then down."""
    db = _db(tmp_path)
    _seed_sparse(db)
    insert = (
        "INSERT INTO fundamental "
        "(ticker, statement, field, value, period_start, period_end, filed, form) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
    )
    db.execute_sql(insert, ("DEMO", "income", "operating_income", 40.0, 0, 1, 2, "8-K"))
    db.execute_sql(insert, ("DEMO", "balance", "assets", 5.0, 0, 1, 2, "10-Q"))
    select = (
        "SELECT ticker, statement, field, value, period_start, period_end, filed, form "
        "FROM fundamental ORDER BY ticker, statement, field, period_start, period_end, "
        "filed, form"
    )
    before = db.execute_sql(select).fetchall()

    assert run_pending(db, _ONLY_0006) == (m0006.NAME,)
    assert run_down(db, _ONLY_0006) == (m0006.NAME,)

    assert db.execute_sql(select).fetchall() == before


def test_down_unpivots_losslessly_back_to_sparse_rows(tmp_path) -> None:
    db = _db(tmp_path)
    _seed_sparse(db)
    run_pending(db, _ONLY_0006)

    assert run_down(db, _ONLY_0006) == (m0006.NAME,)

    rows = db.execute_sql(
        "SELECT statement, field, value, period_start, period_end, filed, form "
        "FROM fundamental WHERE ticker = 'DEMO' ORDER BY filed, field"
    ).fetchall()
    assert rows == [
        ("income", "net_income", 10.0, 0, 1, 2, "10-Q"),
        ("income", "revenue", 100.0, 0, 1, 2, "10-Q"),
        ("income", "net_income", 99.0, 0, 1, 3, "10-K"),
    ]
