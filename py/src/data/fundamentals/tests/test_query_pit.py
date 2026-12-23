"""PIT tests: as-first-stated dedupe, cursor safety, snapshot roundtrip, latest."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pytest

from src.bt.strategies.fundamentals_context import Fundamentals
from src.data.fundamentals.query import (
    _to_rows,
    as_first_stated,
    build_series,
    rows_to_snapshot,
)
from src.data.fundamentals.schema import Form, FundamentalRow, Income, Statement
from src.data.fundamentals.types import SnapshotQuery
from src.db.models.fundamentals import VALUE_COLUMNS
from src.utils import parse_timestamp


def ts(value: str) -> pd.Timestamp:
    return parse_timestamp(value)


@dataclass(frozen=True)
class _RowSpec:
    field: str
    value: float
    period_start: str
    period_end: str
    filed: str
    statement: Statement = "income"
    ticker: str = "DEMO"
    form: Form = "10-Q"


def _row(spec: _RowSpec) -> FundamentalRow:
    return FundamentalRow(
        ticker=spec.ticker,
        statement=spec.statement,
        field=spec.field,
        value=spec.value,
        period_start=parse_timestamp(spec.period_start),
        period_end=parse_timestamp(spec.period_end),
        filed=parse_timestamp(spec.filed),
        form=spec.form,
    )


Q1 = _row(_RowSpec("net_income", 10.0, "2023-01-01", "2023-03-31", "2023-05-01"))
Q2 = _row(_RowSpec("net_income", 20.0, "2023-04-01", "2023-06-30", "2023-08-01"))
Q3 = _row(_RowSpec("net_income", 30.0, "2023-07-01", "2023-09-30", "2023-11-06"))
Q1_RESTATED = _row(
    _RowSpec("net_income", 99.0, "2023-01-01", "2023-03-31", "2024-02-01", form="10-K")
)


def test_as_first_stated_drops_restatement_and_keeps_distinct_facts() -> None:
    assert as_first_stated([Q1, Q1_RESTATED]) == (Q1,)
    assert as_first_stated([Q1_RESTATED, Q1]) == (Q1,)
    revenue = _row(_RowSpec("revenue", 1.0, "2023-01-01", "2023-03-31", "2023-05-01"))
    balance = _row(
        _RowSpec(
            "assets",
            5.0,
            "2023-01-01",
            "2023-03-31",
            "2023-05-01",
            statement="balance",
        )
    )
    kept = as_first_stated([Q1, Q2, Q3, revenue, balance])
    assert len(kept) == 5


def test_build_series_isolates_one_statement_field_from_a_mixed_row_set() -> None:
    """Only the named field survives, restatements dropped, periods ascending."""
    revenue = _row(_RowSpec("revenue", 7.0, "2023-01-01", "2023-03-31", "2023-05-01"))
    assets = _row(
        _RowSpec(
            "assets",
            5.0,
            "2023-01-01",
            "2023-03-31",
            "2023-05-01",
            statement="balance",
        )
    )
    series = build_series(
        [Q2, revenue, Q1_RESTATED, assets, Q1], "income", "net_income"
    )
    assert series[:] == [10.0, 20.0]
    assert series.period == (ts("2023-03-31"), ts("2023-06-30"))


# --- series cursor safety --------------------------------------------------


def test_series_cursor_bounds_visibility_and_binds_live_cursor() -> None:
    cursor: list[pd.Timestamp | None] = [ts("2024-01-15")]
    fund = Fundamentals.build(
        {"DEMO": [Q1, Q2, Q3, Q1_RESTATED]}, cursor=lambda: cursor[0]
    )
    ni = fund.income("DEMO").net_income
    assert ni.visible == 3 and ni[-3:] == [10.0, 20.0, 30.0] and len(ni) == 3
    cursor[0] = ts("2024-02-01")
    assert ni.visible == 3 and ni[-3:] == [10.0, 20.0, 30.0]
    cursor[0] = ts("2023-09-01")
    assert ni[-1] == 20.0
    cursor[0] = None
    assert len(ni) == 0
    cursor[0] = ts("2023-01-01")
    assert len(ni) == 0 and ni.last() is None and ni.spans() == ()

    unbound = Fundamentals.build({"DEMO": [Q1, Q2]})
    assert unbound.income("DEMO").net_income[:] == [10.0, 20.0]


def test_series_slice_and_latest() -> None:
    cursor = lambda: ts("2024-06-01")
    fund = Fundamentals.build({"DEMO": [Q1, Q2, Q3, Q1_RESTATED]}, cursor=cursor)
    series = fund.income("DEMO").net_income
    assert series[-1] == 30.0 and series[0] == 10.0
    assert series[-2:] == [20.0, 30.0] and series[:2] == [10.0, 20.0]
    assert series[:] == [10.0, 20.0, 30.0]
    for bad in (3, -4):
        with pytest.raises(IndexError):
            _ = series[bad]
    assert series.spans()[:2] == (
        (ts("2023-01-01"), ts("2023-03-31")),
        (ts("2023-04-01"), ts("2023-06-30")),
    )
    assert series.forms() == ("10-Q", "10-Q", "10-Q")
    latest = fund.latest("DEMO", "income")
    assert isinstance(latest, Income) and latest.net_income == 30.0
    assert fund.latest("DEMO", "balance") is None
    assert fund.latest("NOPE", "income") is None


def test_snapshot_roundtrip_and_mixed_statements() -> None:
    period = ts("2023-03-31")
    first = rows_to_snapshot([Q1, Q1_RESTATED], SnapshotQuery("DEMO", period))
    restated = rows_to_snapshot(
        [Q1, Q1_RESTATED], SnapshotQuery("DEMO", period, as_first=False)
    )
    assert isinstance(first, Income) and first.net_income == 10.0
    assert isinstance(restated, Income) and restated.net_income == 99.0
    assert rows_to_snapshot([Q1], SnapshotQuery("DEMO", ts("1999-12-31"))) is None

    balance = _row(
        _RowSpec(
            "assets",
            5.0,
            "2023-01-01",
            "2023-03-31",
            "2023-05-01",
            statement="balance",
        )
    )
    assert rows_to_snapshot([Q1, balance], SnapshotQuery("DEMO", period)) is None
    income = rows_to_snapshot(
        [Q1, balance], SnapshotQuery("DEMO", period, statement="income")
    )
    assert isinstance(income, Income) and income.net_income == 10.0


def test_latest_restates_the_newest_period_when_that_period_was_restated() -> None:
    cursor: list[pd.Timestamp | None] = [ts("2024-06-01")]
    fund = Fundamentals.build({"DEMO": [Q1, Q1_RESTATED]}, cursor=lambda: cursor[0])
    latest = fund.latest("DEMO", "income")
    assert isinstance(latest, Income) and latest.net_income == 99.0
    assert fund.income("DEMO").net_income[-1] == 10.0


def test_latest_restated_and_cursor_bounded() -> None:
    cursor: list[pd.Timestamp | None] = [ts("2024-06-01")]
    fund = Fundamentals.build(
        {"DEMO": [Q1, Q2, Q3, Q1_RESTATED]}, cursor=lambda: cursor[0]
    )
    latest = fund.latest("DEMO", "income")
    assert isinstance(latest, Income) and latest.net_income == 30.0
    assert fund.income("DEMO").net_income[0] == 10.0
    cursor[0] = ts("2024-01-15")
    latest = fund.latest("DEMO", "income")
    assert isinstance(latest, Income) and latest.net_income == 30.0
    cursor[0] = ts("2023-01-01")
    assert fund.latest("DEMO", "income") is None


def test_visibility_is_per_row_when_filed_disagrees_with_period_order() -> None:
    old_year = _row(
        _RowSpec(
            "net_income", 1.0, "2022-01-01", "2022-12-31", "2025-03-01", form="10-K"
        )
    )
    newer_quarters = [
        _row(_RowSpec("net_income", 2.0, "2023-01-01", "2023-03-31", "2023-05-01")),
        _row(_RowSpec("net_income", 3.0, "2023-04-01", "2023-06-30", "2023-08-01")),
    ]
    cursor: list[pd.Timestamp | None] = [ts("2024-01-01")]
    fund = Fundamentals.build(
        {"DEMO": [old_year, *newer_quarters]}, cursor=lambda: cursor[0]
    )
    ni = fund.income("DEMO").net_income
    assert len(ni) == 2 and ni[:] == [2.0, 3.0] and ni.last() == 3.0
    assert [end.year for _, end in ni.spans()] == [2023, 2023]
    assert ni.forms() == ("10-Q", "10-Q")
    cursor[0] = ts("2025-03-01")
    assert ni[:] == [1.0, 2.0, 3.0] and ni[-1] == 3.0
    assert ni.forms() == ("10-K", "10-Q", "10-Q")


# --- storage -> domain expansion: one wide row, its statement's field slice ---


def _wide_record(
    statement: Statement, fields: dict[str, float], ms: tuple[int, int, int]
) -> tuple[object, ...]:
    """A ``fundamental`` row as the raw SELECT returns it: keys, then values.

    The value columns are laid out in the DB leaf's declared ``VALUE_COLUMNS``
    order, so a field belonging to another statement still occupies its own
    column (as it does in storage).
    """
    return (
        "DEMO",
        statement,
        "10-Q",
        *ms,
        *(fields.get(name) for name in VALUE_COLUMNS),
    )


def test_wide_record_expands_only_its_own_statement_fields() -> None:
    """The load path reads each statement's own columns; NULLs are skipped.

    A non-NULL value in another statement's column (``revenue`` on a balance
    row) must never leak into the expanded rows: that is the failure mode of a
    wrong value-column offset.
    """
    stamps: dict[int, pd.Timestamp] = {}
    income_row = _wide_record(
        "income", {"revenue": 100.0, "eps_diluted": 0.5}, (1, 2, 3)
    )
    balance_row = _wide_record("balance", {"assets": 900.0, "revenue": 7.0}, (4, 5, 6))

    income = _to_rows(income_row, stamps)
    balance = _to_rows(balance_row, stamps)

    assert [(r.statement, r.field, r.value) for r in income] == [
        ("income", "revenue", 100.0),
        ("income", "eps_diluted", 0.5),
    ]
    assert [(r.statement, r.field, r.value) for r in balance] == [
        ("balance", "assets", 900.0)
    ]
    first = income[0]
    assert first.ticker == "DEMO"
    assert first.form == "10-Q"
    assert first.period_start == pd.Timestamp(1, unit="ms")
    assert first.period_end == pd.Timestamp(2, unit="ms")
    assert first.filed == pd.Timestamp(3, unit="ms")
    # The second record's stamps come from the same per-load memo, not a stale one.
    assert balance[0].filed == pd.Timestamp(6, unit="ms")
