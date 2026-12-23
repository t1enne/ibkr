"""Tests for SEC payload -> sparse rows (pure mapping)."""

from __future__ import annotations

import pandas as pd

from src.data.fundamentals.normalize import sec_payload_to_rows
from src.data.fundamentals.schema import FundamentalRow
from src.utils import parse_timestamp


def ts(value: str) -> pd.Timestamp:
    return parse_timestamp(value)


def _fact(**overrides) -> dict:
    """One raw Q1-2024 USD fact; any field set to None is left out entirely."""
    base = {
        "start": "2024-01-01",
        "end": "2024-03-31",
        "val": 1.0,
        "form": "10-Q",
        "filed": "2024-05-01",
    }
    return {key: val for key, val in {**base, **overrides}.items() if val is not None}


def _body(*facts: dict, unit: str = "USD") -> dict:
    return {"units": {unit: list(facts)}}


def _payload(*facts: tuple[str, dict], namespace: str = "us-gaap") -> dict:
    return {"facts": {namespace: dict(facts)}}


def test_maps_income_balance_and_cashflow_fields() -> None:
    payload = _payload(
        (
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            _body(_fact(val=1000.0)),
        ),
        ("NetIncomeLoss", _body(_fact(val=120.0))),
        ("Assets", _body(_fact(start="2024-03-31", end="2024-03-31", val=5000.0))),
        ("NetCashProvidedByUsedInOperatingActivities", _body(_fact(val=200.0))),
    )
    rows = sec_payload_to_rows("aapl", payload)
    by_key = {(r.statement, r.field): r for r in rows}
    assert by_key[("income", "revenue")].value == 1000.0
    assert by_key[("income", "net_income")].value == 120.0
    assert by_key[("balance", "assets")].value == 5000.0
    assert by_key[("cashflow", "operating_cash_flow")].value == 200.0
    assert all(r.ticker == "AAPL" for r in rows)
    revenue = by_key[("income", "revenue")]
    assert revenue.period_start == ts("2024-01-01")
    assert revenue.period_end == ts("2024-03-31")
    assert revenue.filed == ts("2024-05-01") and revenue.form == "10-Q"


def test_first_matching_tag_wins_without_double_counting() -> None:
    payload = _payload(
        (
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            _body(_fact(val=1000.0)),
        ),
        ("Revenues", _body(_fact(val=9999.0))),
    )
    revenue = [r for r in sec_payload_to_rows("AAPL", payload) if r.field == "revenue"]
    assert len(revenue) == 1 and revenue[0].value == 1000.0


def test_restated_period_emits_both_filings() -> None:
    restated = {"start": "2023-07-01", "end": "2023-09-30"}
    body = _body(
        _fact(val=10.0, filed="2023-11-06", **restated),
        _fact(val=30.0, form="10-K", filed="2024-02-01", **restated),
    )
    rows = [
        r
        for r in sec_payload_to_rows("DEMO", _payload(("NetIncomeLoss", body)))
        if r.field == "net_income"
    ]
    assert sorted(r.value for r in rows) == [10.0, 30.0]
    assert sorted(r.filed for r in rows) == [ts("2023-11-06"), ts("2024-02-01")]


def test_unusable_facts_are_dropped_not_zeroed() -> None:
    body = _body(
        _fact(end="1999-12-31", val=5.0),
        _fact(val="n/a"),
        _fact(val=5.0, form="S-1"),
        _fact(val=5.0, filed=None),
        _fact(val=5.0, start=None, filed=None),
    )
    assert sec_payload_to_rows("AAPL", _payload(("Assets", body))) == []


def test_balance_instants_are_kept_with_collapsed_span() -> None:
    body = _body(_fact(end="2024-03-31", start=None, val=5.0))
    rows = sec_payload_to_rows("AAPL", _payload(("Assets", body)))
    assert len(rows) == 1
    row = rows[0]
    assert (row.statement, row.field, row.value) == ("balance", "assets", 5.0)
    assert row.period_start == row.period_end == ts("2024-03-31")
    assert row.filed == ts("2024-05-01")


def test_duplicate_fact_repeats_dedupe() -> None:
    body = _body(*([_fact(val=7.0)] * 3))
    rows = [
        r
        for r in sec_payload_to_rows("AAPL", _payload(("Assets", body)))
        if r.field == "assets"
    ]
    assert len(rows) == 1


def test_free_cash_flow_requires_both_components_in_the_same_filing() -> None:
    ocf = "NetCashProvidedByUsedInOperatingActivities"
    capex = "PaymentsToAcquirePropertyPlantAndEquipment"
    cross = _payload(
        (ocf, _body(_fact(val=200.0))),
        (capex, _body(_fact(val=-80.0, filed="2024-06-15"))),
    )
    assert [
        r for r in sec_payload_to_rows("AAPL", cross) if r.field == "free_cash_flow"
    ] == []

    same = _payload(
        (ocf, _body(_fact(val=200.0, filed="2024-06-15"))),
        (capex, _body(_fact(val=-80.0, filed="2024-06-15"))),
    )
    rows = sec_payload_to_rows("AAPL", same)
    fcf = [r for r in rows if r.field == "free_cash_flow"]
    assert len(fcf) == 1 and fcf[0].value == 120.0
    assert fcf[0].filed == ts("2024-06-15") and fcf[0].form == "10-Q"
    assert [r.value for r in rows if r.field == "capex"] == [-80.0]


def test_free_cash_flow_derived_per_filing_for_restatements() -> None:
    ocf = _body(_fact(val=200.0), _fact(val=240.0, form="10-K", filed="2025-03-01"))
    capex = _body(_fact(val=-80.0), _fact(val=-90.0, form="10-K", filed="2025-03-01"))
    payload = _payload(
        ("NetCashProvidedByUsedInOperatingActivities", ocf),
        ("PaymentsToAcquirePropertyPlantAndEquipment", capex),
    )
    fcf = sorted(
        (
            r
            for r in sec_payload_to_rows("AAPL", payload)
            if r.field == "free_cash_flow"
        ),
        key=lambda r: r.filed,
    )
    assert [(r.filed, r.value) for r in fcf] == [
        (ts("2024-05-01"), 120.0),
        (ts("2025-03-01"), 150.0),
    ]


def test_shares_resolve_from_dei_and_non_positive_vanish() -> None:
    dei = _payload(
        (
            "EntityCommonStockSharesOutstanding",
            _body(
                _fact(start="2024-03-31", end="2024-03-31", val=1234.0),
                unit="shares",
            ),
        ),
        namespace="dei",
    )
    shares = [
        r
        for r in sec_payload_to_rows("SPOT", dei)
        if (r.statement, r.field) == ("balance", "shares_outstanding")
    ]
    assert [(r.value, r.period_end) for r in shares] == [(1234.0, ts("2024-03-31"))]

    body = _body(
        *(
            _fact(start=end, end=end, val=value, filed=filed)
            for end, value, filed in (
                ("2024-06-30", 0.0, "2024-08-01"),
                ("2024-09-30", -5.0, "2024-11-01"),
                ("2024-12-31", 900.0, "2025-02-01"),
            )
        ),
        unit="shares",
    )
    rows = [
        r
        for r in sec_payload_to_rows(
            "CRWD", _payload(("CommonStockSharesOutstanding", body))
        )
        if (r.statement, r.field) == ("balance", "shares_outstanding")
    ]
    assert [r.value for r in rows] == [900.0]


def test_retag_mid_history_keeps_later_periods_via_coarse_fallback() -> None:
    specific = _body(
        _fact(start="2021-01-01", end="2021-03-31", val=100.0, filed="2021-05-01")
    )
    coarse = _body(
        *(
            _fact(start=start, end=end, val=value, filed=filed)
            for start, end, value, filed in (
                ("2021-01-01", "2021-03-31", 111.0, "2021-05-01"),
                ("2024-01-01", "2024-03-31", 200.0, "2024-05-01"),
                ("2024-04-01", "2024-06-30", 210.0, "2024-08-01"),
            )
        )
    )
    payload = _payload(
        ("RevenueFromContractWithCustomerExcludingAssessedTax", specific),
        ("Revenues", coarse),
    )
    revenue = [r for r in sec_payload_to_rows("DEMO", payload) if r.field == "revenue"]
    assert [r.period_end for r in revenue] == [
        ts("2021-03-31"),
        ts("2024-03-31"),
        ts("2024-06-30"),
    ]
    assert [r.value for r in revenue] == [100.0, 200.0, 210.0]


def test_complete_preferred_tag_is_unchanged_by_the_period_fallback() -> None:
    periods = (
        ("2024-01-01", "2024-03-31", 100.0, "2024-05-01"),
        ("2024-04-01", "2024-06-30", 110.0, "2024-08-01"),
    )
    bodies = [
        _body(*(_fact(start=s, end=e, val=v + d, filed=f) for s, e, v, f in periods))
        for d in (0.0, 1.0)
    ]
    payload = _payload(
        ("RevenueFromContractWithCustomerExcludingAssessedTax", bodies[0]),
        ("Revenues", bodies[1]),
    )
    rows = [r for r in sec_payload_to_rows("DEMO", payload) if r.field == "revenue"]
    assert rows == [
        FundamentalRow("DEMO", "income", "revenue", v, ts(s), ts(e), ts(f), "10-Q")
        for s, e, v, f in periods
    ]
