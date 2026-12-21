"""Tests for SEC payload -> sparse rows (pure mapping)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.data.fundamentals.normalize import TAG_MAP, sec_payload_to_rows
from src.data.fundamentals.schema import FundamentalRow
from src.utils import parse_timestamp


def ts(value: str) -> pd.Timestamp:
    """``pd.Timestamp`` narrowed past its ``NaTType`` union (repo convention)."""
    return parse_timestamp(value)


@dataclass(frozen=True)
class _Fact:
    """One SEC fact fixture: tag/value/span/filing identity + unit."""

    tag: str
    value: float | str
    start: str
    end: str
    filed: str
    form: str = "10-Q"
    unit: str = "USD"


def _payload(*facts: _Fact | tuple[str, dict], namespace: str = "us-gaap") -> dict:
    bodies: dict[str, dict] = {}
    for fact in facts:
        if isinstance(fact, _Fact):
            bodies[fact.tag] = {
                "units": {
                    fact.unit: [
                        {
                            "start": fact.start,
                            "end": fact.end,
                            "val": fact.value,
                            "form": fact.form,
                            "filed": fact.filed,
                        }
                    ]
                }
            }
        else:
            tag, body = fact
            bodies[tag] = body
    return {"facts": {namespace: bodies}}


def test_maps_income_balance_and_cashflow_fields() -> None:
    payload = _payload(
        _Fact(
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            1000.0,
            "2024-01-01",
            "2024-03-31",
            "2024-05-01",
        ),
        _Fact("NetIncomeLoss", 120.0, "2024-01-01", "2024-03-31", "2024-05-01"),
        _Fact("Assets", 5000.0, "2024-03-31", "2024-03-31", "2024-05-01"),
        _Fact(
            "NetCashProvidedByUsedInOperatingActivities",
            200.0,
            "2024-01-01",
            "2024-03-31",
            "2024-05-01",
        ),
    )
    rows = sec_payload_to_rows("aapl", payload)

    by_key = {(r.statement, r.field): r for r in rows}
    assert by_key[("income", "revenue")].value == 1000.0
    assert by_key[("income", "net_income")].value == 120.0
    assert by_key[("balance", "assets")].value == 5000.0
    assert by_key[("cashflow", "operating_cash_flow")].value == 200.0
    # Ticker is normalized to the stored (uppercase) convention.
    assert all(r.ticker == "AAPL" for r in rows)
    # The fiscal span and the PIT anchor survive the mapping intact.
    revenue = by_key[("income", "revenue")]
    assert revenue.period_start == ts("2024-01-01")
    assert revenue.period_end == ts("2024-03-31")
    assert revenue.filed == ts("2024-05-01")
    assert revenue.form == "10-Q"


def test_first_matching_tag_wins_and_does_not_double_count() -> None:
    """A filer tagging both a specific and a coarse revenue tag yields one row."""
    payload = _payload(
        _Fact(
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            1000.0,
            "2024-01-01",
            "2024-03-31",
            "2024-05-01",
        ),
        _Fact("Revenues", 9999.0, "2024-01-01", "2024-03-31", "2024-05-01"),
    )
    revenue = [r for r in sec_payload_to_rows("AAPL", payload) if r.field == "revenue"]
    assert len(revenue) == 1
    assert revenue[0].value == 1000.0


def test_restated_period_emits_both_filings() -> None:
    """Both the original and the restatement are kept — the PIT distinction is data."""
    tag = "NetIncomeLoss"
    body = {
        "units": {
            "USD": [
                {
                    "start": "2023-07-01",
                    "end": "2023-09-30",
                    "val": 10.0,
                    "form": "10-Q",
                    "filed": "2023-11-06",
                },
                {
                    "start": "2023-07-01",
                    "end": "2023-09-30",
                    "val": 30.0,
                    "form": "10-K",
                    "filed": "2024-02-01",
                },
            ]
        }
    }
    rows = [
        r
        for r in sec_payload_to_rows("DEMO", _payload((tag, body)))
        if r.field == "net_income"
    ]
    assert sorted(r.value for r in rows) == [10.0, 30.0]
    assert sorted(r.filed for r in rows) == [
        ts("2023-11-06"),
        ts("2024-02-01"),
    ]


def test_unusable_facts_are_dropped_not_zeroed() -> None:
    """Null-date sentinel, non-numeric val, unknown form, missing filed -> no row."""
    body = {
        "units": {
            "USD": [
                {
                    "start": "2024-01-01",
                    "end": "1999-12-31",
                    "val": 5.0,
                    "form": "10-Q",
                    "filed": "2024-05-01",
                },
                {
                    "start": "2024-01-01",
                    "end": "2024-03-31",
                    "val": "n/a",
                    "form": "10-Q",
                    "filed": "2024-05-01",
                },
                {
                    "start": "2024-01-01",
                    "end": "2024-03-31",
                    "val": 5.0,
                    "form": "S-1",
                    "filed": "2024-05-01",
                },
                {
                    "start": "2024-01-01",
                    "end": "2024-03-31",
                    "val": 5.0,
                    "form": "10-Q",
                },  # no filed
                {
                    "end": "2024-03-31",
                    "val": 5.0,
                    "form": "10-Q",
                },  # no filed, instant
            ]
        }
    }
    assert sec_payload_to_rows("AAPL", _payload(("Assets", body))) == []


def test_balance_instants_are_kept_with_collapsed_span() -> None:
    """A balance-sheet fact is an instant: ``end`` without ``start`` is valid.

    SEC reports stocks (assets/equity) as point-in-time facts, so rejecting a
    missing ``start`` silently dropped **every** balance row. The admitted row
    collapses its span to one day, which is what lets a strategy tell a stock
    (``spans()`` start == end) from a flow (a real fiscal duration) — and it is
    what makes the column non-empty in the first place.
    """
    body = {
        "units": {
            "USD": [
                {
                    "end": "2024-03-31",
                    "val": 5.0,
                    "form": "10-Q",
                    "filed": "2024-05-01",
                }
            ]
        }
    }
    rows = sec_payload_to_rows("AAPL", _payload(("Assets", body)))
    assert len(rows) == 1
    row = rows[0]
    assert row.statement == "balance"
    assert row.field == "assets"
    assert row.value == 5.0
    assert row.period_start == row.period_end == parse_timestamp("2024-03-31")
    assert row.filed == parse_timestamp("2024-05-01")


def test_duplicate_fact_repeats_dedupe() -> None:
    """SEC repeats a fact per unit/context — the same datum must not become two rows."""
    body = {
        "units": {
            "USD": [
                {
                    "start": "2024-01-01",
                    "end": "2024-03-31",
                    "val": 7.0,
                    "form": "10-Q",
                    "filed": "2024-05-01",
                }
            ]
            * 3
        }
    }
    rows = [
        r
        for r in sec_payload_to_rows("AAPL", _payload(("Assets", body)))
        if r.field == "assets"
    ]
    assert len(rows) == 1


def test_free_cash_flow_requires_both_components_in_the_same_filing() -> None:
    """No FCF row exists when OCF and capex live in different filings.

    The per-filing derive pairs components on ``(start, end, filed)``; crossing
    filings would fabricate a value no single filing ever reported. A same-filed
    pair produces one row anchored to that filing's ``filed``/``form``.
    """

    def _body(val: float, filed: str) -> dict:
        return {
            "units": {
                "USD": [
                    {
                        "start": "2024-01-01",
                        "end": "2024-03-31",
                        "val": val,
                        "form": "10-Q",
                        "filed": filed,
                    }
                ]
            }
        }

    cross_filed = _payload(
        ("NetCashProvidedByUsedInOperatingActivities", _body(200.0, "2024-05-01")),
        (
            "PaymentsToAcquirePropertyPlantAndEquipment",
            _body(-80.0, "2024-06-15"),
        ),
    )
    assert [
        r
        for r in sec_payload_to_rows("AAPL", cross_filed)
        if r.field == "free_cash_flow"
    ] == []

    same_filed = _payload(
        ("NetCashProvidedByUsedInOperatingActivities", _body(200.0, "2024-06-15")),
        (
            "PaymentsToAcquirePropertyPlantAndEquipment",
            _body(-80.0, "2024-06-15"),
        ),
    )
    fcf = [
        r
        for r in sec_payload_to_rows("AAPL", same_filed)
        if r.field == "free_cash_flow"
    ]
    assert len(fcf) == 1
    assert fcf[0].value == 120.0
    assert fcf[0].filed == ts("2024-06-15")
    assert fcf[0].form == "10-Q"
    # Capex keeps its reported (negative) sign on the row itself.
    raw_capex = [
        r for r in sec_payload_to_rows("AAPL", same_filed) if r.field == "capex"
    ]
    assert raw_capex[0].value == -80.0


def test_free_cash_flow_derived_per_filing_for_restatements() -> None:
    """Each filing carries its own FCF: a 10-Q report and its 10-K restatement
    both emit a row, at their own ``filed`` date and from their own numbers.

    As-first-stated selection is the read layer's job (earliest-filed row for
    the period), so the derive keeps both facts intact.
    """
    ocf = _multi_facts(
        {
            "start": "2024-01-01",
            "end": "2024-03-31",
            "val": 200.0,
            "form": "10-Q",
            "filed": "2024-05-01",
        },
        {
            "start": "2024-01-01",
            "end": "2024-03-31",
            "val": 240.0,
            "form": "10-K",
            "filed": "2025-03-01",
        },
    )
    capex = _multi_facts(
        {
            "start": "2024-01-01",
            "end": "2024-03-31",
            "val": -80.0,
            "form": "10-Q",
            "filed": "2024-05-01",
        },
        {
            "start": "2024-01-01",
            "end": "2024-03-31",
            "val": -90.0,
            "form": "10-K",
            "filed": "2025-03-01",
        },
    )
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
    assert len(fcf) == 2
    assert fcf[0].filed == ts("2024-05-01")
    assert fcf[0].value == 120.0
    assert fcf[1].filed == ts("2025-03-01")
    assert fcf[1].value == 150.0


def test_no_fcf_when_a_component_is_missing() -> None:
    """A half-computed FCF would read as a real number — emit nothing instead."""
    ocf = {
        "units": {
            "USD": [
                {
                    "start": "2024-01-01",
                    "end": "2024-03-31",
                    "val": 200.0,
                    "form": "10-Q",
                    "filed": "2024-05-01",
                }
            ]
        }
    }
    payload = _payload(("NetCashProvidedByUsedInOperatingActivities", ocf))
    assert [
        r for r in sec_payload_to_rows("AAPL", payload) if r.field == "free_cash_flow"
    ] == []


def test_shares_resolve_from_the_dei_namespace() -> None:
    """A dei cover-page share count must produce a row.

    ``EntityCommonStockSharesOutstanding`` lives only under ``facts["dei"]``, so
    a lookup pinned to ``facts["us-gaap"]`` returned nothing and that fallback
    was unreachable — eight filers had no share count at all. The assertion is on
    the emitted row, not on the payload shape.
    """
    payload = _payload(
        _Fact(
            "EntityCommonStockSharesOutstanding",
            1234.0,
            "2024-03-31",
            "2024-03-31",
            "2024-05-01",
            unit="shares",
        ),
        namespace="dei",
    )

    shares = [
        r
        for r in sec_payload_to_rows("SPOT", payload)
        if (r.statement, r.field) == ("balance", "shares_outstanding")
    ]

    assert [(r.value, r.period_end) for r in shares] == [(1234.0, ts("2024-03-31"))]


def test_non_positive_share_counts_are_not_reported_at_all() -> None:
    """A zero/negative share count is not a fact about shares outstanding.

    SEC ships a literal ``val: 0`` for the undimensioned count once a filer
    reports per class; emitting it stores a row that masks every earlier good
    count (the newest row wins downstream). Both non-positive cases must vanish.
    """
    body = {
        "units": {
            "shares": [
                {"start": end, "end": end, "val": value, "form": "10-Q", "filed": filed}
                for end, value, filed in (
                    ("2024-06-30", 0.0, "2024-08-01"),
                    ("2024-09-30", -5.0, "2024-11-01"),
                    ("2024-12-31", 900.0, "2025-02-01"),
                )
            ]
        }
    }
    payload = _payload(("CommonStockSharesOutstanding", body))

    shares = [
        r
        for r in sec_payload_to_rows("CRWD", payload)
        if (r.statement, r.field) == ("balance", "shares_outstanding")
    ]

    assert [r.value for r in shares] == [900.0]


def test_tag_map_targets_are_valid_statement_fields() -> None:
    """Every mapped (statement, field) must exist on that statement's dataclass."""
    from src.data.fundamentals.schema import field_names

    for statement, field in TAG_MAP:
        assert field in field_names(statement), (
            f"{statement}.{field} is not a dataclass field"
        )


def _multi_facts(*facts: dict) -> dict:
    """A tag body carrying several facts (the ``_fact`` helper holds only one)."""
    return {"units": {"USD": list(facts)}}


def test_retag_mid_history_keeps_later_periods_via_coarse_fallback() -> None:
    """A filer that RE-TAGS mid-history must not lose the periods after the switch.

    The specific revenue tag stops covering new periods (NVDA's real shape: its
    facts end at the FY2022 10-K) while the coarse ``Revenues`` tag carries
    everything after it. First-match-over-the-whole-tuple resolution kept only
    the stale pre-switch rows and dropped every later quarter forever.
    """
    specific = _multi_facts(
        {
            "start": "2021-01-01",
            "end": "2021-03-31",
            "val": 100.0,
            "form": "10-Q",
            "filed": "2021-05-01",
        }
    )
    coarse = _multi_facts(
        *(
            {
                "start": start,
                "end": end,
                "val": value,
                "form": "10-Q",
                "filed": filed,
            }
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

    # (a) the post-switch periods survive.
    assert [r.period_end for r in revenue] == [
        ts("2021-03-31"),
        ts("2024-03-31"),
        ts("2024-06-30"),
    ]
    # The overlap period keeps the specific value; the fallback covers the rest.
    assert [r.value for r in revenue] == [100.0, 200.0, 210.0]


def test_overlap_period_emits_one_row_with_the_more_specific_tag() -> None:
    """Both tags state the SAME period -> exactly one row, specific tag's value."""
    specific = _multi_facts(
        {
            "start": "2024-01-01",
            "end": "2024-03-31",
            "val": 1000.0,
            "form": "10-Q",
            "filed": "2024-05-01",
        }
    )
    coarse = _multi_facts(
        {
            "start": "2024-01-01",
            "end": "2024-03-31",
            "val": 9999.0,
            "form": "10-Q",
            "filed": "2024-05-01",
        }
    )
    payload = _payload(
        ("RevenueFromContractWithCustomerExcludingAssessedTax", specific),
        ("Revenues", coarse),
    )
    revenue = [r for r in sec_payload_to_rows("DEMO", payload) if r.field == "revenue"]
    assert len(revenue) == 1
    assert revenue[0].value == 1000.0


def test_complete_preferred_tag_is_unchanged_by_the_period_fallback() -> None:
    """The ~289 filers whose preferred tag is complete must see a no-op.

    Pinned as exact row equality (value, span, ``filed``, ``form``, order), not
    a count: a fallback that merged or reordered a complete series would be a
    silent data change for every untouched symbol.
    """
    tag = "RevenueFromContractWithCustomerExcludingAssessedTax"
    periods = (
        ("2024-01-01", "2024-03-31", 100.0, "2024-05-01"),
        ("2024-04-01", "2024-06-30", 110.0, "2024-08-01"),
    )
    specific = _multi_facts(
        *(
            {
                "start": start,
                "end": end,
                "val": value,
                "form": "10-Q",
                "filed": filed,
            }
            for start, end, value, filed in periods
        )
    )
    # The coarse tag states the same periods at a different value: it must be
    # fully shadowed, not merged in.
    coarse = _multi_facts(
        *(
            {
                "start": start,
                "end": end,
                "val": value + 1.0,
                "form": "10-Q",
                "filed": filed,
            }
            for start, end, value, filed in periods
        )
    )
    revenue = [
        r
        for r in sec_payload_to_rows(
            "DEMO", _payload((tag, specific), ("Revenues", coarse))
        )
        if r.field == "revenue"
    ]
    assert revenue == [
        FundamentalRow(
            ticker="DEMO",
            statement="income",
            field="revenue",
            value=value,
            period_start=ts(start),
            period_end=ts(end),
            filed=ts(filed),
            form="10-Q",
        )
        for start, end, value, filed in periods
    ]
