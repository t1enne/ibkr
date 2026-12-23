# Mapping: raw IBKR JSON -> typed records, with malformed rows warned not fatal.

from __future__ import annotations

import pandas as pd
import pytest

from src.exec.types import OrderSide
from src.live.adapters.ibkr.mapping import (
    executions_in_keys,
    parse_executions,
    parse_positions,
    parse_summary,
    series_symbols,
)


def test_parse_positions_reads_signed_qty_and_tolerates_string_numbers() -> None:
    positions, warnings = parse_positions(
        [
            {
                "acctId": "DU1",
                "conid": 265598,
                "contractDesc": "AAPL",
                "position": -12.0,
                "avgCost": 180.5,
                "mktPrice": 123.5,
                "currency": "USD",
            },
            {
                "conid": "265598",
                "contractDesc": "MSFT",
                "position": "5",
                "avgCost": "10.25",
            },
        ]
    )
    assert warnings == ()
    assert [(p.symbol, p.qty, p.avg_cost, p.mkt_price) for p in positions] == [
        ("AAPL", -12.0, 180.5, 123.5),
        ("MSFT", 5.0, 10.25, 0.0),
    ]


def test_parse_positions_skips_unidentifiable_and_zero() -> None:
    positions, warnings = parse_positions(
        [{"position": 3}, {"conid": 1, "contractDesc": "MSFT", "position": 0}]
    )
    assert positions == ()
    assert len(warnings) == 2
    assert "no conid or symbol" in warnings[0] and "net-zero" in warnings[1]


def test_parse_executions_canonicalises_numeric_order_id_and_keeps_non_numeric() -> (
    None
):
    """A float-shaped order_id and its int form mint the SAME lot handle."""
    rows = [
        {
            "execution_id": eid,
            "order_id": oid,
            "conid": 265598,
            "side": "B",
            "size": 1,
            "trade_time_r": 1,
        }
        for eid, oid in (("e1", "97932.0"), ("e2", 97932), ("e3", "o1"))
    ]
    records, _ = parse_executions(rows)
    assert [r.order_id for r in records] == ["97932", "97932", "o1"]


def test_parse_summary_reads_amounts_falls_back_and_warns_on_missing() -> None:
    summary, warnings = parse_summary(
        {
            "netliquidation": {"amount": 51000.0, "currency": "USD"},
            "availablefunds": {"amount": 4000.0},
        }
    )
    assert (summary.net_liquidation, summary.total_cash, summary.currency) == (
        51000.0,
        4000.0,
        "USD",
    )
    assert warnings == ()
    empty, empty_warnings = parse_summary({})
    assert (empty.net_liquidation, empty.total_cash) == (0.0, 0.0)
    assert len(empty_warnings) == 2


def test_parse_executions_happy_and_side_spellings() -> None:
    rows = [
        {
            "execution_id": "e1",
            "order_id": "o1",
            "conid": 265598,
            "order_ref": "abc12345-deadbeef-20240101T0900-000",
            "symbol": "AAPL",
            "side": "BOT",
            "size": "10",
            "price": "100.5",
            "commission": "1",
            "trade_time_r": 1704187800000,
        },
        {
            "execution_id": "e2",
            "order_id": "o1",
            "conid": 265598,
            "order_ref": "abc12345-deadbeef-20240101T0900-000",
            "symbol": "AAPL",
            "side": "SLD",
            "size": 4,
            "price": 110,
            "trade_time_r": 1704191400000,
        },
    ]
    records, warnings = parse_executions(rows)
    assert warnings == ()
    assert [e.side for e in records] == [OrderSide.BUY, OrderSide.SELL]
    assert (records[0].qty, records[0].price) == (10.0, 100.5)
    assert records[0].ts == pd.Timestamp(1704187800000, unit="ms", tz="UTC")


def test_parse_executions_skips_malformed_rows() -> None:
    base = {
        "order_id": "o",
        "conid": 265598,
        "side": "B",
        "size": 1,
        "trade_time_r": 1,
    }
    rows = [
        {"execution_id": "a", "side": "B", "size": 1, "trade_time_r": 1},
        {**base, "execution_id": "b", "side": "?"},
        {**base, "execution_id": "c", "size": 0},
        {**base, "execution_id": "d", "trade_time_r": 0},
    ]
    records, warnings = parse_executions(rows)
    assert records == () and len(warnings) == 4


def test_a_series_key_round_trips_and_unlisted_symbols_pass_through() -> None:
    """The gateway reports the BARE ticker; the book must be keyed by the key."""
    symbols = series_symbols(["ENI.MI", "AAPL", "BRK.B"])
    assert (symbols.broker_of("ENI.MI"), symbols.key_of("ENI")) == ("ENI", "ENI.MI")
    assert (symbols.broker_of("AAPL"), symbols.key_of("AAPL")) == ("AAPL", "AAPL")
    assert symbols.broker_of("BRK.B") == "BRK.B"
    # A manual trade or drifted lot keeps its own name, never renamed.
    assert (symbols.key_of("MSFT"), symbols.broker_of("SAP.DE")) == ("MSFT", "SAP")


def test_one_broker_symbol_for_two_keys_is_refused() -> None:
    with pytest.raises(ValueError, match="share the broker symbol"):
        series_symbols(["ENI.MI", "ENI.PA"])


def test_executions_are_rewritten_to_series_keys() -> None:
    rows = [
        {
            "execution_id": "e1",
            "order_id": "o1",
            "order_ref": "momentum-1a2b",
            "conid": 200,
            "symbol": "ENI",
            "side": "B",
            "size": 10,
            "price": 15.0,
            "trade_time_r": 1704191400000,
        }
    ]
    executions, _ = parse_executions(rows)
    (keyed,) = executions_in_keys(executions, series_symbols(["ENI.MI"]))
    assert (keyed.symbol, keyed.conid, keyed.qty) == ("ENI.MI", 200, 10.0)
