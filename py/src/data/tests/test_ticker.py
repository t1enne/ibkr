"""The ticker grammar: ``<BASE>[@<broker>]``, and what it refuses."""

from __future__ import annotations

import json

import click
import pytest

from src.data._shared import resolve_symbol_list
from src.data.ticker import (
    Ticker,
    base_of,
    broker_of,
    normalise,
    parse,
    qualify,
    require_broker,
    split,
)
from src.data.types import SymbolRequest
from src.data.venue import bare_ticker, series_key, venue_of


def test_parse_and_normalise_boundaries() -> None:
    assert normalise(" aapl ") == "AAPL"
    assert parse("eni.mi").text == "ENI.MI"
    assert normalise("BTC@ibkr") == "BTC@ibkr"
    assert parse("BTC@etoro") == Ticker("BTC", "etoro")
    for raw in (
        "BTC@IBKR",
        "btc@Ibkr",
        "BTC@kraken",
        "BTC@",
        "@ibkr",
        "BTC@ibkr@etoro",
        "",
        "   ",
    ):
        with pytest.raises(ValueError):
            parse(raw)


def test_split_require_broker_and_venue_rules() -> None:
    assert split("btc@WHATEVER") == ("BTC", "WHATEVER")
    assert base_of("BTC@ibkr") == "BTC" and broker_of("BTC@ibkr") == "ibkr"
    assert broker_of("BTC") is None and qualify("BTC", None) == "BTC"
    assert require_broker("BTC@ibkr", "ibkr") == "BTC@ibkr"
    assert require_broker("BTC", "ibkr") == "BTC"
    with pytest.raises(ValueError, match="qualified for broker 'etoro'"):
        require_broker("BTC@etoro", "ibkr")
    assert series_key("ENI@ibkr", "BVME") == "ENI.MI@ibkr"
    assert series_key("ENI.MI@ibkr", "BVME") == "ENI.MI@ibkr"
    assert series_key("BTC@ibkr", "SMART") == "BTC@ibkr"
    assert venue_of("ENI.MI@ibkr") == "MI"
    assert bare_ticker("ENI.MI@ibkr") == "ENI" and bare_ticker("BTC@ibkr") == "BTC"


def test_cli_arguments_fold_the_base_only() -> None:
    assert resolve_symbol_list(("btc@ibkr",), ()).tickers == ("BTC@ibkr",)
    assert resolve_symbol_list(("eni.mi",), ()).tickers == ("ENI.MI",)
    assert resolve_symbol_list(("aapl", "btc@ibkr"), ()).tickers == (
        "AAPL",
        "BTC@ibkr",
    )
    with pytest.raises(click.UsageError, match="unknown broker 'ETORO'"):
        resolve_symbol_list(("BTC@ETORO",), ())


def _universe(tmp_path, name: str, payload: dict) -> str:
    path = tmp_path / name
    path.write_text(json.dumps(payload))
    return str(path)


def test_universe_files_merge_dedupe_and_validate(tmp_path) -> None:
    first = _universe(tmp_path, "a.json", {"symbols": ["AAPL", "MSFT"]})
    second = _universe(tmp_path, "b.json", {"symbols": ["MSFT", "NVDA"]})
    assert resolve_symbol_list((), (first, second)) == SymbolRequest(
        tickers=("AAPL", "MSFT", "NVDA"), exchange=None
    )
    assert resolve_symbol_list(("nvda", first), ()) == SymbolRequest(
        tickers=("AAPL", "MSFT", "NVDA"), exchange=None
    )
    only = _universe(tmp_path, "one.json", {"symbols": ["eni.mi"], "exchange": "bvme"})
    assert resolve_symbol_list((), (only,)) == SymbolRequest(
        tickers=("ENI.MI",), exchange="BVME"
    )
    for bad in ("missing.json", "strats/nope.json"):
        path = str(tmp_path / bad)
        with pytest.raises(click.UsageError, match=bad):
            resolve_symbol_list((path,), ())
    mi = _universe(tmp_path, "mi.json", {"symbols": ["eni.mi"], "exchange": "BVME"})
    lon = _universe(tmp_path, "lon.json", {"symbols": ["vod.l"], "exchange": "LSE"})
    with pytest.raises(click.UsageError, match="conflicting exchanges") as excinfo:
        resolve_symbol_list((mi, lon), ())
    assert mi in str(excinfo.value) and lon in str(excinfo.value)
    with pytest.raises(click.UsageError, match="provide SYMBOLS or --universe"):
        resolve_symbol_list((), ())
