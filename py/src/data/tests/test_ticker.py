"""The ticker grammar: ``<BASE>[@<broker>]``, and what it refuses.

The qualifier exists for ONE reason — two brokers quoting the same name on tapes
whose numbers are not comparable — so the tests are about the boundaries where a
silently-normalised key would mislabel a tape: unknown broker, wrong case, two
separators, empty base. A key that passes is checked for what it does NOT do
(drop or case-fold the qualifier), and the venue helpers are checked for treating
the qualifier as transparent.
"""

from __future__ import annotations

import json

import pytest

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
from src.shared.brokers import BROKERS


def test_the_base_is_upper_cased_like_every_stored_key() -> None:
    assert normalise(" aapl ") == "AAPL"
    assert parse("eni.mi").text == "ENI.MI"


def test_a_qualified_key_keeps_its_qualifier_verbatim() -> None:
    assert normalise("BTC@ibkr") == "BTC@ibkr"
    assert parse("BTC@etoro") == Ticker("BTC", "etoro")


@pytest.mark.parametrize(
    "raw",
    [
        "BTC@IBKR",  # a qualifier is never case-folded
        "btc@Ibkr",
        "BTC@kraken",  # not in the broker vocabulary
        "BTC@",  # empty qualifier
        "@ibkr",  # no base
        "BTC@ibkr@etoro",  # two separators
        "",
        "   ",
    ],
)
def test_a_malformed_or_unknown_qualifier_is_refused(raw: str) -> None:
    with pytest.raises(ValueError):
        parse(raw)


def test_the_vocabulary_is_the_shared_broker_enum() -> None:
    assert BROKERS == {"ibkr", "etoro"}
    for broker in BROKERS:
        assert parse(f"BTC@{broker}").broker == broker


def test_the_lenient_split_does_no_validation_for_stored_keys() -> None:
    assert split("btc@WHATEVER") == ("BTC", "WHATEVER")
    assert base_of("BTC@ibkr") == "BTC"
    assert broker_of("BTC@ibkr") == "ibkr"
    assert broker_of("BTC") is None
    assert qualify("BTC", None) == "BTC"


def test_an_adapter_refuses_a_key_qualified_for_another_broker() -> None:
    assert require_broker("BTC@ibkr", "ibkr") == "BTC@ibkr"
    assert require_broker("BTC", "ibkr") == "BTC", "an unqualified key is not refused"
    with pytest.raises(ValueError, match="qualified for broker 'etoro'"):
        require_broker("BTC@etoro", "ibkr")


def test_the_venue_rules_apply_to_the_base_and_preserve_the_qualifier() -> None:
    assert series_key("ENI@ibkr", "BVME") == "ENI.MI@ibkr"
    assert series_key("ENI.MI@ibkr", "BVME") == "ENI.MI@ibkr", "idempotent"
    assert series_key("BTC@ibkr", "SMART") == "BTC@ibkr"
    assert venue_of("ENI.MI@ibkr") == "MI"


def test_a_gateway_search_string_drops_the_local_tape_label() -> None:
    assert bare_ticker("ENI.MI@ibkr") == "ENI"
    assert bare_ticker("BTC@ibkr") == "BTC"


def test_a_cli_argument_folds_only_the_base() -> None:
    """M1: ``data preview|dl|query`` args are series keys, not ``str.upper()`` fodder.

    ``map(str.upper, symbols)`` turned ``btc@ibkr`` into ``BTC@IBKR``, which the
    grammar refuses and no row matches — the inline-argument path was unusable for
    a qualified tape. A bare ticker behaves exactly as before.
    """
    from src.data._shared import resolve_symbol_list

    assert resolve_symbol_list(("btc@ibkr",), ()).tickers == ("BTC@ibkr",)
    assert resolve_symbol_list(("eni.mi",), ()).tickers == ("ENI.MI",)
    assert resolve_symbol_list(("aapl", "btc@ibkr"), ()).tickers == (
        "AAPL",
        "BTC@ibkr",
    )


def test_a_cli_argument_with_an_unknown_broker_is_a_usage_error() -> None:
    """The grammar rejects it AT THE CLI EDGE, not as a crash in the query path."""
    import click

    from src.data._shared import resolve_symbol_list

    with pytest.raises(click.UsageError, match="unknown broker 'ETORO'"):
        resolve_symbol_list(("BTC@ETORO",), ())


def _universe_file(tmp_path, name: str, payload: dict) -> str:
    path = tmp_path / name
    path.write_text(json.dumps(payload))
    return str(path)


def test_universe_files_merge_and_dedupe(tmp_path) -> None:
    """Glob expansion passes several strategy configs; overlaps collapse once.

    Rule: -U files first, then path-like positionals, then bare tickers, each in
    the order given, de-duplicated keeping the first occurrence.
    """
    from src.data._shared import resolve_symbol_list

    first = _universe_file(tmp_path, "a.json", {"symbols": ["AAPL", "MSFT"]})
    second = _universe_file(tmp_path, "b.json", {"symbols": ["MSFT", "NVDA"]})

    assert resolve_symbol_list((), (first, second)) == SymbolRequest(
        tickers=("AAPL", "MSFT", "NVDA"), exchange=None
    )
    assert resolve_symbol_list((first, second), ()) == SymbolRequest(
        tickers=("AAPL", "MSFT", "NVDA"), exchange=None
    )
    assert resolve_symbol_list(("nvda", first), ()) == SymbolRequest(
        tickers=("AAPL", "MSFT", "NVDA"), exchange=None
    )


def test_a_single_universe_file_is_unchanged(tmp_path) -> None:
    from src.data._shared import resolve_symbol_list

    only = _universe_file(
        tmp_path, "one.json", {"symbols": ["eni.mi"], "exchange": "bvme"}
    )
    assert resolve_symbol_list((), (only,)) == SymbolRequest(
        tickers=("ENI.MI",), exchange="BVME"
    )


@pytest.mark.parametrize("bad", ["missing.json", "strats/nope.json"])
def test_a_path_like_token_must_load_as_a_universe(tmp_path, bad) -> None:
    """A nonexistent path is a usage error naming it, never a ticker lookup."""
    import click

    from src.data._shared import resolve_symbol_list

    path = str(tmp_path / bad)
    with pytest.raises(click.UsageError, match=path.replace("/", r"/")):
        resolve_symbol_list((path,), ())
    with pytest.raises(click.UsageError, match=path.replace("/", r"/")):
        resolve_symbol_list((), (path,))


def test_conflicting_exchanges_across_files_are_a_usage_error(tmp_path) -> None:
    """One run has one venue: two files disagreeing must be refused by name."""
    import click

    from src.data._shared import resolve_symbol_list

    mi = _universe_file(
        tmp_path, "mi.json", {"symbols": ["eni.mi"], "exchange": "BVME"}
    )
    lon = _universe_file(
        tmp_path, "lon.json", {"symbols": ["vod.l"], "exchange": "LSE"}
    )
    with pytest.raises(click.UsageError, match="conflicting exchanges") as excinfo:
        resolve_symbol_list((mi, lon), ())
    assert mi in str(excinfo.value)
    assert lon in str(excinfo.value)
    assert "BVME" in str(excinfo.value)
    assert "LSE" in str(excinfo.value)


def test_no_symbols_and_no_universe_is_a_usage_error() -> None:
    import click

    from src.data._shared import resolve_symbol_list

    with pytest.raises(click.UsageError, match="provide SYMBOLS or --universe"):
        resolve_symbol_list((), ())
