"""The ticker grammar: ``<BASE>[@<broker>]``, and what it refuses.

The qualifier exists for ONE reason — two brokers quoting the same name on tapes
whose numbers are not comparable — so the tests are about the boundaries where a
silently-normalised key would mislabel a tape: unknown broker, wrong case, two
separators, empty base. A key that passes is checked for what it does NOT do
(drop or case-fold the qualifier), and the venue helpers are checked for treating
the qualifier as transparent.
"""

from __future__ import annotations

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

    assert resolve_symbol_list(("btc@ibkr",), None).tickers == ("BTC@ibkr",)
    assert resolve_symbol_list(("eni.mi",), None).tickers == ("ENI.MI",)
    assert resolve_symbol_list(("aapl", "btc@ibkr"), None).tickers == (
        "AAPL",
        "BTC@ibkr",
    )


def test_a_cli_argument_with_an_unknown_broker_is_a_usage_error() -> None:
    """The grammar rejects it AT THE CLI EDGE, not as a crash in the query path."""
    import click

    from src.data._shared import resolve_symbol_list

    with pytest.raises(click.UsageError, match="unknown broker 'ETORO'"):
        resolve_symbol_list(("BTC@ETORO",), None)
