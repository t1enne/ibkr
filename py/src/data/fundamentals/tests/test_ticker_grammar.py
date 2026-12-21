"""Fundamentals honours the ticker grammar: qualified keys never reach SEC.

SEC CIKs are issuer-level and keyed by the bare ticker, so a broker-qualified
series (``BTC@etoro``) must be skipped with an explicit reason instead of being
folded to its base and pasting a same-named issuer's financials onto another
tape. Bare keys still fold through the grammar (``aapl`` -> ``AAPL``), and the
cache filename mapping round-trips a qualified key through the reader.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from src.data.fundamentals import dl as dl_mod
from src.data.fundamentals import sec_client
from src.data.fundamentals.dl import is_sec_listed
from src.data.fundamentals.normalize import sec_payload_to_rows
from src.data.fundamentals.types import (
    FundamentalsDownloadRequest,
    SecFetchConfig,
)


def _no_http_client() -> httpx.Client:
    """An httpx client whose transport fails if any request is attempted."""

    def _fail(request: httpx.Request) -> httpx.Response:
        raise AssertionError("SEC was contacted")

    return httpx.Client(transport=httpx.MockTransport(_fail))


def test_is_sec_listed_rejects_a_qualified_key() -> None:
    assert not is_sec_listed("BTC@etoro")
    assert not is_sec_listed("BTC@ibkr")


def test_partition_keeps_qualified_separate_and_upper_bases(monkeypatch) -> None:
    monkeypatch.setattr(dl_mod, "_stored_market", lambda _symbol: None)

    asked, foreign, qualified = dl_mod._sec_listed_symbols(
        ["aapl", "BTC@etoro", "eni.mi", "BTC@ibkr"]
    )

    assert asked == ["AAPL"]
    assert foreign == ["ENI.MI"]
    assert qualified == ["BTC@etoro", "BTC@ibkr"]


@pytest.mark.asyncio
async def test_download_skips_qualified_with_a_reason_and_zero_requests(
    monkeypatch,
) -> None:
    submitted: list[str] = []

    async def _fetch(symbols: list[str], config: object) -> dict[str, object]:
        submitted.extend(symbols)
        return {}

    monkeypatch.setattr(dl_mod, "_stored_market", lambda _symbol: None)
    monkeypatch.setattr(dl_mod, "download_fundamentals", _fetch)
    monkeypatch.setattr(dl_mod, "bootstrap", lambda: None)
    lines: list[str] = []
    monkeypatch.setattr(dl_mod.click, "echo", lambda msg, err=False: lines.append(msg))

    recaps = await dl_mod.download(FundamentalsDownloadRequest(("aapl", "BTC@etoro")))

    assert submitted == ["AAPL"]
    assert [r.symbol for r in recaps] == ["AAPL"]
    assert any("Skipped (qualified ticker): 1 (BTC@etoro)" in line for line in lines)


@pytest.mark.asyncio
async def test_download_reports_ifrs_only_as_unsupported_not_not_found(
    monkeypatch,
) -> None:
    async def _fetch(symbols: list[str], config: object) -> dict[str, object]:
        return {symbol: {"facts": {"ifrs-full": {"Assets": {}}}} for symbol in symbols}

    monkeypatch.setattr(dl_mod, "_stored_market", lambda _symbol: None)
    monkeypatch.setattr(dl_mod, "download_fundamentals", _fetch)
    monkeypatch.setattr(dl_mod, "bootstrap", lambda: None)
    lines: list[str] = []
    monkeypatch.setattr(dl_mod.click, "echo", lambda msg, err=False: lines.append(msg))

    recaps = await dl_mod.download(FundamentalsDownloadRequest(("AZN",)))

    assert [r.rows for r in recaps] == [0]
    assert any("Unsupported (IFRS-only): 1 (AZN)" in line for line in lines)
    assert not any("Not found" in line for line in lines)


def test_payload_rows_keep_a_qualified_ticker_verbatim() -> None:
    payload = {
        "facts": {
            "us-gaap": {
                "Assets": {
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
            }
        }
    }
    rows = sec_payload_to_rows("btc@etoro", payload)
    assert rows
    assert all(row.ticker == "BTC@etoro" for row in rows)


def test_cik_for_ticker_folds_bare_lowercase_and_refuses_qualified(
    tmp_path: Path,
) -> None:
    directory = sec_client.cache_dir(tmp_path)
    (directory / "company_tickers.json").write_text(
        json.dumps({"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple"}})
    )

    assert sec_client.cik_for_ticker("aapl", SecFetchConfig(cache=directory)) == (
        "0000320193"
    )
    with pytest.raises(ValueError, match="broker-qualified"):
        sec_client.cik_for_ticker("BTC@etoro", SecFetchConfig(cache=directory))


@pytest.mark.asyncio
async def test_download_fundamentals_skips_qualified_without_fetch(monkeypatch) -> None:
    calls: list[str] = []

    def _fetch(ticker: str, config: object) -> dict[str, str]:
        calls.append(ticker)
        return {"ticker": ticker}

    monkeypatch.setattr(sec_client, "fetch_companyfacts", _fetch)

    out = await sec_client.download_fundamentals(
        ["aapl", "BTC@etoro"], SecFetchConfig(batch_delay_s=0.0)
    )

    assert calls == ["AAPL"]
    assert out == {"AAPL": {"ticker": "AAPL"}}


def test_cache_filename_round_trips_for_a_qualified_key(tmp_path: Path) -> None:
    payload = {"facts": {"dei": {}}}
    directory = sec_client.cache_dir(tmp_path)
    path = sec_client._cache_path(directory, "btc@etoro")
    assert path.name == "BTC@etoro.json"
    sec_client._write_cache(path, payload)

    with _no_http_client() as client:
        out = sec_client.fetch_companyfacts(
            "btc@etoro", SecFetchConfig(cache=directory, client=client)
        )

    assert out == payload


def test_fetch_companyfacts_qualified_cache_miss_never_hits_network(
    tmp_path: Path,
) -> None:
    with (
        _no_http_client() as client,
        pytest.raises(ValueError, match="broker-qualified"),
    ):
        sec_client.fetch_companyfacts(
            "BTC@etoro", SecFetchConfig(cache=tmp_path, client=client)
        )
