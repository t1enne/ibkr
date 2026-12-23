"""Fundamentals honours the ticker grammar: qualified keys never reach SEC."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from src.data.fundamentals import dl as dl_mod
from src.data.fundamentals import sec_client
from src.data.fundamentals.normalize import sec_payload_to_rows
from src.data.fundamentals.types import (
    FundamentalsDownloadRequest,
    SecFetchConfig,
)


def _no_http_client() -> httpx.Client:
    def _fail(request: httpx.Request) -> httpx.Response:
        raise AssertionError("SEC was contacted")

    return httpx.Client(transport=httpx.MockTransport(_fail))


def test_payload_rows_keep_a_qualified_ticker_verbatim() -> None:
    fact = {"end": "2024-03-31", "val": 5.0, "form": "10-Q", "filed": "2024-05-01"}
    payload = {"facts": {"us-gaap": {"Assets": {"units": {"USD": [fact]}}}}}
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
async def test_download_fundamentals_skips_qualified_without_fetch(
    tmp_path: Path,
) -> None:
    cache = sec_client.cache_dir(tmp_path)
    payload = {"facts": {"dei": {}}}
    (cache / "AAPL.json").write_text(json.dumps(payload))

    out = await sec_client.download_fundamentals(
        ["aapl", "BTC@etoro"], SecFetchConfig(batch_delay_s=0.0, cache=cache)
    )

    assert out == {"AAPL": payload}
    assert not (cache / "BTC@etoro.json").exists()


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


@pytest.mark.asyncio
async def test_qualified_and_ifrs_are_reported_as_skips_not_misses(
    tmp_path: Path, fund_db, capsys
) -> None:
    """Qualified keys are skipped explicitly; IFRS-only filers read unsupported."""
    del fund_db
    cache = sec_client.cache_dir(tmp_path / "cache")
    (cache / "AZN.json").write_text(
        json.dumps({"facts": {"ifrs-full": {"Assets": {}}}})
    )

    recaps = await dl_mod.download(
        FundamentalsDownloadRequest(
            ("azn", "BTC@etoro"),
            fetch=SecFetchConfig(cache=cache, batch_delay_s=0.0),
        )
    )

    assert [r.rows for r in recaps] == [0]
    err = capsys.readouterr().err
    assert "Unsupported (IFRS-only): 1 (AZN)" in err
    assert "Skipped (qualified ticker): 1 (BTC@etoro)" in err
    assert "Not found" not in err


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
