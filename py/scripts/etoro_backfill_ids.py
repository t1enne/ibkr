#!/usr/bin/env python3
"""Backfill eToro ``broker_symbol`` ids for every symbol in the data DB.

Read-only against the DB: resolves each ``symbol.ticker`` that has no
``broker_symbol`` row for broker ``etoro`` via the eToro public market-data
API (exact ``internalSymbolFull`` match, then the ``symbolFull`` instruments
anchor) and writes a reviewed seed file for
``src.live.adapters.etoro.seed``. Apply it with:

    uv run python -m src.live.adapters.etoro.seed <seed.json> --db ../data/ibkr.db --apply

Rows are written with source ``search:<UTC date>`` (the auto-resolve source);
``capture:`` rows stay untouched (source strength is enforced by the seed tool).

Usage:
    uv run python scripts/etoro_backfill_ids.py [--db PATH] [--out seed.json]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.live.adapters.etoro.adapter import (
    _INSTRUMENTS,
    EtoroClient,
    EtoroError,
    parse_instrument_row,
    parse_search_exact,
)

CONCURRENCY = 3
RETRIES = 5


def _match(body: Mapping[str, object], ticker: str) -> str | None:
    """The id for *ticker*: exact internalSymbolFull, else ``<ticker>.US``.

    The eToro search API returns ``internalSymbolFull`` exactly: US listings
    are either bare (AAPL, XEL) or carry a ``.US`` suffix (ADI.US, VT.US).
    Routed exchange listings use their own suffix (A2A.MI). Other listing
    variants (``.RTH``/``.EUR``/``.24-7``) are never accepted.
    """
    exact = parse_search_exact(body, ticker)
    if exact is not None:
        return exact
    if "." in ticker:
        return None
    want = f"{ticker}.US"
    items = body.get("items") if isinstance(body, dict) else None
    if not isinstance(items, list):
        return None
    hits = [
        str(item.get("instrumentId"))
        for item in items
        if isinstance(item, dict) and item.get("internalSymbolFull") == want
    ]
    return hits[0] if len(hits) == 1 else None


async def _search(
    client: EtoroClient, sem: asyncio.Semaphore, ticker: str
) -> tuple[str, str | None, str]:
    async with sem:
        for attempt in range(RETRIES):
            try:
                body = await client.search(ticker)
                return ticker, _match(body, ticker), ""
            except EtoroError as exc:
                if exc.kind in ("rate_limit", "transport") and attempt < RETRIES - 1:
                    await asyncio.sleep(4 * 2**attempt)
                    continue
                return ticker, None, f"{exc.kind}: {exc.message}"
    return ticker, None, "retries exhausted"


async def _verify(
    client: EtoroClient, found: dict[str, str]
) -> tuple[dict[str, str], dict[str, str]]:
    """Keep only ids whose instruments row has symbolFull == ticker."""
    ok: dict[str, str] = {}
    bad: dict[str, str] = {}
    items = list(found.items())
    for start in range(0, len(items), 50):
        chunk = items[start : start + 50]
        ids = ",".join(bid for _, bid in chunk)
        for attempt in range(RETRIES):
            body: Mapping[str, object] = {}
            try:
                body = await client.get_json(
                    _INSTRUMENTS,
                    {"instrumentIds": ids, "fields": "instrumentId,symbolFull"},
                )
                break
            except EtoroError as exc:
                if exc.kind in ("rate_limit", "transport") and attempt < RETRIES - 1:
                    await asyncio.sleep(4 * 2**attempt)
                    continue
                print(f"verify chunk failed: {exc.message}", file=sys.stderr)
                break
        for ticker, bid in chunk:
            row = parse_instrument_row(body, bid) if body else None
            sym = None
            if row is not None:
                sym = row.get("symbolFull", row.get("SymbolFull"))
            if sym == ticker or sym == f"{ticker}.US":
                ok[ticker] = bid
            else:
                bad[ticker] = f"symbolFull={sym!r}"
    return ok, bad


async def run(db_path: Path, out_path: Path) -> int:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        all_tickers = [
            r[0] for r in conn.execute("SELECT ticker FROM symbol ORDER BY ticker")
        ]
        have = {
            r[0]
            for r in conn.execute(
                "SELECT ticker FROM broker_symbol WHERE broker = 'etoro'"
            )
        }
    finally:
        conn.close()
    todo = [t for t in all_tickers if t not in have]
    print(
        f"symbols={len(all_tickers)} already_mapped={len(all_tickers) - len(todo)} to_resolve={len(todo)}"
    )

    client = EtoroClient.from_env()
    sem = asyncio.Semaphore(CONCURRENCY)
    results = await asyncio.gather(*(_search(client, sem, t) for t in todo))

    found: dict[str, str] = {}
    unresolved: list[str] = []
    errors: dict[str, str] = {}
    for ticker, bid, err in results:
        if err:
            errors[ticker] = err
        elif bid is None:
            unresolved.append(ticker)
        else:
            found[ticker] = bid

    ok, bad = await _verify(client, found)

    source = f"search:{datetime.now(UTC).date().isoformat()}"
    seed = [
        {"broker": "etoro", "ticker": t, "broker_id": bid, "source": source}
        for t, bid in sorted(ok.items())
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(seed, indent=2) + "\n")
    report = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "symbols": len(all_tickers),
        "already_mapped": len(all_tickers) - len(todo),
        "resolved": len(ok),
        "unresolved": unresolved,
        "verify_failed": bad,
        "errors": errors,
        "seed_file": str(out_path),
    }
    report_path = out_path.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    print(
        f"resolved={len(ok)} unresolved={len(unresolved)} "
        f"verify_failed={len(bad)} errors={len(errors)}"
    )
    for label, rows in (
        ("unresolved", unresolved),
        ("verify_failed", bad),
        ("errors", errors),
    ):
        if rows:
            print(f"-- {label} --")
            if isinstance(rows, dict):
                for k, v in rows.items():
                    print(f"  {k}: {v}")
            else:
                print("  " + " ".join(rows))
    print(f"seed: {out_path}\nreport: {report_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--db",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "ibkr.db",
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    return asyncio.run(run(args.db, args.out))


if __name__ == "__main__":
    sys.exit(main())
