"""Shared etoro test wiring: respx over P0 fixtures + a temp data DB.

The respx router serves the captured demo bodies; POST/DELETE routes are
recorded (never served success-by-default) so "zero POSTs" is an assertion,
not an eyeball. The moving-state requirement is P2's fake; P1's fake only
reads. The ledger is a temp sqlite; the data DB is a temp file with the
real ``broker_symbol`` DDL from ``data_0004``'s helpers.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import httpx
import peewee
import pytest
import respx
from httpx import Response

from src.db.models.broker_symbol import (
    create_broker_symbol_table,
    ensure_broker_symbol_indexes,
)
from src.live.adapters.etoro.seed import SeedRow
from src.live.ledger import SqliteLedger
from src.live.types import LiveConfig

FIXTURES = Path(__file__).parent / "fixtures"
BASE = "https://public-api.etoro.com/api/v1"


CFG = LiveConfig(
    strategy_type="momo_breadth_div",
    symbols=("SPY",),
    initial_capital=100_000.0,
    strategy_params={},
    bars=("1h", "1d"),
    warmup="120d",
)


def fixture_body(name: str) -> tuple[int, object]:
    """A captured fixture's ``(status, body)`` pair."""
    doc = json.loads((FIXTURES / name).read_text())
    return int(doc["status"]), doc["body"]


class RecordingRouter(respx.MockRouter):
    """A MockRouter recording every POST/DELETE request into ``posts``."""

    def __init__(
        self,
        *,
        assert_all_called: bool = True,
        assert_all_mocked: bool = True,
        base_url: str | None = None,
    ) -> None:
        super().__init__(
            assert_all_called=assert_all_called,
            assert_all_mocked=assert_all_mocked,
            base_url=base_url,
        )
        self.posts: list[object] = []


@pytest.fixture()
def router() -> Iterator[RecordingRouter]:
    """respx router with every POST/DELETE recorded into ``router.posts``."""
    posts: list[object] = []

    def _handler(request: object) -> Response:
        posts.append(request)
        return Response(599)  # never a fill: a POST here is a test failure

    with RecordingRouter(assert_all_called=False) as entered:
        mock = cast("RecordingRouter", entered)
        mock.posts = posts
        mock.post(url__regex=".*").mock(side_effect=_handler)
        mock.delete(url__regex=".*").mock(side_effect=_handler)
        yield mock


def serve_portfolio(router: RecordingRouter, name: str = "portfolio_demo.json") -> None:
    """Serve one captured portfolio body at the demo endpoint."""
    status, body = fixture_body(name)
    router.get(f"{BASE}/trading/info/demo/portfolio").mock(
        return_value=Response(status, json=body)
    )


def serve_search_and_instruments(router: RecordingRouter) -> None:
    """Serve the captured per-ticker search + instruments-metadata bodies."""
    search = json.loads((FIXTURES / "search.json").read_text())
    assert isinstance(search, dict)
    for ticker, doc in search.items():
        router.get(
            f"{BASE}/market-data/search", params={"internalSymbolFull": ticker}
        ).mock(return_value=Response(int(doc["status"]), json=doc["body"]))
    status, body = fixture_body("instruments.json")
    router.get(f"{BASE}/market-data/instruments").mock(
        return_value=Response(status, json=body)
    )


def _num(value: object) -> float:
    return float(value) if isinstance(value, (int, float)) else 0.0


class MovingBroker:
    """Moving-state respx fake (AGENTS rule): POSTs mutate served portfolio.

    ``post_mode``: fill (position appears), queue (ordersForOpen only, the
    captured closed-market shape), ambiguous_fill (transport error after
    the fill landed), ambiguous_none (transport error, nothing landed),
    reject (definitive 400 errorCode). Search/instruments serve a row
    carrying the P1-hypothesised tradability fields — UNPROVEN field
    names, fake-only; the captured instruments.json pin (live-shaped,
    field-free) separately proves the resolver fails closed on real data.
    """

    def __init__(self, post_mode: str = "fill", *, search_status: int = 200) -> None:
        self.post_mode = post_mode
        self.search_status = search_status
        self.positions: list[dict[str, object]] = []
        self.queued: list[dict[str, object]] = []
        self.portfolio_reads = 0
        self.flat_reads_after_open = 0
        self._flat_shown = 0
        #: After an open's lot becomes visible, serve it WITHOUT SL/TP for the
        #: first ``attach_lag_reads`` portfolio reads (inline bracket lag).
        self.attach_lag_reads = 0
        self._attach_lag_shown = 0
        #: FIFO HTTP statuses for portfolio reads; empty -> 200. Lets a test
        #: fail one settle read mid-poll without wedging the whole route.
        self.next_statuses: list[int] = []
        #: portfolio_reads ordinal observed at each POST: equal values across a
        #: batch pin that every POST landed before the first reconcile read.
        self.post_read_counts: list[int] = []
        self.next_pid = 920000001
        self.next_oid = 410000001
        self.open_price = 500.0
        self.attach_rates = True
        self.delete_mode = "ok"
        #: ticker -> (isBuyEnabled, isDelisted) for metadata-field searches;
        #: default passes, None omits both flags (fail-closed gate case).
        self.short_meta: dict[str, tuple[bool, bool] | None] = {}
        #: HTTP status for metadata-field search responses (fail-closed probe).
        self.metadata_status = 200
        #: instrumentID -> instrumentTypeID the fake instruments read serves.
        #: ``None`` omits the field ("unknown type" case); a str pins the
        #: stringified-id path. The price guard (spec §B.9(f)) reads it.
        self.types_by_id: dict[int, int | str | None] = {3000: 6, 3006: 6}
        self.rates_by_id: dict[int, tuple[float, float]] = {
            3000: (510.0, 511.0),
            3006: (510.0, 511.0),
        }

    def _portfolio_response(self) -> Response:
        status = self.next_statuses.pop(0) if self.next_statuses else 200
        if status != 200:
            self.portfolio_reads += 1
            return Response(status, json={"errorCode": "X"})
        return Response(200, json=self.portfolio_body())

    def portfolio_body(self) -> dict[str, object]:
        self.portfolio_reads += 1
        # Delayed visibility (capture lag): after an open, serve flat for
        # the first ``flat_reads_after_open`` reads, then the real lots.
        shown = self.positions
        if shown and self._flat_shown < self.flat_reads_after_open:
            self._flat_shown += 1
            shown = []
        elif shown and self._attach_lag_shown < self.attach_lag_reads:
            self._attach_lag_shown += 1
            shown = [
                {**pos, "stopLossRate": 0.0, "takeProfitRate": 0.0} for pos in shown
            ]
        return {
            "clientPortfolio": {
                "positions": shown,
                "mirrors": [],
                "credit": 129895.04,
                "orders": [],
                "stockOrders": [],
                "entryOrders": [],
                "exitOrders": [],
                "ordersForOpen": self.queued,
                "ordersForClose": [],
                "ordersForCloseMultiple": [],
                "bonusCredit": 0.0,
            }
        }

    def _order_row(self, body: dict[str, object]) -> dict[str, object]:
        units = _num(body.get("AmountInUnits", 0))
        return {
            "instrumentID": body.get("InstrumentID"),
            "amount": units * self.open_price,
            "amountInUnits": units,
            "isBuy": body.get("IsBuy", True),
            "leverage": 1,
            "stopLossRate": body.get("StopLossRate", 0.0),
            "takeProfitRate": body.get("TakeProfitRate", 0.0),
            "isTslEnabled": False,
            "mirrorID": 0,
            "totalExternalCosts": 1.06,
            "lotCount": 1.0,
            "orderID": self.next_oid,
            "orderType": 18,
            "statusID": 1,
            "CID": 0,
        }

    def _apply_open(self, body: dict[str, object]) -> dict[str, object]:
        self._flat_shown = 0
        self._attach_lag_shown = 0
        row = self._order_row(body)
        self.next_oid += 1
        if self.post_mode == "queue":
            self.queued.append(row)
            return row
        units = _num(body.get("AmountInUnits", 0))
        if self.post_mode == "partial":
            units *= 0.5
        rates = body if self.attach_rates else {}
        # Position rows carry 2-dp rates (captured open_armed_response echo is
        # exact, portfolio_executed_armed position row is broker-rounded).
        self.positions.append(
            {
                "positionID": self.next_pid,
                "instrumentID": body.get("InstrumentID"),
                "isBuy": body.get("IsBuy", True),
                "amount": units * self.open_price,
                "leverage": 1,
                "openRate": self.open_price,
                "units": units,
                "takeProfitRate": round(_num(rates.get("TakeProfitRate")), 2),
                "stopLossRate": round(_num(rates.get("StopLossRate")), 2),
            }
        )
        self.next_pid += 1
        return row

    _router: RecordingRouter

    def install(self, router: RecordingRouter) -> None:
        """Route portfolio/search/instruments + moving POST/DELETE handlers.

        The shared router fixture's catch-all POST/DELETE (599 + record)
        was registered first and respx matches in registration order, so
        it is moved to the end here; these handlers record into
        ``router.posts`` themselves (same assertion surface as P1).
        """
        self._router = router
        catchall = [
            (i, r)
            for i, r in enumerate(router.routes)
            if "re.compile('.*')" in str(r.pattern)
        ]
        for i, _route in reversed(catchall):
            router.routes._routes.pop(i)
        router.get(f"{BASE}/trading/info/demo/portfolio").mock(
            side_effect=lambda req: self._portfolio_response()
        )
        search_doc = json.loads((FIXTURES / "search.json").read_text())
        by_ticker = {t: d["body"] for t, d in search_doc.items() if isinstance(d, dict)}
        ids = {
            t: next(
                i["instrumentId"]
                for i in b["items"]
                if i.get("internalSymbolFull") == t
            )
            for t, b in by_ticker.items()
            if any(i.get("internalSymbolFull") == t for i in b["items"])
        }

        def _search(request: httpx.Request) -> Response:
            if self.search_status != 200:
                return Response(self.search_status, json={"errorCode": "X"})
            ticker = request.url.params.get("internalSymbolFull", "")
            body = by_ticker.get(ticker) or {"items": []}
            fields = request.url.params.get("fields", "")
            if "isBuyEnabled" in fields or "isDelisted" in fields:
                if self.metadata_status != 200:
                    return Response(self.metadata_status, json={"errorCode": "X"})
                meta = self.short_meta.get(ticker, (True, False))
                if meta is not None:
                    body = {
                        **body,
                        "items": [
                            {
                                **item,
                                "isBuyEnabled": meta[0],
                                "isDelisted": meta[1],
                            }
                            for item in body.get("items", [])
                            if isinstance(item, dict)
                        ],
                    }
            return Response(200, json=body)

        router.get(f"{BASE}/market-data/search").mock(side_effect=_search)
        router.get(f"{BASE}/market-data/instruments/rates").mock(
            side_effect=lambda req: Response(
                200,
                json={
                    "rates": [
                        {"instrumentID": iid, "bid": bid, "ask": ask}
                        for iid, (bid, ask) in sorted(self.rates_by_id.items())
                    ]
                },
            )
        )

        def _instruments(request: httpx.Request) -> Response:
            wanted = request.url.params.get("instrumentIds", "")
            rows = [
                {
                    "instrumentID": int(i),
                    "symbolFull": t,
                    "instrumentDisplayName": t,
                    "quoteCurrency": "USD",
                    "supportsByUnits": True,
                    # Absent (not null) when unmapped-to-None: the real wire
                    # shape drops unknown fields entirely.
                    **(
                        {}
                        if self.types_by_id.get(int(i), 6) is None
                        else {"instrumentTypeID": self.types_by_id.get(int(i), 6)}
                    ),
                }
                for t, i in ids.items()
                if str(i) == wanted
            ]
            return Response(200, json={"instrumentDisplayDatas": rows})

        router.get(f"{BASE}/market-data/instruments").mock(side_effect=_instruments)
        router.post(f"{BASE}/trading/execution/demo/market-open-orders/by-units").mock(
            side_effect=self._open
        )
        router.post(
            url__regex=f"{BASE}/trading/execution/demo/market-close-orders/positions/.*"
        ).mock(side_effect=self._close)
        router.delete(
            url__regex=f"{BASE}/trading/execution/demo/market-open-orders/.*"
        ).mock(side_effect=self._cancel)
        for _i, route in catchall:
            router.routes.add(route)

    def _open(self, request: httpx.Request) -> Response:

        self._router.posts.append(request)
        self.post_read_counts.append(self.portfolio_reads)

        body = json.loads(request.content.decode())
        if self.post_mode == "reject":
            return Response(400, json={"errorCode": "Bad", "errorMessage": "no"})
        row = (
            self._apply_open(body)
            if self.post_mode != "ambiguous_none"
            else self._order_row(body)
        )
        if self.post_mode.startswith("ambiguous"):
            raise httpx.ConnectError("boom", request=request)
        return Response(200, json={"orderForOpen": row, "token": "d"})

    def _close(self, request: httpx.Request) -> Response:
        self._router.posts.append(request)
        pid = int(request.url.path.rsplit("/", 1)[-1])
        body = json.loads(request.content.decode())
        for pos in list(self.positions):
            if pos["positionID"] == pid:
                deduct = body.get("UnitsToDeduct")
                if deduct is None:
                    self.positions.remove(pos)
                else:
                    pos["units"] = _num(pos["units"]) - _num(deduct)
        return Response(200, json={"token": "d"})

    def _cancel(self, request: httpx.Request) -> Response:
        self._router.posts.append(request)
        oid = int(request.url.path.rsplit("/", 1)[-1])
        if self.delete_mode != "ambiguous_present":
            self.queued = [q for q in self.queued if q["orderID"] != oid]
        if self.delete_mode.startswith("ambiguous"):
            raise httpx.ConnectError("boom", request=request)
        return Response(200, json={"token": "d"})


@pytest.fixture()
def data_db(tmp_path: Path) -> Path:
    """A temp data DB: symbol/candle stubs + real broker_symbol DDL/indexes."""
    path = tmp_path / "data.sqlite"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE symbol (conid INTEGER PRIMARY KEY, ticker TEXT NOT NULL,"
        " name TEXT, market TEXT NOT NULL, currency TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE candle (conid INTEGER NOT NULL, ticker TEXT NOT NULL,"
        " timestamp INTEGER NOT NULL, open REAL, high REAL, low REAL,"
        " close REAL, volume REAL)"
    )
    database = peewee.SqliteDatabase(str(path))
    create_broker_symbol_table(database)
    ensure_broker_symbol_indexes(database)
    conn.close()
    return path


def seed_symbol_row(data_db: Path, ticker: str, conid: int = 1) -> None:
    """Insert one symbol row (the seed tool's orphan-check input)."""
    conn = sqlite3.connect(data_db)
    conn.execute(
        "INSERT INTO symbol VALUES (?, ?, NULL, 'SMART', 'USD')", (conid, ticker)
    )
    conn.commit()
    conn.close()


def seed_broker_row(data_db: Path, row: SeedRow) -> None:
    """Insert one broker_symbol row directly (test setup, not the seed tool)."""
    conn = sqlite3.connect(data_db)
    conn.execute(
        "INSERT INTO broker_symbol VALUES (?, ?, ?, 't', ?)",
        (row.broker, row.ticker, row.broker_id, row.source),
    )
    conn.commit()
    conn.close()


@dataclass(frozen=True)
class EtoroEnv:
    """The three per-test fixtures every etoro suite needs together.

    Bundled so a parametrized test keeps ≤3 parameters: a case axis plus this
    one environment, never the three fixtures AND the case axis.
    """

    tmp_path: Path
    data_db: Path
    router: RecordingRouter


@pytest.fixture()
def env(tmp_path: Path, data_db: Path, router: RecordingRouter) -> EtoroEnv:
    """The temp dir, its data DB and its recording router as one frozen value."""
    return EtoroEnv(tmp_path=tmp_path, data_db=data_db, router=router)


@dataclass(frozen=True)
class AdapterOpts:
    """The knobs a test varies when it builds the fixture adapter."""

    dry_run: bool = False
    allow_oth: bool = False
    ledger: SqliteLedger | None = None


def broker_rows(data_db: Path) -> list[tuple[object, ...]]:
    """Every broker_symbol row, for zero-write assertions on DB contents."""
    conn = sqlite3.connect(data_db)
    try:
        return conn.execute(
            "SELECT broker, ticker, broker_id, updated_at, source "
            "FROM broker_symbol ORDER BY broker, ticker"
        ).fetchall()
    finally:
        conn.close()
