"""eToro adapter (P2): demo-only placement behind capture-proven shapes.

Sim-shape (``account_filtered``): ``read_book`` is one demo-portfolio GET,
SCOPED to the lots this scope's own fill fold owns (the demo account is SHARED
between scopes, so foreign pids are dropped — they are never this scope's
book); it writes no live-book row (so a dry run places nothing). It MAY persist
a MISSING ``broker_symbol`` mapping in the data DB when a position's
instrumentID is unmapped — resolved through ``client.instruments`` and validated
by the seed tool before persisting, so no ``ETORO#`` placeholder is ever booked.
A dry run resolves such an id IN MEMORY only and writes no ``broker_symbol`` row.
P2 capture
(2026-12-13, weekend): by-units POST -> ``{orderForOpen{orderID,...},token}``
(no positionId; market-closed orders queue in ``ordersForOpen[]`` and a
market-open DELETE cancels them). Post-P2 capture (2026-12-13) proved
per-trade lots on demo BTC, so ``read_book`` maps lots per pid with a
conservative SL/TP guard (Q3 partial-lift: wrong-side/>50%-away levels map
to ``None``; armed mismatches stay UNPROTECTED). Q5 was redesigned around
that capture: no metadata currency/tradability field exists (capture-
proven absent), so the resolver accepts iff the stored row's source is a
seed-legal shape AND live search/instruments triple-anchor agrees (§D.7).
A ticker with no stored mapping row stays Err-gated; a live cycle may
auto-mint only those verified `search:<date>` rows.
Closes resolve by pid only and never consult the resolver. The HTTP edge raises
:class:`EtoroError` only; adapter methods convert it at the boundary.
"""

from __future__ import annotations

import asyncio
import math
import os
import sqlite3
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

import httpx
import pandas as pd

from src.bt.exchange import execute_signal
from src.bt.portfolio.pure import cohort_cash_scale
from src.bt.state import ActionType, FillEvent, PortfolioState, Position
from src.data.ticker import base_of, normalise, require_broker
from src.db.models.broker_symbol import canonical_broker_id
from src.db.path import resolve_db_path
from src.exec.types import OrderType
from src.live.adapters.etoro.seed import (
    SOURCE_SHAPE,
    SeedRejected,
    SeedRow,
    apply_rows,
    validate_rows,
)
from src.live.book import (
    AccountBook,
    AccountLot,
    BookOwnership,
    BookSeed,
    PendingOpen,
    adapter_ownership,
    book_to_state,
    capital_seed,
    filters_by_owned,
    net_by_symbol,
    scope_lots,
    unexplained,
)
from src.live.capabilities import capabilities_of
from src.live.identity import OrderOutcome
from src.live.ledger import SqliteLedger
from src.live.pure import OrderResult, intent_to_signal, ref_candle, trade_signal
from src.live.result import Err, Ok, Result
from src.live.types import (
    AdapterBuildRequest,
    FeedError,
    LiveConfig,
    OrderIntent,
    PortfolioSnapshot,
    SignalSpec,
    exec_params_of,
    feed_error,
)

BASE_URL = "https://public-api.etoro.com/api/v1"
#: The label an eToro portfolio read carries (the API exposes no account id).
_ETORO_ACCOUNT = "eToro demo (no account id exposed)"
_SEARCH = "/market-data/search"
_INSTRUMENTS = "/market-data/instruments"
_RATES = "/market-data/instruments/rates"
_PROBE_TS = cast("pd.Timestamp", pd.Timestamp(0))
#: Kinds meaning "the POST may have landed" — settle by re-read, never retry.
_AMBIGUOUS_KINDS = frozenset({"transport", "bad_fixture", "rate_limit", "unresolved"})
_SEARCH_FIELDS = "instrumentId,internalSymbolFull,displayname"
#: Short preflight asks for the only tradability flags the API exposes.
_METADATA_FIELDS = "instrumentId,internalSymbolFull,displayname,isBuyEnabled,isDelisted"
_FLAT_QTY_EPS = 1e-9
#: One tick of eToro's 2-dp rate grid: stopLossRate/takeProfitRate are stored
#: rounded to 2 decimals, so a raw computed level sent in the open body comes
#: back up to one tick away (live WDAY: sent 142.26041107859726, read back
#: 142.27, Δ0.0096). Attach verification tolerates at most this tick, never
#: more, so a genuinely different level still fails closed.
_BROKER_RATE_TOL = 0.01
#: Bounded GET-only settle poll (spec §B.8): reads at 0, 0.5, 1.5, 3.5, 6.5,
#: 9.5, 12s — capture lag evidence ~6-10s. Tests inject a no-op ``_sleep_fn``.
_SETTLE_DELAYS_S = (0.5, 1.0, 2.0, 3.0, 3.0, 2.5)
#: Batched open reconcile: exactly FIVE GET-only reads — one immediate, then
#: one per backoff delay (1, 2, 4, 8s => reads at 0, 1, 3, 7, 15s). eToro
#: attaches inline SL/TP seconds AFTER the lot appears (2026-12-21 demo
#: AUDC/IONS shorts), so a single read raced to a false UNPROTECTED; bounded
#: to ~15s so genuinely absent levels still fail closed. Tests inject a
#: no-op ``_sleep_fn`` on the adapter — never sleep real time.
_RECONCILE_BACKOFF_S = (1.0, 2.0, 4.0, 8.0)
#: Pre-POST price-sanity tolerance (docs/etoro-btc-tape-diagnosis.md §5c):
#: the DB close the engine sized off must sit within this relative distance
#: of the live broker mid, else the intent is a wrong-instrument sizing.
_PRICE_TOL_SESSION = 0.05
_PRICE_TOL_24_7 = 0.10
#: Crypto-class instrument types (24/7 quote, wider gap tolerance).
#: Type 10 comes from operator-captured demo metadata collected OUTSIDE this
#: tree (a BTC row); no fixture here proves that id, so treat the 10% band as
#: an observed heuristic, not a capture. `priceSource` is NOT a discriminator:
#: MTUM is type 6 with `priceSource "eToro"`, so the pairing does not hold.
#: An unproven/absent/non-numeric type keeps the strict session tolerance.
_CRYPTO_TYPE_IDS = frozenset({10})


async def _sleep(seconds: float) -> None:
    """Sleep seam for the settle poll: the adapter's default ``_sleep_fn``."""
    await asyncio.sleep(seconds)


@dataclass(frozen=True)
class _PollPlan[T]:
    """One bounded settle poll: the fold, its two transitions and delays."""

    state: T
    step: Callable[[T, Result[AccountBook, FeedError]], T]
    done: Callable[[T], bool]
    delays: tuple[float, ...]


@dataclass(frozen=True)
class EtoroError(Exception):
    """An eToro edge failure, before conversion to a ``FeedError`` value."""

    kind: str
    message: str


def _pick(body: Mapping[str, object], *names: str) -> object | None:
    """First present field among *names* (exact, then case-insensitive)."""
    for name in names:
        if name in body:
            return body[name]
    lowered = {key.lower(): value for key, value in body.items()}
    for name in names:
        if name.lower() in lowered:
            return lowered[name.lower()]
    return None


def _float(value: object) -> float | None:
    """A finite float for a wire number, else ``None`` (bools excluded)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _type_id(raw: object) -> int | None:
    """``instrumentTypeID`` as an int, stringified ids included.

    A ``"10"`` must not silently read as unknown: the fallback is the STRICT
    5% band, so dropping a stringified type would refuse legitimate crypto
    opens. Anything not numeric (``None``, a dict, ``"crypto"``) is unknown.
    """
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.isdigit():
            return int(stripped)
    return None


@dataclass(frozen=True)
class ParsedPosition:
    """One portfolio position mapped at the edge (pid already namespaced)."""

    position_id: str
    instrument_id: str
    ticker: str
    is_buy: bool
    units: float
    open_rate: float
    stop_loss: float | None
    take_profit: float | None


def _levels(
    raw: Mapping[str, object], *, is_buy: bool, open_rate: float
) -> tuple[float | None, float | None]:
    """``(stop_loss, take_profit)`` for one raw position, each level sanitised.

    Direction-aware sanity (Q3 partial-lift): a long SL sits below openRate
    and its TP above (short mirrored); equality counts as wrong-side. For a
    long, exactly 50% of openRate away is KEPT; strictly more drops to
    ``None`` (sentinel 0.01/0.21 vs a ~47957 openRate therefore maps to
    ``None``, while an armed broker-clamped level within 50% is kept as
    captured). For a short, >= 50% away drops because the captured unarmed
    short SL sentinel is 1.5 x openRate (``isNoStopLoss`` false).
    """

    def _level(value: object, *, is_stop: bool) -> float | None:
        number = _float(value)
        if number is None or number <= 0 or open_rate <= 0:
            return None
        if is_buy and is_stop and number >= open_rate:
            return None
        if is_buy and not is_stop and number <= open_rate:
            return None
        if not is_buy and is_stop and number <= open_rate:
            return None
        if not is_buy and not is_stop and number >= open_rate:
            return None
        distance = abs(number - open_rate)
        # Long keeps exactly 50% away (existing pin); a short drops >= 50%
        # because the captured unarmed short SL sentinel is 1.5 x openRate
        # (isNoStopLoss false), which sits exactly on that boundary.
        if distance > 0.5 * open_rate or (not is_buy and distance >= 0.5 * open_rate):
            return None
        return number

    return (
        _level(_pick(raw, "stopLossRate", "StopLossRate"), is_stop=True),
        _level(_pick(raw, "takeProfitRate", "TakeProfitRate"), is_stop=False),
    )


def parse_position(raw: object, reverse: Mapping[str, str]) -> ParsedPosition:
    """Map one skill-documented portfolio entry; any gap is ``bad_fixture``."""
    if not isinstance(raw, Mapping):
        raise EtoroError("bad_fixture", "portfolio position is not an object")
    pid = canonical_broker_id(_pick(raw, "positionID", "positionId"))
    iid = canonical_broker_id(_pick(raw, "instrumentID", "instrumentId"))
    units = _float(_pick(raw, "units", "Units"))
    open_rate = _float(_pick(raw, "openRate", "OpenRate"))
    is_buy = _pick(raw, "isBuy", "IsBuy")
    if pid is None or iid is None or units is None or open_rate is None:
        raise EtoroError("bad_fixture", f"position missing id/units/openRate: {raw!r}")
    if not isinstance(is_buy, bool):
        raise EtoroError("bad_fixture", f"position missing isBuy: {raw!r}")
    stop_loss, take_profit = _levels(raw, is_buy=is_buy, open_rate=open_rate)
    return ParsedPosition(
        position_id=f"etoro:{pid}",
        instrument_id=iid,
        ticker=reverse.get(iid, f"ETORO#{iid}"),
        is_buy=is_buy,
        units=abs(units),
        open_rate=open_rate,
        stop_loss=stop_loss,
        take_profit=take_profit,
    )


@dataclass(frozen=True)
class ParsedQueuedOrder:
    """One captured ``ordersForOpen[]`` row (closed-market pending open)."""

    order_id: str
    instrument_id: str
    is_buy: bool
    amount_in_units: float
    amount: float
    total_external_costs: float


def _root_book(body: Mapping[str, object]) -> Mapping[str, object]:
    root = _pick(body, "clientPortfolio", "ClientPortfolio")
    return body if not isinstance(root, Mapping) else root


def parse_queued_orders(
    body: Mapping[str, object],
) -> tuple[ParsedQueuedOrder, ...]:
    """Map captured ``ordersForOpen[]`` rows; malformed rows are skipped.

    Skipping (not failing) is safe here: a queued row is matched by bare
    ``orderID`` only, so an unparseable row can never be adopted as a fill.
    """
    raw = _pick(_root_book(body), "ordersForOpen", "OrdersForOpen")
    if not isinstance(raw, list):
        return ()
    out: list[ParsedQueuedOrder] = []
    for row in raw:
        if not isinstance(row, Mapping):
            continue
        oid = canonical_broker_id(_pick(row, "orderID", "orderId"))
        iid = canonical_broker_id(_pick(row, "instrumentID", "instrumentId"))
        units = _float(_pick(row, "amountInUnits", "AmountInUnits"))
        is_buy = _pick(row, "isBuy", "IsBuy")
        if oid is None or iid is None or units is None or not isinstance(is_buy, bool):
            continue
        out.append(
            ParsedQueuedOrder(
                order_id=oid,
                instrument_id=iid,
                is_buy=is_buy,
                amount_in_units=units,
                amount=_float(_pick(row, "amount", "Amount")) or 0.0,
                total_external_costs=_float(
                    _pick(row, "totalExternalCosts", "TotalExternalCosts")
                )
                or 0.0,
            )
        )
    return tuple(out)


def parse_portfolio(
    body: Mapping[str, object], reverse: Mapping[str, str]
) -> tuple[tuple[ParsedPosition, ...], float]:
    """Map a captured portfolio body to (positions, credit cash).

    An unknown ``instrumentID`` (no ``broker_symbol`` reverse row) is a
    ``bad_fixture`` Err for the whole read — never a silently dropped or
    ``ETORO#``-invented lot, so divergence/guards stay fail-closed.
    """
    book = _root_book(body)
    raw_positions = _pick(book, "positions", "Positions")
    cash = _float(_pick(book, "credit", "Credit"))
    if not isinstance(raw_positions, list) or cash is None:
        raise EtoroError("bad_fixture", "portfolio missing positions[] or credit")
    parsed = tuple(parse_position(raw, reverse) for raw in raw_positions)
    for pos in parsed:
        if pos.instrument_id not in reverse:
            raise EtoroError(
                "bad_fixture",
                f"portfolio position instrumentID {pos.instrument_id} has no "
                "etoro broker_symbol reverse row; refusing to book it",
            )
    return parsed, cash


def parse_search_exact(body: Mapping[str, object], ticker: str) -> str | None:
    """The canonical id iff exactly one item's internal symbol equals *ticker*."""
    items = _pick(body, "items", "Items")
    if not isinstance(items, list):
        return None
    exact = [
        canonical_broker_id(_pick(item, "instrumentId", "instrumentID", "instrumentID"))
        for item in items
        if isinstance(item, Mapping)
        and _pick(item, "internalSymbolFull", "InternalSymbolFull") == ticker
    ]
    return exact[0] if len(exact) == 1 else None


def search_match(
    body: Mapping[str, object], ticker: str
) -> tuple[str | None, str | None]:
    """``(id, label)`` for *ticker*'s eToro search body, else ``(None, None)``.

    A US listing is labelled either bare (``SPY``) or with the ``.US`` suffix
    (``ADI.US``) — the suffix is a naming variant only, so when no bare match
    exists accept exactly one ``internalSymbolFull == "<ticker>.US"`` item and
    return that label for the instruments anchor. Other listing variants
    (``.RTH``/``.EUR``/``.24-7``) are never accepted, and a dotted ticker gets
    no ``.US`` fallback (its own suffix is part of the name, e.g. ``A2A.MI``).
    """
    found = parse_search_exact(body, ticker)
    if found is not None:
        return found, ticker
    if "." in ticker:
        return None, None
    want = f"{ticker}.US"
    items = _pick(body, "items", "Items")
    if not isinstance(items, list):
        return None, None
    exact = [
        canonical_broker_id(_pick(item, "instrumentId", "instrumentID", "instrumentID"))
        for item in items
        if isinstance(item, Mapping)
        and _pick(item, "internalSymbolFull", "InternalSymbolFull") == want
    ]
    hits = [bid for bid in exact if bid is not None]
    if len(exact) == 1 and hits:
        return hits[0], want
    return None, None


def parse_short_metadata(
    body: Mapping[str, object], ticker: str, broker_id: str
) -> str | None:
    """Short preflight refusal reason from live search metadata, else ``None``.

    No shortability/sell-permission field exists on the API's read surfaces
    (capture-proven absent). The only live tradability flags are ``isDelisted``
    and ``isBuyEnabled``; this gate fails closed on a missing/mismatched anchor,
    absent or non-bool flags, a delisted symbol or a buy-disabled symbol.
    Broker-side rejection remains the per-instrument shortability decision and
    maps to REJECTED, never a fill.
    """
    found, label = search_match(body, ticker)
    if found is None or label is None or found != broker_id:
        return f"short metadata anchor mismatch for {ticker}"
    items = _pick(body, "items", "Items")
    row = (
        next(
            (
                item
                for item in items
                if isinstance(item, Mapping)
                and _pick(item, "internalSymbolFull", "InternalSymbolFull") == label
            ),
            None,
        )
        if isinstance(items, list)
        else None
    )
    if row is None:
        return f"short metadata row missing for {ticker}"
    delisted = _pick(row, "isDelisted", "IsDelisted")
    buy_enabled = _pick(row, "isBuyEnabled", "IsBuyEnabled")
    if not isinstance(delisted, bool) or not isinstance(buy_enabled, bool):
        return f"short metadata missing isDelisted/isBuyEnabled for {ticker}"
    if delisted or not buy_enabled:
        return (
            f"short refused: {ticker} isDelisted={delisted} isBuyEnabled={buy_enabled}"
        )
    return None


def parse_instrument_row(
    body: Mapping[str, object], broker_id: str
) -> Mapping[str, object] | None:
    """The metadata row for *broker_id* in an instruments body, else ``None``."""
    rows = _pick(body, "instrumentDisplayDatas", "InstrumentDisplayDatas")
    if not isinstance(rows, list):
        return None
    for row in rows:
        if (
            isinstance(row, Mapping)
            and canonical_broker_id(_pick(row, "instrumentID", "instrumentId"))
            == broker_id
        ):
            return row
    return None


@dataclass(frozen=True)
class EtoroEndpoints:
    """The account/execution path family one eToro account tier speaks (data).

    Data, never a decision: only ``DEMO_ENDPOINTS`` is constructed in-tree.
    Which profile a run uses (credential/mode resolution) is resolved ABOVE
    this edge and injected via ``EtoroClient.endpoints`` — no env/config read
    of the profile lives here.
    """

    portfolio: str
    open_by_units: str
    close_positions: str  # prefix; the bare pid is appended by the client
    cancel_open: str  # prefix; the bare broker orderId is appended
    placement_allowed: bool = False  # fail-closed default


DEMO_ENDPOINTS = EtoroEndpoints(
    portfolio="/trading/info/demo/portfolio",
    open_by_units="/trading/execution/demo/market-open-orders/by-units",
    close_positions="/trading/execution/demo/market-close-orders/positions",
    cancel_open="/trading/execution/demo/market-open-orders",
    placement_allowed=True,
)


@dataclass(frozen=True)
class _HttpCall:
    """One eToro request: verb + path with its optional query params/body."""

    method: str
    path: str
    params: Mapping[str, str] | None = None
    payload: Mapping[str, object] | None = None


@dataclass(frozen=True)
class EtoroClient:
    """The httpx edge: demo base URL + skill auth headers (GET/POST/DELETE)."""

    public_key: str
    user_key: str
    base_url: str = BASE_URL
    endpoints: EtoroEndpoints = DEMO_ENDPOINTS

    @classmethod
    def from_env(cls) -> EtoroClient:
        """Client from ``ETORO_PUBLIC_KEY``/``ETORO_API_KEY`` (may be empty)."""
        return cls(
            public_key=os.environ.get("ETORO_PUBLIC_KEY", ""),
            user_key=os.environ.get("ETORO_API_KEY", ""),
        )

    def _headers(self, *, json_body: bool = False) -> dict[str, str]:
        headers = {
            "x-request-id": str(uuid.uuid4()),
            "x-api-key": self.public_key,
            "x-user-key": self.user_key,
        }
        if json_body:
            headers["Content-Type"] = "application/json"
        return headers

    async def _request(self, call: _HttpCall) -> Mapping[str, object]:
        """One authenticated request; every failure is an ``EtoroError``.

        Error kinds: ``auth`` (401/403 or missing keys), ``rate_limit`` (429),
        ``rejected`` (other >=400 with a proven ``errorCode`` body, else also
        rejected but flagged by status), ``transport`` (no reply — AMBIGUOUS
        for a POST), ``bad_fixture`` (unparseable/non-object 2xx — AMBIGUOUS
        for a POST: the order may have landed).
        """
        if not self.public_key or not self.user_key:
            raise EtoroError("auth", "etoro credentials not configured")
        try:
            async with httpx.AsyncClient(base_url=self.base_url) as client:
                response = await client.request(
                    call.method,
                    call.path,
                    params=call.params,
                    json=call.payload,
                    headers=self._headers(json_body=call.payload is not None),
                )
        except httpx.HTTPError as exc:
            raise EtoroError(
                "transport", f"etoro {call.method} {call.path} failed: {exc}"
            ) from exc
        label = f"etoro {call.method} {call.path}"
        if response.status_code in (401, 403):
            raise EtoroError("auth", f"{label} -> {response.status_code}")
        if response.status_code == 429:
            raise EtoroError("rate_limit", f"{label} -> 429")
        if response.status_code >= 400:
            raise EtoroError(
                "rejected", f"{label} -> {response.status_code}: {response.text[:200]}"
            )
        try:
            body = response.json()
        except ValueError as exc:
            raise EtoroError("bad_fixture", f"{label} returned non-JSON") from exc
        if not isinstance(body, Mapping):
            raise EtoroError("bad_fixture", f"{label} returned non-object JSON")
        return cast("Mapping[str, object]", body)

    async def get_json(
        self, path: str, params: Mapping[str, str] | None = None
    ) -> Mapping[str, object]:
        """One authenticated GET; every failure is an ``EtoroError``."""
        return await self._request(_HttpCall("GET", path, params=params))

    async def _write(
        self,
        method: Literal["POST", "DELETE"],
        path: str,
        payload: Mapping[str, object] | None = None,
    ) -> Mapping[str, object]:
        """The ONE guarded write edge: refuse writes the profile does not allow."""
        if not self.endpoints.placement_allowed:
            raise EtoroError(
                "rejected", "etoro placement is not proven for this endpoint profile"
            )
        return await self._request(_HttpCall(method, path, payload=payload))

    async def portfolio(self) -> Mapping[str, object]:
        """The demo portfolio (captured shape: ``clientPortfolio.*``)."""
        return await self.get_json(self.endpoints.portfolio)

    async def search(self, ticker: str) -> Mapping[str, object]:
        """Search one ticker (``fields`` is required by the API)."""
        params = {"internalSymbolFull": ticker, "fields": _SEARCH_FIELDS}
        return await self.get_json(_SEARCH, params)

    async def search_metadata(self, ticker: str) -> Mapping[str, object]:
        """Search with the captured tradability flags (no shortability field)."""
        params = {"internalSymbolFull": ticker, "fields": _METADATA_FIELDS}
        return await self.get_json(_SEARCH, params)

    async def instruments(self, broker_id: str) -> Mapping[str, object]:
        """Metadata for one instrument id."""
        return await self.get_json(_INSTRUMENTS, {"instrumentIds": broker_id})

    async def rates(self) -> Mapping[str, object]:
        """All market rates (captured: ``rates[]`` with bid/ask per instrument)."""
        return await self.get_json(_RATES)

    async def open_by_units(self, body: Mapping[str, object]) -> Mapping[str, object]:
        """Demo by-units market open (captured: ``{orderForOpen, token}``)."""
        return await self._write("POST", self.endpoints.open_by_units, body)

    async def close_position(
        self, bare_pid: str, instrument_id: int, units_to_deduct: float | None
    ) -> Mapping[str, object]:
        """Demo market close by pid; ``UnitsToDeduct=None`` = full close."""
        body: dict[str, object] = {
            "InstrumentId": instrument_id,
            "UnitsToDeduct": units_to_deduct,
        }
        return await self._write(
            "POST", f"{self.endpoints.close_positions}/{bare_pid}", body
        )

    async def cancel_market_open(self, order_id: str) -> Mapping[str, object]:
        """Demo cancel of a market open order by broker orderId (Q10 proven
        for the market-open kind by live capture; other kinds unproven)."""
        return await self._write("DELETE", f"{self.endpoints.cancel_open}/{order_id}")


def _ro_connect(db_path: Path) -> sqlite3.Connection | None:
    """A read-only connection, or ``None`` when the file/table is unusable."""
    if not db_path.exists():
        return None
    try:
        return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.Error:
        return None


def _candidate_row(db_path: Path, ticker: str) -> tuple[str, str] | None:
    """Stored ``(etoro, ticker)`` -> (canonical id, source); read-only.

    *ticker* is the series key AS STORED, so a qualified ``BTC@etoro`` is looked up
    verbatim: upper-casing it would fold the qualifier and miss the row.
    """
    conn = _ro_connect(db_path)
    if conn is None:
        return None
    try:
        found = conn.execute(
            "SELECT broker_id, source FROM broker_symbol "
            "WHERE broker = 'etoro' AND ticker = ?",
            (normalise(ticker),),
        ).fetchone()
    except sqlite3.Error:
        return None
    finally:
        conn.close()
    if found is None:
        return None
    canon = canonical_broker_id(found[0])
    return (canon, str(found[1])) if canon is not None else None


def reverse_map(db_path: Path) -> dict[str, str]:
    """``broker_id -> ticker`` for etoro rows; ``{}`` when the DB is unusable."""
    conn = _ro_connect(db_path)
    if conn is None:
        return {}
    try:
        rows = conn.execute(
            "SELECT ticker, broker_id FROM broker_symbol WHERE broker = 'etoro'"
        ).fetchall()
    except sqlite3.Error:
        return {}
    finally:
        conn.close()
    return {
        canon: str(ticker)
        for ticker, raw_id in rows
        if (canon := canonical_broker_id(raw_id)) is not None
    }


def _mapping_source() -> str:
    """Today's UTC date as the seed-legal ``search:<YYYY-MM-DD>`` source.

    An auto-resolved row is a live API lookup, not a human-reviewed seed and
    never an executed fill. ``search:`` ranks weakest, so a reviewed
    ``seed``/``capture`` row still outranks it.
    """
    return f"search:{datetime.now(UTC).date().isoformat()}"


def _position_instrument_ids(body: Mapping[str, object]) -> tuple[str, ...]:
    """Every canonical instrumentID in the body's raw positions, deduped.

    Reads the body BEFORE :func:`parse_portfolio` so an unmapped id can be
    resolved and persisted first. A non-object row or missing id is the same
    ``bad_fixture`` refusal ``parse_position`` would raise.
    """
    raw_positions = _pick(_root_book(body), "positions", "Positions")
    if not isinstance(raw_positions, list):
        raise EtoroError("bad_fixture", "portfolio missing positions[] or credit")
    ids: list[str] = []
    for raw in raw_positions:
        if not isinstance(raw, Mapping):
            raise EtoroError("bad_fixture", "portfolio position is not an object")
        iid = canonical_broker_id(_pick(raw, "instrumentID", "instrumentId"))
        if iid is None:
            raise EtoroError("bad_fixture", f"position missing instrumentID: {raw!r}")
        if iid not in ids:
            ids.append(iid)
    return tuple(ids)


async def _resolve_symbol(
    client: EtoroClient, broker_id: str
) -> tuple[str | None, str]:
    """Resolve *broker_id*'s ticker via the instruments endpoint, or a reason.

    The ticker is the row's ``symbolFull`` — the same anchor ``resolve_ticker``
    checks; a missing or blank field is a refusal, never an invented label.
    """
    try:
        body = await client.instruments(broker_id)
    except EtoroError as exc:
        return None, exc.message
    row = parse_instrument_row(body, broker_id)
    symbol = _pick(row, "symbolFull") if row is not None else None
    if not isinstance(symbol, str) or not symbol.strip():
        return None, f"instruments returned no symbolFull for {broker_id}"
    return symbol, ""


def _validate_resolved(
    conn: sqlite3.Connection, candidates: Sequence[tuple[str, str, str]]
) -> tuple[tuple[SeedRow, ...], list[str]]:
    """Validate each (id, ticker, source) with the seed tool; collect failures."""
    rows: list[SeedRow] = []
    failures: list[str] = []
    seen_tickers: dict[str, str] = {}
    for broker_id, ticker, source in candidates:
        raw = {
            "broker": "etoro",
            "ticker": ticker,
            "broker_id": broker_id,
            "source": source,
        }
        try:
            (row,) = validate_rows((raw,), conn)
        except SeedRejected as exc:
            failures.append(f"{broker_id}: {exc}")
            continue
        prior = seen_tickers.get(row.ticker)
        if prior is not None:
            failures.append(
                f"{broker_id}: ticker {row.ticker} already resolved from {prior}"
            )
            continue
        seen_tickers[row.ticker] = broker_id
        rows.append(row)
    return tuple(rows), failures


async def _resolve_rows(
    client: EtoroClient, data_db_path: Path, missing: tuple[str, ...]
) -> tuple[SeedRow, ...]:
    """Resolve *missing* ids and validate them, writing nothing (fail closed)."""
    if not data_db_path.exists():
        raise EtoroError(
            "rejected",
            f"etoro broker_symbol data DB {data_db_path} does not exist; "
            "cannot resolve position instrument ids",
        )
    candidates: list[tuple[str, str, str]] = []
    failures: list[str] = []
    source = _mapping_source()
    for broker_id in missing:
        symbol, reason = await _resolve_symbol(client, broker_id)
        if symbol is None:
            failures.append(f"{broker_id}: {reason}")
        else:
            candidates.append((broker_id, symbol, source))
    try:
        # Read-only URI: validation is SELECT-only, so a dry run must never take
        # a write lock or fail on a read-only data DB.
        conn = sqlite3.connect(f"file:{data_db_path}?mode=ro", uri=True)
        try:
            rows, validation_failures = _validate_resolved(conn, candidates)
        finally:
            conn.close()
    except sqlite3.Error as exc:
        raise EtoroError(
            "rejected",
            f"etoro broker_symbol data DB unusable ({exc}); apply data "
            "migrations (incl. data_0004 broker_symbol) then retry",
        ) from exc
    failures.extend(validation_failures)
    if failures:
        raise EtoroError(
            "rejected",
            "etoro portfolio instrument mapping failed: " + "; ".join(failures),
        )
    return rows


def _persist_rows(data_db_path: Path, rows: tuple[SeedRow, ...]) -> None:
    """Upsert validated mapping rows in the seed tool's ONE transaction."""
    try:
        apply_rows(data_db_path, rows)
    except sqlite3.Error as exc:
        raise EtoroError(
            "rejected", f"etoro broker_symbol mapping write failed ({exc})"
        ) from exc


@dataclass(frozen=True)
class EtoroReadRequest:
    """One eToro account read: the edge client, its data DB, and the two modes.

    ``dry_run`` reaches :func:`ensure_portfolio_mappings` (a dry read resolves
    mappings in memory and writes no ``broker_symbol`` row); ``marks`` adds ONE
    rates GET, so the cycle pays none while a report gets live mids.
    """

    client: EtoroClient
    data_db_path: Path
    dry_run: bool = False
    marks: bool = False


async def ensure_portfolio_mappings(
    read: EtoroReadRequest,
    body: Mapping[str, object],
) -> dict[str, str]:
    """Resolve missing ``etoro`` mappings; persist ONLY from a live writer.

    Runs BEFORE the body is parsed into positions. Each instrumentID absent from
    ``broker_symbol`` is looked up through ``client.instruments``, validated
    exactly as the offline seed tool (:func:`seed.validate_rows` and
    ``decide_mapping_write``) and — unless *dry_run* — upserted through the seed
    module's own ONE-transaction path (:func:`seed.apply_rows`). A dry run
    resolves IN MEMORY only, writing no row, and extends the returned reverse map
    with the resolved ids so the caller parses identically. Any HTTP error, empty
    symbol, ticker absent from our universe or mapping conflict raises ONE
    ``EtoroError`` naming every failed id and its reason and writes nothing.
    After resolution EVERY position id is re-asserted to map; returns the reverse
    map so the caller parses only proven mappings.

    Which entry point writes: a live cycle read (``dry_run=self.dry_run``, so only
    a non-dry cycle) and ``live adopt --yes`` (``dry_run=False``) persist the
    validated rows; ``live pf``, ``live adopt`` plan-only and any dry cycle pass
    ``dry_run=True`` and write nothing (so a report can read a read-only DB).
    """
    ids = _position_instrument_ids(body)
    reverse = reverse_map(read.data_db_path)
    missing = tuple(i for i in ids if i not in reverse)
    if missing:
        rows = await _resolve_rows(read.client, read.data_db_path, missing)
        if read.dry_run:
            reverse = {**reverse, **{row.broker_id: row.ticker for row in rows}}
        else:
            _persist_rows(read.data_db_path, rows)
            reverse = reverse_map(read.data_db_path)
    still = tuple(i for i in ids if i not in reverse)
    if still:
        raise EtoroError(
            "rejected",
            "etoro portfolio positions still unmapped after resolution: "
            + ", ".join(f"{i}: no etoro broker_symbol row" for i in still),
        )
    return reverse


def unprotected_rows(
    book: PortfolioState, account: AccountBook | None
) -> tuple[OrderResult, ...]:
    """UNPROTECTED rows for armed lots whose attached rates do not verify."""
    by_pid = {lot.key: lot for lot in account.lots} if account is not None else {}
    rows: list[OrderResult] = []
    for lots in book.positions.values():
        for lot in lots:
            if lot.qty <= _FLAT_QTY_EPS or not lot.position_id:
                continue
            if lot.stop_loss is None and lot.take_profit is None:
                continue
            live = by_pid.get(lot.position_id)
            if live is None or not (
                _level_attached(lot.stop_loss, live.stop_loss)
                and _level_attached(lot.take_profit, live.take_profit)
            ):
                rows.append(_unprotected_row(lot.symbol, lot.position_id, lot.qty))
    return tuple(rows)


def _level_attached(want: float | None, got: float | None) -> bool:
    """True iff an armed level verifies on the fresh position within one
    broker rate tick (eToro stores SL/TP rates rounded to 2 decimals)."""
    return want is None or (
        got is not None and math.isclose(want, got, rel_tol=0, abs_tol=_BROKER_RATE_TOL)
    )


def _attached_ok(
    want_sl: float | None, want_tp: float | None, live: AccountLot
) -> bool:
    """True iff both armed levels verify within one broker rate tick."""
    return _level_attached(want_sl, live.stop_loss) and _level_attached(
        want_tp, live.take_profit
    )


def _armed(intent: OrderIntent) -> bool:
    """True iff the intent carries at least one protective level to verify."""
    return intent.stop_loss is not None or intent.take_profit is not None


async def _etoro_marks(
    client: EtoroClient, positions: tuple[ParsedPosition, ...]
) -> tuple[dict[str, float], str | None]:
    """Live mid per instrumentID from ONE rates GET; failure is a warning, not fatal.

    Empty when there is no position to mark (no pointless GET). A failed rates
    read degrades the whole read to entry prices and says so; a single unusable
    quote degrades only its lot.
    """
    if not positions:
        return {}, None
    try:
        body = await client.rates()
    except EtoroError as exc:
        return {}, (
            f"etoro rates read failed ({exc.message}); last/unrealized use "
            "openRate (entry)"
        )
    marks: dict[str, float] = {}
    for instrument_id in dict.fromkeys(pos.instrument_id for pos in positions):
        mid = mid_price(body, instrument_id)
        if mid is not None:
            marks[instrument_id] = mid
    return marks, None


def _mark_warnings(
    positions: tuple[ParsedPosition, ...],
    marks: Mapping[str, float],
    rate_warning: str | None,
) -> tuple[str, ...]:
    """The degraded-mark warning: the failed read, or one line naming unmarked lots."""
    if rate_warning is not None:
        return (rate_warning,)
    missing = tuple(
        f"{pos.ticker} ({pos.position_id})"
        for pos in positions
        if pos.instrument_id not in marks
    )
    if not missing:
        return ()
    return (
        (
            f"etoro: no live rate for {', '.join(missing)}; "
            "last/unrealized use openRate (entry)"
        ),
    )


def _account_lot(pos: ParsedPosition, mark: float | None) -> AccountLot:
    """One parsed position as an ``AccountLot``; no mark stays ``None``, never a guess."""
    last = pos.open_rate if mark is None else mark
    return AccountLot(
        key=pos.position_id,
        symbol=pos.ticker,
        side="long" if pos.is_buy else "short",
        qty=pos.units,
        avg_cost=pos.open_rate,
        last_price=mark,
        market_value=pos.units * last,
        stop_loss=pos.stop_loss,
        take_profit=pos.take_profit,
        instrument_id=pos.instrument_id,
    )


def _pending_open(row: ParsedQueuedOrder) -> PendingOpen:
    """One parsed ``ordersForOpen`` row as the data-only ``PendingOpen`` value."""
    return PendingOpen(
        order_id=row.order_id,
        instrument_id=row.instrument_id,
        is_buy=row.is_buy,
        qty=row.amount_in_units,
        amount=row.amount,
        total_external_costs=row.total_external_costs,
    )


async def read_etoro_account(read: EtoroReadRequest) -> Result[AccountBook, FeedError]:
    """ONE portfolio GET -> ``AccountBook``: the ONE eToro read and parse.

    ``read.dry_run`` reaches ``ensure_portfolio_mappings`` (reports and adopt
    plans write no row); ``read.marks`` adds ONE rates GET, so the cycle pays
    none while a report gets live mids. Queued ``ordersForOpen`` rows land in
    ``pending_orders``. Advisory findings (a failed rates read, an unmarked lot)
    are ``warnings`` data, never an exception; a portfolio/auth/mapping failure
    is ``Err``.
    """
    try:
        body = await read.client.portfolio()
        reverse = await ensure_portfolio_mappings(read, body)
        positions, cash = parse_portfolio(body, reverse)
    except EtoroError as exc:
        return Err(feed_error(exc.kind, exc.message))
    queued = parse_queued_orders(body)
    as_of = pd.Timestamp.now(tz="UTC")
    mark_by_id: Mapping[str, float] = {}
    warnings: tuple[str, ...] = ()
    if read.marks:
        mark_by_id, rate_warning = await _etoro_marks(read.client, positions)
        warnings = _mark_warnings(positions, mark_by_id, rate_warning)
    return Ok(
        AccountBook(
            adapter="etoro",
            account=_ETORO_ACCOUNT,
            source=f"{read.client.base_url}{read.client.endpoints.portfolio}",
            as_of=as_of,
            lots=tuple(
                _account_lot(pos, mark_by_id.get(pos.instrument_id))
                for pos in positions
            ),
            cash=cash,
            net_liquidation=None,
            pending_orders=tuple(_pending_open(row) for row in queued),
            warnings=warnings,
        )
    )


def _rate_row(
    body: Mapping[str, object], instrument_id: str
) -> Mapping[str, object] | None:
    """The rates row for *instrument_id* in a captured rates body, else ``None``."""
    rows = _pick(body, "rates", "Rates")
    if not isinstance(rows, list):
        return None
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        if canonical_broker_id(_pick(row, "instrumentID", "instrumentId")) == (
            instrument_id
        ):
            return row
    return None


def _close_ref_price(
    body: Mapping[str, object], instrument_id: str, is_buy: bool
) -> float | None:
    """Modelled close ref price from captured rates: long->bid, short->ask."""
    row = _rate_row(body, instrument_id)
    if row is None:
        return None
    field = "bid" if is_buy else "ask"
    price = _float(_pick(row, field, field.capitalize()))
    return price if price is not None and price > 0 else None


def mid_price(body: Mapping[str, object], instrument_id: str) -> float | None:
    """Live mid from a rates body; ``None`` when the quote is unusable."""
    row = _rate_row(body, instrument_id)
    if row is None:
        return None
    bid = _float(_pick(row, "bid", "Bid"))
    ask = _float(_pick(row, "ask", "Ask"))
    if bid is None or ask is None:
        return None
    # _float already dropped non-finite values; only positivity/order remain.
    if bid <= 0 or ask <= 0 or bid > ask:
        return None
    return (bid + ask) / 2


def _price_sanity(
    intent: OrderIntent, mid: float | None, instrument_type: int | None
) -> str | None:
    """Pre-POST price consistency: sizing price vs live broker mid; ``None``=pass.

    Ref basis is ``intent.ref_price``: the DB ``candle`` close that
    ``signals._ref_price`` read and the sizer used (no separate field is
    needed — the intent already carries its own price basis). Fail-closed:
    no usable quote means refuse, never place blind.
    """
    tol = (
        _PRICE_TOL_24_7
        if instrument_type is not None and instrument_type in _CRYPTO_TYPE_IDS
        else _PRICE_TOL_SESSION
    )
    if mid is None:
        return (
            f"price guard {intent.symbol}: no usable broker rate for sizing "
            f"price {round(intent.ref_price, 2):g} — refusing blind"
        )
    # NaN/inf must be caught here, not by the tolerance compare: every
    # `nan > tol` / `nan <= 0` test is False, so a non-finite ref would sail
    # through every other gate and size a nonsense order. The ref side is the
    # reachable one (DB `candle.close`); the mid side guards a bid+ask sum
    # that overflows to inf.
    if not (math.isfinite(intent.ref_price) and math.isfinite(mid)):
        return (
            f"price guard {intent.symbol}: non-finite price (sizing "
            f"{round(intent.ref_price, 2):g}, mid {round(mid, 2):g}) — refusing"
        )
    dev = abs(intent.ref_price - mid) / mid
    if dev > tol:
        return (
            f"price guard {intent.symbol}: sizing price {intent.ref_price} vs "
            f"broker mid {round(mid, 2):g} off by {round(dev, 2):g} > {tol:.2f}"
        )
    return None


def _unprotected_row(symbol: str, position_id: str, qty: float) -> OrderResult:
    """One UNPROTECTED report row (exit-3 outcome, never a placement)."""
    intent = OrderIntent(
        symbol=symbol,
        action=ActionType.close,
        qty=qty,
        ref_price=0.0,
        reason="re-arm: etoro attached SL/TP not proven on portfolio",
        position_id=position_id,
        protective=True,
    )
    return OrderResult(
        intent=intent,
        fill=None,
        ok=False,
        message=f"{symbol} ({position_id}): attached SL/TP not proven",
        position_id=position_id,
        outcome=OrderOutcome.UNPROTECTED,
        error_kind="unprotected",
        filled_qty=0.0,
    )


#: The three non-reject outcomes, keyed by the error kind that states them; any
#: other edge/adapter kind (``auth``, ``rate_limit``, ``rejected``, ...) is a plain
#: REJECTED, so kind and outcome stay one axis (never two args that can disagree).
_OUTCOME_BY_KIND = {
    "unfunded": OrderOutcome.UNFUNDED,
    "divergence": OrderOutcome.DIVERGENCE,
    "unresolved": OrderOutcome.UNRESOLVED,
}


def _failed(intent: OrderIntent, message: str, kind: str = "rejected") -> OrderResult:
    """A non-fill OrderResult (rejected / divergence / unresolved / unfunded)."""
    return OrderResult(
        intent=intent,
        fill=None,
        ok=False,
        message=message,
        outcome=_OUTCOME_BY_KIND.get(kind, OrderOutcome.REJECTED),
        error_kind=kind,
        filled_qty=None,
    )


def _bare_pid(position_id: str | None) -> str | None:
    """Strip the ``etoro:`` namespace; ``None`` when absent/malformed."""
    if not isinstance(position_id, str) or not position_id.startswith("etoro:"):
        return None
    return canonical_broker_id(position_id.removeprefix("etoro:"))


@dataclass(frozen=True)
class _SettleRequest:
    """One sent open awaiting settle proof: what was sent and what pre-existed.

    ``pre_pids`` is the pid set of the pre-POST account read, so a settle lot is
    "new" only by exclusion; ``order_id``/``costs`` are the parsed POST response
    (both absent/zero when the POST reply was ambiguous).
    """

    intent: OrderIntent
    instrument_id: str
    pre_pids: frozenset[str]
    order_id: str | None = None
    costs: float = 0.0


def _fresh_lots(
    positions: tuple[AccountLot, ...], request: _SettleRequest
) -> list[AccountLot]:
    """New lots from a settle read matching instrument+side and units <= sent."""
    is_buy = request.intent.action is ActionType.long
    side = "long" if is_buy else "short"
    return [
        p
        for p in positions
        if p.key not in request.pre_pids
        and p.instrument_id == request.instrument_id
        and p.side == side
        and p.qty <= request.intent.qty + 1e-9
    ]


def _account_residual(
    ledger: SqliteLedger, account: AccountBook
) -> Mapping[str, float]:
    """The account net our eToro scopes' booked folds do not explain, per symbol.

    THE open-guard oracle: every eToro scope on the shared demo account is summed
    through :func:`src.live.book.adapter_ownership`, so a sibling scope's lot on
    the instrument explains the account instead of blocking this scope's open —
    while a human's extra pid stays unexplained and still refuses with
    ``DIVERGENCE``.
    """
    owned = adapter_ownership(ledger, "etoro", ledger.scopes_of_store())
    return unexplained(account, net_by_symbol(owned))


@dataclass(frozen=True)
class _CohortGuard:
    """The per-cohort read facts every open leg of one ``place_cohort`` shares.

    ``residual`` is :func:`src.live.book.unexplained` computed once per cohort,
    over the fresh account read; ``closed_tickers`` are the symbols a close leg
    already confirmed this cycle, so they are exempt from the open guard.
    """

    account: AccountBook
    residual: Mapping[str, float]
    closed_tickers: frozenset[str]


def _open_guard_divergence(intent: OrderIntent, guard: _CohortGuard) -> str | None:
    """Account net the booked folds cannot explain on the opened symbol."""
    if intent.symbol in guard.closed_tickers:
        return None
    net = guard.residual.get(intent.symbol)
    if net is None:
        return None
    return f"open guard divergence {intent.symbol}: unexplained account net {round(net, 2):g}"


@dataclass(frozen=True)
class _FillSpec:
    """The broker-proven numbers of one settled fill, priced off its intent."""

    qty: float
    price: float
    commission: float
    position_side: ActionType | None = None


def _fill(intent: OrderIntent, spec: _FillSpec) -> FillEvent:
    """A settled fill event priced at the broker-proven settle price."""
    return FillEvent(
        signal=trade_signal(
            SignalSpec(
                symbol=intent.symbol,
                action=intent.action,
                price=spec.price,
                qty=spec.qty,
                ts=pd.Timestamp.now(tz="UTC"),
                reason=intent.reason,
                position_id=intent.position_id,
                stop_loss=intent.stop_loss,
                take_profit=intent.take_profit,
                position_side=spec.position_side,
            )
        ),
        filled_qty=spec.qty,
        executed_price=spec.price,
        commission=spec.commission,
        slippage=0.0,
        timestamp=pd.Timestamp.now(tz="UTC"),
    )


def _validate_intent(intent: OrderIntent) -> str | None:
    """Fail-closed intent vetting (spec §B.3/B.9, §E P2); ``None`` = pass."""
    if intent.protective:
        return "protective intents refused: etoro SL/TP attach inline at open"
    if intent.order_type is not OrderType.MKT:
        return "non-market entries refused (LMT unproven)"
    if intent.qty <= 0 or intent.ref_price <= 0:
        return "qty and ref_price must be positive"
    if intent.action is ActionType.close:
        if _bare_pid(intent.position_id) is None:
            return "close requires an etoro:-namespaced position_id (pid-only)"
        return None
    if intent.cash_bound is None or not math.isfinite(intent.cash_bound):
        return "open without a cash_bound refused (fail-closed)"
    return None


def _open_body(
    intent: OrderIntent, instrument_id: int, qty: float
) -> dict[str, object]:
    """Skill PascalCase by-units body; SL/TP attached iff armed, Lev=1 pinned."""
    body: dict[str, object] = {
        "InstrumentID": instrument_id,
        "IsBuy": intent.action is ActionType.long,
        "Leverage": 1,
        "AmountInUnits": qty,
    }
    if intent.stop_loss is not None:
        body["StopLossRate"] = intent.stop_loss
    if intent.take_profit is not None:
        body["TakeProfitRate"] = intent.take_profit
    return body


def _parse_open_response(body: Mapping[str, object]) -> tuple[str | None, float]:
    """(orderID, totalExternalCosts) from a captured open response body."""
    row = _pick(body, "orderForOpen", "OrderForOpen")
    if not isinstance(row, Mapping):
        return None, 0.0
    oid = canonical_broker_id(_pick(row, "orderID", "orderId"))
    costs = _float(_pick(row, "totalExternalCosts", "TotalExternalCosts")) or 0.0
    return oid, costs


def _scale_opens(
    opens: tuple[OrderIntent, ...], config: LiveConfig
) -> tuple[dict[int, OrderIntent], tuple[OrderResult, ...]]:
    """Shared cohort scale via ``cohort_cash_scale``; lone opens unscaled.

    Returns ({id(original): scaled intent}, dropped-result rows). Scaled
    quantities floor to 4dp (the pure backtest rule); a scale-to-zero open
    is UNFUNDED, never sent at 0. Opens disagreeing on cash_bound are all
    refused (as dropped rows). Requested notional and the commission
    reserve come from probe fills through ``execute_signal`` (ibkr parity).
    """
    if len(opens) <= 1:
        return {id(i): i for i in opens}, ()
    bounds = {i.cash_bound for i in opens}
    if len(bounds) != 1 or None in bounds:
        msg = "cohort opens disagree on cash_bound; cannot prove a shared budget"
        return {}, tuple(_failed(i, msg) for i in opens)
    (bound,) = bounds
    assert bound is not None
    params = exec_params_of(config)
    fills = tuple(
        execute_signal(
            intent_to_signal(i, _PROBE_TS, None),
            ref_candle(i.ref_price, i.symbol, _PROBE_TS),
            params,
        )
        for i in opens
    )
    commission = sum(f.commission for f in fills)
    requested = sum(f.signal.qty * f.executed_price for f in fills)
    scale = cohort_cash_scale(requested, bound - commission)
    if scale is None:
        return {id(i): i for i in opens}, ()
    kept: dict[int, OrderIntent] = {}
    dropped: list[OrderResult] = []
    for intent in opens:
        qty = math.floor(intent.qty * scale * 1e4) / 1e4
        if qty <= _FLAT_QTY_EPS:
            dropped.append(
                _failed(
                    intent,
                    f"cohort scale x{round(scale, 2):g} floors {intent.symbol} to zero",
                    "unfunded",
                )
            )
        else:
            kept[id(intent)] = replace(intent, qty=qty)
    return kept, tuple(dropped)


def _vet_intents(
    intents: tuple[OrderIntent, ...],
) -> tuple[list[OrderIntent], dict[int, OrderResult]]:
    """Split intents into vetting-passed and already-failed results (by object id)."""
    valid: list[OrderIntent] = []
    results: dict[int, OrderResult] = {}
    for intent in intents:
        reason = _validate_intent(intent)
        if reason is None:
            valid.append(intent)
        else:
            results[id(intent)] = _failed(intent, reason)
    return valid, results


def _queued_match(
    account: AccountBook, instrument_id: str, intent: OrderIntent
) -> PendingOpen | None:
    """The queued ordersForOpen row holding same instrument+side, if any."""
    return next(
        (
            q
            for q in account.pending_orders
            if q.instrument_id == instrument_id
            and q.is_buy is (intent.action is ActionType.long)
        ),
        None,
    )


def _pending_result(intent: OrderIntent, order_id: str) -> OrderResult:
    """A closed-market quota accepted by the broker: PENDING, no fill claimed."""
    return OrderResult(
        intent=intent,
        fill=None,
        ok=True,
        message=(
            f"order {order_id}: accepted pending (queued in ordersForOpen; "
            "market closed?) — no fill yet"
        ),
        position_id=None,
        outcome=OrderOutcome.PENDING,
        error_kind=None,
        filled_qty=0.0,
    )


def _placed_open_result(
    request: _SettleRequest, account: AccountBook, pos: AccountLot
) -> OrderResult:
    """A uniquely settled open -> PLACED (or UNPROTECTED when armed levels missed)."""
    intent = request.intent
    queued_cost = next(
        (
            q.total_external_costs
            for q in account.pending_orders
            if q.order_id == request.order_id
        ),
        request.costs,
    )
    fill = _fill(
        intent, _FillSpec(qty=pos.qty, price=pos.avg_cost, commission=queued_cost)
    )
    if _armed(intent) and not _attached_ok(intent.stop_loss, intent.take_profit, pos):
        return OrderResult(
            intent=intent,
            fill=fill,
            ok=False,
            message=(
                f"placed {intent.symbol} units={pos.qty} but armed "
                "SL/TP not attached on settle read; unprotected"
            ),
            position_id=pos.key,
            outcome=OrderOutcome.UNPROTECTED,
            error_kind="unprotected",
            filled_qty=pos.qty,
        )
    return OrderResult(
        intent=intent,
        fill=fill,
        ok=True,
        message=f"placed {intent.symbol} units={pos.qty}",
        position_id=pos.key,
        filled_qty=pos.qty,
    )


def _closed_result(intent: OrderIntent, spec: _FillSpec) -> OrderResult:
    """A confirmed close -> PLACED at the modelled ref price."""
    fill = _fill(intent, spec)
    return OrderResult(
        intent=intent,
        fill=fill,
        ok=True,
        message=f"closed {intent.position_id} units={spec.qty} (modelled ref_price)",
        position_id=intent.position_id,
        filled_qty=spec.qty,
    )


@dataclass(frozen=True)
class EtoroAdapter:
    """Sim-shape adapter: portfolio GET book, resolver, attest, demo placement.

    ``allow_oth`` lets an off-hours order request be SENT: a closed-market queued
    order is reported as an accepted PENDING outcome (no fill claimed) instead
    of UNRESOLVED.
    """

    scope: str
    config: LiveConfig
    ledger: SqliteLedger
    dry_run: bool
    log: Callable[[str], None]
    client: EtoroClient
    data_db_path: Path
    allow_oth: bool = False
    _cache: dict[str, str] = field(default_factory=dict)
    #: instrumentID -> instrumentTypeID memo, filled by the resolver. Survives
    #: the whole adapter (built per cycle), not just one placement call.
    _types: dict[str, int | None] = field(default_factory=dict)
    #: Settle-poll sleep seam; production awaits asyncio, tests inject a no-op.
    _sleep_fn: Callable[[float], Awaitable[None]] = _sleep

    @property
    def ownership(self) -> BookOwnership:
        """eToro's shared demo book is filtered to the scope's owned pids."""
        return capabilities_of("etoro").book_ownership

    async def _read_account(self, marks: bool) -> Result[AccountBook, FeedError]:
        """One account read wearing this adapter's own client/data-DB/dry flags."""
        return await read_etoro_account(
            EtoroReadRequest(
                client=self.client,
                data_db_path=self.data_db_path,
                dry_run=self.dry_run,
                marks=marks,
            )
        )

    async def read_book(self) -> Result[PortfolioSnapshot, FeedError]:
        """This SCOPE's book composed from ``read_etoro_account``; no live-book write.

        One account read (``marks=False``, so the cycle pays no rates GET), then
        the pure composition: ``filters_by_owned(self.ownership)`` (True for
        eToro's ``account_filtered`` book) gates ``scope_lots``, which keeps only
        the pids this scope's fill fold owns (the demo account is SHARED, so a
        foreign lot can never reach the screen book, reconcile or the divergence
        oracle); ``book_to_state`` projects the lots into the cycle's
        ``PortfolioState``. Cash stays the account credit. A missing
        ``broker_symbol`` mapping is resolved by the read itself (dry runs
        resolve in memory only).
        """
        fetched = await self._read_account(marks=False)
        if isinstance(fetched, Err):
            return Err(cast("FeedError", fetched.error))
        account = fetched.value
        owned = self.ledger.ownership_of(self.scope)
        lots = (
            scope_lots(account, owned)
            if filters_by_owned(self.ownership)
            else account.lots
        )
        portfolio = book_to_state(
            lots,
            BookSeed(
                cash=account.cash or 0.0,
                initial_capital=capital_seed(
                    self.ledger.initial_capital_of(self.scope),
                    self.config.initial_capital,
                ),
                as_of=account.as_of,
            ),
        )
        return Ok(
            PortfolioSnapshot(
                portfolio=portfolio,
                as_of=account.as_of,
                warnings=account.warnings,
            )
        )

    async def resync(self) -> Result[tuple[OrderResult, ...], FeedError]:
        """No-op: SL/TP rest server-side at eToro; nothing to reconcile here."""
        return Ok(())

    async def resolve_ticker(self, ticker: str) -> Result[str, FeedError]:
        """Read-only resolver for OPENS: stored mapping row + live triple-anchor.

        Q5 redesign (§D.7): accept iff the stored ``(etoro, ticker)`` row's
        source is a seed-legal shape AND live search returns exactly one
        ``internalSymbolFull == ticker`` (or its single ``<TICKER>.US``
        listing variant) whose canonical id equals the stored id AND the
        instruments row's ``symbolFull`` equals that search label. No
        metadata currency/tradability field is required (capture-proven
        absent). Any miss is ``Err(rejected)`` with NO fallback to the
        stored id alone and NO data-DB write. Closes/attest never call
        this (pid-only resolution, §D.7).

        A broker-qualified key (``BTC@etoro``) is the tape this DATA file records
        and is looked up verbatim in ``broker_symbol``; eToro itself is asked for
        the key's bare ticker, because the qualifier is this repo's label, not the
        platform's. A key qualified for another broker is an ``Err`` here — never a
        fallback onto eToro's own instrument.
        """
        try:
            key = require_broker(ticker, "etoro")
        except ValueError as exc:
            return Err(feed_error("rejected", str(exc), ticker))
        query = base_of(key)
        if key in self._cache:
            return Ok(self._cache[key])
        stored = _candidate_row(self.data_db_path, key)
        if stored is None:
            return Err(feed_error("rejected", f"no etoro mapping row for {key}", key))
        candidate, source = stored
        # Same shape regex as the seed tool (seed.SOURCE_SHAPE): a hand-edited
        # ``capture:x`` or garbage source row must not pass the resolver.
        if SOURCE_SHAPE.fullmatch(source) is None:
            return Err(
                feed_error("rejected", f"etoro mapping source unproven for {key}", key)
            )
        try:
            found, label = search_match(await self.client.search(query), query)
            row = (
                parse_instrument_row(
                    await self.client.instruments(candidate), candidate
                )
                if found == candidate
                else None
            )
        except EtoroError as exc:
            return Err(feed_error(exc.kind, exc.message, key))
        # Verbatim spec gate: instruments anchor is symbolFull ONLY
        # (internalSymbolFull is the search anchor, not interchangeable).
        # ``label`` is the ticker or its ``<TICKER>.US`` listing variant.
        symbol = _pick(row, "symbolFull") if row else None
        if found != candidate or row is None or label is None or symbol != label:
            return Err(
                feed_error("rejected", f"etoro verification failed for {key}", key)
            )
        raw_type = _pick(row, "instrumentTypeID", "instrumentTypeId")
        self._types[candidate] = _type_id(raw_type)
        self._cache[key] = candidate
        return Ok(candidate)

    async def attest_protection(
        self, book: PortfolioState
    ) -> Result[tuple[OrderResult, ...], FeedError]:
        """One fresh portfolio GET; armed lots without proven rates are naked.

        A failed read reports EVERY armed target UNPROTECTED (ambiguity is
        never clean) and places nothing. Pid-only: never consults the
        resolver, so search/mapping failures cannot trap an exit.
        """
        fetched = await self._read_account(marks=False)
        account = fetched.value if isinstance(fetched, Ok) else None
        return Ok(unprotected_rows(book, account))

    async def place(
        self, book: PortfolioState, intent: OrderIntent
    ) -> Result[OrderResult, FeedError]:
        """Route ONE order as a cohort of one (lone open fills or rejects)."""
        placed = await self.place_cohort(book, (intent,))
        if isinstance(placed, Err):
            return Err(cast("FeedError", placed.error))
        return Ok(placed.value[0])

    async def place_cohort(
        self, book: PortfolioState, intents: tuple[OrderIntent, ...]
    ) -> Result[tuple[OrderResult, ...], FeedError]:
        """Guarded demo placement: closes first (pid-only), then scaled opens.

        Guards (spec §B.9): dry-run refuses at the edge; ONE fresh portfolio
        read gates the whole batch (Err => Err, zero POSTs); a failed close
        drops every open it funded; ALL opens POST before ONE batched GET-only
        reconcile (5 attempts, exponential backoff, §B.8) to PLACED/
        UNPROTECTED/UNRESOLVED and are never re-POSTed this cycle. Live opens
        pass the resolver's Q5 gate (§D.7; seed-legal stored source + live
        search/instruments anchors).
        """
        if self.dry_run:
            return Err(feed_error("rejected", "etoro dry-run: refusing placement"))
        if not intents:
            return Ok(())
        fetched = await self._read_account(marks=False)
        if isinstance(fetched, Err):
            return Err(cast("FeedError", fetched.error))
        account = fetched.value
        residual = _account_residual(self.ledger, account)
        valid, results = _vet_intents(intents)
        opens = tuple(i for i in valid if i.action is not ActionType.close)
        scaled_by_id, dropped = _scale_opens(opens, self.config)
        for row in dropped:
            results[id(row.intent)] = row
        closes = [i for i in valid if i.action is ActionType.close]
        close_failed, closed_tickers, close_rows = await self._place_closes(
            book, tuple(closes), account
        )
        for row in close_rows:
            results[id(row.intent)] = row
        guard = _CohortGuard(
            account=account,
            residual=residual,
            closed_tickers=frozenset(closed_tickers),
        )
        # Phase 1: validate every open (pre-POST guards) and POST them ALL
        # before any settle read, collecting each reply into the batch.
        prepared: list[tuple[OrderIntent, _SettleRequest]] = []
        for original in opens:
            intent = scaled_by_id.get(id(original))
            if intent is None:
                continue  # dropped/refused row already recorded
            if close_failed:
                results[id(original)] = _failed(
                    intent,
                    "dropped open: a funding close leg did not fill this cycle",
                )
                continue
            outcome = await self._prepare_open(intent, guard)
            if isinstance(outcome, OrderResult):
                results[id(original)] = outcome
            else:
                prepared.append((original, outcome))
        pending: list[tuple[OrderIntent, _SettleRequest]] = []
        for original, request in prepared:
            submitted = await self._submit_open(request)
            if isinstance(submitted, OrderResult):
                results[id(original)] = submitted
            else:
                pending.append((original, submitted))
        # Phase 2: ONE reconciliation pass over the whole batch (GET-only).
        if pending:
            rows = await self._reconcile_opens(tuple(req for _, req in pending))
            for (original, _), row in zip(pending, rows, strict=True):
                results[id(original)] = row
        return Ok(tuple(results[id(i)] for i in intents))

    async def _place_closes(
        self,
        book: PortfolioState,
        closes: tuple[OrderIntent, ...],
        account: AccountBook,
    ) -> tuple[bool, frozenset[str], tuple[OrderResult, ...]]:
        """Place every close leg first.

        Returns (any-failed, closed tickers, the per-leg result rows in order). A
        PENDING close is NOT a confirmed close: ``close_failed`` stays True so
        no open is funded off a merely queued close.
        """
        close_failed = False
        closed_tickers: set[str] = set()
        rows: list[OrderResult] = []
        for intent in closes:
            row = await self._place_close(book, intent, account)
            rows.append(row)
            if row.ok and row.outcome is not OrderOutcome.PENDING:
                closed_tickers.add(intent.symbol)
            else:
                close_failed = True
        return close_failed, frozenset(closed_tickers), tuple(rows)

    async def _price_guard(self, intent: OrderIntent, instrument_id: str) -> str | None:
        """The pre-POST price sanity guard; a failed rates read is never a pass.

        docs/etoro-btc-tape-diagnosis.md §5c: the BTC/ETF collision sized a
        $128k by-units order off a 2350x-wrong close and only the broker stopped
        it. One full rates GET per OPEN intent; a failed read refuses blind.
        """
        try:
            rates_body = await self.client.rates()
        except EtoroError as exc:
            return (
                f"price guard {intent.symbol}: rates read failed ({exc.message}) "
                "— refusing blind"
            )
        return _price_sanity(
            intent,
            mid_price(rates_body, instrument_id),
            self._types.get(instrument_id),
        )

    async def _short_gate(self, intent: OrderIntent, instrument_id: str) -> str | None:
        """Pre-POST short gate: live metadata anchor + captured tradability flags."""
        try:
            key = require_broker(intent.symbol, "etoro")
        except ValueError as exc:
            return str(exc)
        query = base_of(key)
        try:
            body = await self.client.search_metadata(query)
        except EtoroError as exc:
            return (
                f"short metadata read failed for {intent.symbol} "
                f"({exc.message}) — refused"
            )
        return parse_short_metadata(body, query, instrument_id)

    async def _prepare_open(
        self, intent: OrderIntent, guard: _CohortGuard
    ) -> OrderResult | _SettleRequest:
        """One open's pre-POST guards: a fail row, or the request to POST."""
        resolved = await self.resolve_ticker(intent.symbol)
        if isinstance(resolved, Err):
            err = cast("FeedError", resolved.error)
            return _failed(intent, err.message, err.kind)
        instrument_id = resolved.value
        assert intent.cash_bound is not None
        if intent.qty * intent.ref_price > intent.cash_bound + 1e-9:
            return _failed(intent, "open notional exceeds its cash_bound")
        if intent.action is ActionType.short:
            short_reason = await self._short_gate(intent, instrument_id)
            if short_reason is not None:
                return _failed(intent, short_reason)
        price_reason = await self._price_guard(intent, instrument_id)
        if price_reason is not None:
            return _failed(intent, price_reason)
        divergence = _open_guard_divergence(intent, guard)
        if divergence is not None:
            return _failed(intent, divergence, "divergence")
        # ordersForOpen-only until Q3: other portfolio order arrays stay unparsed.
        queued = _queued_match(guard.account, instrument_id, intent)
        if queued is not None:
            if self.allow_oth:
                return _pending_result(intent, queued.order_id)
            return _failed(
                intent,
                "duplicate blocked: queued ordersForOpen same instrument+side",
                "unresolved",
            )
        pre_pids = frozenset(lot.key for lot in guard.account.lots)
        return _SettleRequest(
            intent=intent, instrument_id=instrument_id, pre_pids=pre_pids
        )

    async def _submit_open(
        self, request: _SettleRequest
    ) -> OrderResult | _SettleRequest:
        """POST one validated open: a fail row, or the request to reconcile."""
        intent = request.intent
        instrument_id = request.instrument_id
        try:
            iid_int = int(instrument_id)
        except ValueError:
            return _failed(intent, f"non-canonical instrument id {instrument_id}")
        try:
            body = await self.client.open_by_units(
                _open_body(intent, iid_int, intent.qty)
            )
        except EtoroError as exc:
            if exc.kind in _AMBIGUOUS_KINDS:
                return request
            return _failed(intent, exc.message, exc.kind)
        order_id, costs = _parse_open_response(body)
        return replace(request, order_id=order_id, costs=costs)

    async def _poll_reads[T](self, plan: _PollPlan[T]) -> T:
        """Bounded GET-only settle poll (§B.8): immediate read then one per
        backoff delay (``len(delays) + 1`` attempts), applying ``step`` to
        every read's result until ``done`` or exhaustion. NEVER re-POSTs; a
        failed read is surfaced to ``step`` and polling continues."""
        attempts = len(plan.delays) + 1
        state = plan.state
        for attempt in range(attempts):
            fetched = await self._read_account(marks=False)
            state = plan.step(state, fetched)
            if plan.done(state) or attempt == attempts - 1:
                break
            await self._sleep_fn(plan.delays[attempt])
        return state

    def _batch_row(
        self, request: _SettleRequest, account: AccountBook
    ) -> OrderResult | None:
        """Terminal row for one leg on *account*; None keeps it reconciling."""
        fresh = _fresh_lots(account.lots, request)
        if len(fresh) == 1:
            if not _armed(request.intent) or _attached_ok(
                request.intent.stop_loss, request.intent.take_profit, fresh[0]
            ):
                return _placed_open_result(request, account, fresh[0])
            return None
        queued_hit = request.order_id is not None and any(
            q.order_id == request.order_id for q in account.pending_orders
        )
        return self._unsettled_open_row(request, account) if queued_hit else None

    def _unsettled_open_row(
        self, request: _SettleRequest, account: AccountBook | None
    ) -> OrderResult:
        """Exhaustion row: unique fresh lot => PLACED/UNPROTECTED, queued =>
        PENDING/UNRESOLVED, else UNRESOLVED. Fail-closed on unknown."""
        intent = request.intent
        if account is not None:
            fresh = _fresh_lots(account.lots, request)
            if len(fresh) == 1:
                return _placed_open_result(request, account, fresh[0])
            queued_hit = request.order_id is not None and any(
                q.order_id == request.order_id for q in account.pending_orders
            )
            if queued_hit:
                if self.allow_oth:
                    return _pending_result(intent, request.order_id)
                return _failed(
                    intent,
                    "open queued in ordersForOpen (market closed?); "
                    "unresolved, no retry",
                    "unresolved",
                )
        return _failed(
            intent,
            "open ambiguous: no unique settle match; unresolved, no retry",
            "unresolved",
        )

    async def _reconcile_opens(
        self, pending: tuple[_SettleRequest, ...]
    ) -> list[OrderResult]:
        """ONE batched GET-only reconcile: 5 reads with exponential backoff.

        Reads at 0, 1, 3, 7, 15s (``_RECONCILE_BACKOFF_S``). Each read checks
        EVERY still-pending leg: unique fresh lot AND, for armed intents,
        attached SL/TP via ``_attached_ok``; verified legs settle PLACED on the
        spot. A queued (ordersForOpen) leg settles on the first read showing
        it. A failed read changes nothing and the pass continues. Exhaustion
        adjudicates from the last confirmed read: missing levels stay fail-closed
        UNPROTECTED, no unique lot stays UNRESOLVED. NEVER re-POSTs.
        """
        settled: dict[int, OrderResult] = {}
        initial: tuple[tuple[int, ...], AccountBook | None] = (
            tuple(range(len(pending))),
            None,
        )

        def _step(
            state: tuple[tuple[int, ...], AccountBook | None],
            fetched: Result[AccountBook, FeedError],
        ) -> tuple[tuple[int, ...], AccountBook | None]:
            active = state[0]
            if isinstance(fetched, Err):
                return state
            latest = fetched.value
            still: list[int] = []
            for idx in active:
                row = self._batch_row(pending[idx], latest)
                if row is None:
                    still.append(idx)
                else:
                    settled[idx] = row
            return tuple(still), latest

        active, account = await self._poll_reads(
            _PollPlan(
                state=initial,
                step=_step,
                done=lambda state: not state[0],
                delays=_RECONCILE_BACKOFF_S,
            )
        )
        for idx in active:
            settled[idx] = self._unsettled_open_row(pending[idx], account)
        return [settled[idx] for idx in range(len(pending))]

    async def _place_close(
        self,
        book: PortfolioState,
        intent: OrderIntent,
        account: AccountBook,
    ) -> OrderResult:
        """Close by pid only: resolver independence is structural (no lookup)."""
        bare = _bare_pid(intent.position_id)
        assert intent.position_id is not None and bare is not None
        lot = next(
            (
                item
                for item in book.positions.get(intent.symbol, ())
                if item.position_id == intent.position_id
            ),
            None,
        )
        if lot is None:
            return _failed(intent, "close refused: lot not owned by this book")
        live = next((p for p in account.lots if p.key == intent.position_id), None)
        if live is None:
            return _failed(intent, "close refused: pid not in fresh portfolio")
        if live.instrument_id is None:
            return _failed(intent, "close refused: live lot carries no instrument id")
        if intent.qty > lot.qty + 1e-9 or intent.qty > live.qty + 1e-9:
            return _failed(intent, "close refused: qty exceeds lot/live units")
        full = intent.qty >= lot.qty - _FLAT_QTY_EPS
        deduct = None if full else intent.qty
        try:
            iid_int = int(live.instrument_id)
        except ValueError:
            return _failed(intent, f"non-canonical instrument id {live.instrument_id}")
        try:
            await self.client.close_position(bare, iid_int, deduct)
        except EtoroError as exc:
            if exc.kind in _AMBIGUOUS_KINDS:
                return await self._settle_close(intent, lot, live)
            return _failed(intent, exc.message, exc.kind)
        return await self._settle_close(intent, lot, live)

    async def _settle_close(
        self, intent: OrderIntent, lot: Position, live: AccountLot
    ) -> OrderResult:
        """Settle poll: pid gone/reduced => PLACED at modelled ref; else UNRESOLVED."""
        assert intent.position_id is not None
        assert live.instrument_id is not None

        def _done(account: AccountBook) -> bool:
            now = next((p for p in account.lots if p.key == intent.position_id), None)
            return now is None or now.qty < live.qty - _FLAT_QTY_EPS

        state: Result[AccountBook, FeedError] | None = None
        fetched = await self._poll_reads(
            _PollPlan(
                state=state,
                step=lambda _previous, result: result,
                done=lambda current: isinstance(current, Ok) and _done(current.value),
                delays=_SETTLE_DELAYS_S,
            )
        )
        assert fetched is not None
        if isinstance(fetched, Err):
            return _failed(
                intent,
                "close ambiguous and settle re-read failed; unresolved",
                "unresolved",
            )
        now = next((p for p in fetched.value.lots if p.key == intent.position_id), None)
        if now is None:
            filled = live.qty
        else:
            filled = live.qty - now.qty
        if filled <= _FLAT_QTY_EPS:
            return _failed(
                intent,
                "close ambiguous: pid unchanged on settle read; unresolved",
                "unresolved",
            )
        # Modelled (not executed) ref price from captured rates bid/ask; never
        # the entry openRate. Missing/unusable rate => UNRESOLVED, no fill.
        try:
            ref_price = _close_ref_price(
                await self.client.rates(),
                live.instrument_id,
                live.side == "long",
            )
        except EtoroError:
            ref_price = None
        if ref_price is None:
            return _failed(
                intent,
                "close confirmed but modelled ref_price unavailable; unresolved",
                "unresolved",
            )
        return _closed_result(
            intent,
            _FillSpec(
                qty=filled, price=ref_price, commission=0.0, position_side=lot.type
            ),
        )

    async def cancel_order(self, order_id: str) -> Result[None, FeedError]:
        """Cancel a market open order by broker orderId (demo DELETE, Q10).

        Confirmed by re-read: the queued row must be gone. CLI cancel stays
        refused for etoro scopes (P3) — this is the internal adapter path.
        """
        if self.dry_run:
            return Err(feed_error("rejected", "etoro dry-run: refusing cancel"))
        bare = canonical_broker_id(order_id.removeprefix("etoro:"))
        if bare is None:
            return Err(feed_error("rejected", f"malformed order id {order_id!r}"))
        ambiguous = ""
        try:
            await self.client.cancel_market_open(bare)
        except EtoroError as exc:
            ambiguous = f" (DELETE {exc.kind}: {exc.message})"
        fetched = await self._read_account(marks=False)
        if isinstance(fetched, Err):
            err = cast("FeedError", fetched.error)
            return Err(feed_error("unresolved", err.message + ambiguous))
        if any(q.order_id == bare for q in fetched.value.pending_orders):
            return Err(
                feed_error(
                    "unresolved", f"cancel {bare} not confirmed on re-read{ambiguous}"
                )
            )
        return Ok(None)

    async def close(self) -> Result[None, FeedError]:
        """No persistent client to release (one AsyncClient per GET)."""
        return Ok(None)


def build_etoro_adapter(
    request: AdapterBuildRequest,
    client: EtoroClient | None = None,
    data_db_path: Path | None = None,
) -> EtoroAdapter:
    """Wire the etoro adapter from the shared build request.

    ``request.allow_oth`` is honoured: an off-hours order request is SENT, and a
    closed-market queued order is reported as accepted PENDING (no fill claimed).
    ``request.dry_run`` refuses placement at the adapter edge
    (``place_cohort``/``cancel_order``). ``client``/``data_db_path`` are the two
    eToro-only collaborators: a missing client resolves from the env, a missing
    data DB path from the repo layout.
    """
    return EtoroAdapter(
        scope=request.scope,
        config=request.cfg,
        ledger=request.ledger,
        dry_run=request.dry_run,
        log=request.log,
        client=client if client is not None else EtoroClient.from_env(),
        data_db_path=data_db_path if data_db_path is not None else resolve_db_path(),
        allow_oth=request.allow_oth,
    )


__all__ = [
    "EtoroAdapter",
    "EtoroClient",
    "EtoroError",
    "EtoroReadRequest",
    "build_etoro_adapter",
    "mid_price",
    "read_etoro_account",
    "reverse_map",
]
