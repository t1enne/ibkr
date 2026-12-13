"""eToro adapter (P1): read-only portfolio book + resolver, no placement.

Sim-shape (``owns_book=True``): ``read_book`` is one demo-portfolio GET mapped
to a snapshot — it never persists, so a dry run writes nothing by
construction. Placement methods return ``Err(rejected)`` ("not wired") and
contain NO POST code paths; P2 adds placement behind captured-response
fixtures (spec §E). The HTTP edge raises :class:`EtoroError` only (never a
``FeedError`` leak); adapter methods convert it at the boundary. Position
fields follow the eToro skill's documented portfolio shape — the P0 capture
was flat (0 positions), so entry shape beyond ``clientPortfolio``/``credit``
remains skill-documented, not capture-proven (see fixtures README).
``read_book`` fails closed (Err) on any non-empty ``positions[]`` (Q3
unproven-shape gate): mapping hand-built qty/sign/SLTP semantics pre-P2
would silently mis-book the cycle. ``parse_position`` survives only as the
pid-namespacing identity invariant used by attest (``etoro:<pid>``).
"""

from __future__ import annotations

import math
import os
import sqlite3
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import httpx
import pandas as pd

from src.bt.state import ActionType, PortfolioState, Position
from src.db.models.broker_symbol import canonical_broker_id
from src.db.path import resolve_db_path
from src.live.identity import OrderOutcome
from src.live.ledger import SqliteLedger
from src.live.pure import OrderResult
from src.live.result import Err, Ok, Result
from src.live.types import (
    FeedError,
    LiveConfig,
    OrderIntent,
    PortfolioSnapshot,
    feed_error,
)

BASE_URL = "https://public-api.etoro.com/api/v1"
_DEMO_PORTFOLIO = "/trading/info/demo/portfolio"
_SEARCH = "/market-data/search"
_INSTRUMENTS = "/market-data/instruments"
_SEARCH_FIELDS = "instrumentId,internalSymbolFull,displayname"
_FLAT_QTY_EPS = 1e-9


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


def _level(value: object) -> float | None:
    """A protective rate, or ``None`` when absent/zero (wire "no leg")."""
    number = _float(value)
    return number if number not in (None, 0.0) else None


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
    return ParsedPosition(
        position_id=f"etoro:{pid}",
        instrument_id=iid,
        ticker=reverse.get(iid, f"ETORO#{iid}"),
        is_buy=is_buy,
        units=abs(units),
        open_rate=open_rate,
        stop_loss=_level(_pick(raw, "stopLossRate", "StopLossRate")),
        take_profit=_level(_pick(raw, "takeProfitRate", "TakeProfitRate")),
    )


def parse_portfolio(
    body: Mapping[str, object], reverse: Mapping[str, str]
) -> tuple[tuple[ParsedPosition, ...], float]:
    """Map a captured portfolio body to (positions, credit cash)."""
    root = _pick(body, "clientPortfolio", "ClientPortfolio")
    book: Mapping[str, object] = body if not isinstance(root, Mapping) else root
    raw_positions = _pick(book, "positions", "Positions")
    cash = _float(_pick(book, "credit", "Credit"))
    if not isinstance(raw_positions, list) or cash is None:
        raise EtoroError("bad_fixture", "portfolio missing positions[] or credit")
    parsed = tuple(parse_position(raw, reverse) for raw in raw_positions)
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


def _tradability_proven(row: Mapping[str, object]) -> bool:
    """True only if captured metadata proves USD quote AND tradable/by-units.

    P0 metadata carries neither field family, so this is False on proven
    shapes today — the resolver fails closed (Q5) rather than inventing
    tradability. When real fields land, both proofs must be present.
    """
    currency = _pick(row, "quoteCurrency", "QuoteCurrency", "currency", "Currency")
    flags = [
        _pick(row, name)
        for name in ("isTradable", "tradable", "supportsByUnits", "allowByUnits")
    ]
    currency_ok = isinstance(currency, str) and currency.upper() == "USD"
    tradable_ok = any(flag is True for flag in flags)
    return currency_ok and tradable_ok


@dataclass(frozen=True)
class EtoroClient:
    """The httpx edge: demo base URL + skill auth headers, GETs ONLY (P1)."""

    public_key: str
    user_key: str
    base_url: str = BASE_URL

    @classmethod
    def from_env(cls) -> EtoroClient:
        """Client from ``ETORO_PUBLIC_KEY``/``ETORO_API_KEY`` (may be empty)."""
        return cls(
            public_key=os.environ.get("ETORO_PUBLIC_KEY", ""),
            user_key=os.environ.get("ETORO_API_KEY", ""),
        )

    async def get_json(
        self, path: str, params: Mapping[str, str] | None = None
    ) -> Mapping[str, object]:
        """One authenticated GET; every failure is an ``EtoroError``."""
        if not self.public_key or not self.user_key:
            raise EtoroError("auth", "etoro credentials not configured")
        headers = {
            "x-request-id": str(uuid.uuid4()),
            "x-api-key": self.public_key,
            "x-user-key": self.user_key,
        }
        try:
            async with httpx.AsyncClient(base_url=self.base_url) as client:
                response = await client.get(path, params=params, headers=headers)
        except httpx.HTTPError as exc:
            raise EtoroError("transport", f"etoro GET {path} failed: {exc}") from exc
        if response.status_code in (401, 403):
            raise EtoroError("auth", f"etoro GET {path} -> {response.status_code}")
        if response.status_code == 429:
            raise EtoroError("rate_limit", f"etoro GET {path} -> 429")
        if response.status_code >= 400:
            raise EtoroError("rejected", f"etoro GET {path} -> {response.status_code}")
        try:
            body = response.json()
        except ValueError as exc:
            raise EtoroError(
                "bad_fixture", f"etoro GET {path} returned non-JSON"
            ) from exc
        if not isinstance(body, Mapping):
            raise EtoroError(
                "bad_fixture", f"etoro GET {path} returned non-object JSON"
            )
        return cast("Mapping[str, object]", body)

    async def portfolio(self) -> Mapping[str, object]:
        """The demo portfolio (captured shape: ``clientPortfolio.*``)."""
        return await self.get_json(_DEMO_PORTFOLIO)

    async def search(self, ticker: str) -> Mapping[str, object]:
        """Search one ticker (``fields`` is required by the API)."""
        params = {"internalSymbolFull": ticker, "fields": _SEARCH_FIELDS}
        return await self.get_json(_SEARCH, params)

    async def instruments(self, broker_id: str) -> Mapping[str, object]:
        """Metadata for one instrument id."""
        return await self.get_json(_INSTRUMENTS, {"instrumentIds": broker_id})


def _ro_connect(db_path: Path) -> sqlite3.Connection | None:
    """A read-only connection, or ``None`` when the file/table is unusable."""
    if not db_path.exists():
        return None
    try:
        return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.Error:
        return None


def _candidate_id(db_path: Path, ticker: str) -> str | None:
    """The stored ``(etoro, ticker)`` candidate id — read-only, never written."""
    conn = _ro_connect(db_path)
    if conn is None:
        return None
    try:
        found = conn.execute(
            "SELECT broker_id FROM broker_symbol WHERE broker = 'etoro' AND ticker = ?",
            (ticker.upper(),),
        ).fetchone()
    except sqlite3.Error:
        return None
    finally:
        conn.close()
    return canonical_broker_id(found[0]) if found is not None else None


def _reverse_map(db_path: Path) -> dict[str, str]:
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


def unprotected_rows(
    book: PortfolioState, parsed: tuple[ParsedPosition, ...] | None
) -> tuple[OrderResult, ...]:
    """UNPROTECTED rows for armed lots whose attached rates do not verify."""
    by_pid = {pos.position_id: pos for pos in parsed or ()}
    rows: list[OrderResult] = []
    for lots in book.positions.values():
        for lot in lots:
            if lot.qty <= _FLAT_QTY_EPS or not lot.position_id:
                continue
            if lot.stop_loss is None and lot.take_profit is None:
                continue
            live = by_pid.get(lot.position_id)

            def _matches(want: float | None, got: float | None) -> bool:
                return want is None or (
                    got is not None and math.isclose(want, got, rel_tol=0, abs_tol=1e-9)
                )

            if live is None or not (
                _matches(lot.stop_loss, live.stop_loss)
                and _matches(lot.take_profit, live.take_profit)
            ):
                rows.append(_unprotected_row(lot.symbol, lot.position_id, lot.qty))
    return tuple(rows)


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


@dataclass(frozen=True)
class EtoroAdapter:
    """Sim-shape read adapter: portfolio GET book, resolver, attest. No POSTs."""

    scope: str
    config: LiveConfig
    ledger: SqliteLedger
    dry_run: bool
    log: Callable[[str], None]
    client: EtoroClient
    data_db_path: Path
    owns_book: bool = True
    _cache: dict[str, str] = field(default_factory=dict)

    async def _fetch_positions(
        self,
    ) -> Result[tuple[tuple[ParsedPosition, ...], float], FeedError]:
        """One fresh portfolio read mapped to positions + credit cash."""
        try:
            body = await self.client.portfolio()
            return Ok(parse_portfolio(body, _reverse_map(self.data_db_path)))
        except EtoroError as exc:
            return Err(feed_error(exc.kind, exc.message))

    async def read_book(self) -> Result[PortfolioSnapshot, FeedError]:
        """The account book from one portfolio GET; persists nothing (dry-safe)."""
        fetched = await self._fetch_positions()
        if isinstance(fetched, Err):
            return Err(cast("FeedError", fetched.error))
        positions, cash = fetched.value
        if positions:
            return Err(
                feed_error(
                    "bad_fixture",
                    "etoro portfolio positions[] non-empty: Q3 unproven-shape "
                    "gate — captured portfolio is flat; position mapping in "
                    "read_book disabled until captured-nonflat capture proves "
                    "semantics (P2 gate)",
                )
            )
        as_of = pd.Timestamp.now(tz="UTC")
        grouped: dict[str, list[Position]] = {}
        for pos in positions:
            grouped.setdefault(pos.ticker, []).append(
                Position(
                    symbol=pos.ticker,
                    qty=pos.units,
                    entry_price=pos.open_rate,
                    entry_time=as_of,
                    stop_loss=pos.stop_loss,
                    take_profit=pos.take_profit,
                    last_price=pos.open_rate,
                    type=ActionType.long if pos.is_buy else ActionType.short,
                    position_id=pos.position_id,
                )
            )
        book = PortfolioState(
            cash=cash,
            positions={sym: tuple(items) for sym, items in grouped.items()},
            trades=(),
            equity_curve=(),
            initial_capital=(
                self.ledger.initial_capital_of(self.scope)
                or self.config.initial_capital
            ),
        )
        return Ok(PortfolioSnapshot(portfolio=book, as_of=as_of))

    async def resync(self) -> Result[tuple[OrderResult, ...], FeedError]:
        """No-op: SL/TP rest server-side at eToro; nothing to reconcile here."""
        return Ok(())

    async def resolve_ticker(self, ticker: str) -> Result[str, FeedError]:
        """Read-only resolver for OPENS: candidate row + live exact verification.

        Verifies THIS cycle: exactly-one exact search match whose canonical
        id equals the stored candidate, plus a metadata row naming the same
        ticker/id with proven USD/tradable fields. Any miss, mismatch,
        ambiguity, stale metadata position, or unproven tradability (Q5: P0
        metadata has no such fields) is ``Err(rejected)`` with NO fallback
        to the stored id and NO data-DB write — in dry and non-dry cycles
        alike. Closes/attest never call this (pid-only resolution, §D.7).
        """
        key = ticker.upper()
        if key in self._cache:
            return Ok(self._cache[key])
        candidate = _candidate_id(self.data_db_path, key)
        if candidate is None:
            return Err(feed_error("rejected", f"no etoro mapping row for {key}", key))
        try:
            found = parse_search_exact(await self.client.search(key), key)
            row = (
                parse_instrument_row(
                    await self.client.instruments(candidate), candidate
                )
                if found == candidate
                else None
            )
        except EtoroError as exc:
            return Err(feed_error(exc.kind, exc.message, key))
        symbol = _pick(row, "symbolFull", "internalSymbolFull") if row else None
        if found != candidate or row is None or symbol != key:
            return Err(
                feed_error("rejected", f"etoro verification failed for {key}", key)
            )
        if not _tradability_proven(row):
            return Err(
                feed_error(
                    "rejected", f"etoro metadata tradability unproven for {key}", key
                )
            )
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
        fetched = await self._fetch_positions()
        parsed = fetched.value[0] if isinstance(fetched, Ok) else None
        return Ok(unprotected_rows(book, parsed))

    async def place(
        self, book: PortfolioState, intent: OrderIntent
    ) -> Result[OrderResult, FeedError]:
        """P1: placement is not wired (P2) — refused, no POST path exists."""
        return Err(feed_error("rejected", "etoro placement not wired (P2)"))

    async def place_cohort(
        self, book: PortfolioState, intents: tuple[OrderIntent, ...]
    ) -> Result[tuple[OrderResult, ...], FeedError]:
        """P1: placement is not wired (P2) — refused, no POST path exists."""
        return Err(feed_error("rejected", "etoro placement not wired (P2)"))

    async def cancel_order(self, order_id: str) -> Result[None, FeedError]:
        """P1: cancel is deferred (P3) — refused, no DELETE path exists."""
        return Err(feed_error("rejected", "etoro cancel not wired (P3)"))

    async def close(self) -> Result[None, FeedError]:
        """No persistent client to release (one AsyncClient per GET)."""
        return Ok(None)


def build_etoro_adapter(
    cfg: LiveConfig,
    scope: str,
    ledger: SqliteLedger,
    dry_run: bool,
    log: Callable[[str], None],
    *,
    client: EtoroClient | None = None,
    data_db_path: Path | None = None,
    allow_oth: bool = False,
) -> EtoroAdapter:
    """Wire the etoro adapter for one cycle (keyword-only client injection).

    ``--allow-oth`` has no eToro meaning: it is ignored with a warning, so a
    config shipping ``allow_oth=true`` still runs. ``dry_run`` needs no
    placement guard here because P1 has no placement path at all.
    """
    if allow_oth:
        log("etoro: --allow-oth ignored (no eToro meaning)")
    return EtoroAdapter(
        scope=scope,
        config=cfg,
        ledger=ledger,
        dry_run=dry_run,
        log=log,
        client=client if client is not None else EtoroClient.from_env(),
        data_db_path=data_db_path if data_db_path is not None else resolve_db_path(),
    )


__all__ = ["EtoroAdapter", "EtoroClient", "EtoroError", "build_etoro_adapter"]
