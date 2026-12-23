"""Bot-side candle sync — derive the download and bound it (plan §5.4).

The bot must not trade a stale tail, so before every cycle it refreshes the
config's candles through the SAME ``data dl`` primitive an operator uses. This
module owns the DERIVATION (which symbols/bar/start date the config implies)
and the TIMEOUT (``download`` has none, and an unbounded one would wedge a
cycle forever). The seam is :class:`SyncFn`.

It also owns the HOST-WIDE sync lock. Concurrent bot processes (one per config)
sync overlapping symbols at once, so both would hammer the IBKR gateway and
duplicate the same download. One ``flock`` per candle DB serializes them: the
waiter proceeds when the holder's download finishes, and then finds no
remaining gaps. The lock is BLOCKING (unlike :func:`src.live.lease.file_lease`,
which is per-scope and refuses) because a queued download replays the same
idempotent work; the holder is bounded by ``SYNC_TIMEOUT_S`` and the kernel drops
the lock on crash, so blocking cannot wedge a bot. Held only around the download,
never for the bot's life.
"""

from __future__ import annotations

import asyncio
import fcntl
import math
import os
import sqlite3
from collections.abc import Awaitable, Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, Protocol, cast

import pandas as pd

from src.bt.warmup import parse_warmup_days
from src.data.dl import DownloadRequest, download
from src.data.types import SyncResult
from src.data.xcal import get_xcal, venue_open_on
from src.db.connection import get_connection
from src.db.path import resolve_db_path
from src.intervals import NATIVE_BAR, bar_minutes
from src.live.types import LiveConfig

if TYPE_CHECKING:
    from src.bot.journal import Journal

#: How long one sync may take before the bot gives up and retries. Deliberately
#: generous: a full-history backfill of a large universe is slow but finite.
SYNC_TIMEOUT_S = 900.0

#: The async download seam (the real ``download`` in production).
type DownloadFn = Callable[[DownloadRequest], Awaitable[SyncResult | None]]

#: Upper bound on how far back the fast path walks for a closed session bar.
#: Covers weeks of consecutive holidays; a larger closure is a calendar bug and
#: fails loudly rather than looping forever.
_BACKSTEP_LIMIT = 2048


def _utc_now() -> pd.Timestamp:
    """Production wall clock (UTC) for the sync fast path."""
    return pd.Timestamp.now(tz="UTC")


@dataclass(frozen=True)
class SyncSettings:
    """Timeout, clock, journal and the injected download seam for one sync."""

    timeout_s: float = SYNC_TIMEOUT_S
    fetch: DownloadFn = download
    now: Callable[[], pd.Timestamp] = _utc_now
    journal: Journal | None = None


class SyncFn(Protocol):
    """Runs the candle sync for a config; ``loop.py`` injects this seam."""

    def __call__(self, cfg: LiveConfig, *, today: date) -> None:
        """Fetch the config's candles; raise (or time out) to fail the cycle."""
        ...


def derive_from_date(cfg: LiveConfig, today: date) -> date:
    """The download's start date: *today* less the config's warmup span.

    The warmup string is a CALENDAR span (``"300d"``/``"1y"``), so the head of
    the window is ``today - span``: a cycle needs the warmup bars LEADING UP TO
    now, not to some long-past backtest start.
    """
    days = parse_warmup_days(cfg.warmup)
    return today - timedelta(days=math.ceil(days))


def sync_lock_path() -> str:
    """The host-wide candle-sync lock file: ``<candle db>.sync.lock``.

    Keyed on the candle DB, not the live DB and not any scope, so every bot
    process on the host that writes that DB resolves the SAME path — that shared
    path, not the file's existence, is what makes the lock mutual (the lock is
    the open fd).
    """
    return f"{resolve_db_path()}.sync.lock"


@contextmanager
def _exclusive_sync_lock() -> Generator[None]:
    """Blocking exclusive ``flock`` serializing bot candle syncs host-wide."""
    lock_path = sync_lock_path()
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


async def _download(
    request: DownloadRequest, timeout_s: float, fetch: DownloadFn
) -> None:
    """Fetch the request's candles under a bot-owned deadline (no timeout in dl)."""
    await asyncio.wait_for(fetch(request), timeout=timeout_s)


def _session_close_ms(start: pd.Timestamp, market: str | None) -> int | None:
    """Session close (ms epoch) for *start*'s session, or ``None`` if unknown.

    Out-of-range dates (or a venue with no calendar) return ``None`` so the
    caller can match on the open-session check alone instead of raising.
    """
    try:
        calendar = get_xcal(market)
        label = calendar.minute_to_session(start)
        return int(calendar.session_close(label).value // 1_000_000)
    except Exception:  # noqa: BLE001  # out-of-range date -> no close bound
        return None


def _closed_bar(start_ms: int, end_ms: int, market: str | None) -> bool:
    """Whether a bar on that grid belongs to an open session and fits its close."""
    start = cast("pd.Timestamp", pd.Timestamp(start_ms, unit="ms", tz="UTC"))
    if not venue_open_on(start, market):
        return False
    close_ms = _session_close_ms(start, market)
    if close_ms is None:
        return True
    return end_ms <= close_ms


def expected_bar_start_ms(now: pd.Timestamp, market: str | None = None) -> int:
    """Start (ms epoch) of the newest closed ``NATIVE_BAR`` session bar at *now*.

    A candidate bar must have closed (``end <= now``), start on an open minute
    for *market*'s calendar (early closes included) and end no later than that
    session's close. Steps back on the ``NATIVE_BAR`` grid until one matches;
    out-of-range dates fall back to the weekday rule via the xcal helpers.
    """
    minutes = bar_minutes(NATIVE_BAR)
    assert minutes is not None, f"NATIVE_BAR must parse: {NATIVE_BAR!r}"
    step_ms = minutes * 60_000
    moment = now.tz_convert("UTC") if now.tzinfo else now.tz_localize("UTC")
    now_ms = int(moment.timestamp() * 1000)
    candidate = (now_ms // step_ms) * step_ms
    for _ in range(_BACKSTEP_LIMIT):
        end_ms = candidate + step_ms
        if end_ms <= now_ms and _closed_bar(candidate, end_ms, market):
            return candidate
        candidate -= step_ms
    raise AssertionError(
        f"no closed {NATIVE_BAR} session bar within {_BACKSTEP_LIMIT} steps of {now}"
    )


def _utc_moment(now: datetime) -> pd.Timestamp:
    """Normalise *now* to a UTC ``pd.Timestamp``; a naive value is taken as UTC.

    Accepts stdlib aware ``datetime`` and pandas ``Timestamp`` alike so the
    pure decision API never depends on a caller's clock shape.
    """
    moment = cast("pd.Timestamp", pd.Timestamp(now))
    return moment.tz_convert("UTC") if moment.tzinfo else moment.tz_localize("UTC")


def bar_due(
    last_dl_ms: int | None, *, now: datetime, market: str | None = None
) -> bool:
    """Whether a download is due for a symbol's newest stored candle at *now*.

    Pure: no DB, clock read or network. ``None`` (no stored candle) is due;
    otherwise due iff the stored tail predates the newest closed
    ``NATIVE_BAR`` venue-session bar expected at *now*.
    """
    if last_dl_ms is None:
        return True
    return last_dl_ms < expected_bar_start_ms(_utc_moment(now), market)


def symbols_due(
    last_dl_candle: Mapping[str, int | None],
    *,
    now: datetime,
    market: str | None = None,
) -> dict[str, bool]:
    """Per-symbol :func:`bar_due` verdicts, preserving input keys and order.

    ``any(verdicts.values())`` is the sync's download decision; an empty input
    yields ``{}`` and therefore False (nothing to fetch).
    """
    moment = _utc_moment(now)
    return {
        symbol: bar_due(ms, now=moment, market=market)
        for symbol, ms in last_dl_candle.items()
    }


def _last_dl_candles(symbols: tuple[str, ...]) -> dict[str, int | None]:
    """Newest stored candle timestamp (ms) per config symbol, one SQL query.

    ``candle.ticker`` is stored UPPERCASE, so the grouped ``MAX(timestamp)``
    rows map back onto each ORIGINAL config key (lowercase symbols included).
    An absent ticker or a missing DB/table yields ``None`` => due => download.
    """
    if not symbols:
        return {}
    upper = tuple(dict.fromkeys(symbol.upper() for symbol in symbols))
    placeholders = ",".join("?" * len(upper))
    try:
        con = get_connection()
        try:
            rows = con.execute(
                "SELECT ticker, MAX(timestamp) FROM candle "
                f"WHERE ticker IN ({placeholders}) GROUP BY ticker",
                upper,
            ).fetchall()
        finally:
            con.close()
    except sqlite3.Error:
        rows = []
    newest_by_upper = {str(ticker).upper(): int(ts) for ticker, ts in rows}
    return {symbol: newest_by_upper.get(symbol.upper()) for symbol in symbols}


def _iso(ms: int) -> str:
    """UTC ISO rendering of an epoch-ms timestamp."""
    return pd.Timestamp(ms, unit="ms", tz="UTC").isoformat()


def _skip_fields(
    newest_ms: int | None, expected_ms: int, market: str | None
) -> dict[str, str]:
    """The structured ``sync.skip`` field set.

    ``newest`` is the max of the per-symbol stored tails; an empty universe has
    no tail and logs the explicit sentinel ``none`` instead of a fake ISO time.
    """
    return {
        "newest": _iso(newest_ms) if newest_ms is not None else "none",
        "expected": _iso(expected_ms),
        "market": market or "default",
    }


def _emit_skip(journal: Journal | None, fields: dict[str, str]) -> None:
    """Journal the skip line; a journal failure never breaks the sync path."""
    if journal is None:
        return
    try:
        journal.emit("INFO", "sync.skip", fields)
    except Exception:  # noqa: BLE001  # logging is never on the trade path
        return


def sync_cfg(
    cfg: LiveConfig,
    *,
    today: date,
    settings: SyncSettings = SyncSettings(),
) -> None:
    """Sync the candles the config needs, bounded by *settings.timeout_s*.

    The download always asks for the STORED granularity (``NATIVE_BAR``): the
    candle series holds one cadence, so ``bars[0]`` — an OUTPUT request, "1d"
    for most configs — must never be written into it. A raise or a timeout
    propagates: the loop maps it to exit 1 and never runs the cycle on the
    stale tail.

    Fast path: one grouped ``MAX(timestamp)`` query feeds the pure
    :func:`symbols_due` decision; when every config symbol already holds the
    most recent closed ``NATIVE_BAR`` venue-session bar, skip the lock and
    download (journaling one ``sync.skip`` line).
    """
    now = settings.now()
    last_dl_candle = _last_dl_candles(cfg.symbols)
    verdicts = symbols_due(last_dl_candle, now=now, market=cfg.exchange)
    if any(verdicts.values()):
        from_date = derive_from_date(cfg, today)
        request = DownloadRequest(
            tuple(cfg.symbols), from_date=from_date, bar=NATIVE_BAR
        )
        with _exclusive_sync_lock():
            asyncio.run(_download(request, settings.timeout_s, settings.fetch))
        return
    newest = max((ms for ms in last_dl_candle.values() if ms is not None), default=None)
    expected = expected_bar_start_ms(_utc_moment(now), cfg.exchange)
    _emit_skip(settings.journal, _skip_fields(newest, expected, cfg.exchange))
    return


__all__ = [
    "SYNC_TIMEOUT_S",
    "DownloadFn",
    "SyncFn",
    "SyncSettings",
    "bar_due",
    "derive_from_date",
    "expected_bar_start_ms",
    "symbols_due",
    "sync_cfg",
    "sync_lock_path",
]
