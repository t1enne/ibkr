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
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Protocol

from src.bt.warmup import parse_warmup_days
from src.data.dl import DownloadRequest, download
from src.data.types import SyncResult
from src.db.path import resolve_db_path
from src.intervals import NATIVE_BAR
from src.live.types import LiveConfig

#: How long one sync may take before the bot gives up and retries. Deliberately
#: generous: a full-history backfill of a large universe is slow but finite.
SYNC_TIMEOUT_S = 900.0

#: The async download seam (the real ``download`` in production).
type DownloadFn = Callable[[DownloadRequest], Awaitable[SyncResult | None]]


@dataclass(frozen=True)
class SyncSettings:
    """Timeout plus the injected download seam for one sync call."""

    timeout_s: float = SYNC_TIMEOUT_S
    fetch: DownloadFn = download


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
    """
    from_date = derive_from_date(cfg, today)
    request = DownloadRequest(tuple(cfg.symbols), from_date=from_date, bar=NATIVE_BAR)
    with _exclusive_sync_lock():
        asyncio.run(_download(request, settings.timeout_s, settings.fetch))


__all__ = [
    "SYNC_TIMEOUT_S",
    "DownloadFn",
    "SyncFn",
    "SyncSettings",
    "derive_from_date",
    "sync_cfg",
    "sync_lock_path",
]
