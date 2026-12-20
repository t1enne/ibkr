import asyncio
import math
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from typing import cast

from ib_rest_api_client.api.trading_market_data import get_iserver_marketdata_history
from ib_rest_api_client.models import (
    GetIserverMarketdataHistoryDirection,
    IserverHistoryBidAskResponse,
    SingleHistoricalBarBidAsk,
)
from peewee import SQL, fn

from src.data.types import CandleDict, CandleSchema, SymbolSchema, db
from src.data.xcal import is_non_trading_day
from src.db.models.broker_symbol import broker_id_for, canonical_broker_id
from src.shared.runtime_log import error as _log_error
from src.shared.runtime_log import info as _log_info
from src.shared.runtime_log import warn as _log_warn

from .client import default_client
from .rate_limiter import with_retry
from .shared import get_contract_info

# Maximum number of candles per API request. The gateway truncates a history
# response at about this many bars whatever ``period`` asked for, so it is also
# the target size of a chunk the walk tries to ask for.
MAX_CANDLES_PER_REQUEST = 1000

# Maximum period (in days) for a single IBKR API request.
# The API rejects periods longer than 365 days. For bar sizes shorter
# than 1d (e.g. 1h), the effective limit may be lower, but 365d is the
# documented maximum for daily bars and serves as an upper bound.
MAX_PERIOD_DAYS = 365

# Pause (seconds) between chunked history requests in _fetch_candles_iterative.
# IBKR caps each response at ~2000 bars, so a multi-year hourly backfill issues
# many back-to-back calls that can trip the gateway's server-side rate limiter
# (HTTP 429/503). This delay spreads the requests to stay under that threshold.
CHUNK_DELAY_S = 1.0

# Upper bound (seconds) for the adaptive inter-chunk delay. Doubled on repeated
# throttling responses so a sustained burst backs off up to this cap before
# giving up, then decays back toward CHUNK_DELAY_S once requests succeed.
CHUNK_DELAY_MAX_S = 60.0

# Statuses the gateway serves when we must slow down: 429 (pacing violation) and
# 503 (server-side rate limiter). Both retry the SAME window after backoff; only
# exhausting CHUNK_THROTTLE_ATTEMPTS aborts the symbol.
CHUNK_THROTTLE_STATUSES = frozenset({429, 503})

#: Throttled retries one window may burn before the symbol is reported failed.
CHUNK_THROTTLE_ATTEMPTS = 6

#: SQL day bucket of a candle timestamp (UTC epoch millis). The same key
#: :func:`find_internal_gaps` scans, so a stored "session" and a missing day are
#: the same thing.
_DAY_SQL = "DATE(datetime(timestamp/1000, 'unixepoch'))"

#: Shortest stored range a density is measured over. Two bars an hour apart say
#: nothing about how many bars a session holds — they are one session's adjacency.
MIN_DENSITY_SPAN_MS = 86_400_000

#: Densest believable session: one bar a minute, round the clock. Nothing here
#: fetches finer than ``1h``, so a higher figure means the stored span is broken
#: (a bad timestamp, a mixed bar size), not that the venue is that busy.
MAX_BARS_PER_SESSION = 1440.0


class CandleFetchError(RuntimeError):
    """A history window could not be fetched (throttled out or bad response)."""


def _days_spanning(delta: timedelta) -> int:
    """Whole days *delta* touches, rounded up, never below one."""
    days = math.ceil(delta.total_seconds() / 86_400)
    assert days >= 0, delta
    return max(1, days)


def _next_period_days(bars: int, span: timedelta) -> int:
    """Smallest ``period`` request that still fills a chunk of *bars* bars.

    The gateway caps a response at ``MAX_CANDLES_PER_REQUEST`` bars, so asking
    for more calendar days than the bars can cover only inflates the work the
    server does to answer — and an over-long ``period`` is what trips its rate
    limiter. The chunk just received carries the density for THIS bar size and
    session: *bars* bars over *span* calendar days. Ask for the days that would
    hold one full chunk at that density, clamped to ``MAX_PERIOD_DAYS``.

    A degenerate chunk (no bars, or no span) teaches nothing, so it falls back
    to the bar-agnostic ceiling.
    """
    span_days = span.total_seconds() / 86_400
    if bars <= 0 or span_days <= 0.0:
        return MAX_PERIOD_DAYS
    bars_per_day = bars / span_days
    wanted = math.ceil(MAX_CANDLES_PER_REQUEST / bars_per_day)
    assert wanted >= 1, (bars, span)
    return min(wanted, MAX_PERIOD_DAYS)


def _retry_after_seconds(headers: Mapping[str, str]) -> float | None:
    """Seconds the gateway asked us to wait, from a ``Retry-After`` header.

    Only the delta-seconds form is read: the HTTP-date form is rare on the
    gateway, and an unparseable header must not be guessed into a long sleep.
    """
    for name, value in headers.items():
        if name.lower() != "retry-after":
            continue
        try:
            seconds = float(value.strip())
        except ValueError:
            return None
        if not math.isfinite(seconds) or seconds <= 0.0:
            return None
        return min(seconds, CHUNK_DELAY_MAX_S)
    return None


def _throttle_delay_s(current: float, headers: Mapping[str, str]) -> float:
    """Next inter-chunk delay after a 429/503: the gateway's hint, or doubling.

    A hint larger than the doubling curve wins — the server is telling us the
    wait it enforces, and retrying sooner would only burn a bounded retry. A
    smaller hint does not shorten the curve: the retry budget is small enough
    that the backoff growth is worth keeping.
    """
    doubled = min(current * 2.0, CHUNK_DELAY_MAX_S)
    hinted = _retry_after_seconds(headers)
    if hinted is None:
        return doubled
    return min(max(doubled, hinted), CHUNK_DELAY_MAX_S)


def _refuse_unmapped_series(conid: int, ticker: str) -> None:
    """Refuse a batch whose series key is not bound to *conid* in ``broker_symbol``.

    ``on_conflict_ignore`` drops the incoming row on the ``(ticker, timestamp)``
    unique index, so a cross-venue mix-up would look exactly like a successful
    re-download: the fetch reports done and the bar count never moves. The mapping
    is the only place a series' contract id lives, so it is what the batch is
    checked against — an unmapped series is refused too, because bars under a key
    nobody recorded a contract for cannot be attributed afterwards.

    Raises:
        ValueError: the series is unmapped, or bound to a different conid.
    """
    stored = broker_id_for(ticker)
    if stored is None:
        raise ValueError(
            f"no ibkr broker id for {ticker} in broker_symbol; refusing to write "
            f"candles for conid {conid}"
        )
    if stored != canonical_broker_id(conid):
        raise ValueError(
            f"candle series {ticker} already belongs to conid {stored}; "
            f"refusing to write conid {conid}"
        )


def _chunked_insert(
    conid: int, insert_data: list[CandleDict], batch_size: int = 500
) -> None:
    """Insert candles in batches to avoid SQLite's variable limit.

    *conid* is the contract the batch was FETCHED for and travels beside the rows
    because a candle row is keyed by the tape (``ticker``, ``timestamp``); it is
    what the series-ownership guard checks, never a stored column.
    """
    if not insert_data:
        return
    tickers = {row["ticker"] for row in insert_data}
    if len(tickers) != 1:
        raise ValueError(f"one candle batch must be one series, got {sorted(tickers)}")
    for i in range(0, len(insert_data), batch_size):
        batch = insert_data[i : i + batch_size]
        _refuse_unmapped_series(conid, batch[0]["ticker"])
        with db.atomic():
            CandleSchema.insert_many(batch).on_conflict_ignore().execute()


def date_to_timestamp(d: date) -> int:
    return int(datetime.combine(d, datetime.min.time()).timestamp() * 1000)


def timestamp_to_datetime(ts: int) -> datetime:
    """Convert ms epoch timestamp (UTC) to naive UTC datetime."""
    return datetime.fromtimestamp(ts / 1000, tz=UTC).replace(tzinfo=None)


def _stored_market(ticker: str) -> str | None:
    """The venue recorded for *ticker* in the `symbol` table, if any.

    Reading the row directly (rather than through ``resolve_symbols``) keeps this
    module free of a cycle: ``src.data.symbols`` imports this package.
    """
    row = SymbolSchema.get_or_none(SymbolSchema.ticker == ticker)
    return row.market if row is not None else None


def _is_all_non_trading(
    gap_start: datetime,
    gap_end: datetime,
    market: str | None = None,
) -> bool:
    """Check if every date in [gap_start, gap_end] is a non-trading day.

    The boundaries are partial by construction, so neither end is judged as a
    whole day:

    - **Start day** is skipped always. A gap begins at the last stored bar —
      mid-session — so the remainder of that day was never expected to exist.
      Deliberately date-based: the universe spans markets with different session
      hours, so no single close time would be right.
    - **Future days** (past today, UTC) are skipped. Bars for a day not yet
      started cannot be owed, so the tail beyond today is settled by today's
      own judgement.

    Today is NOT skipped: bars land through the session and the gateway serves
    them, and a bot must see the latest hourly/daily bar. Re-fetching an
    unsettled tail is idempotent (unique index), so the cost is one small
    window, not a wrong bar.

    *market* selects the holiday calendar (see :mod:`src.data.xcal`); ``None``
    keeps the historical New York one.

    Examples (today = Mon, last bar Fri 15:30, gap runs to Tue):
      → Sun 10:23:  Sat+Sun are non-trading, nothing else in range → True
      → Mon 23:59:  Mon is today and a trading day → False
      → Thu 09:00:  Wed is past and a trading day → False
    """
    # Only days strictly in the future are exempt: today may already hold bars
    # the vendor has served, so it is judged like any past day.
    today = _today_utc()

    d = gap_start.date()
    end = gap_end.date()
    while d <= end:
        dt = datetime.combine(d, datetime.min.time())
        # The gap starts mid-session at the last stored bar, so the rest of
        # that day is not owed.
        if d == gap_start.date():
            d += timedelta(days=1)
            continue
        # A future day lies beyond the requested window and owes nothing yet.
        if d > today:
            d += timedelta(days=1)
            continue
        if not is_non_trading_day(dt, market):
            return False
        d += timedelta(days=1)
    return True


def _today_utc() -> date:
    """UTC today — the clock domain of every stored timestamp.

    ``timestamp_to_datetime`` yields naive UTC, so the forward edge must be
    judged in UTC too; a local date runs a day ahead east of Greenwich. A seam,
    so a test can pin the forward-edge clock.
    """
    return datetime.now(UTC).date()


def calculate_gaps(
    requested_from: datetime,
    requested_to: datetime,
    oldest_existing: int | None,
    newest_existing: int | None,
    market: str | None = None,
) -> list[tuple[datetime, datetime]]:
    """Calculate gaps between requested date range and existing data.

    Pure function that returns a list of (start, end) tuples representing
    missing date ranges that need to be fetched.

    Detects TWO kinds of gaps:
    1. Backward gap: before the oldest existing candle
    2. Forward gap: after the newest existing candle

    Gaps that consist entirely of non-trading days (weekends + holidays)
    are filtered out.

    Internal gaps (missing days BETWEEN existing candles) are detected
    separately by find_internal_gaps() — that function operates at day
    granularity, while this function uses exact timestamp precision.

    Args:
        requested_from: Start of the requested datetime range
        requested_to: End of the requested datetime range
        oldest_existing: Oldest timestamp in DB (ms), or None if empty
        newest_existing: Newest timestamp in DB (ms), or None if empty
        market: Venue whose holiday calendar filters the edges (``None`` = US)

    Returns:
        List of (start_datetime, end_datetime) tuples for gaps to fetch,
        sorted chronologically.
    """
    gaps: list[tuple[datetime, datetime]] = []

    if oldest_existing is None and newest_existing is None:
        return [(requested_from, requested_to)]

    if oldest_existing is None:
        oldest_existing = newest_existing
    if newest_existing is None:
        newest_existing = oldest_existing

    existing_from_ts = cast(int, oldest_existing)
    existing_to_ts = cast(int, newest_existing)

    existing_from = timestamp_to_datetime(existing_from_ts)
    existing_to = timestamp_to_datetime(existing_to_ts)

    # 1. Backward gap: strictly before the oldest existing candle
    if requested_from < existing_from and not _is_all_non_trading(
        requested_from, existing_from, market
    ):
        gaps.append((requested_from, existing_from))

    # 2. Forward gap: strictly after the newest existing candle
    if existing_to < requested_to and not _is_all_non_trading(
        existing_to, requested_to, market
    ):
        gaps.append((existing_to, requested_to))

    return gaps


def find_internal_gaps(
    ticker: str,
    requested_from: datetime,
    requested_to: datetime,
    max_gap_hours: float = 48.0,
    market: str | None = None,
) -> list[tuple[datetime, datetime]]:
    """Find missing data INTERNAL to the existing range by scanning
    consecutive candle timestamps.

    Unlike calculate_gaps() which only looks at the edges (oldest/newest),
    this function detects a gap between two existing candles where the
    time difference exceeds max_gap_hours — indicating a full trading
    day (or more) of missing data.

    This is needed because IBKR's API may fail to return certain days
    during a fetch, or a previous sync may have completed but skipped
    a trading day (e.g. due to API limits or transient errors that were
    swallowed).

    Args:
        ticker: Symbol to check for internal gaps
        requested_from: Lower bound for gap detection
        requested_to: Upper bound for gap detection
        max_gap_hours: Max allowed hours between consecutive candles.
                        Default 48h (covers weekend Fri 21:00 → Mon 15:30).
        market: Venue whose holiday calendar decides which missing days are
                        real gaps (``None`` = New York).

    Returns:
        List of (gap_start, gap_end) tuples for internal gaps found.
    """
    from peewee import SQL

    # Get all distinct trading days within the requested range
    days: list[str] = [
        r.date
        for r in CandleSchema.select(
            SQL("DATE(datetime(timestamp/1000, 'unixepoch'))").alias("date")
        )
        .where(
            CandleSchema.ticker == ticker,
            CandleSchema.timestamp >= int(requested_from.timestamp() * 1000),
            CandleSchema.timestamp <= int(requested_to.timestamp() * 1000),
        )
        .distinct()
        .order_by(SQL("date"))
    ]

    if not days:
        return []

    gaps: list[tuple[datetime, datetime]] = []
    for i in range(len(days) - 1):
        curr = datetime.strptime(days[i], "%Y-%m-%d")
        nxt = datetime.strptime(days[i + 1], "%Y-%m-%d")
        gap_days = (nxt - curr).days

        if gap_days == 1:
            # Adjacent trading days — no gap
            continue

        # Scan each missing day to find the first and last non-holiday/non-weekend days
        missing_start: datetime | None = None
        missing_end: datetime | None = None

        for offset in range(1, gap_days):
            missing_day = curr + timedelta(days=offset)
            if is_non_trading_day(missing_day, market):
                # If we were tracking a gap range, close it before the holiday
                if missing_start is not None:
                    if missing_end is not None:
                        gaps.append((missing_start, missing_end))
                    missing_start = None
                    missing_end = None
                continue

            # This is a real missing trading day
            if missing_start is None:
                missing_start = missing_day
            missing_end = missing_day + timedelta(days=1)  # end is exclusive

        # Close any remaining gap range
        if missing_start is not None and missing_end is not None:
            gaps.append((missing_start, missing_end))

    return gaps


def _merge_and_sort_gaps(
    gaps: list[tuple[datetime, datetime]],
) -> list[tuple[datetime, datetime]]:
    """Merge overlapping/adjacent gaps and sort chronologically.

    Args:
        gaps: List of (start, end) gap tuples (unsorted, possibly overlapping)

    Returns:
        Merged, sorted list of non-overlapping gaps
    """
    if not gaps:
        return []

    # Sort by start time
    sorted_gaps = sorted(gaps, key=lambda g: g[0])
    merged: list[tuple[datetime, datetime]] = [sorted_gaps[0]]

    for start, end in sorted_gaps[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            # Overlapping or adjacent — merge
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))

    return merged


def get_existing_range_sync(ticker: str) -> tuple[int | None, int | None]:
    """Returns (oldest_timestamp, newest_timestamp) for ticker, or (None, None) if empty.

    Synchronous — use get_existing_range() from async contexts to avoid blocking the event loop.
    """
    result = (
        CandleSchema.select(
            fn.MIN(CandleSchema.timestamp).alias("oldest"),
            fn.MAX(CandleSchema.timestamp).alias("newest"),
        )
        .where(CandleSchema.ticker == ticker)
        .first()
    )

    if result is None or result.oldest is None:
        return None, None
    return result.oldest, result.newest


async def get_existing_range(ticker: str) -> tuple[int | None, int | None]:
    """Async wrapper around get_existing_range_sync to avoid blocking the event loop."""
    return await asyncio.to_thread(get_existing_range_sync, ticker)


async def _fetch_candles_iterative(
    conid: int,
    ticker: str,
    bar: str,
    from_datetime: datetime,
    to_datetime: datetime,
    on_chunk: Callable[[list[CandleDict]], None] | None = None,
    on_rows: Callable[[int], None] | None = None,
) -> list[CandleDict]:
    """Iteratively fetch candles from IBKR API for a given datetime range.

    Walks BACKWARD from ``to_datetime`` down toward ``from_datetime`` in chunks
    capped at MAX_PERIOD_DAYS, using ``direction=-1`` (backward) anchored at the
    current walk cursor.

    Empirically, IBKR's history endpoint serves backward requests reliably
    (``direction=-1``), while the forward variant (``direction=1``) returns HTTP
    500 ``Chart data unavailable`` for all requests on common gateways. Anchoring
    ``startTime`` at the newest boundary and walking backward also keeps the
    cursor advancing monotonically toward the past, so multi-year backfills stay
    within the per-request ``period`` cap without drifting stale cursors.

    The ``period`` of every request after the first is learned from the chunk
    before it (see ``_next_period_days``): a bar size whose 1000-bar chunk
    covers two months asks for two months, not the 365-day ceiling.

    Each API response is a ``chunk`` of candles. When ``on_chunk`` is supplied it
    is called with every chunk as soon as it arrives — letting the caller write
    candles to the DB immediately instead of buffering the whole backfill in
    memory. If ``on_chunk`` is None (e.g. for pure tests of the fetch loop), the
    chunks are accumulated in memory and returned. The return value is the list
    of fetched candles in chronological order in both cases. When ``on_rows`` is
    supplied it is called with each chunk's candle count as it arrives — the
    measurement a progress line is built from.
    """
    first_chunk = True
    current_to = to_datetime
    accumulated_data: list[CandleDict] = []
    # Adaptive pacing. A multi-year backfill issues many sequential history calls
    # (IBKR caps each response at 2000 bars and/or 365d), and a burst of
    # back-to-back requests trips the gateway's server-side rate limiter (HTTP
    # 429/503). We keep a short base delay between chunks and throttle it up on a
    # throttled response so a sustained burst backs off instead of aborting the
    # whole symbol.
    delay = CHUNK_DELAY_S
    throttled = 0
    # Period for the NEXT request; ``None`` until a chunk reveals the bar
    # density, so the first ask keeps the bar-agnostic ceiling.
    period_days: int | None = None

    while current_to > from_datetime:
        if not first_chunk:
            await asyncio.sleep(delay)
        first_chunk = False

        remaining_days = _days_spanning(current_to - from_datetime)
        if remaining_days > MAX_PERIOD_DAYS:
            _log_info(f"range {from_datetime}→{current_to}>{MAX_PERIOD_DAYS}d chunks")
        days_to_fetch = min(
            period_days or remaining_days, remaining_days, MAX_PERIOD_DAYS
        )

        resp = await get_iserver_marketdata_history.asyncio_detailed(
            client=default_client().history_rest,
            conid=conid,
            bar=bar,
            period=f"{days_to_fetch}d",
            start_time=current_to.strftime("%Y%m%d-%H:%M:%S"),
            direction=GetIserverMarketdataHistoryDirection.VALUE_NEGATIVE_1,
        )
        r = resp.parsed

        if resp.status_code in CHUNK_THROTTLE_STATUSES:
            # Pacing violation (429) or gateway rate limit (503): grow the
            # inter-chunk delay and retry the SAME window after backing off. The
            # retries are bounded — a gateway that throttles past the cap fails
            # the symbol instead of sleeping forever.
            throttled += 1
            if throttled > CHUNK_THROTTLE_ATTEMPTS:
                raise CandleFetchError(
                    f"throttled {throttled}x at status={resp.status_code}"
                )
            delay = _throttle_delay_s(delay, resp.headers)
            _log_warn(
                f"{ticker} {resp.status_code} throttled to {delay}s, "
                f"retry window {current_to}"
            )
            continue

        throttled = 0

        if (
            resp.status_code != 200
            or not isinstance(r, IserverHistoryBidAskResponse)
            or not r.data
        ):
            _log_error(f"{ticker} bad response status={resp.status_code}")
            raise CandleFetchError(f"Unexpected response: status={resp.status_code}")

        # Success — gently decay the delay back toward the base.
        if delay > CHUNK_DELAY_S:
            delay = max(CHUNK_DELAY_S, delay / 2.0)

        # the guard above rejected an empty payload; ``data`` is a list here
        bars = cast("list[SingleHistoricalBarBidAsk]", r.data)
        sorted_data = sorted(bars, key=lambda x: cast("int", x.t))
        if not sorted_data or not sorted_data[0].t:
            _log_info(f"{ticker}: no more data")
            break

        oldest_ts = cast(int, sorted_data[0].t)

        new_candles = cast(
            list[CandleDict],
            [
                {
                    "ticker": ticker,
                    "timestamp": item.t,
                    "open": item.o,
                    "high": item.h,
                    "low": item.l,
                    "close": item.c,
                    "volume": item.v,
                }
                for item in sorted_data
            ],
        )
        # Write the chunk as soon as it arrives when a sink is provided;
        # otherwise buffer it (backward-compatible path for tests).
        if on_chunk is not None:
            on_chunk(new_candles)
        else:
            accumulated_data = new_candles + accumulated_data
        if on_rows is not None:
            on_rows(len(new_candles))

        oldest_datetime = timestamp_to_datetime(oldest_ts)
        _log_info(
            f"{ticker} got {len(sorted_data)} candles, oldest {oldest_datetime}, "
            f"asked {days_to_fetch}d"
        )

        # We've reached or passed the from_datetime boundary
        if oldest_datetime <= from_datetime:
            break
        # Safety: if oldest_datetime hasn't advanced, avoid infinite loop
        if oldest_datetime >= current_to:
            break
        period_days = _next_period_days(len(sorted_data), current_to - oldest_datetime)
        current_to = oldest_datetime

    return accumulated_data


@with_retry(max_retries=3, base_delay_ms=1000, max_delay_ms=10000)
async def candles(
    conid: int,
    from_datetime: datetime,
    to_datetime: datetime | None = None,
    bar: str = "1h",
    force_fetch: bool = False,
    ticker: str | None = None,
    on_chunk: Callable[[list[CandleDict]], None] | None = None,
    on_rows: Callable[[int], None] | None = None,
    market: str | None = None,
) -> list[tuple[datetime, datetime]]:
    """Fetch candles from IBKR API with rate limiting and retry support.

    Args:
        conid: Contract ID
        from_datetime: Start datetime for fetching
        to_datetime: End datetime for fetching (defaults to now)
        bar: Bar size (e.g., "1h", "1d")
        force_fetch: If True, ignore existing data and fetch all (default: False)
        ticker: Optional ticker symbol. If not provided, will fetch from API.
        on_chunk: Called with each fetched chunk as it arrives, so a caller can
            write candles without buffering a multi-year backfill. ``None``
            writes each chunk to the DB (the default, standalone behaviour).
        on_rows: Called with each chunk's candle count as it arrives, for
            progress measurement. Independent of ``on_chunk`` so a progress
            reader never has to take over the write.
        market: Venue whose holiday calendar filters the gaps. Defaults to the
            symbol row's stored market, so a European listing is not asked for
            bars on its own holidays.

    Returns:
        The merged gap ranges still missing AFTER the fetch — empty means the
        symbol holds the full requested window. One slice is the contract the
        operator report and a bot's health both read.
    """
    if to_datetime is None:
        to_datetime = datetime.now()

    if ticker is None:
        symbol_info = await get_contract_info(conid)
        ticker = symbol_info.ticker
    if market is None:
        market = _stored_market(ticker)

    gaps = await planned_gaps(
        ticker, from_datetime, to_datetime, market, force_fetch=force_fetch
    )
    if not gaps:
        return []

    _log_info(f"{ticker} {len(gaps)} gap(s) {gaps[0][0]}→{gaps[-1][1]}")

    def _write_chunk(chunk: list[CandleDict]) -> None:
        # Write each chunk as it arrives so a multi-year backfill never buffers
        # the whole range in memory.
        try:
            _chunked_insert(conid, chunk, batch_size=500)
        except Exception:
            _log_error(f"bulk insert failed for {ticker}")
            raise

    sink = on_chunk if on_chunk is not None else _write_chunk
    for gap_start, gap_end in gaps:
        await _fetch_candles_iterative(
            conid, ticker, bar, gap_start, gap_end, on_chunk=sink, on_rows=on_rows
        )

    return await remaining_gaps(ticker, from_datetime, to_datetime, market)


async def planned_gaps(
    ticker: str,
    from_datetime: datetime,
    to_datetime: datetime,
    market: str | None = None,
    *,
    force_fetch: bool = False,
) -> list[tuple[datetime, datetime]]:
    """Gap ranges a fetch of *ticker* over the window would walk.

    The single definition of "what is missing": :func:`candles` fetches exactly
    these ranges and the download planner counts exactly these, so a progress
    total cannot drift from the work actually queued. Merged and chronological.
    """
    if force_fetch:
        return [(from_datetime, to_datetime)]
    oldest_existing, newest_existing = await get_existing_range(ticker)
    edge = calculate_gaps(
        from_datetime, to_datetime, oldest_existing, newest_existing, market
    )
    internal = await asyncio.to_thread(
        find_internal_gaps, ticker, from_datetime, to_datetime, 48.0, market
    )
    return _merge_and_sort_gaps(edge + internal)


def gap_sessions(
    gaps: Sequence[tuple[datetime, datetime]], market: str | None = None
) -> int:
    """Trading sessions the gap ranges touch — the unit stored density is in.

    A gap range is a fetch window, not a promise of bars. An internal range
    already holds only missing trading days (:func:`find_internal_gaps` breaks at
    every holiday), while an edge range spans whatever calendar the window covers;
    counting sessions with the venue's calendar puts both in the same unit as
    :func:`stored_bars_per_session`, so a weekend inside an edge gap is not priced
    as two sessions of bars and an internal gap is not undercounted.

    *market* selects the holiday calendar (see :mod:`src.data.xcal`); ``None``
    keeps the historical New York one.
    """
    assert all(end >= start for start, end in gaps), gaps
    sessions = 0
    for start, end in gaps:
        day = datetime.combine(start.date(), datetime.min.time())
        while day < end:
            if not is_non_trading_day(day, market):
                sessions += 1
            day += timedelta(days=1)
    assert sessions >= 0, sessions
    return sessions


def stored_bars_per_session(ticker: str) -> float | None:
    """Bars per stored trading SESSION in *ticker*'s history, or ``None``.

    Measured density turns a planned gap range into an expected bar count. Its
    unit is one SESSION, not one calendar day, because that is what
    :func:`gap_sessions` counts: a calendar day would average every bar over the
    weekend and price a gap's trading days ~30% low. The stored rows already
    carry the venue's session length, holidays and half days, none of which the
    gap math knows.

    Fewer than two rows, a span shorter than :data:`MIN_DENSITY_SPAN_MS`, or a
    density past :data:`MAX_BARS_PER_SESSION` measures nothing honest, so the
    caller gets ``None`` and falls back to the run's average.
    """
    row = (
        CandleSchema.select(
            fn.COUNT(CandleSchema.id).alias("rows"),
            fn.COUNT(SQL(f"DISTINCT {_DAY_SQL}")).alias("sessions"),
            fn.MIN(CandleSchema.timestamp).alias("oldest"),
            fn.MAX(CandleSchema.timestamp).alias("newest"),
        )
        .where(CandleSchema.ticker == ticker)
        .first()
    )
    if row is None or row.oldest is None or row.newest is None:
        return None
    if row.rows < 2 or not row.sessions or row.sessions <= 0:
        return None
    if row.newest - row.oldest < MIN_DENSITY_SPAN_MS:
        return None
    density = row.rows / row.sessions
    if not math.isfinite(density) or density > MAX_BARS_PER_SESSION:
        return None
    assert density > 0.0, density
    return density


async def remaining_gaps(
    ticker: str,
    from_datetime: datetime,
    to_datetime: datetime,
    market: str | None = None,
) -> list[tuple[datetime, datetime]]:
    """Gaps still missing for *ticker* over the window, after a fetch.

    Re-reads the stored edges and re-scans internals, so it reports what a
    later reader would actually find rather than what a fetch claimed to write.
    *market* is the venue whose holidays are not owed bars.
    """
    oldest, newest = await get_existing_range(ticker)
    edge = calculate_gaps(from_datetime, to_datetime, oldest, newest, market)
    internal = await asyncio.to_thread(
        find_internal_gaps, ticker, from_datetime, to_datetime, 48.0, market
    )
    return _merge_and_sort_gaps(edge + internal)
    oldest, newest = await get_existing_range(ticker)
    edge = calculate_gaps(from_datetime, to_datetime, oldest, newest)
    internal = await asyncio.to_thread(
        find_internal_gaps, ticker, from_datetime, to_datetime
    )
    return _merge_and_sort_gaps(edge + internal)


def gap_range(
    gaps: tuple[tuple[datetime, datetime], ...] | list[tuple[datetime, datetime]],
) -> str:
    """Short range string for a gap list, e.g. "2026-10-13→2026-10-15"."""
    if not gaps:
        return "-"
    start = gaps[0][0].strftime("%Y-%m-%d")
    end = gaps[-1][1].strftime("%Y-%m-%d")
    return f"{start}→{end}"


async def candles_batch(
    conids: list[int],
    from_datetime: datetime,
    to_datetime: datetime | None = None,
    max_concurrent: int = 1,
    bar: str = "1h",
    on_chunk: Callable[[list[CandleDict]], None] | None = None,
    on_item: Callable[[int, list[tuple[datetime, datetime]] | None], None]
    | None = None,
    on_rows: Callable[[int], None] | None = None,
) -> dict[int, list[tuple[datetime, datetime]] | None]:
    """Fetch candles for multiple conids with rate limiting and batching.

    Args:
        conids: List of conids to fetch candles for
        from_datetime: Start datetime for fetching
        to_datetime: End datetime for fetching (defaults to now)
        max_concurrent: Maximum concurrent requests
        bar: Bar size (e.g., "1h", "1d")
        on_chunk: Sink for fetched chunks (default: write straight to the DB)
        on_item: Called once per conid with its gaps still missing, or ``None``
            when the fetch raised — the only per-symbol signal a progress bar
            and a report need.
        on_rows: Called with each landed chunk's candle count, for progress
            measurement across every conid in the batch.

    Returns:
        ``{conid: gaps still missing}`` for every conid; a ``None`` value means
        that symbol's fetch raised. ``candles()`` already computed those gaps, so
        they are passed through rather than re-scanned here.
    """
    semaphore = asyncio.Semaphore(max_concurrent)

    async def fetch_with_limit(
        c: int,
    ) -> tuple[int, list[tuple[datetime, datetime]] | None]:
        gaps: list[tuple[datetime, datetime]] | None = None
        try:
            async with semaphore:
                gaps = await candles(
                    c,
                    from_datetime,
                    to_datetime,
                    bar,
                    on_chunk=on_chunk,
                    on_rows=on_rows,
                )
        except Exception as e:  # noqa: BLE001  # log and continue on a per-conid fetch failure
            _log_error(f"failed to fetch conid {c}: {e}")
            gaps = None
        if on_item is not None:
            on_item(c, gaps)
        return c, gaps

    results = await asyncio.gather(*[fetch_with_limit(c) for c in conids])

    return dict(results)
