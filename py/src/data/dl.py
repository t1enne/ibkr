"""`data dl` command — download historical candles and SEC fundamentals.

Owns the download orchestration (previously buried in the `sync` module).
Imports the actual fetching primitives from the ibkr layer, symbol resolution
from `symbols` and the SEC ingest from `fundamentals.dl` — it never imports
from `sync`.

Two independent phases, each owning its own progress line and its own summary:
:func:`run_fundamentals` (SEC EDGAR) then :func:`run_candles` (IBKR Gateway).
The command is just those two calls in order, so neither phase knows about the
other and either can be run alone. The candle phase's line is wget-shaped and
driven by CANDLES, not symbols: the run plans how many bars the fetch will land
(:func:`_plan_candles`), then measures the elapsed seconds and landed bars as
chunks arrive, from which percent, rate and ETA follow. Inside a phase the
per-chunk INFO stream is muted (:func:`set_verbose`) because a bar and
timestamped progress lines cannot share one terminal; warn/error/retry stay loud,
and the phase's report table carries the outcome — failures and remaining gaps
alike.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import date, datetime
from typing import TextIO

import click

from src.bt.table import LABEL_MAX_WIDTH, Col, Table
from src.bt.table import render as render_table
from src.data._shared import resolve_symbol_list
from src.data.fundamentals.dl import download as download_fundamentals
from src.data.fundamentals.types import (
    FilingWindow,
    FundamentalsDownloadRequest,
    SecFetchConfig,
)
from src.data.ibkr.candles import (
    candles_batch,
    gap_range,
    gap_sessions,
    planned_gaps,
    stored_bars_per_session,
)
from src.data.progress import (
    CandleProgress,
    advance,
    format_progress,
    plan_total,
)
from src.data.symbols import resolve_symbols, validate_tickers
from src.data.types import (
    CandleDict,
    CandleRequest,
    CandleSinks,
    CandleWindow,
    ISymbol,
    SymbolOutcome,
    SyncResult,
)
from src.intervals import NATIVE_BAR, CandleBarError, is_native
from src.shared.cli import TypedCommand
from src.shared.runtime_log import info as _log_info
from src.shared.runtime_log import set_verbose as _set_verbose
from src.shared.runtime_log import warn as _log_warn
from src.shared.style import Styler

#: Sink for a fetched chunk of candles (I/O boundary — default writes to the DB).
type ChunkSink = Callable[[list[CandleDict]], None]
#: Called with the measured candle state as bars land (I/O boundary).
type CandleFn = Callable[[CandleProgress], None]
#: Called with each landed chunk's candle count (I/O boundary).
type RowsFn = Callable[[int], None]
#: Runs one phase under a progress line; returns the lines it wants printed.
type PhaseFn[T] = Callable[[CandleFn], Awaitable[T]]

_NO_SINKS = CandleSinks()


@dataclass(frozen=True)
class _CandleFetch:
    """The per-conid batch seam plus its sinks for one candle fetch."""

    batch: Callable[
        ..., Awaitable[dict[int, list[tuple[datetime, datetime]] | None]]
    ] = candles_batch
    sinks: CandleSinks = _NO_SINKS


@dataclass(frozen=True)
class DownloadRequest:
    """One candle download: tickers, date range, bar size and optional sinks."""

    tickers: tuple[str, ...]
    from_date: date
    to_date: date | None = None
    bar: str = NATIVE_BAR
    exchange: str | None = None
    on_candles: CandleFn | None = None
    on_chunk: ChunkSink | None = None


# ── Progress line ──────────────────────────────────────────────


def _term_width(file: TextIO) -> int:
    """Usable columns for the progress line — one short of the terminal, so a
    redraw cannot wrap.

    Measured on *file* rather than stdout: the line is drawn on stderr, and a run
    whose stdout is redirected into a pipeline can still sit on a wide terminal.
    """
    try:
        columns = os.get_terminal_size(file.fileno()).columns
    except OSError, ValueError:
        # No terminal behind the stream (a pipe, a StringIO): take the fallback.
        columns = shutil.get_terminal_size((80, 24)).columns
    return max(40, columns - 1)


def _is_tty(file: TextIO) -> bool:
    """Whether *file* is a terminal; a closed or broken stream is not one."""
    try:
        return bool(file.isatty())
    except OSError, ValueError:
        return False


class _ProgressLine:
    """One self-updating stderr line for the candle phase.

    On a TTY it redraws in place (``\\r`` plus padding to the width already drawn,
    so a shorter line cannot leave a tail). On a pipe, journal or log file nothing
    is written while running and only the closing line is emitted, so no escape
    codes or half-overwritten text ever reach a captured stream.

    The display is best-effort: the first write failure (a closed stderr, a
    broken pipe) switches the line off for good. A download must never fail, be
    retried, or lose its report because a progress bar could not be painted.
    """

    def __init__(self, label: str, *, file: TextIO) -> None:
        self._label = label
        self._file = file
        self._tty = _is_tty(file)
        self._width = _term_width(file)
        self._drawn = 0
        self._enabled = True

    def disable(self) -> None:
        """Switch the line off for good after a display failure."""
        self._enabled = False

    def render(self, state: CandleProgress) -> None:
        """Show *state*, redrawing in place when a terminal is attached."""
        if self._tty:
            self._draw(state, end="")

    def finish(self, state: CandleProgress) -> None:
        """Close the line: in place on a TTY, once on any other stream."""
        self._draw(state, end="\n")

    def _draw(self, state: CandleProgress, *, end: str) -> None:
        if not self._enabled:
            return
        # format_progress is pure arithmetic over the snapshot, so it is outside
        # the guard: a bug there is a programmer error and must stay loud. Only
        # the terminal I/O is allowed to fail quietly.
        text = format_progress(state, label=self._label, max_width=self._width)
        try:
            if self._tty:
                self._file.write("\r" + text.ljust(self._drawn) + end)
                self._drawn = len(text)
            else:
                self._file.write(text + end)
            self._file.flush()
        except OSError, ValueError:
            self._enabled = False


# ── Phase runner ───────────────────────────────────────────────


async def run_phase[T](body: PhaseFn[T], *, label: str) -> T:
    """Run *body* under one self-updating candle progress line labelled *label*.

    ``body`` reports the measured state through the ``CandleFn`` it is handed; the
    line is redrawn from every snapshot and closed with the measured state — a run
    that ended short of its estimate closes short, never painted full. INFO is
    muted for the duration (see the module docstring) and restored afterwards,
    even on failure. The closing line cannot replace *body*'s return value or its
    exception: :class:`_ProgressLine` swallows its own write failures.
    """
    line = _ProgressLine(label, file=sys.stderr)
    state = CandleProgress()

    def _on_candles(next_state: CandleProgress) -> None:
        nonlocal state
        state = next_state
        try:
            line.render(state)
        except Exception:  # noqa: BLE001  # display must never enter the fetch path
            line.disable()

    _set_verbose(False)
    try:
        return await body(_on_candles)
    finally:
        _set_verbose(True)
        try:
            line.finish(state)
        except Exception:  # noqa: BLE001  # a close must never mask the body outcome
            line.disable()


# ── Candle phase ───────────────────────────────────────────────


async def _get_candles(
    symbols: list[ISymbol],
    window: CandleWindow,
    fetch: _CandleFetch = _CandleFetch(),
) -> dict[str, list[tuple[datetime, datetime]] | None]:
    """Fetch missing candle data for resolved symbols.

    Returns ``{series key: gaps still missing or None if the fetch raised}``, so
    the result is addressed the same way a strategy addresses a series. The
    fetch itself is per conid, and a conid-keyed dict would collapse two listings
    of one contract into a single silent outcome; the key is the series, which
    cannot be shared (``symbol.ticker`` is unique).
    """
    requests = [
        CandleRequest(symbol.conid, symbol.ticker, window) for symbol in symbols
    ]
    by_conid = await fetch.batch(requests, fetch.sinks)
    key_of = {symbol.conid: symbol.ticker for symbol in symbols}
    return {key_of[conid]: gaps for conid, gaps in by_conid.items()}


def _window(
    from_date: date, to_date: date | None, bar: str = NATIVE_BAR
) -> CandleWindow:
    """The datetime window a download covers: midnight of *from_date* to the last
    instant of *to_date* (now when unset).

    Raises :class:`CandleBarError` when *bar* is not the stored granularity: the
    single candle series holds one cadence, so writing a coarser (or finer) bar
    into it would interleave two cadences under one implicit constant.
    """
    if not is_native(bar):
        _log_warn(f"refusing to download bar {bar!r}: the store is {NATIVE_BAR}")
        raise CandleBarError(
            f"download bar must be the stored {NATIVE_BAR}, got {bar!r}"
        )
    start = datetime.combine(from_date, datetime.min.time())
    end = datetime.combine(to_date, datetime.max.time()) if to_date else datetime.now()
    return CandleWindow(from_datetime=start, to_datetime=end, bar=bar)


async def _plan_candles(symbols: list[ISymbol], window: CandleWindow) -> int | None:
    """Candles this run is expected to download, or ``None`` when unmeasurable.

    Per symbol: the gap ranges the fetch will walk (:func:`planned_gaps`), counted
    in trading SESSIONS on that symbol's own calendar (:func:`gap_sessions`), times
    its stored density in the same unit (:func:`stored_bars_per_session`) — so
    session lengths, holidays and half days are measured rather than guessed.
    Which densities the run can trust, and the fallback for a symbol with no
    history, are :func:`plan_total`'s rule.
    """

    async def _span(symbol: ISymbol) -> tuple[float, float | None]:
        sym_window = replace(window, market=symbol.market)
        gaps = await planned_gaps(symbol.ticker, sym_window)
        sessions = gap_sessions(gaps, symbol.market)
        if sessions <= 0:
            return 0.0, None
        density = await asyncio.to_thread(stored_bars_per_session, symbol.ticker)
        return float(sessions), density

    return plan_total(await asyncio.gather(*[_span(s) for s in symbols]))


async def _progress_sink(
    symbols: list[ISymbol],
    window: CandleWindow,
    sink: CandleFn,
) -> RowsFn:
    """Plan the candle total, open the line with it, and count bars as they land.

    The total comes from the same gap plan the fetch walks, so percent and ETA
    describe the work actually queued. The returned callback turns each landed
    chunk into a fresh measured snapshot the line can draw; a display failure is
    contained inside :class:`_ProgressLine`, so no callback here can escape into
    the fetch and be retried as if the gateway had failed.
    """
    total = await _plan_candles(symbols, window)
    enabled = True

    def _emit(snapshot: CandleProgress) -> None:
        nonlocal enabled
        if not enabled:
            return
        try:
            sink(snapshot)
        except Exception:  # noqa: BLE001  # a display sink must never fail a fetch
            enabled = False

    _emit(CandleProgress(total=total))
    started = time.monotonic()
    state = CandleProgress(total=total)

    def _on_rows(count: int) -> None:
        nonlocal state
        state = advance(state, count, time.monotonic() - started)
        _emit(state)

    return _on_rows


def _report(result: SyncResult, *, file: TextIO | None = None) -> None:
    """Render the run's final table: totals, then one row per symbol.

    A symbol is a problem only when it failed, still has gaps, or is delisted;
    clean symbols collapse into the header count so a 300-symbol universe stays
    readable. A delisted symbol is listed even with no gaps — its state is a
    fact worth surfacing, never a silent skip.
    """
    out = file or sys.stderr
    styler = Styler(enabled=out.isatty())
    broken = [
        s
        for s in result.symbols
        if s.delisted_at is not None or not (s.ok and not s.gaps)
    ]

    complete = sum(
        1 for s in result.symbols if s.ok and not s.gaps and s.delisted_at is None
    )
    delisted = sum(1 for s in result.symbols if s.delisted_at is not None)
    heading = (
        f"resolved {result.resolved}  "
        f"complete {complete}  "
        f"delisted {delisted}  "
        f"failed {sum(1 for s in result.symbols if not s.ok)}  "
        f"gaps {result.gaps_found}  "
        f"unresolved {len(result.unresolved)}"
    )
    click.echo(heading, err=out is sys.stderr, file=out)

    if not broken:
        click.echo("  no failures, no remaining gaps", err=out is sys.stderr, file=out)
        return

    def _state(outcome: SymbolOutcome) -> str:
        if not outcome.ok:
            return "failed"
        if outcome.delisted_at is not None:
            return "delisted"
        return "gaps" if outcome.gaps else "ok"

    rows = tuple(
        (
            s.ticker,
            _state(s),
            str(len(s.gaps)) if s.gaps else "-",
            gap_range(s.gaps),
            (s.error or "")[:80],
        )
        for s in broken
    )
    cols = (
        Col("symbol", role="strong", max_width=LABEL_MAX_WIDTH),
        Col("state"),
        Col("gaps", ">"),
        Col("range"),
        Col("detail"),
    )
    lines = render_table(Table(columns=cols, rows=rows), sep="  ", styler=styler)
    click.echo("\n".join(lines), err=out is sys.stderr, file=out)


async def _resolve(
    tickers: list[str], exchange: str | None
) -> tuple[list[ISymbol], tuple[str, ...]]:
    """Resolve *tickers* and return their symbols and the requested keys that did
    not resolve — compared in key space, since a bare ``ENI`` resolves to
    ``ENI.MI``."""
    wanted = validate_tickers(tickers, exchange)
    symbols = await resolve_symbols(tickers, exchange)
    resolved_keys = {s.ticker for s in symbols}
    unresolved = tuple(k for k in wanted if k not in resolved_keys)
    if not symbols:
        raise ValueError(f"No symbols resolved for tickers: {tickers}")
    return symbols, unresolved


async def download(request: DownloadRequest) -> SyncResult:
    """Sync historical candle data for the given request.

    Args:
        request: Tickers, date range, bar size, venue and optional sinks
            (measured-progress callback, chunk sink).

    Returns:
        SyncResult with per-symbol outcomes — failures, remaining gaps and
        unresolved tickers all land here rather than in the log stream. Symbols
        are addressed by series key throughout.

    Raises:
        ValueError: If no symbols could be resolved
        CandleBarError: If the requested bar is not the stored granularity
        UnmappedVenueError: If the venue has no series-key rule
    """
    # One window for the plan and the fetch both: the plan counts the gaps the
    # fetch will walk, so an unset ``to_date`` (now) is sampled once here. Built
    # BEFORE the symbol resolution: a bar the store cannot hold is refused
    # without a gateway round-trip.
    window = _window(request.from_date, request.to_date, request.bar)
    symbols, unresolved = await _resolve(list(request.tickers), request.exchange)
    rows = (
        await _progress_sink(symbols, window, request.on_candles)
        if request.on_candles is not None
        else None
    )
    fetched = await _get_candles(
        symbols,
        window,
        _CandleFetch(
            sinks=CandleSinks(on_chunk=request.on_chunk, on_rows=rows),
        ),
    )

    return _result(symbols, fetched, unresolved)


def _result(
    symbols: list[ISymbol],
    fetched: dict[str, list[tuple[datetime, datetime]] | None],
    unresolved: tuple[str, ...],
) -> SyncResult:
    """The run's outcome table: one :class:`SymbolOutcome` per symbol in series
    space, plus the unresolved keys the caller asked for."""
    outcomes = tuple(
        SymbolOutcome(
            sym.ticker,
            sym.conid,
            error="fetch failed",
            delisted_at=sym.delisted_at,
        )
        if fetched.get(sym.ticker) is None
        else SymbolOutcome(
            sym.ticker,
            sym.conid,
            gaps=tuple(fetched[sym.ticker] or ()),
            delisted_at=sym.delisted_at,
        )
        for sym in symbols
    )

    return SyncResult(
        resolved=len(symbols),
        fetched=[o.conid for o in outcomes if o.ok],
        gaps_found=sum(len(o.gaps) for o in outcomes),
        symbols=outcomes,
        unresolved=unresolved,
    )


async def run_candles(request: DownloadRequest) -> SyncResult:
    """Candle phase: one ``candles`` progress line, then the outcome table.

    Owns everything the merged command needs, so the command itself stays a
    call list: line, quiet INFO, report. Returns the :class:`SyncResult` for a
    caller that wants the numbers (a test, a later phase).
    """

    async def _body(on_candles: CandleFn) -> SyncResult:
        result = await download(replace(request, on_candles=on_candles))
        _report(result)
        return result

    return await run_phase(_body, label="candles")


async def run_fundamentals(request: FundamentalsDownloadRequest) -> int:
    """Fundamentals phase: one ``fundamentals`` bar, then the written-row count.

    Reads as the candle phase's twin, but the bar is SEC's own — its download
    already reports progress per symbol, so this adds no second one. Returns the
    total rows written so a caller need not parse the printed summary.
    """
    recaps = await download_fundamentals(request)
    return sum(r.rows for r in recaps)


# ── Command ────────────────────────────────────────────────────


@dataclass(frozen=True)
class DlCli:
    """Click payload for ``data dl`` (field names == click parameter names)."""

    symbols: tuple[str, ...]
    universe: tuple[str, ...]
    from_date: str
    to_date: str | None
    bar: str
    fundamentals_from: str | None
    fundamentals_to: str | None
    refresh_fundamentals: bool
    fundamentals_cache: str | None


@click.command(name="dl", cls=TypedCommand)
@click.argument("symbols", nargs=-1, required=False)
@click.option(
    "--universe",
    "-U",
    multiple=True,
    help="Universe/strategy file PATH (repeatable, or as a *.json positional).",
)
@click.option(
    "--from", "-f", "from_date", required=True, help="Start date (YYYY-MM-DD)"
)
@click.option("--to", "-t", "to_date", help="End date (YYYY-MM-DD)")
@click.option(
    "--bar",
    default=NATIVE_BAR,
    help="Bar size. Must be the stored 30m — the series holds one cadence.",
)
@click.option(
    "--fundamentals-from",
    "fundamentals_from",
    default=None,
    help="Only SEC filings on/after this date (YYYY-MM-DD). Default: all filings.",
)
@click.option(
    "--fundamentals-to",
    "fundamentals_to",
    default=None,
    help="Only SEC filings on/before this date (YYYY-MM-DD). Default: all filings.",
)
@click.option(
    "--refresh-fundamentals",
    is_flag=True,
    help="Bypass the SEC payload cache and re-fetch from EDGAR.",
)
@click.option(
    "--fundamentals-cache",
    "fundamentals_cache",
    default=None,
    help="SEC payload cache dir (default: ../data/fundamentals_cache).",
)
def dl_cmd(args: DlCli) -> None:
    """Download IBKR candles + SEC fundamentals for SYMBOLS or --universe.

    Candles come from the Gateway, bounded by `--from`/`--to`; fundamentals come
    from EDGAR as wide fiscal rows (one per filed statement period, nullable
    field columns), unbounded by default (a strategy's as-first-stated history
    needs the earliest filings, so the candle window is never silently imposed on
    it).
    """
    symbols_list = resolve_symbol_list(args.symbols, args.universe)
    fundamentals_request = FundamentalsDownloadRequest(
        symbols=tuple(symbols_list.tickers),
        window=FilingWindow(
            from_date=_opt_date(args.fundamentals_from),
            to_date=_opt_date(args.fundamentals_to),
        ),
        fetch=SecFetchConfig(
            cache=args.fundamentals_cache,
            refresh=args.refresh_fundamentals,
        ),
    )
    candle_request = DownloadRequest(
        tickers=tuple(symbols_list.tickers),
        from_date=date.fromisoformat(args.from_date),
        to_date=_opt_date(args.to_date),
        bar=args.bar,
        exchange=symbols_list.exchange,
    )

    async def _run() -> None:
        await run_fundamentals(fundamentals_request)
        result = await run_candles(candle_request)
        if result.unresolved:
            _log_info(f"unresolved: {', '.join(result.unresolved)}")

    asyncio.run(_run())


def _opt_date(value: str | None) -> date | None:
    """Parse an optional ``YYYY-MM-DD`` flag value."""
    return date.fromisoformat(value) if value else None


def register(group: click.Group) -> None:
    """Register this command onto the data group."""
    group.add_command(dl_cmd)
