"""Shared helpers for data CLI commands.

Pure display/gap helpers shared across the `data` command modules
(query, dl, preview). No side effects; DB reads go through `src.data.symbols`.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta

import click
import pandas as pd

from src.data.db import query_candles
from src.data.ibkr.candles import timestamp_to_datetime
from src.data.symbols import (
    load_universe_config,
    market_for_ticker,
    symbol_facts,
)
from src.data.ticker import normalise
from src.data.types import (
    CandleWindow,
    PreviewResult,
    SymbolFacts,
    SymbolRequest,
    UniverseConf,
)
from src.data.xcal import is_non_trading_day
from src.timestamps import to_optional_ts


def _all_non_trading(
    gap_start: datetime,
    gap_end: datetime,
    market: str | None = None,
) -> bool:
    """Check if every date in (gap_start, gap_end) is a non-trading day."""
    d = gap_start.date() + timedelta(days=1)
    end = gap_end.date()
    while d < end:
        dt = datetime.combine(d, datetime.min.time())
        if not is_non_trading_day(dt, market):
            return False
        d += timedelta(days=1)
    return True


def find_gaps_48h(
    df: pd.DataFrame,
    market: str | None = None,
) -> list[tuple[datetime, datetime]]:
    """Find gaps >48h between consecutive candles in a DataFrame.

    Filters out gaps that consist entirely of non-trading days on *market*'s
    calendar (weekends + that venue's holidays). *market* is the IBKR venue code
    from the `symbol` row; ``None`` keeps the historical New York calendar, and
    using it for a European listing reports every Italian holiday as a gap.

    Args:
        df: DataFrame with DatetimeIndex, sorted chronologically.
        market: Venue whose calendar decides holidays (``None`` = New York).

    Returns:
        List of (gap_start, gap_end) tuples for real data gaps.
    """
    if df.empty or len(df) < 2:
        return []

    gaps: list[tuple[datetime, datetime]] = []
    idx = df.index
    for i in range(len(idx) - 1):
        delta = idx[i + 1] - idx[i]
        if delta > timedelta(hours=48):
            gap_start = idx[i].to_pydatetime()
            gap_end = idx[i + 1].to_pydatetime()
            if not _all_non_trading(gap_start, gap_end, market):
                gaps.append((gap_start, gap_end))
    return gaps


def recap(df: pd.DataFrame, subject: SymbolFacts) -> str:
    """Build a recap string for one series: rows, range, gaps, delisting note."""
    if df.empty:
        if subject.delisted_at is not None:
            return (
                f"{subject.key}: {_delist_note(subject.delisted_at)}, no stored rows"
            )
        return f"{subject.key}: no data"

    gaps = find_gaps_48h(df, subject.market)
    gap_lines = ""
    if gaps:
        pieces = "\n  ".join(
            f"{g[0].strftime('%Y-%m-%d %H:%M')} → {g[1].strftime('%Y-%m-%d %H:%M')}"
            for g in gaps
        )
        gap_lines = f"\n  gaps >48h ({len(gaps)}):\n  {pieces}"

    delisted = (
        f"  {_delist_note(subject.delisted_at)}"
        if subject.delisted_at is not None
        else ""
    )
    return (
        f"{subject.key}: {len(df)} rows"
        f"  {df.index[0].strftime('%Y-%m-%d %H:%M')}"
        f" → {df.index[-1].strftime('%Y-%m-%d %H:%M')}"
        f"{gap_lines}{delisted}"
    )


def _day(ms: int) -> str:
    """The UTC calendar day of an ms epoch stamp, ``YYYY-MM-DD``."""
    return timestamp_to_datetime(ms).strftime("%Y-%m-%d")


def _delist_note(ms: int) -> str:
    """``delisted DATE`` once its UTC day has begun, ``delists DATE`` before."""
    day = timestamp_to_datetime(ms).date()
    verb = "delists" if day > datetime.now(UTC).date() else "delisted"
    return f"{verb} {_day(ms)}"


def print_recap(
    symbols: tuple[str, ...],
    window: CandleWindow,
) -> None:
    """Query each symbol from DB and print its recap to stderr.

    The venue comes from the symbol's own row, so a European listing is measured
    against its own holiday calendar rather than New York's. The ticker goes to
    :func:`~src.data.db.query_candles` as the series key it is — folding it with
    ``str.upper()`` would rewrite a broker qualifier (``BTC@ibkr`` -> ``BTC@IBKR``)
    and find nothing.
    """
    for sym in symbols:
        key = normalise(sym)
        df = query_candles(key, window)
        click.echo(recap(df, symbol_facts(key)), err=True)


def read_ohlcv_stdin() -> pd.DataFrame:
    """Read OHLCV JSON lines from stdin and return a DataFrame.

    Expects: {"t":"2026-01-05T...","o":100.5,"h":...,"l":...,"c":...,"v":...}
    """
    if sys.stdin.isatty():
        return pd.DataFrame()

    records: list[dict] = []
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            click.echo(f"Warning: skipping invalid JSON line: {line[:80]}", err=True)

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["t"])
    df = df.set_index("timestamp").drop(columns=["t"])

    renames = {"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}
    df = df.rename(columns=renames)
    return df


def _is_path_like(arg: str) -> bool:
    """Whether a positional CLI token names a universe/strategy file."""
    return arg.endswith(".json") or "/" in arg


def _conf_arg(path: str) -> UniverseConf:
    """Load the universe/strategy file at *path*, or fail as a usage error."""
    try:
        return load_universe_config(path)
    except (FileNotFoundError, ValueError) as exc:
        raise click.UsageError(str(exc)) from None


def resolve_symbol_list(
    symbols: tuple[str, ...], universes: tuple[str, ...] = ()
) -> SymbolRequest:
    """Resolve CLI symbol args and universe files to tickers plus one venue.

    Order rule: every ``-U`` file first (in the order given), then every
    path-like positional (``*.json`` or containing ``/``, in the order given),
    then the remaining bare ticker positionals; duplicates are dropped keeping
    the first occurrence. A path-like token must load as a universe/strategy
    file — it is never reinterpreted as a ticker.

    Venue rule: the loaded files must agree. Zero exchange fields means the
    historical US path; one distinct non-None value is the venue; two or more
    are a usage error naming the conflicting files (a run has one venue).

    Every inline ticker is normalised through the grammar — base folded, broker
    qualifier kept EXACTLY as typed — because a qualified tape is a legitimate
    argument (``btc@ibkr`` is ``BTC@ibkr``) while a qualifier naming no broker
    (``BTC@ETORO``) is a usage error that belongs at the CLI edge, not a crash from
    deep in the query path.

    Raises:
        click.UsageError: unknown argument shape, unreadable file, conflicting
            exchanges, or an inline ticker outside the grammar.
    """
    paths = (*universes, *(s for s in symbols if _is_path_like(s)))
    bare = tuple(s for s in symbols if not _is_path_like(s))
    if not paths and not bare:
        raise click.UsageError("provide SYMBOLS or --universe/-U")

    loaded = tuple((path, _conf_arg(path)) for path in paths)
    venues = tuple(
        (conf.exchange, path) for path, conf in loaded if conf.exchange is not None
    )
    if len({exchange for exchange, _ in venues}) > 1:
        detail = ", ".join(f"{path} ({exchange})" for exchange, path in venues)
        raise click.UsageError(f"conflicting exchanges across universe files: {detail}")

    tickers = tuple(sym for _, conf in loaded for sym in conf.symbols) + tuple(
        _ticker_arg(sym) for sym in bare
    )
    return SymbolRequest(
        tickers=tuple(dict.fromkeys(tickers)),
        exchange=venues[0][0] if venues else None,
    )


def _ticker_arg(raw: str) -> str:
    """*raw* as its stored series key, or a usage error naming the argument."""
    try:
        return normalise(raw)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from None


def display_preview(
    result: PreviewResult,
    from_date: str,
    to_date: str | None,
) -> None:
    """Display a PreviewResult to stderr — shared by preview and dl commands."""
    click.echo(
        f"resolved {result.resolved}, {result.total_gaps} fetch gaps across all symbols\n",
        err=True,
    )

    for plan in result.plans:
        ticker = plan.ticker
        click.echo(f"{ticker} (conid {plan.conid}):", err=True)

        if plan.gaps:
            suffix = (
                f" ({_delist_note(plan.delisted_at)})"
                if plan.delisted_at is not None
                else ""
            )
            for g in plan.gaps:
                click.echo(
                    f"  fetch: {g[0].strftime('%Y-%m-%d %H:%M')}"
                    f" → {g[1].strftime('%Y-%m-%d %H:%M')}{suffix}",
                    err=True,
                )
        elif plan.delisted_at is not None:
            click.echo(
                f"  fetch: none ({_delist_note(plan.delisted_at)})", err=True
            )
        else:
            click.echo("  fetch: up to date", err=True)

        start_ts = to_optional_ts(from_date)
        end_ts = to_optional_ts(to_date)
        # ``ticker`` is already a series key (the plans come from resolution), so it
        # is passed through unfolded: ``query_candles`` normalises it itself.
        df = query_candles(ticker, CandleWindow(start_ts, end_ts))
        if not df.empty:
            gaps = find_gaps_48h(df, market_for_ticker(ticker))
            if gaps:
                for g in gaps:
                    click.echo(
                        f"  gap >48h: {g[0].strftime('%Y-%m-%d %H:%M')}"
                        f" → {g[1].strftime('%Y-%m-%d %H:%M')}",
                        err=True,
                    )
            else:
                click.echo("  gap >48h: none", err=True)
        else:
            click.echo("  gap >48h: no existing data to check", err=True)

        click.echo("", err=True)
