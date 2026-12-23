#!/usr/bin/env python3
"""Repopulate candle history at a finer bar into a SEPARATE tmp sqlite db.

WHY A SEPARATE FILE, AND WHY THE ENV COMES FIRST: ``src/db/path.py`` reads
``IBKR_DB_PATH`` at IMPORT time and ``src/db/connection.py`` binds the
process-global peewee handle at import, so the target db must be chosen before
any ``src`` module is imported. This script therefore parses its args with the
stdlib only, binds the env, and only then imports the package. The assertion in
:func:`_assert_bound` is the guard that keeps the script from ever writing the
live ``data/ibkr.db``: if the process-global path is not the requested target it
refuses and prints the exact invocation that would fix it.

FLOW: migrate the target -> seed ``symbol``/``broker_symbol``/``fundamental``
from the source (ATTACH + ``INSERT OR IGNORE ... SELECT``, so a re-run resumes)
-> for each ticker in the source ``candle`` table download from that ticker's
own oldest bar at the chosen granularity -> report per-ticker coverage loss
against the source. Promotion/swapping back into the live db is deliberately NOT
done here; the summary prints the hint.

Run:
    uv run python scripts/repopulate_candles.py --tickers SPY --limit 1
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import os
import shlex
import sqlite3
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from types import ModuleType
from urllib.parse import quote

#: Env var ``src/db/path.py`` reads at import to pick the data file.
_DB_PATH_ENV = "IBKR_DB_PATH"

#: The non-candle tables copied from the source, in FK-safe order.
_SEED_TABLES: tuple[str, ...] = ("symbol", "broker_symbol", "fundamental")


def _default_bar() -> str:
    """The stored granularity — the only bar a download may ask for.

    Imported lazily: this module is stdlib-only at import time (see the Paths
    section) and the constant lives in ``src.intervals``. The IBKR spelling
    (``"30min"`` — its ``m`` means month) is applied at the fetch boundary.
    """
    from src.intervals import NATIVE_BAR

    return NATIVE_BAR


class GuardError(RuntimeError):
    """A precondition that protects the live db failed; the run must not start."""


@dataclass(frozen=True)
class SeriesStats:
    """Row count and timestamp range (ms epoch) of one ticker's candle series."""

    rows: int
    oldest: int | None
    newest: int | None


@dataclass(frozen=True)
class Probe:
    """What one ticker's repopulation produced, measured against its source."""

    ticker: str
    from_date: date
    source: SeriesStats
    new: SeriesStats
    error: str | None
    unresolved: bool
    gaps: int

    @property
    def failed(self) -> bool:
        """A ticker is a failure when it errored, never resolved, or wrote nothing."""
        return self.error is not None or self.unresolved or self.new.rows == 0


@dataclass(frozen=True)
class _LivePaths:
    """The repo's live data/book paths, resolved independent of ambient env."""

    data: Path
    book: Path


@dataclass(frozen=True)
class _Paths:
    """Target and source db paths for one repopulation run."""

    target: Path
    source: Path


@dataclass(frozen=True)
class _Repopulation:
    """The immutable job inputs shared by fetch, plan and report stages."""

    paths: _Paths
    bar: str
    conn: sqlite3.Connection
    series: Mapping[str, SeriesStats]


# ── Paths (stdlib only — nothing here may import src.*) ────────


def _load_path_module() -> ModuleType:
    """Load ``src/db/path.py`` by location, bypassing the ``src.db`` package.

    ``import src.db.path`` executes ``src/db/__init__.py``, which re-exports
    ``src.db.connection`` and binds the peewee handle — exactly the binding this
    script must control. The leaf imports nothing more than ``os``/``pathlib``,
    so exec'ing the file alone reads the one path truth safely.
    """
    here = Path(__file__).resolve().parents[1]
    source = here / "src" / "db" / "path.py"
    spec = importlib.util.spec_from_file_location("_ibkr_db_path_scratch", source)
    assert spec is not None, source
    assert spec.loader is not None, source
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pristine_paths() -> _LivePaths:
    """The repo's live data/book paths, ignoring any ambient ``IBKR_DB_PATH``.

    The leaf reads the env at import, so exec it with the variable removed;
    otherwise a caller who already exported ``IBKR_DB_PATH=<target>`` (the very
    thing the guard asks for) would see the target as the source and as the
    default target itself.
    """
    saved = os.environ.pop(_DB_PATH_ENV, None)
    try:
        leaf = _load_path_module()
    finally:
        if saved is not None:
            os.environ[_DB_PATH_ENV] = saved
    return _LivePaths(data=leaf.DEFAULT_DB_PATH, book=leaf.LIVE_DB_PATH)


def _invocation(argv: Sequence[str], target: Path) -> str:
    """The exact command that runs this script against *target*."""
    script = Path(__file__).resolve()
    try:
        script = script.relative_to(Path.cwd())
    except ValueError:
        pass  # running from another directory: print the absolute path
    return f"IBKR_DB_PATH={target} uv run python {script} {shlex.join(argv)}"


def _guard_paths(paths: _Paths, live: _LivePaths) -> None:
    """Refuse a target that would write the live db or read it as the target."""
    target = paths.target
    source = paths.source
    live_data = live.data.resolve()
    live_book = live.book.resolve()
    assert live_data != live_book, (live_data, live_book)
    if target == live_data:
        raise GuardError(f"target {target} IS the live data db")
    if target == live_book:
        raise GuardError(f"target {target} IS the live book db")
    if target == source:
        raise GuardError(f"target {target} IS the source db")
    if not source.is_file():
        raise GuardError(f"source db not found: {source}")


def _bind_env(target: Path, argv: Sequence[str]) -> None:
    """Point the process at *target* BEFORE any ``src`` module is imported.

    An ambient ``IBKR_DB_PATH`` naming a DIFFERENT file is refused rather than
    overridden: silently rebinding it would write a db the caller did not ask
    for. When it is unset this binds it for the caller, which is the normal case.
    """
    ambient = os.environ.get(_DB_PATH_ENV)
    if ambient and Path(ambient).expanduser().resolve() != target:
        raise GuardError(
            f"ambient {_DB_PATH_ENV}={ambient} is not the target {target} — run:\n"
            f"  {_invocation(argv, target)}"
        )
    os.environ[_DB_PATH_ENV] = str(target)


def _assert_bound(target: Path, argv: Sequence[str]) -> None:
    """Verify the import-time binding honoured *target* — the live-db guard."""
    from src.db.path import resolve_db_path

    resolved = resolve_db_path().expanduser().resolve()
    if resolved != target:
        raise GuardError(
            f"process db is {resolved}, not the target {target} — run:\n"
            f"  {_invocation(argv, target)}"
        )


# ── Migrate + seed ─────────────────────────────────────────────


def _migrate_target() -> tuple[str, ...]:
    """Apply every pending DATA migration to the bound (target) peewee handle."""
    from src.db.connection import db
    from src.db.migrations.runner import run_pending
    from src.db.migrations.versions import DATA_MIGRATIONS

    return run_pending(db, DATA_MIGRATIONS)


def _table_exists(conn: sqlite3.Connection, schema: str, table: str) -> bool:
    """True when *table* exists in the attached *schema* (``main`` or ``src``)."""
    row = conn.execute(
        f"SELECT 1 FROM {schema}.sqlite_master WHERE type='table' AND name=?",
        (table,),
    ).fetchone()
    return row is not None


def _columns(conn: sqlite3.Connection, schema: str, table: str) -> tuple[str, ...]:
    """The column names of *schema*.*table*, in declaration order."""
    rows = conn.execute(f'PRAGMA {schema}.table_info("{table}")').fetchall()
    return tuple(str(r[1]) for r in rows)


def _seed_tables(
    conn: sqlite3.Connection, source: Path, tables: tuple[str, ...]
) -> dict[str, int]:
    """Copy *tables* from *source* into the target with ``INSERT OR IGNORE``.

    A table missing on either side is skipped rather than failing the run, and
    the column list is the INTERSECTION of both schemas so a source file from a
    different migration vintage still seeds what it has. Rows already in the
    target are ignored by their unique keys, which is what makes a re-run resume.
    """
    counts: dict[str, int] = {}
    conn.execute("ATTACH DATABASE ? AS src", (str(source),))
    try:
        for table in tables:
            ok = _table_exists(conn, "src", table) and _table_exists(
                conn, "main", table
            )
            if not ok:
                counts[table] = 0
                continue
            theirs = set(_columns(conn, "src", table))
            cols = tuple(c for c in _columns(conn, "main", table) if c in theirs)
            assert cols, table
            col_sql = ", ".join(f'"{c}"' for c in cols)
            conn.execute(
                f'INSERT OR IGNORE INTO main."{table}" ({col_sql}) '
                f'SELECT {col_sql} FROM src."{table}"'
            )
            counts[table] = int(conn.execute("SELECT changes()").fetchone()[0])
        conn.commit()
    finally:
        conn.execute("DETACH DATABASE src")
    return counts


# ── Series measurement ─────────────────────────────────────────


def _ro_uri(path: Path) -> str:
    """A read-only sqlite URI for *path* (percent-encoded, ``mode=ro``)."""
    return f"file:{quote(str(path))}?mode=ro"


def _stats(rows: int, oldest: int | None, newest: int | None) -> SeriesStats:
    """Build :class:`SeriesStats` from raw aggregate columns."""
    assert rows >= 0, rows
    return SeriesStats(rows=rows, oldest=oldest, newest=newest)


def _source_series(source: Path) -> dict[str, SeriesStats]:
    """``{ticker: SeriesStats}`` for the source candle table.

    ``mode=ro`` because the source is the live WAL db with a concurrent writer:
    the read must never be able to take a write lock or create sidecars.
    """
    conn = sqlite3.connect(_ro_uri(source), uri=True, timeout=30)
    try:
        rows = conn.execute(
            "SELECT ticker, COUNT(*), MIN(timestamp), MAX(timestamp) "
            "FROM candle GROUP BY ticker"
        ).fetchall()
    finally:
        conn.close()
    return {str(t): _stats(int(n), int(lo), int(hi)) for t, n, lo, hi in rows}


def _target_series(conn: sqlite3.Connection, ticker: str) -> SeriesStats:
    """``SeriesStats`` for one *ticker* in the target db."""
    row = conn.execute(
        "SELECT COUNT(*), MIN(timestamp), MAX(timestamp) FROM candle WHERE ticker = ?",
        (ticker,),
    ).fetchone()
    assert row is not None, ticker
    count, oldest, newest = row
    return _stats(
        int(count),
        int(oldest) if oldest is not None else None,
        int(newest) if newest is not None else None,
    )


def _epoch_to_date(ms: int) -> date:
    """The UTC calendar date of a millisecond epoch timestamp."""
    return datetime.fromtimestamp(ms / 1000, tz=UTC).date()


def _day(ms: int | None) -> str:
    """``YYYY-MM-DD`` for a millisecond epoch timestamp, or ``-`` when absent."""
    if ms is None:
        return "-"
    return _epoch_to_date(ms).isoformat()


# ── Per-ticker fetch ───────────────────────────────────────────


async def _run_one(
    ticker: str,
    from_date: date,
    run: _Repopulation,
) -> Probe:
    """Download one ticker into the target, measure it, and print its line."""
    from src.data.dl import DownloadRequest, download

    error: str | None = None
    unresolved = False
    gaps = 0
    try:
        result = await download(
            DownloadRequest((ticker,), from_date=from_date, bar=run.bar)
        )
    except Exception as exc:  # noqa: BLE001  # one ticker must never abort the run
        error = f"{type(exc).__name__}: {exc}"
    else:
        unresolved = ticker in result.unresolved
        outcome = next((o for o in result.symbols if o.ticker == ticker), None)
        gaps = len(outcome.gaps) if outcome is not None else 0
        error = outcome.error if outcome is not None else None

    probe = Probe(
        ticker=ticker,
        from_date=from_date,
        source=run.series[ticker],
        new=_target_series(run.conn, ticker),
        error=error,
        unresolved=unresolved,
        gaps=gaps,
    )
    _echo_probe(probe)
    return probe


def _echo_probe(probe: Probe) -> None:
    """One progress line per ticker, plus the coverage-loss WARN when it applies."""
    print(
        f"{probe.ticker:10} new rows={probe.new.rows:>7} "
        f"{_day(probe.new.oldest)}..{_day(probe.new.newest)} | "
        f"src rows={probe.source.rows:>7} "
        f"{_day(probe.source.oldest)}..{_day(probe.source.newest)} | "
        f"gaps={probe.gaps}",
        flush=True,
    )
    if probe.unresolved:
        print(
            f"  ERROR {probe.ticker}: unresolved (no symbol/broker_symbol row)",
            flush=True,
        )
    elif probe.error is not None:
        print(f"  ERROR {probe.ticker}: {probe.error}", flush=True)
    elif probe.new.rows == 0:
        print(f"  ERROR {probe.ticker}: produced 0 rows", flush=True)
    new_min, src_min = probe.new.oldest, probe.source.oldest
    if new_min is not None and src_min is not None and new_min > src_min:
        lost = (new_min - src_min) // 86_400_000
        print(
            f"  WARN {probe.ticker}: coverage loss — new min {_day(new_min)} is "
            f"{lost}d later than source min {_day(src_min)} (IBKR depth limit)",
            flush=True,
        )


async def _run_all(
    tickers: Sequence[str],
    from_dates: dict[str, date],
    run: _Repopulation,
) -> list[Probe]:
    """Repopulate *tickers* one at a time, in order.

    One event loop for the whole run: ``default_client()`` caches an
    ``httpx.AsyncClient``, which binds to the loop that first used it, so a
    fresh ``asyncio.run`` per ticker would poison every call after the first.
    """
    assert tickers, "no tickers selected"
    return [await _run_one(t, from_dates[t], run) for t in tickers]


# ── Report / CLI ───────────────────────────────────────────────


def _failure_reason(probe: Probe) -> str:
    """The single-line reason *probe* counts as a failure."""
    if probe.unresolved:
        return "unresolved"
    if probe.error is not None:
        return probe.error
    return "produced 0 rows"


def _report(
    probes: Sequence[Probe],
    missing: Sequence[str],
    run: _Repopulation,
) -> int:
    """Print the run summary and return the process exit code."""
    target = run.paths.target
    source = run.paths.source
    bar = run.bar
    failed = [p for p in probes if p.failed]
    print("=" * 72)
    print(f"target {target}")
    print(f"source {source}")
    print(f"bar    {bar}")
    print(
        f"tickers {len(probes)}  ok {len(probes) - len(failed)}  "
        f"failed {len(failed)}  missing {len(missing)}"
    )
    for probe in failed:
        print(f"  FAIL {probe.ticker}: {_failure_reason(probe)}")
    for ticker in missing:
        print(f"  MISSING {ticker}: not in the source candle table")
    print(
        "promote (NOT done here): back up the live db, then swap this file in —\n"
        f"  uv run python scripts/backup_ibkr_db.py && mv {target} {source}"
    )
    return 1 if failed or missing else 0


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    """CLI: target/source paths, bar size, ticker subset, dry-run and limit."""
    parser = argparse.ArgumentParser(
        description=(
            "Repopulate candle history at a finer bar into a separate tmp db, "
            "reusing the live db's non-candle tables. Never writes the live db."
        )
    )
    parser.add_argument(
        "--target",
        default=None,
        help="tmp db to build (default: <repo>/data/ibkr-30min.db)",
    )
    parser.add_argument(
        "--source",
        default=None,
        help="db to read tickers/seed rows from (default: the live data db)",
    )
    parser.add_argument(
        "--bar",
        default=_default_bar(),
        help=f"canonical bar token (default: {_default_bar()}; the stored size only)",
    )
    parser.add_argument(
        "--tickers",
        default=None,
        help="comma-separated subset to repopulate (default: every source ticker)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="migrate + seed + print the plan, then fetch nothing",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="cap how many tickers are processed (smoke run)",
    )
    return parser.parse_args(list(argv))


def _select_tickers(
    all_tickers: Sequence[str], wanted: Sequence[str], limit: int | None
) -> tuple[list[str], list[str]]:
    """The tickers to repopulate, plus any requested ones the source lacks."""
    if wanted:
        missing = [t for t in wanted if t not in all_tickers]
        selected = [t for t in wanted if t in all_tickers]
    else:
        missing, selected = [], list(all_tickers)
    if limit is not None:
        selected = selected[: max(0, limit)]
    return selected, missing


def _plan(tickers: Sequence[str], run: _Repopulation) -> None:
    """Print the dry-run plan: what would be fetched from which date."""
    target = run.paths.target
    print(
        f"dry-run: would repopulate {len(tickers)} ticker(s) at bar={run.bar} -> {target}"
    )
    for ticker in tickers:
        stats = run.series[ticker]
        oldest = stats.oldest
        assert oldest is not None, ticker
        print(
            f"  {ticker:10} from={_epoch_to_date(oldest).isoformat()} "
            f"src rows={stats.rows} {_day(stats.oldest)}..{_day(stats.newest)}"
        )


def main(argv: Sequence[str]) -> int:
    """CLI entry point: guard, migrate, seed, repopulate, report."""
    args = _parse_args(argv)
    live = _pristine_paths()
    target = (
        Path(args.target).expanduser().resolve()
        if args.target
        else live.data.parent / "ibkr-30min.db"
    )
    source = Path(args.source).expanduser().resolve() if args.source else live.data
    paths = _Paths(target=target, source=source)
    try:
        _guard_paths(paths, live)
        _bind_env(target, argv)
        target.parent.mkdir(parents=True, exist_ok=True)
        _assert_bound(target, argv)
    except GuardError as exc:
        print(f"repopulate: refused — {exc}", file=sys.stderr, flush=True)
        return 1

    from src.db.connection import get_connection

    applied = _migrate_target()
    print(f"migrated {target}: {list(applied)}", flush=True)
    conn = get_connection()
    try:
        conn.execute("PRAGMA busy_timeout = 30000")
        seeded = _seed_tables(conn, source, _SEED_TABLES)
        print(f"seeded {seeded}", flush=True)
        # Autocommit from here on: every per-ticker read must see the latest
        # committed candle rows written by the peewee handle.
        conn.isolation_level = None
        return _execute(args, paths, conn)
    finally:
        conn.close()


def _execute(
    args: argparse.Namespace,
    paths: _Paths,
    conn: sqlite3.Connection,
) -> int:
    """Enumerate source tickers, then fetch (or plan) and report."""
    source_series = _source_series(paths.source)
    wanted = (
        [t.strip() for t in args.tickers.split(",") if t.strip()]
        if args.tickers
        else []
    )
    tickers, missing = _select_tickers(sorted(source_series), wanted, args.limit)
    if not tickers:
        print("repopulate: no tickers selected", file=sys.stderr, flush=True)
        return 1
    run = _Repopulation(paths=paths, bar=args.bar, conn=conn, series=source_series)
    if args.dry_run:
        _plan(tickers, run)
        return 0
    from_dates = {t: _epoch_to_date(_oldest_of(source_series[t])) for t in tickers}
    probes = asyncio.run(_run_all(tickers, from_dates, run))
    return _report(probes, missing, run)


def _oldest_of(stats: SeriesStats) -> int:
    """The source's oldest timestamp for a ticker, asserted present."""
    assert stats.oldest is not None, stats
    return stats.oldest


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
