#!/usr/bin/env python3
"""Patch sub-day candle holes in the 30min candle db by re-fetching them.

WHY THIS EXISTS: a backfill chunk boundary can drop a single half-hour bar from
an otherwise complete session, leaving every ticker of that chunk one bar short.
The gap scanner works at day resolution, so these holes are invisible to
``repopulate_candles.py`` and a plain re-download never touches them. This script
finds them from the stored bar counts and re-fetches each affected
(ticker, day) with the existing candle module.

ENV-FIRST GUARD: ``src/db/path.py`` reads ``IBKR_DB_PATH`` at import time and
the peewee handle binds to it, so args are parsed with stdlib only, the env is
bound to the target, and only then is the package imported. The guard always
refuses the live book, and refuses the live data db unless ``--allow-live`` is
given; ``_assert_bound`` proves the process is pointed at the requested target
before any write.

DETECTION: a ticker's expected count for a day is its modal bar count on that
weekday. A hole is a day exactly one bar below that modal, on a date most of the
day's tickers are also short (chunk holes are globally shared), outside
exchange early closes, and not the ticker's latest day (which may be
in-progress). Series whose modal is not the regular US session length are
skipped: their short days are sparse trading, not backfill holes.

RESUME: re-fetches insert through the existing ``INSERT OR IGNORE`` chunk path,
and the hole list is recomputed from the db each run, so repaired days drop out
and a re-run continues with what is still short.

Run:
    IBKR_DB_PATH=/home/nasmx/Documents/code/dev/ibkr/data/ibkr-30min.db \\
        uv run python scripts/patch_candle_holes.py --dry-run

To patch the live data db, name it and opt in explicitly (the live book is
never patchable):
    IBKR_DB_PATH=/home/nasmx/Documents/code/dev/ibkr/data/ibkr.db \\
        uv run python scripts/patch_candle_holes.py \\
        --target /home/nasmx/Documents/code/dev/ibkr/data/ibkr.db --allow-live
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import os
import shlex
import sqlite3
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from types import ModuleType

#: Env var ``src/db/path.py`` reads at import to pick the data file.
_DB_PATH_ENV = "IBKR_DB_PATH"

#: IBKR bar string for the target series (``m`` means month, ``min`` minutes).
_BAR = "30min"

#: Bar count of a regular US session at this bar size; series with another
#: modal session length are non-US and their short days are sparse trading.
_FULL_SESSION_BARS = 13

#: A date is globally short only when at least this many tickers have rows and
#: at least this share of them sit below their weekday modal. A repaired hole
#: drops the share, so a partially patched db needs the lower bound: the stopped
#: run repaired 4,250 of 6,911 holes, leaving the affected dates at 0.33-0.38.
_MIN_SHORT_DAY_TICKERS = 20
_SHORT_DAY_MIN_SHARE = 0.3

#: Fetch window around the hole day. Wider than the day so the module's chunk
#: walk covers it, and the chunk delay between its two requests paces the run.
_WINDOW_BEFORE_DAYS = 1
_WINDOW_AFTER_DAYS = 2

#: Abort the run when this many holes in a row fail, so a dead gateway does not
#: burn the whole queue on retries.
_MAX_CONSECUTIVE_FAILURES = 10


class GuardError(RuntimeError):
    """A precondition that protects the live dbs failed; the run must not start."""


@dataclass(frozen=True)
class Hole:
    """One candidate hole: a ticker short one bar on one UTC day."""

    ticker: str
    day: date
    bars: int
    expected: int


@dataclass(frozen=True)
class Outcome:
    """What one re-fetch left on disk for its hole."""

    hole: Hole
    bars_after: int
    error: str | None

    @property
    def repaired(self) -> bool:
        """A hole is repaired only when the fetch succeeded and the day filled."""
        return self.error is None and self.bars_after >= self.hole.expected


@dataclass(frozen=True)
class _LivePaths:
    """The repo's live data/book paths, resolved independent of ambient env."""

    data: Path
    book: Path


# ── Paths (stdlib only — nothing here may import src.*) ────────


def _load_path_module() -> ModuleType:
    """Load ``src/db/path.py`` by location, bypassing the ``src.db`` package.

    Importing ``src.db.path`` executes ``src/db/__init__.py`` and binds the
    peewee handle to the default path before this script can point it at the
    target; the leaf itself imports only stdlib.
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
    """The repo's live paths, ignoring any ambient ``IBKR_DB_PATH``."""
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


def _guard_target(target: Path, live: _LivePaths, allow_live: bool) -> None:
    """Refuse a missing target, the live book, or the unopted-in live data db."""
    data = live.data.resolve()
    book = live.book.resolve()
    assert data != book, (data, book)
    if target == data and not allow_live:
        raise GuardError(
            f"target {target} IS the live data db — pass --allow-live to patch it"
        )
    if target == book:
        raise GuardError(f"target {target} IS the live book db")
    if not target.is_file():
        raise GuardError(f"target db not found: {target}")


def _bind_env(target: Path, argv: Sequence[str]) -> None:
    """Point the process at *target* BEFORE any ``src`` module is imported.

    An ambient ``IBKR_DB_PATH`` naming a different file is refused, never
    silently overridden.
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


# ── Detection (pure; takes counts and calendar state as values) ─


def _detect_holes(
    day_counts: Sequence[tuple[str, date, int]],
    early_closes: frozenset[date],
) -> tuple[Hole, ...]:
    """Find globally shared one-bar-short days from (ticker, day, bars) counts.

    Pure so the rule is testable without a db or calendar: every input is
    passed in. A ticker with no rows on a date contributes nothing for it, so a
    later listing is never mistaken for a hole.
    """
    assert day_counts, "no candle rows to scan"
    by_tw: dict[tuple[str, int], Counter[int]] = defaultdict(Counter)
    latest: dict[str, date] = {}
    for ticker, day, bars in day_counts:
        assert bars > 0, (ticker, day)
        by_tw[(ticker, day.weekday())][bars] += 1
        if day > latest.get(ticker, date.min):
            latest[ticker] = day
    modal = {key: counts.most_common(1)[0][0] for key, counts in by_tw.items()}

    totals: Counter[date] = Counter()
    short: Counter[date] = Counter()
    candidates: list[Hole] = []
    for ticker, day, bars in day_counts:
        totals[day] += 1
        expected = modal[(ticker, day.weekday())]
        if bars < expected:
            short[day] += 1
        one_bar = bars == expected - 1 and expected == _FULL_SESSION_BARS
        if one_bar and day not in early_closes and day != latest[ticker]:
            candidates.append(Hole(ticker, day, bars, expected))

    shared = {
        day
        for day, total in totals.items()
        if total >= _MIN_SHORT_DAY_TICKERS
        and short[day] / total >= _SHORT_DAY_MIN_SHARE
    }
    holes = (hole for hole in candidates if hole.day in shared)
    return tuple(sorted(holes, key=lambda hole: (hole.ticker, hole.day)))


def _day_counts(conn: sqlite3.Connection) -> tuple[tuple[str, date, int], ...]:
    """Every stored (ticker, UTC day, bar count) row, ordered deterministically."""
    rows = conn.execute(
        "SELECT ticker, DATE(timestamp / 1000, 'unixepoch') AS day, COUNT(*) "
        "FROM candle GROUP BY ticker, day ORDER BY ticker, day"
    ).fetchall()
    assert rows, "target candle table is empty"
    return tuple(
        (str(ticker), date.fromisoformat(str(day)), int(bars))
        for ticker, day, bars in rows
    )


def _early_close_dates() -> frozenset[date]:
    """Exchange early-close sessions, from the repo's calendar wrapper."""
    from src.data.xcal import get_xcal

    cal = get_xcal(None)
    stamps = cal.early_closes.strftime("%Y-%m-%d")
    return frozenset(date.fromisoformat(str(stamp)) for stamp in stamps)


def _bars_on(conn: sqlite3.Connection, ticker: str, day: date) -> int:
    """Stored bar count for *ticker* on UTC *day*."""
    row = conn.execute(
        "SELECT COUNT(*) FROM candle WHERE ticker = ? "
        "AND DATE(timestamp / 1000, 'unixepoch') = ?",
        (ticker, day.isoformat()),
    ).fetchone()
    assert row is not None, ticker
    return int(row[0])


# ── Re-fetch ───────────────────────────────────────────────────


def _conid_of(ticker: str) -> int:
    """The IBKR contract id bound to *ticker* in ``broker_symbol``."""
    from src.db.models.broker_symbol import broker_id_for

    raw = broker_id_for(ticker)
    if raw is None:
        raise ValueError(f"no ibkr broker id for {ticker}")
    return int(raw)


async def _fetch_one(hole: Hole, conn: sqlite3.Connection) -> Outcome:
    """Re-fetch one hole through the candle module and re-count the day.

    ``force_fetch=True`` bypasses the module's day-resolution gap planner, so
    the small window is fetched unconditionally and ``INSERT OR IGNORE`` on the
    unique index leaves existing rows untouched. The window spans the day plus a
    margin; its chunk walk issues the request and paces it with the module's
    chunk delay.
    """
    from src.data.ibkr.candles import candles
    from src.data.types import CandleRequest, CandleWindow

    error: str | None = None
    try:
        start = datetime.combine(
            hole.day - timedelta(days=_WINDOW_BEFORE_DAYS), time.min
        )
        end = datetime.combine(hole.day + timedelta(days=_WINDOW_AFTER_DAYS), time.min)
        window = CandleWindow(from_datetime=start, to_datetime=end, bar=_BAR)
        request = CandleRequest(
            conid=_conid_of(hole.ticker),
            ticker=hole.ticker,
            window=window,
            force_fetch=True,
        )
        await candles(request)
    except Exception as exc:  # noqa: BLE001  # one hole must never abort the run
        error = f"{type(exc).__name__}: {exc}"
    return Outcome(
        hole=hole,
        bars_after=_bars_on(conn, hole.ticker, hole.day),
        error=error,
    )


async def _run_all(holes: Sequence[Hole], conn: sqlite3.Connection) -> list[Outcome]:
    """Fetch *holes* one at a time in order; stop on a failure streak."""
    outcomes: list[Outcome] = []
    streak = 0
    for index, hole in enumerate(holes, start=1):
        outcome = await _fetch_one(hole, conn)
        _echo(index, len(holes), outcome)
        outcomes.append(outcome)
        streak = 0 if outcome.error is None else streak + 1
        if streak >= _MAX_CONSECUTIVE_FAILURES:
            print(f"aborting after {streak} consecutive failures", flush=True)
            break
    assert len(outcomes) <= len(holes)
    return outcomes


def _echo(index: int, total: int, outcome: Outcome) -> None:
    """One per-day progress line."""
    hole = outcome.hole
    if outcome.repaired:
        status = "ok"
    elif outcome.error is None:
        status = "still short"
    else:
        status = f"ERROR {outcome.error}"
    print(
        f"[{index}/{total}] {hole.day.isoformat()} {hole.ticker:10} "
        f"{hole.bars}->{outcome.bars_after}/{hole.expected} {status}",
        flush=True,
    )


# ── Selection / reports / CLI ──────────────────────────────────


def _select_holes(
    holes: Sequence[Hole],
    wanted: frozenset[str],
    limit: int | None,
) -> list[Hole]:
    """Ticker subset filter, then the run cap."""
    selected = [hole for hole in holes if not wanted or hole.ticker in wanted]
    if limit is not None:
        selected = selected[: max(0, limit)]
    return selected


def _list_holes(holes: Sequence[Hole]) -> None:
    """Print holes grouped by UTC day."""
    by_day: dict[date, list[Hole]] = defaultdict(list)
    for hole in holes:
        by_day[hole.day].append(hole)
    for day in sorted(by_day):
        group = by_day[day]
        print(f"  {day.isoformat()}  holes={len(group)}")
        for hole in group:
            print(f"    {hole.ticker:10} bars={hole.bars} expected={hole.expected}")


def _report(
    target: Path,
    selected: Sequence[Hole],
    outcomes: Sequence[Outcome],
) -> int:
    """Print the run summary; non-zero when any processed hole is still short."""
    bad = [outcome for outcome in outcomes if not outcome.repaired]
    print("=" * 72)
    print(f"target {target}")
    print(
        f"selected {len(selected)}  processed {len(outcomes)}  "
        f"repaired {len(outcomes) - len(bad)}  unresolved {len(bad)}"
    )
    for outcome in bad:
        hole = outcome.hole
        reason = outcome.error or f"still short ({outcome.bars_after}/{hole.expected})"
        print(f"  FAIL {hole.day.isoformat()} {hole.ticker}: {reason}")
    return 1 if bad or len(outcomes) < len(selected) else 0


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    """CLI: target path, ticker subset, dry-run listing and run cap."""
    parser = argparse.ArgumentParser(
        description=(
            "Detect and re-fetch one-bar-short sessions in a 30min candle db. "
            "Refuses the live data db unless --allow-live is passed."
        )
    )
    parser.add_argument(
        "--target",
        default=None,
        help="30min db to patch (default: <repo>/data/ibkr-30min.db)",
    )
    parser.add_argument(
        "--tickers",
        default=None,
        help="comma-separated subset of tickers (default: every detected hole)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="detect and list holes without fetching",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="cap how many (ticker, day) holes are processed (smoke run)",
    )
    parser.add_argument(
        "--allow-live",
        action="store_true",
        help="permit --target to be the live data db (the live book is never allowed)",
    )
    return parser.parse_args(list(argv))


def main(argv: Sequence[str]) -> int:
    """CLI entry: guard, detect, dry-run or patch, report."""
    args = _parse_args(argv)
    live = _pristine_paths()
    target = (
        Path(args.target).expanduser().resolve()
        if args.target
        else (live.data.parent / "ibkr-30min.db").resolve()
    )
    try:
        _guard_target(target, live, args.allow_live)
        _bind_env(target, argv)
        _assert_bound(target, argv)
    except GuardError as exc:
        print(f"patch-holes: refused — {exc}", file=sys.stderr, flush=True)
        return 1

    from src.db.connection import get_connection

    conn = get_connection()
    try:
        conn.execute("PRAGMA busy_timeout = 30000")
        conn.isolation_level = None
        holes = _detect_holes(_day_counts(conn), _early_close_dates())
        wanted = (
            frozenset(t.strip() for t in args.tickers.split(",") if t.strip())
            if args.tickers
            else frozenset()
        )
        selected = _select_holes(holes, wanted, args.limit)
        dates = {hole.day for hole in holes}
        print(
            f"target {target}: detected {len(holes)} hole(s) on {len(dates)} "
            f"date(s); selected {len(selected)}",
            flush=True,
        )
        if args.dry_run:
            _list_holes(selected)
            return 0
        if not selected:
            print("nothing to patch", flush=True)
            return 0
        outcomes = asyncio.run(_run_all(selected, conn))
        return _report(target, selected, outcomes)
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
