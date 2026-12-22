"""Live CLI — ``ibkr live run <config.json>``: one batch reconcile cycle.

The caller (cron) drives cadence; this runs exactly ONE cycle. ``--dry-run``
reconciles and reports without placing anything. Everything the cycle reads
(config, adapter) is resolved here; the engine owns the pure core.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TextIO

import click
import pandas as pd
import peewee

from src.bot.liveness import bot_pid_path

# CLI-edge composition: this module constructs the bot-registry impl and
# passes it to the live core as a ``RegistryPort`` — the core itself
# (``run_once``/``cycle``) no longer imports ``src.bot``.
from src.bot.registry import BotRegistry
from src.bot.sync import sync_cfg
from src.bt.state import PortfolioState
from src.bt.table import LABEL_MAX_WIDTH, Col, Table, render
from src.config import read_live_config
from src.data.ibkr.client import IbkrClient, IbkrError
from src.data.ibkr.gateway import IbkrGateway
from src.db.path import resolve_db_path, resolve_live_db_path
from src.exec.refs import scope_tag
from src.live.adapters.etoro.adapter import (
    EtoroClient,
    EtoroError,
    EtoroReadRequest,
    read_etoro_account,
)
from src.live.adapters.ibkr.account import AccountQuery, read_ibkr_account
from src.live.adapters.ibkr.adapter import IbkrAdapter
from src.live.adapters.ibkr.mapping import (
    SeriesSymbols,
    series_symbols,
)
from src.live.adapters.ibkr.stable_positions import (
    ExpectedLot,
    WaitFn,
)
from src.live.adapters.sim.adapter import read_sim_account, read_sim_account_flat
from src.live.adapters.sim.store import SimBookStore, resolve_sim_book_path
from src.live.adopt import (
    AdoptionRequest,
    AdoptPlan,
    AdoptRow,
    BookPosition,
    LotOwner,
    plan_adoption,
)
from src.live.book import (
    AccountBook,
    AdapterOwnership,
    BookOwnership,
    adapter_ownership,
    closes_scoped_by_owned,
    net_by_lot,
    ownership_table,
)
from src.live.capabilities import capabilities_of
from src.live.console import console_log
from src.live.cycle import BotLiveRefusal, CycleSyncError
from src.live.freshness import StaleDataError
from src.live.identity import ref_is_tag
from src.live.lease import CycleInProgressError
from src.live.ledger import (
    AdoptConflictError,
    LedgerReadError,
    SqliteLedger,
    StrategySeed,
)
from src.live.options import (
    LiveOptionOverrides,
    LiveOptions,
    adapter_names,
    format_names,
    merge_live_options,
)
from src.live.pf import (
    BrokerRead,
    PfReport,
    StoreSide,
    read_store,
    render_pf,
    scope_holds_positions,
)
from src.live.pipeline import PortfolioFetchError, SignalSource
from src.live.position_book import BookReader, position_book_reader
from src.live.pure import manual_close_signals
from src.live.result import Err
from src.live.rounding import round2

# The cycle orchestration lives in ``src.live.run_once`` (plan §3): ``src/bot``
# imports it directly, so this module is a CONSUMER, never the implementation.
# Importing the names here keeps ONE definition for ``live run``/``live pf``
# and their tests, rather than a second copy that would drift.
from src.live.run_once import (
    RunOnceRequest,
    _build_backend,
    load_strat_config,
    run_once,
)
from src.live.scope import (
    AdapterName,
    filename_scope,
    parse_scope,
)
from src.live.scope import config_hash as intent_config_hash
from src.live.types import (
    AdapterBuildRequest,
    FeedError,
    LiveConfig,
    LiveSignal,
    feed_error,
)
from src.shared.cli import TypedCommand
from src.shared.style import COLOR, PLAIN, Styler

#: Adapters ``--adapter`` accepts, DERIVED from the ONE typing definition
#: (``scope.AdapterName``): a second literal list would let a name be accepted by
#: one layer and rejected by another.
_ADAPTERS = adapter_names()

#: Report formats ``--format`` accepts, derived the same way.
_FORMATS = format_names()

#: A sleep seam so a watch loop's cadence is injectable in tests (never slept
#: through the wall clock). ``time.sleep`` is the production default.
SleepFn = Callable[[float], None]


class SessionNotReady(RuntimeError):
    """The broker session could not be reached, or may not trade the account."""

    def __init__(self, error: FeedError) -> None:
        super().__init__(error.message)
        self.error = error


@dataclass(frozen=True)
class LiveRunCli:
    """Click payload for ``live run`` (fields == Click parameter names)."""

    config_path: str
    dry_run: bool | None
    max_age: int | None
    fmt: str | None
    adapter: str | None
    allow_unsafe: bool
    allow_oth: bool | None
    force_with_bot: bool
    accept_intent_change: bool
    sync: bool


@dataclass(frozen=True)
class LivePfCli:
    """Click payload for ``live pf`` (fields == Click parameter names)."""

    config_path: str | None
    fmt: str | None
    adapter: str | None
    all_scopes: bool
    show_closed: bool
    watch_seconds: float | None


@dataclass(frozen=True)
class LiveCloseCli:
    """Click payload for ``live close`` (fields == Click parameter names)."""

    config_path: str
    scope: str
    symbol: str
    dry_run: bool | None
    max_age: int | None


@dataclass(frozen=True)
class LiveFlattenCli:
    """Click payload for ``live flatten`` (fields == Click parameter names)."""

    config_path: str
    scope: str
    dry_run: bool | None
    max_age: int | None


@dataclass(frozen=True)
class LiveCancelCli:
    """Click payload for ``live cancel`` (fields == Click parameter names)."""

    config_path: str
    scope: str
    order_ref: str
    dry_run: bool


@dataclass(frozen=True)
class _PfQuery:
    """One ``pf``/watch read: the ledger, the selection and report flags."""

    ledger: SqliteLedger
    config_path: str | None
    adapter: AdapterName | None
    all_scopes: bool = False
    show_closed: bool = False


@dataclass(frozen=True)
class _WatchSpec:
    """A watch's fixed inputs, shared by the session/frame builders."""

    query: _PfQuery
    style: Styler
    interval: float = 0.0
    wait: WaitFn | None = None


@dataclass(frozen=True)
class _WatchDisplay:
    """Where one watch tick paints and how it sleeps between frames."""

    tty: bool
    out: TextIO
    sleeper: SleepFn = time.sleep


@dataclass(frozen=True)
class _BrokerReadSpec:
    """One broker read's account, scopes and adapter ownership."""

    account: AccountBook
    scopes: tuple[str, ...]
    owned: AdapterOwnership


@dataclass(frozen=True)
class _ManualCloseSpec:
    """One manual close/flatten invocation."""

    config_path: str
    scope: str
    symbol: str | None
    dry_run: bool | None
    max_age: int | None


@dataclass(frozen=True)
class _RmRequest:
    """One ``live rm`` guard check."""

    ledger: SqliteLedger
    registry: BotRegistry
    scope: str
    force_flat: bool


@dataclass(frozen=True)
class _ScopeMove:
    """One confirmed ``live migrate-scope`` execution."""

    ledger: SqliteLedger
    registry: BotRegistry
    source: str
    target: str


@dataclass(frozen=True)
class _AdoptContext:
    """The locked scope one adoption plan/write runs against."""

    ledger: SqliteLedger
    cfg: LiveConfig
    scope: str
    adapter: AdapterName
    confirmed: bool


@dataclass(frozen=True)
class _PlanHeader:
    """The plan's account name, read basis and cash-seed label."""

    account: str
    basis: str
    base_note: str


@click.group(name="live")
def live_group() -> None:
    """Live trading — one-shot reconcile cycles (cron it)."""


@click.command("run", cls=TypedCommand)
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--dry-run",
    "dry_run",
    flag_value=True,
    default=None,
    help="Reconcile + report; place nothing. Unset: `[live] dry_run`, then false.",
)
@click.option(
    "--max-age",
    "-a",
    type=int,
    default=None,
    help="Staleness gate in days. Unset: `[live] max_age`, then bar-derived (see effective_max_age).",
)
@click.option(
    "--format",
    "-F",
    "fmt",
    type=click.Choice(_FORMATS),
    default=None,
    help="Report format. Unset: `[live] format`, then `text`.",
)
@click.option(
    "--adapter",
    type=click.Choice(_ADAPTERS),
    default=None,
    help=f"Broker adapter to run through ({' | '.join(_ADAPTERS)}). Unset: `[live] adapter`, then the code default.",
)
@click.option(
    "--allow-unsafe",
    is_flag=True,
    help=(
        "Exit 0 even when the cycle is unsafe (placement/resync error, a book "
        "divergence, or an unresolved/wedged/timed-out order). For callers that "
        "consume the report themselves; the default exits non-zero so cron can "
        "see it. DELIBERATELY flag-only: it is never a `[live]` setting."
    ),
)
@click.option(
    "--allow-oth",
    "allow_oth",
    flag_value=True,
    default=None,
    help=(
        "Allow placing BUY/SELL MKT orders outside NYSE trading hours "
        "(Mon-Fri 9:30-16:00 ET). IBKR auto-confirms the off-hours prompt; "
        "eToro sends the request and reports a closed-market queued order as "
        "accepted pending (no fill claimed). Sim ignores it. Unset: "
        "`[live] allow_oth`, then refuse and warn."
    ),
)
@click.option(
    "--force-with-bot",
    is_flag=True,
    help=(
        "Run even while this scope's bot is live (two writers). Default: "
        "refuse exit 1 while the bot is live; stop the bot instead."
    ),
)
@click.option(
    "--accept-intent-change",
    is_flag=True,
    help=(
        "Continue this scope after a config edit while "
        "exposed. Flag-only; without it the cycle refuses exit 3. While "
        "flat, intent edits continue freely without this flag."
    ),
)
@click.option(
    "--sync",
    is_flag=True,
    help="Download the config's bars before the cycle (same sync bots run every tick).",
)
def live_run(args: LiveRunCli) -> None:
    """Run ONE live cycle (cron-friendly). --dry-run reconciles without placing.

    Every knob except ``--allow-unsafe`` may also come from ``config.toml``'s
    ``[live]`` table; a flag always wins over the file.
    """
    try:
        # The merge is INSIDE the guard: a typo in ``[live] adapter`` is a config
        # error and must map to exit 1, not a traceback on a cron line.
        options = _live_options(
            LiveOptionOverrides(
                adapter=args.adapter,
                allow_oth=args.allow_oth,
                max_age=args.max_age,
                dry_run=args.dry_run,
                fmt=args.fmt,
            )
        )
        code = run_once(
            RunOnceRequest(
                config_path=args.config_path,
                options=options,
                allow_unsafe=args.allow_unsafe,
                registry=BotRegistry(resolve_live_db_path()),
                force_with_bot=args.force_with_bot,
                accept_intent_change=args.accept_intent_change,
                sync=sync_cfg if args.sync else None,
            )
        )
    except (
        ValueError,
        StaleDataError,
        PortfolioFetchError,
        CycleInProgressError,
        LedgerReadError,
        BotLiveRefusal,
        CycleSyncError,
    ) as exc:
        # An unsized open (ValueError by default policy) and the typed cycle
        # failures are config/environment problems, not a traceback: they map to
        # the CLI's exit 1 rather than crashing cron.
        raise click.ClickException(str(exc)) from exc
    if code:
        raise click.exceptions.Exit(code)


live_group.add_command(live_run)


@click.command("pf", cls=TypedCommand)
@click.argument(
    "config_path",
    required=False,
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    "--format",
    "-F",
    "fmt",
    type=click.Choice(_FORMATS),
    default=None,
    help="Report format. Unset: `[live] format`, then `text`.",
)
@click.option(
    "--adapter",
    type=click.Choice(_ADAPTERS),
    default=None,
    help=f"Broker to read ({' | '.join(_ADAPTERS)}). Unset: `[live] adapter`. "
    "An `ibkr` read REUSES the running gateway session (`ibkr gw` owns login) "
    "and never starts one; `etoro`/`sim` need no gateway.",
)
@click.option(
    "--all",
    "all_scopes",
    is_flag=True,
    help="Include scopes that hold no open lot (no config given). "
    "Retired config revisions pile up here; `ibkr live rm` retires one.",
)
@click.option(
    "--closed",
    "show_closed",
    is_flag=True,
    help="Also show symbols whose fills already round-tripped (qty 0). "
    "Off by default: they are history, not exposure.",
)
@click.option(
    "--watch",
    "watch_seconds",
    type=click.FloatRange(min=0, min_open=True),
    default=None,
    help=(
        "Refresh the report every SECONDS until Ctrl-C (a polling view). "
        "Absent = one-shot, exactly as before."
    ),
)
def live_pf(args: LivePfCli) -> None:
    """Show scopes, their P&L and one merged positions table, plus the broker.

    With CONFIG_PATH the report covers that config's scope. WITHOUT it, every
    scope that still holds an OPEN lot (``--all`` widens that to every scope the
    store knows, including the retired config revisions that hold nothing);
    that filter selects the STORE half only — the broker is read whatever is
    left, and with no scope at all its lots render as ``foreign`` rows. Either
    way each scope renders its own lots, order intents and stored fills —
    MERGED into one ``positions`` row per
    symbol (lot, newest order and the P&L its fills imply), so the same order
    ref no longer appears in three tables; a ``stats`` table carries the
    headline P&L (realized / unrealized / total, cost basis, win-loss tally).

    ``--adapter`` and ``--format`` follow the SAME precedence ``live run`` uses:
    flag, then ``config.toml [live]``, then the code default. A broker read is
    not required for that: ``pf`` only ever READS an existing gateway session
    (``ibkr gw`` owns login and keepalive), so resolving ``ibkr`` here can never
    start one — it fails cleanly if no session is live. That read is NOT gated
    on the store holding a scope: a bare ``pf`` on an empty store still hits the
    adapter (an ``ibkr`` one exits 1 on a down session, an ``etoro`` one reads
    the demo portfolio).

    ``--watch SECONDS`` turns the one-shot report into a polling view: the store
    and broker are re-read and re-rendered every SECONDS until Ctrl-C (exit 0).
    The ledger is constructed ONCE for the whole session, so no tick runs DDL,
    takes a lease or re-gates. On a TTY the screen is a flicker-free alternate
    screen, restored on exit; off a TTY (a pipe or a cron log) each frame is
    appended after a separator, so ``>> log`` stays readable and NOT ONE escape
    byte is written. ``--watch`` with ``--format json`` is refused: a machine
    format has no use for an endless refresh.

    Nothing is placed, no lease is taken, no strategy row is ensured, no DDL runs
    and NOTHING is written anywhere: the live DB is read-only (an unwritten db
    is an empty store, not a creation), and an ``etoro`` read resolves any
    unmapped position instrumentID IN MEMORY only through the instruments API
    (``ensure_portfolio_mappings(dry_run=True)`` — never a ``broker_symbol``
    write, so ``pf`` works against a read-only/unwritable data DB; only a live
    cycle or ``live adopt --yes`` persists mappings). An ``ibkr`` read reuses the
    session ``ibkr gw`` owns. The exit code is 0 (report printed), 1 (a
    config/gateway/read failure) or 2 (usage) — there is no unsafe path here.
    """
    # Resolved BEFORE the ledger so a ``[live]`` typo is exit 1, not a traceback:
    # one merge feeds the report format AND the adapter the broker read uses.
    try:
        options = merge_live_options(
            LiveOptionOverrides(adapter=args.adapter, fmt=args.fmt),
            read_live_config(),
            LiveOptions(),
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    fmt = options.format
    adapter = options.adapter

    if args.watch_seconds is not None and fmt == "json":
        raise click.ClickException("--watch cannot be combined with --format json")
    if args.all_scopes and args.config_path is not None:
        raise click.ClickException("--all applies to the no-config report only")
    try:
        ledger = SqliteLedger()
        query = _PfQuery(
            ledger=ledger,
            config_path=args.config_path,
            adapter=adapter,
            all_scopes=args.all_scopes,
            show_closed=args.show_closed,
        )
        if args.watch_seconds is not None:
            _watch_pf(query, args.watch_seconds)
            return
        report = (
            _all_scopes_report(query)
            if args.config_path is None
            else _config_report(query)
        )
        _warn_legacy_scopes(ledger)
        click.echo(render_pf(report, fmt, _styler(fmt, sys.stdout.isatty())))
    except (SessionNotReady, ValueError, LedgerReadError) as exc:
        raise click.ClickException(str(exc)) from exc


def _all_scopes_report(query: _PfQuery) -> PfReport:
    """Every scope that holds exposure (or every scope, with *all_scopes*).

    Only the resolved adapter's OWN scopes: another adapter's book is a
    different broker's lot-id space, so it is never rendered (nor compared)
    beside this adapter's read. The default drops scopes whose fill fold holds
    no open lot: a retired config revision leaves a scope behind that nothing
    will ever reconcile again, and listing it beside a live book buries the rows
    that matter. The broker is read REGARDLESS of that filter: a lot the account
    holds that no scope claims is exposure the operator must see, and with an
    empty store every broker lot renders as a ``foreign`` row (no divergence
    lines — there is no store book to compare against).
    """
    scopes = _store_scopes(query.ledger, query.adapter, query.all_scopes)
    stores = tuple(read_store(query.ledger, scope) for scope in scopes)
    reads = _read_broker(query.ledger, query.adapter, stores)
    return PfReport(
        as_of=pd.Timestamp.now(tz="UTC"),
        stores=stores,
        reads=reads,
        show_closed=query.show_closed,
    )


def _config_report(query: _PfQuery) -> PfReport:
    """The config's scope, plus a broker read when one is resolved.

    ONE resolution feeds both halves: the scope minted from ``[live] adapter``
    and the broker actually read, so a report can never show a different backend
    than the one it addresses (``pf`` after ``run --adapter sim`` reads the sim
    scope AND the sim book).
    """
    assert query.config_path is not None  # Config branch always carries its path.
    cfg = load_strat_config(query.config_path)
    resolved = merge_live_options(
        LiveOptionOverrides(adapter=query.adapter),
        read_live_config(),
        LiveOptions(),
    ).adapter
    store = read_store(
        query.ledger,
        _config_scope(query.config_path, resolved),
        initial_capital=cfg.initial_capital,
    )
    reads = _read_broker(query.ledger, resolved, (store,))
    return PfReport(
        as_of=pd.Timestamp.now(tz="UTC"),
        stores=(store,),
        reads=reads,
        show_closed=query.show_closed,
    )


def _legacy_scopes(ledger: SqliteLedger) -> tuple[str, ...]:
    """Store scopes still in the legacy ``<adapter>_<name>_<8hex>`` shape.

    Detected purely by the existing :func:`parse_scope` legacy rule
    (``instance`` non-empty); filename scopes never carry an instance, so
    they are never listed. Warning only — no auto-migration, no dynamic
    resolution, no runtime aliasing: the operator migrates explicitly.
    """
    return tuple(
        scope
        for scope in ledger.scopes_of_store()
        if (parts := parse_scope(scope)) is not None and parts.instance
    )


def _warn_legacy_scopes(ledger: SqliteLedger) -> None:
    """Warn (stderr) about un-migrated legacy scopes in the store, if any."""
    legacy = _legacy_scopes(ledger)
    if legacy:
        click.echo(
            "warning: un-migrated legacy scope(s) in store: "
            + ", ".join(legacy)
            + " — migrate each with `live migrate-scope --from <scope> "
            "--to <filename-scope>`",
            err=True,
        )


def _config_scope(config_path: str, resolved_adapter: AdapterName) -> str:
    """The scope a config addresses: ``filename_scope(config_path, adapter)``.

    The SAME pure resolution ``live run`` uses, so ``pf``/``status`` read the
    scope a cycle writes. *resolved_adapter* is the caller's merge result, so
    the CLI ``--adapter`` flag selects the scope exactly as it does a run.
    """
    return filename_scope(config_path, resolved_adapter)


def _store_scopes(
    ledger: SqliteLedger, adapter: AdapterName | None, all_scopes: bool = False
) -> tuple[str, ...]:
    """The no-config store scopes a report covers, in ONE adapter's lot space.

    A resolved *adapter* keeps only the scopes minted on it (:func:`parse_scope`):
    another adapter's lots are not this broker's to answer for, so they neither
    render beside its book nor enter a divergence comparison. ``None`` means
    store-only and keeps every scope. Without *all_scopes*, scopes holding no
    open lot are dropped (retired config revisions).
    """
    scopes = ledger.scopes_of_store()
    if adapter is not None:
        scopes = tuple(
            scope
            for scope in scopes
            if (parts := parse_scope(scope)) is not None and parts.adapter == adapter
        )
    if all_scopes:
        return scopes
    return tuple(
        scope for scope in scopes if scope_holds_positions(read_store(ledger, scope))
    )


def _adapter_scopes(
    stores: tuple[StoreSide, ...], adapter: AdapterName
) -> tuple[str, ...]:
    """The store scopes on *adapter* — never another adapter's lot-id space."""
    scopes: list[str] = []
    for store in stores:
        parts = parse_scope(store.scope)
        if parts is not None and parts.adapter == adapter:
            scopes.append(store.scope)
    return tuple(scopes)


def _broker_read(ledger: SqliteLedger, spec: _BrokerReadSpec) -> BrokerRead:
    """One account read paired with the scopes it answers for, adapter-filtered."""
    return BrokerRead(
        account=spec.account,
        ownership=tuple(ledger.ownership_of(scope) for scope in spec.scopes),
        adapter_net=net_by_lot(spec.owned),
    )


def _read_broker(
    ledger: SqliteLedger,
    adapter: AdapterName | None,
    stores: tuple[StoreSide, ...],
) -> tuple[BrokerRead, ...]:
    """Read the broker *adapter* names over *stores*, or nothing when ``None``.

    *adapter* is ALREADY resolved by the caller (flag > ``[live] adapter`` >
    default); this function never re-reads a flag or the file. ``None`` means
    store-only. A ``sim`` read is one ``AccountBook`` per sim scope (the store's
    own JSON book) — or the whole file flat when no sim scope exists. An
    ``etoro`` read is one DEMO portfolio GET, shared by its
    scopes. An ``ibkr`` read REUSES the session ``ibkr gw`` owns: it resolves the
    account and reads the book, never logs in. Ownership and lot ids are filtered
    to *adapter* so two adapters' lot-id spaces never mix.
    """
    if adapter is None or not capabilities_of(adapter).pf_broker_read:
        return ()
    scopes = _adapter_scopes(stores, adapter)
    if adapter == "sim":
        return _sim_broker_reads(ledger, scopes)
    owned = adapter_ownership(ledger, adapter, scopes)
    account = (
        asyncio.run(_read_ibkr_pf(owned.expected))
        if adapter == "ibkr"
        else asyncio.run(_read_etoro_pf())
    )
    return (_broker_read(ledger, _BrokerReadSpec(account, scopes, owned)),)


def _sim_broker_reads(
    ledger: SqliteLedger, scopes: tuple[str, ...]
) -> tuple[BrokerRead, ...]:
    """One read per sim scope (its own JSON book), else the one flat file read.

    A sim ACCOUNT book is the per-scope JSON, so a report that owns no sim scope
    yet still reads the file flat: the read is never gated on the store holding
    a scope, and the file's lots render as ``foreign`` rows no scope claims.
    """
    if scopes:
        return tuple(_sim_broker_read(ledger, scope) for scope in scopes)
    owned = adapter_ownership(ledger, "sim", ())
    account = read_sim_account_flat(SimBookStore(resolve_sim_book_path()))
    return (_broker_read(ledger, _BrokerReadSpec(account, (), owned)),)


def _sim_broker_read(ledger: SqliteLedger, scope: str) -> BrokerRead:
    """One sim scope's JSON account book plus that scope's ownership."""
    owned = adapter_ownership(ledger, "sim", (scope,))
    account = read_sim_account(SimBookStore(resolve_sim_book_path()), scope)
    return _broker_read(ledger, _BrokerReadSpec(account, (scope,), owned))


async def _open_ibkr_session() -> tuple[IbkrGateway, str]:
    """Attach to the session ``ibkr gw`` owns and resolve its account.

    Returns the OPEN gateway handle and the resolved account; the caller owns
    ``aclose``. This NEVER logs in and never starts a gateway: a down or logged-out
    session is a typed ``SessionNotReady`` (exit 1), never a traceback.
    """
    gateway = IbkrGateway(IbkrClient())
    try:
        account = await gateway.client.resolve_account()
        return gateway, account
    except IbkrError as exc:
        await gateway.aclose()
        raise SessionNotReady(FeedError(kind=exc.kind, message=str(exc))) from exc
    except BaseException:
        await gateway.aclose()
        raise


async def _ibkr_account(client: IbkrClient, query: AccountQuery) -> AccountBook:
    """Read one IBKR account book; a gateway failure becomes ``SessionNotReady``."""
    read = await read_ibkr_account(client, query)
    if isinstance(read, Err):
        raise SessionNotReady(read.error)
    return read.value


async def _read_ibkr_pf(expected: tuple[ExpectedLot, ...]) -> AccountBook:
    """Resolve the account on the EXISTING session, then read the IBKR book once.

    The client is ALWAYS closed in the ``finally``; nothing is placed and no lease
    is taken. A gateway that is down or logged out surfaces as ``SessionNotReady``
    (exit 1), never a traceback — ``pf`` reports, it does not start a session. An
    UNSTABLE position snapshot is NOT a failure here: the read renders it, because
    a report that raises tells the operator less than one that says what it could
    not verify.
    """
    gateway, account = await _open_ibkr_session()
    try:
        return await _ibkr_account(
            gateway.client,
            AccountQuery(
                account=account,
                symbols=SeriesSymbols(),
                expected=expected,
            ),
        )
    except IbkrError as exc:
        raise SessionNotReady(feed_error(exc.kind, str(exc))) from exc
    finally:
        await gateway.aclose()


async def _read_etoro_pf() -> AccountBook:
    """Read the eToro demo portfolio once (nothing to open or close).

    A missing key, auth refusal or transport failure becomes ``SessionNotReady``
    (exit 1), never a traceback — ``pf`` reports; it does not repair credentials.
    This is a REPORT read: an unmapped instrumentID resolves in memory only and
    no mapping row is persisted (only a live cycle or ``live adopt --yes`` writes).
    """
    try:
        read = await read_etoro_account(
            EtoroReadRequest(
                client=EtoroClient.from_env(),
                data_db_path=resolve_db_path(),
                dry_run=True,
                marks=True,
            )
        )
    except EtoroError as exc:
        raise SessionNotReady(feed_error(exc.kind, exc.message)) from exc
    if isinstance(read, Err):
        raise SessionNotReady(read.error)
    return read.value


#: The alternate-screen + cursor escapes a TTY refresh uses (never a pipe's).
_ALT_SCREEN_ON = "\x1b[?1049h"
_ALT_SCREEN_OFF = "\x1b[?1049l"
_CURSOR_HIDE = "\x1b[?25l"
_CURSOR_SHOW = "\x1b[?25h"
_CLEAR_HOME = "\x1b[H\x1b[2J"
#: The rule a NON-TTY watch appends between frames, so a log stays readable.
_TICK_SEPARATOR = "-" * 72


def _styler(fmt: str, tty: bool) -> Styler:
    """ANSI styling only for a human's terminal AND the human text format.

    Both halves are required: a pipe or cron log must receive text with no escape
    byte in it (a pager or ``grep`` would otherwise see codes), and ``--format
    json`` is parsed by a machine that a colour code would only corrupt.
    """
    return COLOR if fmt == "text" and tty else PLAIN


def _watch_pf(query: _PfQuery, interval: float) -> None:
    """Re-read the store + broker and re-render every *interval* until Ctrl-C.

    The one-shot plumbing runs ONCE — the ledger is reused (so no tick can DDL),
    and an ``ibkr`` gateway handle is taken before the loop and only its book is
    re-read per tick. That handle REUSES the session ``ibkr gw`` already owns; it
    never logs in. A per-tick read failure is rendered as a typed error line and
    the loop keeps going. Teardown restores the screen on every exit path.
    """
    tty = sys.stdout.isatty()
    session = _open_watch_session(
        _WatchSpec(query=query, style=_styler("text", tty), interval=interval)
    )
    try:
        watch_pf_loop(
            session.frame,
            interval,
            _WatchDisplay(tty=tty, out=sys.stdout, sleeper=time.sleep),
        )
    finally:
        session.close()


@dataclass(frozen=True)
class _WatchSession:
    """A watch's per-tick frame plus its teardown (closes any open gateway)."""

    frame: Callable[[], str]
    close: Callable[[], None]


def _open_watch_session(spec: _WatchSpec) -> _WatchSession:
    """Resolve the watch's frame + teardown ONCE, before the loop starts.

    An ``ibkr`` read (with or without a config) holds ONE gateway on ONE
    persistent event loop — only its book is re-read per tick, so the connection
    pool is never rebound to a fresh loop. That gateway is a REUSED session
    (``ibkr gw`` owns login), never one this process starts. A ``sim`` or
    ``etoro`` read needs no session held: both are re-read per tick (eToro builds
    a fresh client per tick). No lease is taken and no DDL runs: the frame calls
    the same read helpers the one-shot path uses.

    *adapter* is ALREADY resolved by the caller, so the watch and the one-shot
    report always address the same backend and mint the same scope.
    """
    query = spec.query
    config_path = query.config_path
    adapter = query.adapter
    assert adapter is not None  # The watch always resolves an adapter.
    if config_path is None:
        if capabilities_of(adapter).requires_gateway:
            return _ibkr_watch_session(
                spec,
                _scopes_fn(query.ledger, adapter, query.all_scopes),
                0.0,
            )
        return _WatchSession(_store_frame(spec, None), _noop)
    cfg = load_strat_config(config_path)
    if not capabilities_of(adapter).requires_gateway:
        return _WatchSession(_store_frame(spec, cfg), _noop)
    return _ibkr_watch_session(
        spec,
        lambda: (_config_scope(config_path, adapter),),
        cfg.initial_capital,
    )


def _scopes_fn(
    ledger: SqliteLedger, adapter: AdapterName | None, all_scopes: bool
) -> Callable[[], tuple[str, ...]]:
    """Per-tick scope list for the no-config watch: exposure only by default.

    Re-evaluated every tick, so a scope that opens or retires mid-watch joins or
    leaves the report without restarting it. Filtered to *adapter*'s own scopes
    by :func:`_store_scopes`, so a tick never shows another adapter's book.
    """

    def scopes() -> tuple[str, ...]:
        return _store_scopes(ledger, adapter, all_scopes)

    return scopes


def _ibkr_watch_session(
    spec: _WatchSpec,
    scopes_fn: Callable[[], tuple[str, ...]],
    initial_capital: float,
) -> _WatchSession:
    """Hold ONE ibkr session open on a persistent loop, then read only the book.

    The loop is held for the whole watch: an ``httpx.AsyncClient`` binds to the
    loop that first runs it, so a fresh ``asyncio.run`` per tick would rebind the
    pool. ``close`` releases the client and the loop on every exit path.
    *scopes_fn* is re-evaluated per tick, so a scope written mid-watch joins the
    read — the same coverage the one-shot path gives at its own instant. *wait* is
    the stable read's pause seam, forwarded to every tick, so a test drives an
    unstable read without the real interval sleeping inside the loop.
    """
    query = spec.query
    ledger = query.ledger
    loop = asyncio.new_event_loop()
    try:
        gateway, account = loop.run_until_complete(_open_ibkr_session())
    except BaseException:
        loop.close()
        raise

    def frame() -> str:
        scopes = scopes_fn()
        stores = tuple(
            read_store(ledger, scope, initial_capital=initial_capital)
            for scope in scopes
        )
        ibkr_scopes = _adapter_scopes(stores, "ibkr")
        owned = adapter_ownership(ledger, "ibkr", ibkr_scopes)
        account_book = loop.run_until_complete(
            _ibkr_account(
                gateway.client,
                AccountQuery(
                    account=account,
                    symbols=SeriesSymbols(),
                    expected=owned.expected,
                    wait=spec.wait,
                ),
            )
        )
        return render_pf(
            PfReport(
                as_of=pd.Timestamp.now(tz="UTC"),
                stores=stores,
                reads=(
                    _broker_read(
                        ledger, _BrokerReadSpec(account_book, ibkr_scopes, owned)
                    ),
                ),
                show_closed=query.show_closed,
            ),
            "text",
            spec.style,
        )

    def close() -> None:
        loop.run_until_complete(gateway.aclose())
        loop.close()

    return _WatchSession(frame, close)


def _store_frame(spec: _WatchSpec, cfg: LiveConfig | None) -> Callable[[], str]:
    """A store (+ sim/etoro broker) frame builder for the scopes a watch covers.

    *adapter* is the broker to read per tick; *resolved_adapter* is the scope-
    selecting adapter (the config's own when *cfg* is None and no flag was
    given), so the two never disagree.
    """

    def frame() -> str:
        stores, reads = _store_and_broker(spec, cfg)
        return render_pf(
            PfReport(
                as_of=pd.Timestamp.now(tz="UTC"),
                stores=stores,
                reads=reads,
                show_closed=spec.query.show_closed,
            ),
            "text",
            spec.style,
        )

    return frame


def _store_and_broker(
    spec: _WatchSpec, cfg: LiveConfig | None
) -> tuple[tuple[StoreSide, ...], tuple[BrokerRead, ...]]:
    """Re-read the store side, then the broker book via the shared dispatcher.

    A ``sim`` read is one per sim scope from its own JSON book, so a watch never
    touches a fixture; an ``etoro`` read is a fresh DEMO portfolio GET per tick
    (no session to hold), and a failed read surfaces as the frame's error line.
    An ``ibkr`` watch holds its own session in ``_ibkr_watch_session`` and never
    reaches this helper. Mirrors ``_all_scopes_report``/``_config_report`` for
    the store half, INCLUDING the ungated broker read: a tick with no scope still
    renders the broker's lots.
    """
    query = spec.query
    adapter = query.adapter
    assert adapter is not None  # The watch always resolves an adapter.
    if cfg is None:
        stores = tuple(
            read_store(query.ledger, scope)
            for scope in _store_scopes(query.ledger, adapter, query.all_scopes)
        )
    else:
        assert query.config_path is not None  # a cfg frame always carries its path
        scope = _config_scope(query.config_path, adapter)
        stores = (
            read_store(
                query.ledger,
                scope,
                initial_capital=cfg.initial_capital,
            ),
        )
    return stores, _read_broker(query.ledger, adapter, stores)


def watch_pf_loop(
    frame: Callable[[], str],
    interval: float,
    display: _WatchDisplay,
) -> None:
    """Paint *frame* every *interval* seconds until Ctrl-C, then exit 0.

    On a TTY the frame is drawn on the alternate screen with the cursor hidden,
    so a refresh never flickers into scrollback; OFF a TTY each frame is appended
    after a separator rule and NOT ONE escape byte is written. A failing frame is
    rendered as an ``error:`` line — a watch outlives a transient read failure.
    The screen and cursor are restored in ``finally``, so Ctrl-C (and any exit
    path) leaves the terminal as it was found. *sleeper* is the cadence seam.
    """
    tty, out = display.tty, display.out
    first = True
    try:
        if tty:
            out.write(_ALT_SCREEN_ON + _CURSOR_HIDE)
            out.flush()
        while True:
            _paint(_safe_frame(frame), first, display)
            first = False
            display.sleeper(interval)
    except KeyboardInterrupt:
        return
    finally:
        if tty:
            out.write(_CURSOR_SHOW + _ALT_SCREEN_OFF)
        out.flush()


def _paint(text: str, first: bool, display: _WatchDisplay) -> None:
    """Draw one frame: a cleared alternate screen, or an appended rule + frame."""
    if display.tty:
        display.out.write(_CLEAR_HOME + text + "\n")
    else:
        prefix = "" if first else _TICK_SEPARATOR + "\n"
        display.out.write(prefix + text + "\n")
    display.out.flush()


def _safe_frame(frame: Callable[[], str]) -> str:
    """One tick's frame; a per-tick read failure is a typed error line, not a stop."""
    try:
        return frame()
    except Exception as exc:  # noqa: BLE001  # per-tick read failure becomes a typed error line
        return f"error: {exc}"


def _noop() -> None:
    """A teardown that owns nothing (a store-only or sim watch has no session)."""
    return


live_group.add_command(live_pf)


@click.command("rm")
@click.argument("scopes", nargs=-1, required=True)
@click.option(
    "--yes",
    "confirmed",
    is_flag=True,
    help="Actually delete. Without it this only reports what WOULD go.",
)
@click.option(
    "--force-flat",
    is_flag=True,
    help="Delete a scope whose book still holds an OPEN lot. Read the warning "
    "before using it: this FORGETS a live position, it does not close one.",
)
def live_rm(scopes: tuple[str, ...], confirmed: bool, force_flat: bool) -> None:
    """Delete the durable book (and bot registry row) for each SCOPE.

    Retiring a config revision leaves its scope behind forever: the fills keep
    piling up in ``live pf`` and the scope is never reconciled again. This is
    the ``docker rm`` for that — it removes OUR record only.

    THREE guards, all failing closed. A scope is refused when (1) the bot
    registry says it is LIVE, or (2) it is not provably FLAT (its own fill fold
    still holds an open lot), unless ``--force-flat``. Guard 2 is the dangerous
    one: deleting the fill fold does not close the position at the broker, it
    FORGETS it, and the next cycle reads a held lot as flat and re-enters it.
    Verify broker-side before passing ``--force-flat``.

    Nothing is placed, cancelled or amended at the broker — run a cycle with
    ``ibkr live run`` to flatten first. The account book (the broker's own, or
    the sim JSON) is never touched.

    Without ``--yes`` this is a dry run: it prints what would go and exits 0.
    """
    ledger = SqliteLedger()
    registry = BotRegistry(resolve_live_db_path())
    known = set(ledger.scopes_of_store())
    failures = 0
    for scope in scopes:
        if scope not in known:
            # Not an error worth aborting the rest: a typo'd scope deleting
            # nothing is exactly what the operator wanted.
            click.echo(
                click.style(f"{scope}: unknown scope, nothing to delete", fg="yellow")
            )
            continue
        refused = _rm_refusal(_RmRequest(ledger, registry, scope, force_flat))
        if refused is not None:
            click.echo(click.style(f"{scope}: REFUSED {refused}", fg="red"), err=True)
            failures += 1
            continue
        fills = ledger.executions_count_of(scope)
        if not confirmed:
            click.echo(f"{scope}: would delete (dry run) {fills} fills + bot row")
            continue
        strategies, executions = ledger.delete_scope(scope)
        registry.forget(scope)
        click.echo(f"{scope}: deleted {executions} fills, {strategies} audit rows")
    if failures:
        raise click.exceptions.Exit(1)


def _rm_refusal(request: _RmRequest) -> str | None:
    """Why *scope* must not be deleted, or ``None`` when it is safe.

    Two independent guards, both reporting the reason so the operator can act on
    it: stop the bot, or flatten the book. Order matters only for the message —
    a live bot is reported before the flat check, since it is the fixable one.
    """
    record = request.registry.probe(request.scope)
    if record is not None and record.state == "live":
        return f"(bot is LIVE, pid {record.pid}) — `ibkr bot stop` it first"
    if not request.force_flat and scope_holds_positions(
        read_store(request.ledger, request.scope)
    ):
        return (
            "(book holds OPEN lots) — flatten it first (`ibkr live flatten "
            "<config> --scope <scope>`), or pass --force-flat to forget the "
            "position (the broker lot stays)"
        )
    return None


live_group.add_command(live_rm)


def _live_options(overrides: LiveOptionOverrides) -> LiveOptions:
    """One command's resolved options: CLI flag > ``[live]`` file > code default.

    The ONE seam every live command resolves through, so no command can invent a
    second default or silently ignore a file setting. ``flatten``/``close`` once
    built a bare ``LiveOptions`` here: ``[live] max_age`` never reached them, the
    gate fell back to the bar-derived 1-day default, and a stale tape then blocked
    a close forever — the one direction an operator must always be able to take.
    """
    return merge_live_options(overrides, read_live_config(), LiveOptions())


def _manual_close_source(
    spec: _ManualCloseSpec,
    ledger: SqliteLedger,
    ownership: BookOwnership,
) -> SignalSource:
    """Synthetic closes for *scope*'s owned lots (scoped per ``BookOwnership``)."""

    def source(
        config_path: str,
        max_age_days: int | None = None,
        *,
        book: PortfolioState | None = None,
    ) -> tuple[LiveSignal, ...]:
        if book is None:
            return ()
        owned = (
            ledger.ownership_of(spec.scope).lot_ids
            if closes_scoped_by_owned(ownership)
            else None
        )
        return manual_close_signals(book, owned, symbol=spec.symbol)

    return source


def _manual_close(spec: _ManualCloseSpec) -> None:
    """Run one cycle whose signals are synthetic closes for *scope*'s lots.

    The identical pipeline tail as a strategy cycle (lease, divergence,
    protection attest, cohort, persist) — only the signal source differs, so
    a manual close can never diverge from a strategy-signalled one. The
    config must resolve (filename scope) to exactly *scope*; anything else is
    refused before a cycle starts. ``accept_intent_change`` is set: closing
    is the safe direction even after an intent edit. One exception stays
    unconditional: a symbol REMOVED from the config while its lots are open
    still refuses (exit 3) even here — reconcile can never close a symbol
    the config no longer sizes, so flatten cannot rescue it; re-add the
    symbol, flatten, then remove it.
    """
    parts = parse_scope(spec.scope)
    if parts is None:
        raise click.ClickException(f"unparseable scope: {spec.scope!r}")
    ledger = SqliteLedger()
    resolved_scope = filename_scope(spec.config_path, parts.adapter)
    if resolved_scope != spec.scope:
        raise click.ClickException(
            f"config resolves to {resolved_scope!r}, not {spec.scope!r}; "
            "pass the config that owns this scope"
        )

    source = _manual_close_source(spec, ledger, ownership_table(parts.adapter))
    try:
        # The scope's adapter WINS over ``[live] adapter``: the scope names the
        # backend this book lives in, so it is passed in the flag position. Every
        # other knob resolves exactly as a strategy cycle's does.
        code = run_once(
            RunOnceRequest(
                config_path=spec.config_path,
                options=_live_options(
                    LiveOptionOverrides(
                        adapter=parts.adapter,
                        max_age=spec.max_age,
                        dry_run=spec.dry_run,
                    )
                ),
                registry=BotRegistry(resolve_live_db_path()),
                accept_intent_change=True,
                signal_source=source,
            )
        )
    except (
        ValueError,
        StaleDataError,
        PortfolioFetchError,
        CycleInProgressError,
        LedgerReadError,
        BotLiveRefusal,
        CycleSyncError,
    ) as exc:
        raise click.ClickException(str(exc)) from exc
    if code:
        raise click.exceptions.Exit(code)


@click.command("close", cls=TypedCommand)
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--scope", required=True, help="The scope whose lots to close.")
@click.option("--symbol", required=True, help="Symbol whose owned lots to close.")
@click.option(
    "--dry-run",
    "dry_run",
    flag_value=True,
    default=None,
    help="Reconcile + report; place nothing. Unset: `[live] dry_run`, then false.",
)
@click.option(
    "--max-age",
    "-a",
    type=int,
    default=None,
    help=(
        "Staleness gate in days. Unset: `[live] max_age`, then bar-derived — the "
        "same resolution `live run` uses. An old tape must not block a CLOSE."
    ),
)
def live_close(args: LiveCloseCli) -> None:
    """Close every lot *scope* owns in *symbol*, through the normal cycle."""
    _manual_close(
        _ManualCloseSpec(
            config_path=args.config_path,
            scope=args.scope,
            symbol=args.symbol,
            dry_run=args.dry_run,
            max_age=args.max_age,
        )
    )


@click.command("flatten", cls=TypedCommand)
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--scope", required=True, help="The scope to flatten.")
@click.option(
    "--dry-run",
    "dry_run",
    flag_value=True,
    default=None,
    help="Reconcile + report; place nothing. Unset: `[live] dry_run`, then false.",
)
@click.option(
    "--max-age",
    "-a",
    type=int,
    default=None,
    help=(
        "Staleness gate in days. Unset: `[live] max_age`, then bar-derived — the "
        "same resolution `live run` uses. An old tape must not block a CLOSE."
    ),
)
def live_flatten(args: LiveFlattenCli) -> None:
    """Close every lot *scope* owns, all symbols, through the normal cycle."""
    _manual_close(
        _ManualCloseSpec(
            config_path=args.config_path,
            scope=args.scope,
            symbol=None,
            dry_run=args.dry_run,
            max_age=args.max_age,
        )
    )


live_group.add_command(live_close)
live_group.add_command(live_flatten)


@click.command("cancel", cls=TypedCommand)
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--scope", required=True, help="Owning scope; the ref must be its own.")
@click.option(
    "--order-ref",
    required=True,
    help="Client order ref to cancel (scope_tag-key_token-bar_token; needs an adapter with cancel-by-ref, i.e. `ibkr`).",
)
@click.option("--dry-run", is_flag=True, help="Print the resolved broker order id.")
def live_cancel(args: LiveCancelCli) -> None:
    """Cancel one working order by ref, under the scope's cycle lease.

    Foreign refs are refused by exact scope-tag segment — never by symbol/side.
    The ref resolves to a broker order id through the broker's
    working-orders read (the OPEN-state authority); nothing is recorded
    locally, so the next cycle's report reflects the broker truth. Dry-run
    prints the resolved id and cancels nothing. Sim scopes refuse: sim orders
    do not rest between cycles. Any adapter without the ``cancel_by_ref``
    capability refuses too: eToro echoes no client order ref, so a ref cannot
    resolve to a broker orderId.
    """
    scope = args.scope
    parts = parse_scope(scope)
    if parts is None:
        raise click.ClickException(f"unparseable scope: {scope!r}")
    if not ref_is_tag(args.order_ref, scope_tag(scope)):
        raise click.ClickException(f"order ref {args.order_ref!r} is not {scope!r}'s")
    if not capabilities_of(parts.adapter).cancel_by_ref:
        if parts.adapter == "sim":
            raise click.ClickException("cancel is broker-only; sim orders do not rest")
        raise click.ClickException(
            "live cancel does not support etoro scopes: eToro echoes no client "
            "order ref, so --order-ref cannot resolve to a broker orderId (Q10). "
            "Cancel market-open orders from the eToro UI; the adapter's "
            "by-orderId cancel stays internal."
        )
    cfg = load_strat_config(args.config_path)
    ledger = SqliteLedger()
    backend_request = AdapterBuildRequest(
        cfg=cfg,
        scope=scope,
        ledger=ledger,
        dry_run=True,
        log=console_log,
    )
    adapter, gateway = _build_backend(parts.adapter, backend_request)
    try:
        assert isinstance(adapter, IbkrAdapter)  # build guarantees ibkr here
        broker = adapter.broker
        if args.dry_run:
            found = asyncio.run(broker.find_working(args.order_ref))
            if isinstance(found, Err):
                raise click.ClickException(str(found.error.message))
            click.echo(
                f"{args.order_ref}: broker order id "
                f"{found.value.order_id if found.value else '(not working)'}"
            )
            return
        with ledger.cycle_lease(scope):
            found = asyncio.run(broker.find_working(args.order_ref))
            if isinstance(found, Err) or found.value is None:
                msg = (
                    "not working" if not isinstance(found, Err) else found.error.message
                )
                raise click.ClickException(f"{args.order_ref}: {msg}")
            cancelled = asyncio.run(adapter.cancel_order(found.value.order_id))
            if isinstance(cancelled, Err):
                raise click.ClickException(str(cancelled.error.message))
        click.echo(f"{args.order_ref}: cancelled (broker order {found.value.order_id})")
    finally:
        if gateway is not None:
            asyncio.run(gateway.aclose())


live_group.add_command(live_cancel)


@click.command("migrate-scope")
@click.option("--from", "source", required=True, help="Orphaned source scope.")
@click.option("--to", "target", required=True, help="Canonical destination scope.")
@click.option(
    "--yes", "confirmed", is_flag=True, help="Execute; default prints the plan."
)
def live_migrate_scope(source: str, target: str, confirmed: bool) -> None:
    """Move a legacy hash scope's fold onto its filename scope (one-off).

    The ONLY migration path for pre-filename-scope books — never automatic.
    Copies fills + the strategy row (cash seed travels), renames the bot pid
    row and the sim book entry, then deletes the source rows in the same
    transaction after count verification. Refuses when the destination
    already holds fills or a bot is live on either scope. The plan mode
    (no ``--yes``) takes NO lease and writes nothing; execution holds BOTH
    scopes' cycle leases (fixed sorted order) around probe + move + renames.
    A rename failure after the ledger move surfaces loudly (nonzero exit)
    and states plainly that the ledger move already committed. Rollback:
    invoke in reverse while flat — rows move, never drop.
    """
    if source == target:
        raise click.ClickException("--from and --to must differ")
    src_parts, dst_parts = parse_scope(source), parse_scope(target)
    if src_parts is None or dst_parts is None:
        raise click.ClickException(
            "both scopes must parse (<adapter>_<stem> or legacy <adapter>_<name>_<hash>)"
        )
    ledger = SqliteLedger()
    registry = BotRegistry(resolve_live_db_path())
    for scope in (source, target):
        _refuse_live_bot_row(registry, scope)
    fills = ledger.executions_count_of(source)
    click.echo(f"plan: move {source} -> {target}: {fills} fills + strategy row")
    click.echo("rename bot pid row + sim book entry")
    if not confirmed:  # plan mode: no lease, no writes (probe above is read-only)
        click.echo("(dry run — pass --yes to execute)")
        return
    moved = _execute_migrate_scope(_ScopeMove(ledger, registry, source, target))
    click.echo(f"moved {moved} fills {source} -> {target}")


def _refuse_live_bot_row(registry: BotRegistry, scope: str) -> None:
    """Refuse when *scope*'s bot row reads live (migrate-scope guard)."""
    record = registry.probe(scope)
    if record is not None and record.state == "live":
        raise click.ClickException(
            f"{scope}: bot is LIVE (pid {record.pid}); stop it first"
        )


def _execute_migrate_scope(move: _ScopeMove) -> int:
    """Execute a confirmed migrate-scope; return fills moved.

    Holds BOTH scopes' cycle leases (acquired in fixed sorted order, so two
    opposite migrations cannot deadlock) around the live-bot probe, the
    ledger move and both file renames — a cycle on either scope cannot race
    the move. Rename failures raise ``ClickException`` (nonzero exit) naming
    the failed rename and stating the ledger move already committed; no
    rename error is ever swallowed. A missing pid row / sim entry is not a
    failure (nothing to rename), but a present-but-unreadable one is.
    """
    source, target = move.source, move.target
    try:
        with ExitStack() as stack:
            for scope in sorted({source, target}):
                stack.enter_context(move.ledger.cycle_lease(scope))
            for scope in (source, target):
                _refuse_live_bot_row(move.registry, scope)
            try:
                moved, _ = move.ledger.move_scope(source, target)
            except ValueError as exc:
                raise click.ClickException(str(exc)) from exc
            try:
                _rename_bot_row(source, target)
                _rename_sim_entry(source, target)
            except Exception as exc:
                raise click.ClickException(
                    f"{exc}; ledger move {source} -> {target} already "
                    f"committed ({moved} fills) — fix the rename manually"
                ) from exc
    except CycleInProgressError as exc:
        raise click.ClickException(str(exc)) from exc
    return moved


def _rename_bot_row(source: str, target: str) -> None:
    """Rewrite the source pid row under the target scope.

    No pid row is not an error (nothing to rename). A row that exists but
    cannot be read, parsed, written or unlinked raises ``RuntimeError``
    naming the failed rename — never swallowed.
    """
    db = resolve_live_db_path()
    src = Path(bot_pid_path(db, source))
    if not src.exists():
        return
    try:
        row = json.loads(src.read_text())
        row["scope"] = target
        Path(bot_pid_path(db, target)).write_text(json.dumps(row))
        src.unlink(missing_ok=True)
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeError(
            f"rename bot pid row {source} -> {target} failed: {exc}"
        ) from exc


def _rename_sim_entry(source: str, target: str) -> None:
    """Move the source scope's entry in the shared sim book JSON.

    No file / no entry is not an error (nothing to rename). A present but
    unreadable or unwritable book raises ``RuntimeError`` naming the failed
    rename — never swallowed.
    """
    store = SimBookStore(resolve_sim_book_path())
    path = store.path
    if not path.exists():
        return
    try:
        raw = json.loads(path.read_text())
        scopes = raw.get("scopes")
        if not isinstance(scopes, dict) or source not in scopes:
            return
        store.write(target, store.read(source))
        scopes = json.loads(path.read_text()).get("scopes", {})
        scopes.pop(source, None)
        path.write_text(json.dumps({"scopes": scopes}))
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise RuntimeError(
            f"rename sim book entry {source} -> {target} failed: {exc}"
        ) from exc


live_group.add_command(live_migrate_scope)


@click.command("adopt")
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--adapter",
    "-a",
    type=click.Choice(_ADAPTERS),
    default=None,
    help="Adapter whose positions are adopted. Unset: `[live] adapter`. Only "
    "an adapter with the `adoptable` capability has a position book this CLI "
    "can adopt from (currently `ibkr` and `etoro`; `sim` refuses).",
)
@click.option(
    "--yes",
    "confirmed",
    is_flag=True,
    help="Actually write the adopted fills. Without it this only prints the plan.",
)
def live_adopt(config_path: str, adapter: str | None, confirmed: bool) -> None:
    """Adopt the broker's CURRENT positions into CONFIG_PATH's scope (book repair).

    A position placed before the fill fold had a record — or before a scope/book
    reset — is invisible to the strategy: `live pf` reports the broker lot as
    foreign and `reconcile` refuses to close a lot we do not own, so the
    strategy can never exit it. This books the missing half as ONE opening
    fill per unbooked position (`adopt-<lot key>`, at the position's average
    cost) — the adapter's own durable lot id (`str(conid)` on IBKR, the
    `etoro:<pid>` lot id on eToro), written as the row's `position_id` so `live
    pf` stops reporting the lot as foreign and reconcile can close it.

    BOOK REPAIR ONLY. It places, amends and cancels nothing at the broker, and it
    changes no order path and no sizing: it HOLDS the scope's cycle lease, so no
    cycle can mutate the book under it, and the only writes are the adopted fill
    rows plus the scope's `live_strategy` row, seeded with the config's
    `initial_capital` when the scope has none (the same seam a cycle uses, so a
    re-minted scope starts from the config's capital, not from 0.00; an existing
    row keeps its original seed). Unlike a read-only cycle run (`pipeline._lease` takes NO lease when dry),
    this lease is taken with AND without `--yes`, so even a plan-only run blocks a
    cycle for the duration of its broker read — fail-safe, because the cycle
    refuses and places nothing.

    Two things it cannot know, printed with the plan: the ORIGINAL fill instant
    (the broker's trades feed is a short window), so the row is stamped at the
    adoption instant, and the commission, which is not reconstructed (zero). A
    PARTIAL residual — the broker holds more than we booked — reuses the WHOLE
    position's average cost, so its price and cash delta are an estimate.

    Refused (exit 1) rather than guessed: an adapter without the `adoptable`
    capability (there is no broker position book to adopt from), a scope another
    live cycle holds —
    whether the bot registry reports LIVE or the cycle lease is already taken (a
    running cycle must never have its book mutated under it), a locked database,
    and an existing adoption row of a different side, size or price. `--yes` is
    what writes; without it nothing is written and the plan is printed. Exit
    codes: 0 clean (including "nothing to adopt"), 1 refused, 2 usage.
    """
    try:
        _adopt(config_path, adapter, confirmed)
    except CycleInProgressError as exc:
        raise click.ClickException(
            f"{exc} — a live cycle is in flight on this scope; retry when it finishes"
        ) from exc
    except peewee.OperationalError as exc:
        # A locked database is the same refusal as a held lease: another writer
        # owns the book right now, so nothing can be planned or written safely.
        raise click.ClickException(
            f"the book is locked by another process ({exc}) — a live cycle is in "
            "flight; retry when it finishes"
        ) from exc
    except (
        ValueError,
        SessionNotReady,
        LedgerReadError,
        AdoptConflictError,
    ) as exc:
        raise click.ClickException(str(exc)) from exc


def _adopt(config_path: str, adapter: str | None, confirmed: bool) -> None:
    """Hold the scope's cycle lease, then plan its adoption and maybe write it."""
    resolved = merge_live_options(
        LiveOptionOverrides(adapter=adapter), read_live_config(), LiveOptions()
    ).adapter
    if not capabilities_of(resolved).adoptable:
        raise click.ClickException(
            f"adapter {resolved!r} has no broker position book to adopt from; an "
            "adoption repairs the fold from the broker's positions, so pass an "
            "adapter with the `adoptable` capability"
        )
    cfg = load_strat_config(config_path)
    scope = _config_scope(config_path, resolved)
    ledger = SqliteLedger()
    # The lease spans the probe AND the write. `_refuse_live_bot` alone is a
    # PROBE, not a lock: a MANUAL live run (non-dry) holds this lease while its
    # registry row still reads 'stale', so a cycle could mutate the book between
    # the check and the write. Holding the lease makes that cycle refuse instead.
    with ledger.cycle_lease(scope):
        _adopt_locked(
            _AdoptContext(
                ledger=ledger,
                cfg=cfg,
                scope=scope,
                adapter=resolved,
                confirmed=confirmed,
            )
        )


def _adopt_locked(ctx: _AdoptContext) -> None:
    """Print one scope's adoption plan, and write it only when *confirmed*.

    The caller holds ``ledger.cycle_lease(scope)``: every read below and the one
    write are inside it. The plan is built ONLY from a STABLE (IBKR) or
    single-read (eToro, caveat printed) position book — a refusal exits 1
    (typed, no traceback) and writes nothing, because a plan drawn from a
    partial read would book an incomplete book.
    """
    ledger, cfg, scope = ctx.ledger, ctx.cfg, ctx.scope
    _refuse_live_bot(scope)
    symbols = series_symbols(cfg.symbols)
    scopes = ledger.scopes_of_store()
    _warn_unreadable_scopes(scopes)
    owned = adapter_ownership(ledger, ctx.adapter, scopes)
    reader: BookReader = position_book_reader(
        ctx.adapter,
        AdapterBuildRequest(
            cfg=cfg,
            scope=scope,
            ledger=ledger,
            dry_run=not ctx.confirmed,
            log=console_log,
        ),
        expected=owned.expected,
    )
    read = asyncio.run(reader())
    if isinstance(read, Err):
        raise click.ClickException(read.error.message)
    book = read.value
    for warning in book.warnings:
        click.echo(click.style(f"warning: {warning}", fg="yellow"), err=True)
    # ONE translation, before planning: a series key (``ENI.MI``) and the bare
    # symbol the gateway reports (``ENI``) must not become two symbol spaces.
    base, base_note = _cash_base(ledger, scope, cfg)
    plan = plan_adoption(
        AdoptionRequest(
            scope=scope,
            universe=frozenset(symbols.by_key),
            positions=_series_positions(book.positions, symbols.key_of),
            owned_by_key=net_by_lot(owned),
            owned_lots=_lot_owners(owned),
            # The live row's seed when it exists, else the config's
            # `initial_capital`: a re-minted scope has no row, and `cash_of`'s
            # 0.0 default would plan a book whose PERMANENT base is zero.
            cash=ledger.cash_of(scope, default_initial=base),
        )
    )
    header = _PlanHeader(account=book.account, basis=book.basis, base_note=base_note)
    click.echo(_plan_text(plan, header))
    if not plan.rows:
        return
    if not ctx.confirmed:
        click.echo("\ndry run: nothing written — re-run with --yes to adopt.")
        return
    _write_adoption(ctx, plan)


def _write_adoption(ctx: _AdoptContext, plan: AdoptPlan) -> None:
    """Seed the scope, write *plan*'s rows, and echo the adopted summary."""
    # Seed the scope the way a cycle does, BEFORE the fills land, and only here
    # (a dry run writes nothing, not even the strategy row). A re-minted scope —
    # any strategy-intent edit changes the hash — has no row, so without this the
    # adopted fills are added to a 0.00 base that `ensure_strategy` then makes
    # permanent (it seeds on the FIRST write and never resets). An EXISTING row
    # keeps its original seed untouched: that method never re-seeds.
    # Seed with the INTENT hash (the audit identity cycles diff against):
    # a whole-document hash would trip the exposed-intent guard spuriously.
    ctx.ledger.ensure_strategy(
        StrategySeed(
            strategy_id=intent_config_hash(ctx.cfg),
            scope=ctx.scope,
            name=ctx.cfg.config_name,
            initial_capital=ctx.cfg.initial_capital,
        )
    )
    written = ctx.ledger.adopt_executions(ctx.scope, plan.rows)
    store = read_store(ctx.ledger, ctx.scope)
    click.echo(
        f"\nadopted {len(written)} fills into {ctx.scope}: "
        f"cash {store.cash:.2f}, {len(store.lots)} open lots"
    )


def _series_positions(
    positions: tuple[BookPosition, ...], key_of: Callable[[str], str]
) -> tuple[BookPosition, ...]:
    """The broker's positions with symbols translated to configured series keys."""
    return tuple(
        replace(position, symbol=key_of(position.symbol)) for position in positions
    )


def _cash_base(ledger: SqliteLedger, scope: str, cfg: LiveConfig) -> tuple[float, str]:
    """The plan's starting cash base, plus the label saying which source it is.

    The scope's STORED seed wins when the row exists (the book is the authority
    once written); the config's ``initial_capital`` is the fallback for a scope
    that has no ``live_strategy`` row yet — after a strategy-intent edit re-mints
    the scope, ``cash_of``'s 0.0 default would otherwise plan from zero and seed
    a permanently zero-based book.
    """
    live = ledger.initial_capital_of(scope)
    if live:
        return live, "seed: live row"
    return cfg.initial_capital, "seed: no strategy row yet"


def _refuse_live_bot(scope: str) -> None:
    """Refuse a scope the bot registry reports LIVE (a cycle owns that book now)."""
    record = BotRegistry(resolve_live_db_path()).probe(scope)
    if record is not None and record.state == "live":
        raise click.ClickException(
            f"scope {scope} belongs to a LIVE bot (pid {record.pid}) — "
            "`ibkr bot stop` it before adopting into its book"
        )


def _lot_owners(ownership: AdapterOwnership) -> dict[str, tuple[LotOwner, ...]]:
    """The adapter scan's per-lot owners in the planner's ``LotOwner`` shape."""
    return {
        key: tuple(LotOwner(scope=scope, qty=signed) for scope, signed in owners)
        for key, owners in ownership.by_lot.items()
    }


def _warn_unreadable_scopes(scopes: tuple[str, ...]) -> None:
    """Warn about every scope ``parse_scope`` cannot read: silent reads as unowned."""
    for scope in scopes:
        if parse_scope(scope) is None:
            _warn_unreadable_scope(scope)


def _warn_unreadable_scope(scope: str) -> None:
    """Say a scope is dropped from the ownership scan: silent would read as unowned."""
    click.echo(
        click.style(
            f"warning: scope {scope!r} is not <adapter>_<name>_<instance> — "
            "its lots are NOT counted as owned",
            fg="yellow",
        ),
        err=True,
    )


#: The adoption plan's columns: what each row would write into the fold.
_PLAN_COLUMNS: tuple[Col, ...] = (
    Col("symbol", role="strong", max_width=LABEL_MAX_WIDTH),
    Col("lot", align=">"),
    Col("side"),
    Col("qty", align=">"),
    Col("price", align=">"),
    Col("cash_delta", align=">"),
    Col("execution_id"),
)


def _plan_text(plan: AdoptPlan, header: _PlanHeader) -> str:
    """The plan as text: the read basis, the fills, the skips and the caveats."""
    lines = [f"scope: {plan.scope}", f"account: {header.account}", header.basis]
    if plan.rows:
        lines.extend(
            render(Table(_PLAN_COLUMNS, tuple(_plan_cells(row) for row in plan.rows)))
        )
    else:
        lines.append("nothing to adopt: the fold already books every position")
    lines.extend(f"skipped {skip}" for skip in plan.skipped)
    lines.append(
        f"cash: {plan.cash_before:.2f} ({header.base_note}) -> {plan.cash_after:.2f}"
    )
    lines.append(
        "price: the position's average cost — a PARTIAL residual reuses the whole "
        "position's average, so it is an estimate"
    )
    lines.append(
        "ts: each adopted fill is stamped at the adoption instant (the original "
        "fill time is not in the broker's window); commission is NOT reconstructed (0)"
    )
    return "\n".join(lines)


def _plan_cells(row: AdoptRow) -> tuple[str, ...]:
    """One planned row as table cells (qty/price trimmed, cash at 2 decimals)."""
    return (
        row.symbol,
        row.lot_key,
        row.side,
        f"{round2(row.qty):g}",
        f"{round2(row.price):g}",
        f"{row.cash_delta:.2f}",
        row.execution_id,
    )


live_group.add_command(live_adopt)
