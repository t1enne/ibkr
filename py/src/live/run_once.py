"""One live cycle behind a callable — the ``live run`` body (plan §3).

``live_run`` (``src.live.cli``) delegates here and ``src.bot`` imports this
module directly, so both get the SAME cycle and every monkeypatch seam lands on
ONE implementation. Config loading, ledger/adapter construction, the exit-code
mapping and report rendering live here; ``pipeline.run_cycle`` owns the pure
core.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from datetime import date
from pathlib import Path
from typing import Any, Literal, cast

import click
import pandas as pd

from src.bt import load_strategy
from src.bt.cmds._shared import _json_default
from src.bt.state import PortfolioState
from src.bt.table import Col, Table
from src.bt.table import render as render_table
from src.bt.types import StrategyConfig
from src.data.ibkr.client import IbkrClient
from src.data.ibkr.gateway import IbkrGateway
from src.live.adapter import LiveAdapter, resolve_adapter
from src.live.capabilities import capabilities_of
from src.live.console import console_log
from src.live.cycle import (
    UNSAFE_EXIT_CODE,
    BotLiveRefusal,
    CycleOutcome,
    CycleRequest,
    CycleSyncError,
    exit_code_of,
    intent_guard,
    render_refusal,
    run_live_cycle,
)
from src.live.divergence import Divergence, book_from_executions
from src.live.ledger import SqliteLedger
from src.live.options import LiveOptions, effective_max_age
from src.live.pipeline import SignalSource, run_cycle
from src.live.ports import BotStartInProgressError, RegistryPort, SyncPort
from src.live.pure import OrderResult
from src.live.report import CycleReport, skipped_wake_at
from src.live.scope import AdapterName, filename_scope
from src.live.scope import config_hash as intent_config_hash
from src.live.signals import live_signals
from src.live.types import CostProvenance, LiveConfig, cost_provenance
from src.shared.runtime_log import info as _log_info

#: Sizing modes the shared ``SizingParams`` layer accepts.
SizeMode = Literal["equity", "cash", "fixed"]
_SIZE_MODES = frozenset({"equity", "cash", "fixed"})
#: The keys ``StrategyConfig`` itself defines — everything else is a live-only key.
_STRATEGY_FIELDS = frozenset(f.name for f in fields(StrategyConfig))
_UNSAFE_EXIT_CODE = UNSAFE_EXIT_CODE


_stderr_log = console_log


def run_once(
    config_path: str,
    *,
    options: LiveOptions,
    allow_unsafe: bool = False,
    registry: RegistryPort | None = None,
    force_with_bot: bool = False,
    accept_intent_change: bool = False,
    sync: SyncPort | None = None,
    signal_source: SignalSource | None = None,
) -> int:
    """Run ONE live cycle for *config_path*; return its machine exit code.

    ``0`` for a clean cycle, ``_UNSAFE_EXIT_CODE`` for a cycle that may hold
    something the operator cannot see. Transient failures propagate as the typed
    exceptions ``live_run`` translates — the caller retries (bot §5) or fails a
    cron line. ``allow_unsafe`` forces ``0`` for an unsafe cycle; it is the ONE
    knob that is flag-only and never a ``[live]`` setting.

    This is the MANUAL entry over the shared core (:func:`run_live_cycle`):
    it refuses (exit 1 via :class:`BotLiveRefusal`) while the scope's bot is
    live unless ``force_with_bot``, registers/stamps the manual pid row when a
    ``registry`` port is supplied, echoes the rendered report (or the
    scope-continuity refusal) and returns the exit code. The bot builds the
    same ``CycleRequest`` directly with ``manual=False``.

    *options* is the ALREADY MERGED option set
    (:func:`src.live.options.merge_live_options`) — this function never re-reads
    a flag or ``config.toml``, so precedence is stated in exactly one place.

    A non-dry run REGISTERS this scope in the bot registry
    (:func:`_register_manual_run`) and stamps the cycle's code onto that row, so
    ``bot ls``/``inspect`` still see the scope after the one-shot process is gone.
    A live bot's row is never touched, and a cycle that raises stays unstamped
    (``stale``).
    """
    outcome = run_live_cycle(
        CycleRequest(
            config_path=config_path,
            options=options,
            allow_unsafe=allow_unsafe,
            accept_intent_change=accept_intent_change,
            sync=sync,
            registry=registry,
            force_with_bot=force_with_bot,
            refuse_if_bot_live=True,
            manual=True,
            signal_source=signal_source,
        )
    )
    if outcome.report is None:
        click.echo(render_refusal(outcome))
        return outcome.exit_code
    click.echo(render_report(outcome.report, options.format, outcome.scope))
    _log_info(f"cycle exit {outcome.exit_code}")
    return outcome.exit_code


def _run_cycle_core(req: CycleRequest) -> CycleOutcome:
    """The shared cycle body behind :func:`src.live.cycle.run_live_cycle`.

    Order is the safety contract: load → filename scope → intent guard
    (refuse BEFORE any write/placement) → optional sync → manual-run
    registration (bot-live refusal) → strategy row → one pipeline pass at
    the ONE ``effective_max_age``. A dry run writes nothing, takes no lease
    and places nothing — but a guard refusal is STILL reported exactly as a
    non-dry refusal (same refusal fields, same exit 3): a preview that
    hides a refusal would run clean in dry mode and refuse for real.
    """
    cfg = load_strat_config(req.config_path)
    raw = _read_json(req.config_path)
    options = req.options
    resolved = options.adapter
    dry_run = options.dry_run
    # Audit key vs ownership key (plan §1.4): the intent hash identifies the
    # strategy revision that wrote the scope (stored on the existing
    # live_strategy row); the filename scope keys the book, the cOID prefix
    # and the lease. Scope is a pure function of (adapter, config path) —
    # config content never enters it, so edits cannot re-mint it. The hash
    # is ``scope.config_hash(cfg)`` over the intent payload ONLY, so
    # friction edits (fees/capital/name) never trip the guard while exposed.
    # One-time effect: books written before this change store a whole-
    # document hash, which differs from every intent hash — the first
    # post-change cycle on an exposed book trips the guard once until
    # ``--accept-intent-change`` advances the stored hash (flat books and
    # first cycles are unaffected).
    strategy_id = intent_config_hash(cfg)
    ledger = SqliteLedger()
    scope = filename_scope(req.config_path, resolved)
    existing_hash = ledger.audit_hash_of(scope)
    changed = existing_hash is not None and existing_hash != strategy_id
    exposed, removed = _exposure(ledger, scope, changed, cfg)
    refusal = intent_guard(
        existing_hash,
        strategy_id,
        exposed,
        removed,
        req.accept_intent_change,
    )
    if refusal is not None:  # dry previews the refusal too (same exit 3)
        return CycleOutcome(UNSAFE_EXIT_CODE, None, scope, refusal)
    if req.sync is not None and not dry_run:
        try:
            req.sync(cfg, today=date.today())
        except Exception as exc:  # a failed sync never reaches the cycle
            raise CycleSyncError(str(exc)) from exc
    strategy = _strategy_config(req.config_path, raw)
    manual: _ManualRun | None = None
    if not dry_run:  # a dry run writes nothing (not even the strategy row)
        if req.manual and req.registry is not None:
            manual = _register_manual_run(
                scope,
                req.config_path,
                req.registry,
                refuse_if_live=req.refuse_if_bot_live,
                force_with_bot=req.force_with_bot,
            )
        ledger.ensure_strategy(strategy_id, scope, strategy.name, cfg.initial_capital)
    backend, gateway = _build_backend(
        cfg, resolved, scope, ledger, dry_run, allow_oth=options.allow_oth
    )
    # Plan §7.3: label which source produced this run's costs. A resolved IBKR run
    # books the broker's exact per-execution commission but still SIZES on the sim
    # model — the report states both, so the mix is never ambiguous.
    cost = cost_provenance(resolved)
    allow_oth = options.allow_oth and capabilities_of(resolved).honours_allow_oth
    report = _execute(
        cfg,
        backend=backend,
        ledger=ledger,
        strategy=strategy,
        strategy_id=strategy_id,
        scope=scope,
        max_age_days=effective_max_age(cfg, options),
        dry_run=dry_run,
        gateway=gateway,
        cost=cost,
        signal_source=req.signal_source,
        pre_place=_pre_place_guard(req, scope, dry_run),
        allow_oth=allow_oth,
    )
    code = exit_code_of(report, req.allow_unsafe)
    if manual is not None:
        manual.record_exit(code)
    return CycleOutcome(code, report, scope, wake_at=skipped_wake_at(report))


def _exposure(
    ledger: SqliteLedger,
    scope: str,
    changed: bool,
    cfg: LiveConfig,
) -> tuple[bool, tuple[str, ...]]:
    """(exposed, removed_symbols) from the fill fold — only when hash changed.

    Unchanged audits short-circuit with NO ledger read: the common path
    pays nothing for the guard, and test fakes need no fold stub.
    """
    if not changed:
        return False, ()
    book = book_from_executions(ledger.executions_of(scope))
    open_symbols = tuple(
        symbol
        for symbol, lots in sorted(book.positions.items())
        if any(lot.qty != 0 for lot in lots)
    )
    removed = tuple(s for s in open_symbols if s not in cfg.symbols)
    return bool(open_symbols), removed


@dataclass(frozen=True)
class _ManualRun:
    """The registry row one manual cycle wrote, so it stamps only its OWN life.

    ``pid`` + ``started_at`` are the identity proof ``record_exit_code`` demands
    (the same pair a bot's ``_Life`` carries): a newer life that took the row over
    in the meantime is never overwritten by a late stamp.
    """

    registry: RegistryPort
    scope: str
    pid: int
    started_at: pd.Timestamp

    def record_exit(self, code: int) -> bool:
        """Stamp *code* onto this life's row; ``False`` if another life owns it."""
        return self.registry.record_exit_code(
            self.scope, code, pid=self.pid, started_at=self.started_at
        )


def _refuse_if_bot_live(registry: RegistryPort, scope: str) -> None:
    """Raise :class:`BotLiveRefusal` when *scope*'s row currently reads live."""
    record = registry.probe(scope)
    if record is not None and record.state == "live":
        raise BotLiveRefusal(
            f"scope {scope} is live under a bot; stop the bot or pass --force-with-bot"
        )


def _pre_place_guard(
    req: CycleRequest, scope: str, dry_run: bool
) -> Callable[[], None] | None:
    """The in-lease bot-live re-probe, or ``None`` when it must not run.

    The claim-side probe in :func:`_register_manual_run` runs BEFORE the
    cycle lease is taken (the lease is the pipeline's, taken later), so a bot
    can become live in between. This guard runs INSIDE that lease,
    immediately after acquisition and before any read/resync that can mutate
    adapter/store state, and refuses (exit 1, nothing placed or mutated) if
    the bot appeared meanwhile. ``None`` for bot-owned cycles (the bot IS the
    writer), dry runs (no lease, no placement) and ``force_with_bot``.
    """
    if (
        dry_run
        or not req.manual
        or req.registry is None
        or not req.refuse_if_bot_live
        or req.force_with_bot
    ):
        return None
    registry = req.registry

    def _guard() -> None:
        _refuse_if_bot_live(registry, scope)

    return _guard


def _register_manual_run(
    scope: str,
    config_path: str,
    registry: RegistryPort,
    *,
    refuse_if_live: bool = False,
    force_with_bot: bool = False,
) -> _ManualRun | None:
    """Register a manual ``live run``'s scope; ``None`` when it must not.

    A one-shot run is tracked exactly like a bot-owned scope: the registry row is
    what ``bot ls``/``inspect`` read, so the scope is still addressable after the
    process exits instead of vanishing with it.

    Returns ``None`` — registering nothing — when the scope already reads
    ``live``: its row is present and that row's lifetime lock is held, i.e. a
    resident bot owns it. Rewriting that row's pid/``started_at`` would break the
    bot's own ``record_exit_code`` identity check, so its ``bot ls`` exit codes
    would silently stop being stamped. With ``refuse_if_live`` (the manual
    entry, Decision 4) a live row instead RAISES :class:`BotLiveRefusal` before
    anything is written or placed — one writer per scope — unless
    ``force_with_bot``.

    Also returns ``None`` when a ``bot start`` currently holds the spawning claim
    for this scope: a bot is being spawned for it, which is the outcome we want
    anyway, so there is no row to write.

    Probe and write run INSIDE that same spawning claim. A bare probe-then-write
    leaves a gap a concurrent ``bot start`` can spawn in, after which our write
    overwrites the child's fresh row and its exit code can never be stamped; the
    claim closes that gap because a spawn cannot start inside it.

    The caller stamps the cycle's exit code on the normal return path only: a
    cycle that RAISES leaves the row unstamped, which reads as ``stale`` — the
    honest report of a run that never reached a verdict.
    """
    try:
        with registry.claim(scope):
            record = registry.probe(scope)
            if record is not None and record.state == "live":
                if refuse_if_live and not force_with_bot:
                    _refuse_if_bot_live(registry, scope)
                return None
            run = _ManualRun(registry, scope, os.getpid(), pd.Timestamp.now())
            registry.write_pid_record(
                scope, pid=run.pid, started_at=run.started_at, config_path=config_path
            )
            return run
    except BotStartInProgressError:
        return None


def _exit_code(report: CycleReport, allow_unsafe: bool) -> int:
    """Back-compat alias for :func:`src.live.cycle.exit_code_of`."""
    return exit_code_of(report, allow_unsafe)


def _build_backend(
    cfg: LiveConfig,
    resolved: AdapterName,
    scope: str,
    ledger: SqliteLedger,
    dry_run: bool,
    allow_oth: bool = False,
) -> tuple[LiveAdapter, IbkrGateway | None]:
    """The adapter plus the IBKR gateway whose client it shares (or ``None``).

    Built from the resolved NAME only — no branch on a backend's internals — so
    a third adapter needs no edit here. The gateway is returned so the cycle can
    close it; a non-IBKR backend gets ``None``.
    """
    client: IbkrClient | None = None
    gateway: IbkrGateway | None = None
    if capabilities_of(resolved).requires_gateway:
        gateway = IbkrGateway(IbkrClient())
        client = gateway.client
    adapter = resolve_adapter(
        cfg,
        resolved,
        scope,
        ledger,
        dry_run,
        _stderr_log,
        client=client,
        allow_oth=allow_oth,
    )
    return adapter, gateway


def _execute(
    cfg: LiveConfig,
    *,
    backend: LiveAdapter,
    ledger: SqliteLedger,
    strategy: StrategyConfig,
    strategy_id: str,
    scope: str,
    max_age_days: int,
    dry_run: bool,
    gateway: IbkrGateway | None,
    cost: CostProvenance,
    signal_source: SignalSource | None = None,
    pre_place: Callable[[], None] | None = None,
    allow_oth: bool = False,
) -> CycleReport:
    """Run one cycle over a strategy-only projection of the config, with costs.

    The live file carries live-only keys that ``load_strategy`` rejects, so it
    gets a strategy-only projection written to a temp dir and cleaned up on exit.
    """
    with tempfile.TemporaryDirectory(prefix="ibkr-live-") as tmp:
        normalized_path = _write_strategy_config(strategy, tmp)
        return replace(
            asyncio.run(
                _run_cycle(
                    cfg,
                    adapter=backend,
                    ledger=ledger,
                    strategy_id=strategy_id,
                    scope=scope,
                    config_path=normalized_path,
                    max_age_days=max_age_days,
                    dry_run=dry_run,
                    gateway=gateway,
                    signal_source=signal_source,
                    pre_place=pre_place,
                    allow_oth=allow_oth,
                )
            ),
            cost=cost,
        )


async def _run_cycle(
    cfg: LiveConfig,
    *,
    adapter: LiveAdapter,
    ledger: SqliteLedger,
    strategy_id: str,
    scope: str,
    config_path: str,
    max_age_days: int,
    dry_run: bool,
    gateway: IbkrGateway | None,
    signal_source: SignalSource | None = None,
    pre_place: Callable[[], None] | None = None,
    allow_oth: bool = False,
) -> CycleReport:
    """Run the cycle, closing the gateway client when it is done.

    Reachability, login and session freshness are ``ibkr gw``'s job: this only
    owns the client's lifetime (the portfolio source shares it, so it outlives
    the read and is released here rather than leaked).
    """
    try:
        return await run_cycle(
            cfg,
            adapter,
            ledger=ledger,
            strategy_id=strategy_id,
            scope=scope,
            config_path=config_path,
            max_age_days=max_age_days,
            dry_run=dry_run,
            signal_source=signal_source or live_signals,
            pre_place=pre_place,
            allow_oth=allow_oth,
        )
    finally:
        # The client is shared with the portfolio source and outlives the read;
        # close it when the cycle is done rather than leaking the pool.
        if gateway is not None:
            await gateway.aclose()


def _write_strategy_config(strategy: StrategyConfig, tmp: str) -> str:
    """Dump a strategy-only projection of *strategy* into *tmp*; return its path.

    ``load_strategy`` validates through ``StrategyConfig(**data)`` and rejects
    unknown top-level keys, so the screen bridge must see ONLY the keys
    ``StrategyConfig`` defines. Live-only keys (sizing) never reach the temp
    file.
    """
    path = Path(tmp) / "strategy.json"
    path.write_text(json.dumps(asdict(strategy), default=_json_default))
    return str(path)


def load_strat_config(path: str) -> LiveConfig:
    """Parse + validate the live JSON -> ``LiveConfig`` (strategy + sizing + venue).

    Strategy fields go through ``StrategyConfig``; the live-only keys are read
    from the raw dict (a key neither knows is ignored). Sizing accepts a nested
    ``"sizing"`` object OR flat keys (top-level, then ``strategy_params``); flat
    wins when both are given. ``exchange`` — the universe's default venue, exactly
    as the data layer names it — is read the same way, so one live config can
    trade a non-US universe. It is absent from every existing config, which is
    the US path.
    """
    raw = _read_json(path)
    strategy = _strategy_config(path, raw)
    params = strategy.strategy_params
    size_mode, size, alloc = _sizing(raw, params)
    commission = _float_or((raw, params), "commission", strategy.commission)
    spread_bps = _float_or((raw, params), "spread_bps", strategy.spread_bps)
    slippage_bps = _float_or((raw, params), "slippage_bps", strategy.slippage_bps)
    per_share = _float_or_none(
        (raw, params), "commission_per_share", strategy.commission_per_share
    )
    commission_min = _float_or((raw, params), "commission_min", strategy.commission_min)
    commission_max_pct = _float_or_none(
        (raw, params), "commission_max_pct", strategy.commission_max_pct
    )
    exchange = _venue_or_none((raw, params))
    return LiveConfig(
        strategy_type=strategy.strategy_type,
        symbols=tuple(strategy.symbols),
        initial_capital=strategy.initial_capital,
        strategy_params=params,
        bars=tuple(strategy.bars),
        warmup=strategy.warmup,
        commission=commission,
        spread_bps=spread_bps,
        slippage_bps=slippage_bps,
        commission_per_share=per_share,
        commission_min=commission_min,
        commission_max_pct=commission_max_pct,
        size_mode=size_mode,
        size=size,
        max_symbol_allocation=alloc,
        config_name=strategy.name,
        exchange=exchange,
    )


def render_report(report: CycleReport, fmt: str, scope: str = "") -> str:
    """Deterministic text table (default) or JSON document for one cycle.

    *scope* is the resolved ownership key, printed in the header so the operator
    sees WHICH book this cycle touched (``<adapter>_<name>_<hash>``) without
    re-deriving it from the config.
    """
    if fmt == "json":
        return _render_json(report, scope)
    return _render_text(report, scope)


def _render_json(report: CycleReport, scope: str = "") -> str:
    """JSON at the edge — reuse the shared encoder for Timestamps/Enums."""
    doc = {
        "as_of": report.as_of,
        "scope": scope,
        "costs": asdict(report.cost),
        "signals": [asdict(s) for s in report.signals],
        "intents": [asdict(i) for i in report.intents],
        "skipped": [
            {
                "symbol": skip.intent.symbol,
                "action": skip.intent.action.value,
                "market": skip.market,
                "next_open": skip.next_open,
                "reason": skip.reason,
            }
            for skip in report.skipped
        ],
        "results": [_result_dict(r) for r in report.results],
        "placement_error": (
            asdict(report.placement_error) if report.placement_error else None
        ),
        "resync_error": (asdict(report.resync_error) if report.resync_error else None),
        # A book disagreement is an exit-3 reason, so a machine consumer must be
        # able to read WHY the cycle was unsafe from the document alone: the
        # exit code is out-of-band and cannot name the lot.
        "divergences": [asdict(d) for d in report.divergences],
        # Advisory read findings flow through too (never an exit-3 reason).
        "warnings": list(report.warnings),
        "portfolio_before": _portfolio_dict(report.portfolio_before),
    }
    return json.dumps(doc, default=_json_default, indent=2)


_SIGNAL_COLS = (
    Col("symbol"),
    Col("action"),
    Col("score", ">"),
    Col("price", ">"),
)
_INTENT_COLS = (
    Col("symbol"),
    Col("action"),
    Col("qty", ">"),
    Col("ref", ">"),
    Col("reason"),
)
_SKIP_COLS = (
    Col("symbol"),
    Col("action"),
    Col("market"),
    Col("next_open"),
    Col("reason"),
)
_RESULT_COLS = (
    Col("symbol"),
    Col("action"),
    Col("outcome"),
    Col("kind"),
    Col("qty", ">"),
    Col("filled", ">"),
    Col("message"),
)


def _divergence_lines(divergences: tuple[Divergence, ...]) -> list[str]:
    """One line per book disagreement, naming the side that is short.

    The operator's next step is a manual reconciliation, so the line states both
    quantities: "ours" is the fill fold (engine-owned), "account" is what the
    broker reported or the operator edited.
    """
    return [
        f"divergence: {d.symbol} {d.position_id or '-'} {d.kind} "
        f"ours={d.ours_qty:g} account={d.account_qty:g}"
        for d in divergences
    ]


def _render_text(report: CycleReport, scope: str = "") -> str:
    """The cycle as block-aligned tables (``src.bt.table``), not run-on rows.

    Scalars stay lines; every list — signals, intents, order results — is one
    table with a title, so a wide order's message column reads instead of
    fighting a ``key=value`` header. The last column of the results table is the
    message, which is allowed to grow; the rest stay tight.
    """
    blocks: list[list[str]] = [[f"scope: {scope}", f"as_of: {report.as_of}"]]
    if report.warnings:
        blocks.append([f"warning: {w}" for w in report.warnings])
    if report.divergences:
        blocks.append(_divergence_lines(report.divergences))
    blocks.append(
        [f"costs: bookkeeping={report.cost.bookkeeping} sizing={report.cost.sizing}"]
    )
    blocks.append(_signal_block(report))
    blocks.append(_intent_block(report))
    blocks.append(_skip_block(report))
    blocks.append(_order_block(report))
    for error, label in (
        (report.resync_error, "resync_error"),
        (report.placement_error, "placement_error"),
    ):
        if error is not None:
            blocks.append([f"{label}: {error.kind}: {error.message}"])
    blocks.append([f"cash: {report.portfolio_before.cash:.2f}"])
    blocks.append(
        [
            (
                f"summary: {len(report.signals)} signals, "
                f"{len(report.intents)} intents, {len(report.results)} orders"
            )
        ]
    )
    return "\n\n".join("\n".join(block) for block in blocks)


def _signal_block(report: CycleReport) -> list[str]:
    """One row per emitted signal."""
    return _title_table(
        "signals",
        _SIGNAL_COLS,
        tuple(
            (sig.symbol, str(sig.action), f"{sig.score:.4f}", f"{sig.price:.4f}")
            for sig in report.signals
        ),
    )


def _intent_block(report: CycleReport) -> list[str]:
    """One row per order intent."""
    return _title_table(
        "intents",
        _INTENT_COLS,
        tuple(
            (
                intent.symbol,
                intent.action.value,
                f"{intent.qty:g}",
                f"{intent.ref_price:.4f}",
                intent.reason,
            )
            for intent in report.intents
        ),
    )


def _skip_block(report: CycleReport) -> list[str]:
    """One row per venue-closed intent left unplaced."""
    return _title_table(
        "skipped",
        _SKIP_COLS,
        tuple(
            (
                skip.intent.symbol,
                skip.intent.action.value,
                skip.market or "-",
                str(skip.next_open) if skip.next_open is not None else "-",
                skip.reason,
            )
            for skip in report.skipped
        ),
    )


def _order_block(report: CycleReport) -> list[str]:
    """One row per order result, with the partial/fill note in the message."""
    return _title_table(
        "orders",
        _RESULT_COLS,
        tuple(
            (
                result.intent.symbol,
                result.intent.action.value,
                result.outcome.value,
                result.error_kind or "-",
                f"{result.intent.qty:g}",
                f"{result.filled_qty:g}" if result.filled_qty is not None else "-",
                f"{result.message}{_partial_note(result)}",
            )
            for result in report.results
        ),
    )


def _title_table(
    title: str, columns: tuple[Col, ...], rows: tuple[tuple[str, ...], ...]
) -> list[str]:
    """A titled table block, or ``"<title>: none"`` when there is nothing to show."""
    if not rows:
        return [f"{title}: none"]
    return [f"{title}:", *render_table(Table(columns=columns, rows=rows))]


def _result_dict(result: OrderResult) -> dict[str, object]:
    """Compact order-result view (the full fill is redundant at the edge)."""
    return {
        "symbol": result.intent.symbol,
        "action": result.intent.action.value,
        "ok": result.ok,
        "qty": result.intent.qty,
        "message": result.message,
        "position_id": result.position_id,
        "outcome": result.outcome.value,
        "kind": result.error_kind,
        "filled": result.filled_qty,
        "shortfall": _shortfall(result),
    }


def _shortfall(result: OrderResult) -> float | None:
    """Unfilled shares against the ticket's ask, or ``None`` when unknown."""
    if result.filled_qty is None:
        return None
    return max(0.0, result.intent.qty - result.filled_qty)


def _partial_note(result: OrderResult) -> str:
    """The filled/short annotation for a GENUINE partial, else ``""``.

    A partial is never chased, so this shortfall is the only trace that the live
    position came in under the ask; under-filling errs toward LESS exposure, so
    it is reported, not acted on. Only a fill STRICTLY between 0 and the ask is
    a partial — a zero-fill refusal or timeout carries ``filled_qty=0.0``.
    """
    filled = result.filled_qty
    if filled is None or not 0.0 < filled < result.intent.qty:
        return ""
    return f" partial={filled:g}/{result.intent.qty:g} short={result.intent.qty - filled:g}"


def _portfolio_dict(portfolio: PortfolioState) -> dict[str, object]:
    """Cash + per-symbol lot counts — never the trades/equity_curve wholesale."""
    return {
        "cash": portfolio.cash,
        "positions": {sym: len(lots) for sym, lots in portfolio.positions.items()},
    }


def _read_json(path: str) -> dict[str, object]:
    """Read a JSON object; a parse/shape failure becomes ``ValueError``."""
    try:
        raw = json.loads(Path(path).read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: config must be a JSON object")  # noqa: TRY004  # ValueError is the config-validation contract; the CLI catches it
    return raw


def _strategy_config(path: str, raw: Mapping[str, object]) -> StrategyConfig:
    """Validate the strategy fields, tolerating live-only top-level keys.

    ``load_strategy`` is ``StrategyConfig(**json)`` and rejects unknown keys, but
    a live config legitimately carries extra live-only keys. A pure file still
    goes through ``load_strategy`` (the canonical loader); otherwise we build the
    same dataclass from the recognised subset.
    """
    if set(raw) <= _STRATEGY_FIELDS:
        return load_strategy(path)
    subset = {k: raw[k] for k in raw if k in _STRATEGY_FIELDS}
    # dataclass kwargs are field-typed; entries are the recognised StrategyConfig fields.
    return StrategyConfig(**cast("dict[str, Any]", subset))


def _sizing(
    raw: Mapping[str, object], params: Mapping[str, object]
) -> tuple[SizeMode, float, float]:
    """Resolve `size_mode`/`size`/`max_symbol_allocation` (flat wins over nested)."""
    nested = raw.get("sizing")
    sources: list[Mapping[str, object]] = [raw]
    if isinstance(nested, Mapping):
        sources.append(cast("Mapping[str, object]", nested))
    sources.append(params)
    mode = _pick(sources, ("size_mode", "sizing_mode"), "equity")
    if mode not in _SIZE_MODES:
        raise ValueError(
            f"size_mode must be one of {sorted(_SIZE_MODES)}, got {mode!r}"
        )
    size = _float_or(sources, "size", 0.0)
    alloc = _float_or(sources, "max_symbol_allocation", 1.0)
    return cast("SizeMode", mode), size, alloc


def _pick(
    sources: Sequence[Mapping[str, object]],
    keys: tuple[str, ...],
    default: object,
) -> object:
    """First present key across *sources* in order, else *default*."""
    for source in sources:
        for key in keys:
            if key in source:
                return source[key]
    return default


def _float_or(
    sources: Sequence[Mapping[str, object]], key: str, default: float
) -> float:
    value = _pick(sources, (key,), default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number, got {value!r}")  # noqa: TRY004  # ValueError is the config-validation contract; the CLI catches it
    return float(value)


def _venue_or_none(sources: Sequence[Mapping[str, object]]) -> str | None:
    """The optional ``exchange`` venue code, upper-cased; ``None`` when absent.

    Validated as a non-empty string only: whether the venue can derive a series
    key is the data layer's call (``src.data.venue``), and duplicating that rule
    here would let the two drift.
    """
    value = _pick(sources, ("exchange",), None)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"exchange must be a non-empty venue code (e.g. 'BVME'), got {value!r}"
        )
    return value.strip().upper()


def _float_or_none(
    sources: Sequence[Mapping[str, object]], key: str, default: float | None
) -> float | None:
    """Like ``_float_or`` but tolerates a null/absent value (optional knob)."""
    value = _pick(sources, (key,), default)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number or null, got {value!r}")  # noqa: TRY004  # ValueError is the config-validation contract; the CLI catches it
    return float(value)


__all__ = [
    "load_strat_config",
    "render_report",
    "run_once",
]
