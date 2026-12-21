"""The ONE live cycle entry: ``CycleRequest`` in, ``CycleOutcome`` out.

Both CLIs build a request and call :func:`run_live_cycle`; equivalence is
defined over identical requests (config bytes, resolved options, book, data
tail, ``as_of``), never over entry-point identity. Entry-point-only concerns
(scheduling, journalling, spawning) live outside the request or enter it as
explicit fields — sync, registry, manual-vs-bot posture — never as ambient
differences like bot's old ``replace(max_age=...)`` injection or live's flat
5-day default. The body itself stays in ``run_once`` (its module-level seams —
``SqliteLedger``, ``run_cycle`` — are what tests patch); this module owns the
request/outcome values, the scope-continuity plan, and the exit-code rule.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.live.console import console_log
from src.live.options import LiveOptions
from src.live.pipeline import SignalSource
from src.live.ports import RegistryPort, SyncPort
from src.live.report import CycleReport, unsafe_outcomes
from src.live.types import IntentGuardRequest

#: The unsafe-class refusal exit (``--allow-unsafe`` semantics unchanged).
UNSAFE_EXIT_CODE = 3


class BotLiveRefusal(RuntimeError):
    """A manual ``live run`` targeted a scope whose bot is live (exit 1)."""


class CycleSyncError(RuntimeError):
    """The request's pre-cycle sync failed; no cycle ran (exit 1)."""


@dataclass(frozen=True)
class Refusal:
    """Why a scope-continuity guard refused a cycle before any placement."""

    reason: str
    old_hash: str
    new_hash: str
    stranded_symbols: tuple[str, ...]


@dataclass(frozen=True)
class CycleRequest:
    """Everything one cycle consumes, stated once. No ambient entry-point state.

    ``sync`` runs before the cycle when set (bot's loop syncs itself and passes
    ``None``; ``live run --sync`` passes the same ``sync_cfg``). ``registry``
    is the bot-registry port for manual-run registration/stamping.
    ``refuse_if_bot_live`` + ``force_with_bot`` encode Decision 4 (manual run
    refused while its bot is live, unless ``--force-with-bot``); a bot's own
    cycles pass both off — the bot IS the writer. ``signal_source`` replaces
    the screen for manual ops (close/flatten); ``None`` screens normally.
    """

    config_path: str
    options: LiveOptions
    allow_unsafe: bool = False
    accept_intent_change: bool = False
    sync: SyncPort | None = None
    registry: RegistryPort | None = None
    force_with_bot: bool = False
    refuse_if_bot_live: bool = False
    manual: bool = False
    signal_source: SignalSource | None = None


@dataclass(frozen=True)
class CycleOutcome:
    """What one cycle decided. ``report`` is ``None`` only on guard refusal.

    ``wake_at`` is the earliest next session open over venue-skipped intents, so
    a resident bot can sleep until it instead of waiting out its full cadence.
    """

    exit_code: int
    report: CycleReport | None
    scope: str
    refusal: Refusal | None = None
    wake_at: pd.Timestamp | None = None


def exit_code_of(report: CycleReport, allow_unsafe: bool) -> int:
    """The machine exit code for one cycle report (0 clean, 3 unsafe).

    ``allow_unsafe`` forces 0 and logs what it suppressed, derived from the
    report (never a fixed string). Flag-only by design — never a file setting.
    """
    if not report.is_unsafe():
        return 0
    if not allow_unsafe:
        return UNSAFE_EXIT_CODE
    console_log(f"allow-unsafe suppressed: {', '.join(unsafe_outcomes(report))}")
    return 0


def intent_guard(request: IntentGuardRequest) -> Refusal | None:
    """The exposed-intent guard as a pure decision (``None`` = proceed).

    Compares the cycle's audit hash against the one already stored on the
    scope's ``live_strategy`` row — no scope-resolution state exists in the
    DB. Refusals, in order:

    * symbols removed from the config while their lots are open —
      unconditional; ``request.accept`` cannot override (reconcile could never
      close them);
    * audit hash changed while the book is exposed, without ``request.accept``.

    Flat books proceed freely; ``ensure_strategy`` then advances the stored
    audit hash to ``request.new_hash``.
    """
    existing_hash, new_hash = request.existing_hash, request.new_hash
    if request.removed_symbols:
        return Refusal(
            reason=(
                "symbols removed from the config while their lots are open; "
                "reconcile can never close them"
            ),
            old_hash=existing_hash or "",
            new_hash=new_hash,
            stranded_symbols=request.removed_symbols,
        )
    if (
        existing_hash is not None
        and existing_hash != new_hash
        and request.exposed
        and not request.accept
    ):
        return Refusal(
            reason=(
                "config changed while the book is exposed; "
                "re-run with --accept-intent-change to continue this scope"
            ),
            old_hash=existing_hash,
            new_hash=new_hash,
            stranded_symbols=(),
        )
    return None


def run_live_cycle(req: CycleRequest) -> CycleOutcome:
    """THE shared cycle core. Raises the typed cycle errors as before.

    The body lives in ``run_once._run_cycle_core`` so its patch seams stay on
    one module; the import is lazy because ``run_once`` imports the request
    types from here (one direction only, at module load).
    """
    from src.live.run_once import _run_cycle_core

    return _run_cycle_core(req)


def render_refusal(outcome: CycleOutcome) -> str:
    """The operator text for a guard refusal: reason, diff fields, stranded."""
    refusal = outcome.refusal
    assert refusal is not None  # only called on a refusal outcome
    lines = [f"refused (exit {outcome.exit_code}): {refusal.reason}"]
    if refusal.old_hash != refusal.new_hash:
        lines.append(
            f"audit hash: {refusal.old_hash or '(none)'} -> {refusal.new_hash}"
        )
    if refusal.stranded_symbols:
        lines.append(f"stranded symbols: {', '.join(refusal.stranded_symbols)}")
    lines.append(f"scope: {outcome.scope}")
    return "\n".join(lines)


__all__ = [
    "UNSAFE_EXIT_CODE",
    "BotLiveRefusal",
    "CycleOutcome",
    "CycleRequest",
    "CycleSyncError",
    "Refusal",
    "exit_code_of",
    "intent_guard",
    "render_refusal",
    "run_live_cycle",
]
