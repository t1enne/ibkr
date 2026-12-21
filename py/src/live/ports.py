"""Live ports not already defined beside their concrete types.

Most live seams live with the code that owns them: the ``LiveAdapter`` Protocol
(``src/live/adapter.py``), ``SignalSource`` (``src/live/pipeline.py``). The one
seam with no natural home is
the **account exposure oracle**: the IBKR broker must compare the account net
against what the ledger can account for before it opens, but the broker is an
adapter and must not import the sqlite ledger. So the Protocol lives here, at the
port layer, and the ledger stays behind it.

Also here: ``RegistryPort``/``BotRecordView`` (the bot-registry surface the
live cycle consumes — defined at the port layer precisely so live need not
import ``src.bot``) and ``SyncPort``. Other seams stay beside their owners.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import date
from typing import Literal, Protocol

import pandas as pd

from src.live.book import LotId
from src.live.types import LiveConfig

#: A bot record's reportable state (``live`` = its lifetime lock is held).
BotStateView = Literal["live", "exited", "stale"]


@dataclass(frozen=True)
class LifeStamp:
    """The identity of ONE bot life: the scope it owns, its pid, and its start.

    This trio IS the identity proof a registry write carries: the pid row and
    the exit-code stamp both key on ``scope`` and both prove ownership with
    ``pid`` + ``started_at``, so a write from a dead life can never stamp over
    the live one. ``config_path`` (the pid row's extra field) and ``code`` (the
    exit stamp's) travel beside it, not inside it.
    """

    scope: str
    pid: int
    started_at: pd.Timestamp


class BotStartInProgressError(RuntimeError):
    """Another ``bot start`` currently holds the spawning claim for this scope.

    Defined HERE, at the port layer, so the live cycle can catch a refused
    registry claim without importing ``src.bot``. ``src.bot.liveness``
    re-exports it; the class identity is one and the same.
    """


class BotRecordView(Protocol):
    """The slice of a bot registry row the live cycle reads (structural)."""

    @property
    def state(self) -> BotStateView:
        """``live`` when the bot's lifetime lock is currently held."""
        ...


class RegistryPort(Protocol):
    """The bot-registry surface the live cycle consumes.

    ``src.bot.registry.BotRegistry`` implements it; the live core depends only
    on this Protocol, which kills the live→bot import that forced the shared
    cycle to carry both packages. Methods mirror the pid-row writes a manual
    cycle performs today: probe under the spawning claim, write its own row,
    stamp its own exit code.
    """

    def probe(self, scope: str) -> BotRecordView | None:
        """The scope's current row; ``None`` when the registry holds none."""
        ...

    def write_pid_record(self, life: LifeStamp, config_path: str) -> None:
        """Atomically (re)write the life's pid row."""
        ...

    def record_exit_code(self, life: LifeStamp, code: int) -> bool:
        """Stamp *code* onto this life's row; ``False`` if another life owns it."""
        ...

    def claim(self, scope: str) -> AbstractContextManager[None]:
        """The short-lived spawning claim (raises mid-flight starts)."""
        ...


class SyncPort(Protocol):
    """The pre-cycle data sync seam (``src.bot.sync.sync_cfg`` satisfies it).

    A ``SyncPort`` on a ``CycleRequest`` makes sync an explicit entry-point
    input instead of a bot-only ambient step: live run gains it via ``--sync``
    and equivalence tests inject a fake with no network.
    """

    def __call__(self, cfg: LiveConfig, *, today: date) -> None:
        """Download the bars the cycle will screen on; raise on failure."""
        ...


class BookExposure(Protocol):
    """What the ledger can account for on one conid, across ALL scopes.

    The IBKR edge reads it to cross-check an account net it did not derive from
    our own book: an OPEN is refused when the two disagree (``booked_net`` is
    our durable rows; the account is the broker's truth). A read that cannot
    answer is a failure the caller treats as "unknown" and fails closed on, never
    a zero book — a zero book reads as "flat" and would re-open everything.
    """

    def booked_net(self, lot: LotId) -> float:
        """Signed net quantity the ledger books on *lot* across every scope."""
        ...
