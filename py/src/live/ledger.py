"""Per-scope sqlite book — the durable, per-strategy position store.

Our own fills are the ONE durable record. ``live_execution`` is the append-only
fold source, keyed ``(scope, execution_id)`` so re-applying a window is a no-op;
``live_strategy`` carries each scope's ownership, audit and ``initial_capital``.
There is NO durable open-order store: the broker is the single source of truth for
whether an order exists (its orders read + positions read cover every order we
placed), so an open is decided by a read, never a remembered row. Per-scope cash
is derived from the scope's own executions (never read from the account summary —
N strategies share one account).

The simulator's ACCOUNT book lives OUTSIDE sqlite (a JSON file,
``src.live.adapters.sim.store``) so an operator can hand-edit it to create a
divergence; our own record stays this sqlite fill fold. Live-only: the backtest
persists nothing. Tables live in the LIVE file
(``src.db.path.resolve_live_db_path``), whose schema is owned by ``src.db`` and
applied by ``ibkr db migrate``. The ledger writes NO DDL: it never creates or
migrates tables, so a ledger on an unmigrated file fails loud (``no such table``)
rather than building a half-schema under a live order.

``strategy_id`` (the config hash) survives on ``live_strategy`` as an AUDIT
column only — never an ownership filter. Ownership is the ``scope`` (the cOID
prefix). ``SqliteLedger`` is the seam implementing the live Protocols; its
per-domain methods live in their own mixins (``MetadataStore``, ``BookStore``)
so each class stays small. Shared plumbing (the template binding, the base model,
the epoch codec) is in ``ledger_base``.

The value shapes (``ExecutionRecord``/``StrategyAudit``) live in
:mod:`src.live.types` and the money/decision code (the write planner
``plan_result_writes`` and the execution projections) lives in
:mod:`src.live.pure_plan`; this module re-exports them so every existing import
path keeps working. The ledger itself only reads rows and applies planned writes
in ONE transaction per cycle.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pandas as pd
import peewee
from peewee import SqliteDatabase, fn

from src.db.path import resolve_live_db_path
from src.exec.refs import scope_tag
from src.live.book import LotId, ScopeOwnership
from src.live.book import ownership_of as book_ownership_of
from src.live.lease import file_lease
from src.live.ledger_base import (
    LedgerReadError,
    _is_missing_table,
    _ms,
    _SqliteOps,
    _ts,
)
from src.live.models import (
    LIVE_MODELS,
    LiveExecution,
    LiveStrategy,
)
from src.live.pure import OrderResult
from src.live.pure_plan import (
    commission_of,
    execution_cash_delta,
    plan_result_writes,
)
from src.live.types import Execution, ExecutionRecord, StrategyAudit, StrategyBook

__all__ = [
    "AdoptConflictError",
    "BookSave",
    "ExecutionRecord",
    "SqliteLedger",
    "StrategyAudit",
    "StrategySeed",
    "execution_cash_delta",
]

if TYPE_CHECKING:
    # Type-only: ``adopt`` imports the IBKR mapping, which the ledger has no other
    # reason to reach for; the write below only reads the row's attributes.
    from src.live.adopt import AdoptRow

logger = logging.getLogger(__name__)

#: The ``bind_ctx`` group: every live model, rebindable per ledger instance.
#: Rebound here (not globally) because peewee binds at CLASS level and two ledgers
#: on two paths share these classes — see :mod:`src.live.models`.
_MODELS = LIVE_MODELS


#: Relative/absolute slack when comparing two adoptions of the same lot: an
#: identical re-plan must be a no-op, a re-sized one must be refused.
_ADOPT_TOLERANCE = 1e-9


@dataclass(frozen=True)
class StrategySeed:
    """The scope's first-write seed + audit identity (``live_strategy`` upsert)."""

    strategy_id: str
    scope: str
    name: str
    initial_capital: float


@dataclass(frozen=True)
class BookSave:
    """One scope book write: the fill batch plus the cash-seed floor."""

    scope: str
    book: StrategyBook
    executions: tuple[Execution, ...]
    initial_capital: float


class AdoptConflictError(RuntimeError):
    """A stored adoption row disagrees with the fill that adoption would write.

    Keyed ``(scope, execution_id)``, so the same lot can only ever book one
    adopted fill. A row already holding a DIFFERENT (qty, price) means the broker
    position moved (or was edited) since the plan was made: overwriting would
    silently rewrite history and ignoring would leave the fold wrong, so the whole
    batch is refused and the operator re-reads the plan.
    """


def _read[T](db: SqliteDatabase, query: Callable[[], T], default: T) -> T:
    """Run *query* under the live model binding; an absent table yields *default*.

    An absent table is the never-written (or dry-run) store, whose reads are
    empty rather than an error. Any OTHER ``OperationalError`` — a lock, a
    corrupt file, a shape drift — raises :class:`LedgerReadError`, so an
    unreadable book can never read as a flat one.
    """
    try:
        with db.bind_ctx(_MODELS):
            return query()
    except peewee.OperationalError as exc:
        if not _is_missing_table(exc):
            raise LedgerReadError(str(exc)) from exc
        return default


class MetadataStore(_SqliteOps):
    """Ledger mixin: the scope's ownership, audit and cash seed (``live_strategy``)."""

    def scopes_of_store(self) -> tuple[str, ...]:
        """Every scope the store knows about, sorted (empty when unwritten).

        The union of the tables that carry a ``scope`` column, so a scope whose
        strategy row was never written but which holds fills is still reported. A
        genuinely missing table contributes nothing; any other read failure raises
        ``LedgerReadError``.
        """
        found: set[str] = set()
        for model in (LiveStrategy, LiveExecution):
            rows = _read(
                self._database,
                lambda m=model: m.select(m.scope).distinct().execute(),
                (),
            )
            found.update(str(row.scope) for row in rows)
        return tuple(sorted(found))

    def ensure_strategy(self, seed: StrategySeed) -> None:
        """Upsert the scope's row: first write seeds, later writes only audit.

        Ownership is the ``scope`` (one book, one cash seed, one cOID prefix);
        ``strategy_id`` is the INTENT hash (``scope.config_hash``: intent
        fields only, so friction edits do not change it) and is stored as the
        latest revision rather than a key. ``initial_capital``
        and ``created_at`` are set on the FIRST write and never reset — a later
        cycle with a different config value must not silently re-seed the book.

        A DIFFERENT config file reusing a scope shares its book, cash seed and cOID
        prefix (identical cOIDs within one second). The two are indistinguishable
        here (no path is stored, and an edit changes the hash), so this WARNS
        rather than refuses — a hard refuse would wedge every config edit. Give
        the other config its own ``scope``.
        """
        now = _ms(pd.Timestamp.now())
        with self._write():
            _warn_rival_configs(seed.scope, seed.strategy_id)
            existing = LiveStrategy.get_or_none(LiveStrategy.scope == seed.scope)
            if existing is None:
                LiveStrategy.insert(
                    scope=seed.scope,
                    strategy_id=seed.strategy_id,
                    name=seed.name,
                    initial_capital=seed.initial_capital,
                    created_at=now,
                    last_cycle_at=None,
                    updated_at=now,
                ).execute()
                return
            LiveStrategy.update(
                strategy_id=seed.strategy_id, name=seed.name, updated_at=now
            ).where(LiveStrategy.scope == seed.scope).execute()

    def audit_hash_of(self, scope: str) -> str | None:
        """The stored audit hash (``live_strategy.strategy_id``) for *scope*.

        ``None`` when the scope has no strategy row yet (first cycle). This is
        the existing audit field the intent-change guard diffs against — no
        scope-resolution state lives in the DB.
        """

        def query() -> str | None:
            row = LiveStrategy.get_or_none(LiveStrategy.scope == scope)
            return row.strategy_id if row is not None else None

        return _read(self._database, query, None)

    def move_scope(self, source: str, target: str) -> tuple[int, int]:
        """Move a scope's fold to *target* in one transaction (migrate-scope).

        Copies every ``live_execution`` row and the ``live_strategy`` row
        (cash seed travels with the source row), verifies counts, then
        deletes the source rows — all-or-nothing
        under ``_write``. Refuses (``ValueError``) when the target already
        holds fills or a strategy row under a different identity: two folds are
        never silently merged. Returns ``(executions_moved, strategies_moved)``.
        """
        with self._write():
            if LiveExecution.select().where(LiveExecution.scope == target).count():
                raise ValueError(f"destination scope {target!r} already holds fills")
            src_rows = list(LiveExecution.select().where(LiveExecution.scope == source))
            src_strategy = LiveStrategy.get_or_none(LiveStrategy.scope == source)
            if src_strategy is None:
                raise ValueError(f"source scope {source!r} has no strategy row")
            LiveStrategy.insert(
                scope=target,
                strategy_id=src_strategy.strategy_id,
                adapter=src_strategy.adapter,
                config_name=src_strategy.config_name,
                instance=src_strategy.instance,
                name=src_strategy.name,
                initial_capital=src_strategy.initial_capital,
                created_at=src_strategy.created_at,
                last_cycle_at=src_strategy.last_cycle_at,
                updated_at=_ms(pd.Timestamp.now()),
            ).execute()
            for row in src_rows:
                LiveExecution.insert(
                    scope=target,
                    execution_id=row.execution_id,
                    position_id=row.position_id,
                    symbol=row.symbol,
                    side=row.side,
                    qty=row.qty,
                    price=row.price,
                    cash_delta=row.cash_delta,
                    ts=row.ts,
                ).execute()
                LiveExecution.delete().where(
                    (LiveExecution.scope == source)
                    & (LiveExecution.execution_id == row.execution_id)
                ).execute()
            LiveStrategy.delete().where(LiveStrategy.scope == source).execute()
            moved = LiveExecution.select().where(LiveExecution.scope == target).count()
            if moved != len(src_rows):
                raise ValueError(
                    f"migrate-scope count mismatch: moved {moved} of {len(src_rows)}"
                )
        return len(src_rows), 1

    def touch_cycle(self, scope: str, at: pd.Timestamp) -> None:
        """Stamp the scope's ``last_cycle_at`` (the audit clock)."""
        with self._write():
            LiveStrategy.update(last_cycle_at=_ms(at)).where(
                LiveStrategy.scope == scope
            ).execute()

    def strategies_of(self, scope: str) -> tuple[StrategyAudit, ...]:
        """The scope's single audit row (empty if the table is absent).

        Read-only: this is the ``ibkr live pf`` view of which config revision last
        wrote the scope. A missing table (the never-written case) reads as empty,
        like the book reads; any OTHER ``OperationalError`` is a genuine read
        failure and raises :class:`LedgerReadError` rather than reporting nothing.
        """
        rows = _read(
            self._database,
            lambda: (
                LiveStrategy.select()
                .where(LiveStrategy.scope == scope)
                .order_by(LiveStrategy.created_at)
                .execute()
            ),
            (),
        )
        return tuple(_audit_of(row) for row in rows)

    def executions_count_of(self, scope: str) -> int:
        """How many fills the scope's book holds (the delete guard's read).

        A missing table reads as ``0``, like every other never-written read.
        """
        rows = _read(
            self._database,
            lambda: (
                LiveExecution.select(
                    fn.COUNT(LiveExecution.execution_id).alias("count")
                )
                .where(LiveExecution.scope == scope)
                .execute()
            ),
            (),
        )
        row = next(iter(rows), None)
        return int(getattr(row, "count", 0) or 0)

    def delete_scope(self, scope: str) -> tuple[int, int]:
        """Delete OUR durable record for *scope*: audit rows and fill fold.

        Returns ``(strategy_rows, execution_rows)`` deleted. ONE transaction, so
        a scope never half-exists.

        This is the destructive verb behind ``ibkr live rm`` and it touches the
        LOCAL book only. It places nothing, cancels nothing and never edits the
        account book: deleting a scope while the account still holds its lots
        makes the next cycle read a held position as FLAT and re-enter it, which
        is double exposure. Callers gate on flat + no live bot; this method
        cannot see either, so it must not be reached without them.

        The fill fold is the ONLY position record, so deleting it does NOT
        flatten a position — it forgets one. Migrations rename-never-drop;
        this is a scope-scoped row delete, not a schema drop.
        """
        with self._write():
            strategies = (
                LiveStrategy.delete().where(LiveStrategy.scope == scope).execute()
            )
            executions = (
                LiveExecution.delete().where(LiveExecution.scope == scope).execute()
            )
        return int(strategies), int(executions)


class BookStore(_SqliteOps):
    """Ledger mixin: our fill-derived book, its executions and its cash seed.

    Our book is the fold of the scope's stored ``live_execution`` rows. The sim
    ACCOUNT book lives OUTSIDE sqlite (the JSON ``src.live.adapters.sim.store``),
    so this is the single durable record of our own fills.
    """

    def load_book(self, scope: str) -> StrategyBook:
        """The durable rows + applied execution ids for *scope* (empty if unaware).

        The rows are DERIVED from the executions (``book_rows_from_executions``),
        so a round trip leaves one closed row and the lot's identity is the fill
        fold's — there is no separate position table to drift.
        """
        #: Deferred import: ``divergence`` imports ``ExecutionRecord`` from this
        #: module's ``types``, so a module-level import here would close a cycle.
        from src.live.divergence import book_rows_from_executions

        executions = self.executions_of(scope)
        return StrategyBook(
            rows=book_rows_from_executions(executions),
            applied=frozenset(e.execution_id for e in executions),
        )

    def save_book(self, save: BookSave) -> None:
        """Persist the newly applied executions and upsert the cash seed.

        Executions are inserted ``OR IGNORE`` keyed ``(scope, execution_id)``, so
        the cash fold accumulates each fill exactly once even across re-runs.
        ``book`` is read for its ``applied`` watermark only: the position rows are
        derived from the stored fills, never written here.
        """
        with self._write():
            LiveStrategy.insert(
                scope=save.scope,
                strategy_id="",
                name="",
                initial_capital=save.initial_capital,
                created_at=_ms(pd.Timestamp.now()),
                last_cycle_at=None,
                updated_at=_ms(pd.Timestamp.now()),
            ).on_conflict("IGNORE").execute()
            for execution in save.executions:
                if execution.execution_id not in save.book.applied:
                    continue
                LiveExecution.insert(
                    scope=save.scope,
                    execution_id=execution.execution_id,
                    position_id=str(execution.conid),
                    symbol=execution.symbol,
                    side=execution.side.value,
                    qty=execution.qty,
                    price=execution.price,
                    cash_delta=execution_cash_delta(execution),
                    ts=_ms(execution.ts),
                ).on_conflict("IGNORE").execute()

    def executions_of(self, scope: str) -> tuple[ExecutionRecord, ...]:
        """Stored fill history for *scope*, oldest first (empty if unwritten).

        One :class:`ExecutionRecord` per applied fill, ``ts`` ascending, with
        ``symbol`` read from its OWN column. A missing table (a never-written
        scope) reads as empty; a genuine read failure raises ``LedgerReadError``.
        """
        rows = _read(
            self._database,
            lambda: (
                LiveExecution.select()
                .where(LiveExecution.scope == scope)
                .order_by(LiveExecution.ts)
                .execute()
            ),
            (),
        )
        return tuple(_model_to_execution(row) for row in rows)

    def ownership_of(self, scope: str) -> ScopeOwnership:
        """The lot ids this scope owns, from its fill fold (empty if unwritten).

        THE ownership producer: delegates to :func:`src.live.book.ownership_of`
        over this scope's stored fills, so every consumer (cycle close scoping,
        pf, adopt) reads the same open-lot set.
        """
        return book_ownership_of(scope, self.executions_of(scope))

    def adopt_executions(
        self, scope: str, rows: Sequence[AdoptRow]
    ) -> tuple[AdoptRow, ...]:
        """Book adopted broker positions into the scope's fill fold (book repair).

        Returns the rows actually WRITTEN, in plan order. ONE transaction for the
        whole batch, so a scope never holds half an adoption.

        Every row is keyed ``(scope, execution_id)`` like a cycle's own fills: an
        identical row already stored is a no-op (an idempotent re-run), and a row
        with the same id but a different (side, qty, price) RAISES
        :class:`AdoptConflictError` — a stale adoption of another size is neither
        silently overwritten nor silently dropped. ``position_id`` is the row's
        ``lot_key`` — the adapter's own lot id, so ``owned`` and reconcile match.

        ``ts`` is the adoption instant: the original fill time is not recoverable
        from the broker's short trades window, and no commission is reconstructed
        (``cash_delta`` carries the whole signed flow).
        """
        written: list[AdoptRow] = []
        now = _ms(pd.Timestamp.now())
        with self._write():
            for row in rows:
                stored = LiveExecution.get_or_none(
                    (LiveExecution.scope == scope)
                    & (LiveExecution.execution_id == row.execution_id)
                )
                if stored is not None:
                    if _same_adoption(row, stored):
                        continue
                    raise AdoptConflictError(_adopt_conflict(scope, row, stored))
                LiveExecution.insert(
                    scope=scope,
                    execution_id=row.execution_id,
                    position_id=row.lot_key,
                    symbol=row.symbol,
                    side=row.side,
                    qty=row.qty,
                    price=row.price,
                    cash_delta=row.cash_delta,
                    ts=now,
                ).on_conflict("IGNORE").execute()
                written.append(row)
        return tuple(written)

    def record_results(
        self,
        scope: str,
        results: tuple[OrderResult, ...],
        now: pd.Timestamp,
    ) -> None:
        """Record a cycle's placement results into the book — the ONE write point.

        The engine hands over what the adapter RETURNED (adapters hold no book),
        so a failed or rejected result records nothing, and each ``ok`` result
        with a fill and a ``position_id`` mints its fill row(s). WHICH rows to
        write is decided by the pure :func:`src.live.pure_plan.plan_result_writes`;
        this method only applies them, all in ONE transaction, so a cycle's
        results land together or not at all (never a half-recorded cycle).
        """
        writes = plan_result_writes(scope, results, now)
        if not writes:
            return
        with self._write():
            for write in writes:
                _insert_execution(write.record)


class CashStore(_SqliteOps):
    """Ledger mixin: per-scope cash, summed from the scope's OWN fills.

    N strategies share one broker account, so the account summary is never the
    authority here: cash is the scope's stored ``initial_capital`` advanced by
    the ``cash_delta`` of its own ``live_execution`` rows.
    """

    def cash_of(self, scope: str, default_initial: float = 0.0) -> float:
        """Per-scope cash: ``initial_capital`` advanced by the scope's own fills.

        The stored ``initial_capital`` (first cycle's config value) wins; a scope
        with no stored row falls back to *default_initial*. Never reads the
        account summary: N strategies share one account's cash.
        """

        def query() -> tuple[float, float]:
            """The stored (or default) initial capital and the fills' summed cash."""
            row = LiveStrategy.get_or_none(LiveStrategy.scope == scope)
            initial = float(row.initial_capital) if row is not None else default_initial
            sunk = (
                LiveExecution.select(fn.COALESCE(fn.SUM(LiveExecution.cash_delta), 0.0))
                .where(LiveExecution.scope == scope)
                .scalar()
            )
            return initial, float(sunk)

        initial, sunk = _read(self._database, query, (default_initial, 0.0))
        return initial + sunk

    def initial_capital_of(self, scope: str) -> float:
        """The scope's stored seed, or ``0.0`` when it has never written."""
        row = _read(
            self._database,
            lambda: LiveStrategy.get_or_none(LiveStrategy.scope == scope),
            None,
        )
        return float(row.initial_capital) if row is not None else 0.0

    def booked_net(self, lot: LotId) -> float:
        """Signed net quantity the book holds on *lot*, summed over ALL scopes.

        The lot id is the stored ``position_id`` in the adapter's own lot space
        (a conid such as ``"265598"`` or an eToro ``"etoro:<pid>"``), so one
        method serves every adapter. A BUY adds, a SELL subtracts, and a lot
        nets out at zero. A missing table reads as a flat (0.0) book — the
        dry-run case; a genuine read failure still raises
        (:class:`LedgerReadError`), never a silent zero.
        """
        rows = _read(
            self._database,
            lambda: (
                LiveExecution.select(LiveExecution.side, LiveExecution.qty)
                .where(LiveExecution.position_id == lot)
                .execute()
            ),
            (),
        )
        return sum(_signed(row.side, row.qty) for row in rows)


def _warn_rival_configs(scope: str, strategy_id: str) -> None:
    """Warn when another config hash already owns *scope* (a shared book).

    Ownership is the scope, so a differing hash on the same scope is NORMAL (a
    tuned config). It is a real danger only when a DIFFERENT config file reuses a
    scope, which is indistinguishable here (no path is stored), so this warns
    rather than refusing — a hard refuse would wedge every config edit.
    """
    others = (
        LiveStrategy.select(LiveStrategy.strategy_id)
        .where(
            (LiveStrategy.scope == scope) & (LiveStrategy.strategy_id != strategy_id)
        )
        .execute()
    )
    for row in others:
        logger.warning(
            "scope %r already belongs to strategy %s; strategy %s now shares "
            "its book, cash seed and cOID prefix — if these are two DIFFERENT "
            "configs, give this one its own scope",
            scope,
            row.strategy_id,
            strategy_id,
        )


def _signed(side: object, qty: object) -> float:
    """Signed fill size: a BUY adds, a SELL subtracts; qty is stored absolute."""
    size = float(cast("float", qty))
    return size if str(side).upper() == "BUY" else -size


def _same_adoption(row: AdoptRow, stored: LiveExecution) -> bool:
    """Whether *stored* books exactly the fill *row* plans (a no-op re-run).

    Compared with a tight tolerance: a re-planned adoption of the same position
    must read as identical, while any real size or price change is refused.
    SIDE is part of that identity: the same id booked at the same size and price
    on the OPPOSITE side is a different fill (adopt BUY 3, then SELL 3), so
    ignoring the side would let a flopped plan look like a no-op.
    """
    return (
        row.side == str(stored.side).upper()
        and math.isclose(
            row.qty,
            _float(stored.qty),
            rel_tol=_ADOPT_TOLERANCE,
            abs_tol=_ADOPT_TOLERANCE,
        )
        and math.isclose(
            row.price,
            _float(stored.price),
            rel_tol=_ADOPT_TOLERANCE,
            abs_tol=_ADOPT_TOLERANCE,
        )
    )


def _adopt_conflict(scope: str, row: AdoptRow, stored: LiveExecution) -> str:
    """The refusal message for a stored adoption of a different side, size or price."""
    return (
        f"{scope}: {row.execution_id} is already booked as "
        f"{str(stored.side).upper()} qty={_float(stored.qty)} "
        f"price={_float(stored.price)}, this plan wants "
        f"{row.side} qty={row.qty} price={row.price}; the position moved — re-read "
        "the plan before writing"
    )


def _float(value: object) -> float:
    """A peewee column value as ``float`` (the columns are ``FloatField``)."""
    return float(cast("float", value))


def _insert_execution(record: ExecutionRecord) -> None:
    """Persist one derived fill row (the caller holds the transaction).

    Keyed ``(scope, execution_id)`` so a re-run is a no-op. Unlike the old fold,
    nothing else is written: the position rows are DERIVED from these fills by
    ``book_rows_from_executions``, so there is no second copy to keep in step.
    """
    ts_ms = 0 if record.ts is None else _ms(record.ts)
    LiveExecution.insert(
        scope=record.scope,
        execution_id=record.execution_id,
        position_id=record.position_id,
        symbol=record.symbol,
        side=record.side,
        qty=record.qty,
        price=record.price,
        cash_delta=record.cash_delta,
        ts=ts_ms,
    ).on_conflict("IGNORE").execute()


class SqliteLedger(MetadataStore, BookStore, CashStore):
    """peewee-backed per-scope book. One database per ledger, bound on init.

    The ledger writes NO DDL, ever: construction writes nothing (a ``--dry-run``
    that only reads must leave the file untouched) and neither does a write.
    Schema is ``src.db``'s job — run ``ibkr db migrate`` before the first cycle.
    An unmigrated file therefore fails LOUD on the first write; a read of a
    genuinely missing table still returns an empty book (see
    :class:`LedgerReadError` for the drifted-table case).

    The default path is the LIVE file (:func:`src.db.path.resolve_live_db_path`),
    NOT the candle file: the book is durable state no download can rebuild, so it
    does not share a file with bulk research data. A ledger pointed at the wrong
    file reads the book as FLAT and re-opens every position.
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._db_path = db_path
        path = str(resolve_live_db_path(db_path))
        self._database = SqliteDatabase(path)

    @property
    def db_path(self) -> str:
        """The resolved sqlite path this ledger is bound to (read-only)."""
        return str(self._database.database)

    @contextmanager
    def _write(self) -> Generator[None]:
        """A write: models bound to this ledger's db, then atomic."""
        with self._database.bind_ctx(_MODELS), self._database.atomic():
            yield

    def cycle_lease(self, scope: str = "") -> AbstractContextManager[None]:
        """Exclusive cross-process lease for ONE scope's cycle on this DB.

        Held for the cycle's duration so a cron overlap or a racing human run
        REFUSES to start rather than both placing off the same pre-order book.
        The lock is PER SCOPE (``<db>.<scope_tag>.cycle.lock``), so two adapters
        — or two configs — run CONCURRENTLY without blocking each other, while
        two cycles on the SAME scope still serialize. The kernel drops the flock
        on process exit, so a crashed run never wedges live trading; there is no
        TTL. Single host / local filesystem only (the caveat ``lease`` documents).
        """
        path = self._db_path if self._db_path is not None else resolve_live_db_path()
        tag = scope_tag(scope) if scope else "global"
        return file_lease(str(path), tag)


def config_hash(config: Mapping[str, object]) -> str:
    """Pure: sha256 of canonical JSON (sorted keys, no whitespace) -> hex.

    An AUDIT key only (which config revision placed what) — never an ownership
    filter, because a parameter edit would then orphan a live lot.
    """
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def _audit_of(row: LiveStrategy) -> StrategyAudit:
    return StrategyAudit(
        strategy_id=cast("str", row.strategy_id),
        scope=cast("str", row.scope),
        name=cast("str", row.name),
        created_at=_ts(cast("int | None", row.created_at)),
        last_cycle_at=_ts(cast("int | None", row.last_cycle_at)),
    )


def _model_to_execution(row: LiveExecution) -> ExecutionRecord:
    """Project a stored execution; ``symbol`` comes from its OWN column.

    The stored row carries no ``commission`` and no ``conid``: the conid is
    derived from a numeric lot id (``None`` for a sim lot) and the fee is
    recovered from the signed ``cash_delta`` via
    :func:`~src.live.pure_plan.commission_of`, the inverse of the cash rule.
    """
    position_id = cast("str", row.position_id)
    side = cast("str", row.side)
    qty = float(cast("float", row.qty))
    price = float(cast("float", row.price))
    cash_delta = float(cast("float", row.cash_delta))
    return ExecutionRecord(
        scope=cast("str", row.scope),
        execution_id=cast("str", row.execution_id),
        conid=_conid_of(position_id),
        position_id=position_id,
        symbol=cast("str", row.symbol),
        side=side,
        qty=qty,
        price=price,
        commission=commission_of(side, qty * price, cash_delta),
        cash_delta=cash_delta,
        ts=_ts(cast("int | None", row.ts)),
    )


def _conid_of(position_id: str) -> int | None:
    """The conid a lot id names, or ``None`` when it is not an IBKR conid.

    ``position_id`` is TEXT and carries either ``str(conid)`` (the IBKR
    executions book) or a sim lot id, so a non-numeric id is a legitimate sim
    value rather than an error; the book-row fold rejects it where one is
    required.
    """
    return int(position_id) if position_id.isdigit() else None
