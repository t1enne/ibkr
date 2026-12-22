"""Live domain types — the shared vocabulary between the live edges and the pure core.

One portfolio interface end to end: live reuses the backtest ``PortfolioState``
and ``Position`` (no parallel ``LivePortfolio``), so ``apply_fill`` /
``apply_fills`` / ``equity_of`` apply unchanged to a live book and ``reconcile``
depends only on the minimal :class:`PortfolioView` Protocol that
``PortfolioState`` satisfies structurally.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast, get_args

import pandas as pd

from src.bt.exchange import SimExchange
from src.bt.state import (
    ActionType,
    ExecutionParams,
    ExecutionParamsConfig,
    PortfolioState,
)
from src.bt.state import (
    PortfolioView as PortfolioView,  # noqa: PLC0414  # redundant alias marks the re-export
)

if TYPE_CHECKING:
    # Type-only: ``src.live.ledger`` imports this module, so a runtime import here
    # would close a cycle. Nothing in this module touches a ledger at runtime.
    from src.live.ledger import SqliteLedger

__all__ = [
    "AdapterBuildRequest",
    "BookRow",
    "BracketIntent",
    "Execution",
    "ExecutionRecord",
    "FreshnessCheck",
    "IntentGuardRequest",
    "SignalSpec",
    "SimCohort",
    "StrategyAudit",
    "StrategyBook",
    "is_ours",
    "synthetic_conid",
]
from src.bt.state.factories import create_execution_params
from src.exec.types import OrderSide, OrderType

#: Actions the screen can emit that require a live decision. ``flat`` is never
#: produced: absence of a signal is HOLD downstream.
SignalAction = Literal["long", "short", "close"]


def synthetic_conid(symbol: str) -> int:
    """A stable per-symbol conid: ``crc32(symbol) & 0x7fffffff``.

    A sim fill/book has no real conid, but the ``live_execution.conid`` column is
    NOT NULL and the JSON position rows are IBKR-shaped, so a symbol-keyed
    synthetic one fills both. ONE definition, shared by the sim store and the
    ledger, so the two cannot drift.
    """
    return zlib.crc32(symbol.encode()) & 0x7FFFFFFF


@dataclass(frozen=True)
class StrategyAudit:
    """One ``live_strategy`` audit row: which config revision wrote this scope.

    ``strategy_id`` is the config HASH (an audit key, never an ownership filter);
    ``created_at``/``last_cycle_at`` are the epoch-ms columns read back as UTC
    timestamps (``None`` when unwritten).
    """

    strategy_id: str
    scope: str
    name: str
    created_at: pd.Timestamp | None
    last_cycle_at: pd.Timestamp | None


@dataclass(frozen=True)
class ExecutionRecord:
    """One stored fill (``live_execution``) projected for the report.

    ``live_execution`` stores ``position_id`` but no symbol, so ``symbol`` is
    resolved from the scope's book rows (the lot's symbol, ``""`` when no row
    remains). ``ts`` is the fill's UTC instant.
    """

    scope: str
    execution_id: str
    #: ``None`` for a sim fill (a sim lot has no conid). IBKR rows derive it from
    #: the stored ``position_id``.
    conid: int | None
    symbol: str
    side: str
    qty: float
    price: float
    commission: float
    cash_delta: float
    ts: pd.Timestamp | None
    #: The lot this fill belongs to, in the BOOK's id space: ``str(conid)`` for an
    #: IBKR row, the sim lot's own minted id for a sim row. This is the fold key
    #: ``book_from_executions`` groups on; ``conid`` cannot serve (it is ``None``
    #: for every sim fill, which would merge a symbol's whole sim book into one lot).
    #: Last and defaulted so an existing caller that only knows the conid still
    #: constructs.
    position_id: str = ""


#: Which source produced a cost figure (plan §7.3). ``broker_executions`` is the
#: broker's own per-execution number (exact); ``modelled`` is the sim
#: ``CommissionModel`` approximation.
CostSource = Literal["broker_executions", "modelled"]


#: Absolute quantity below which a book lot is considered flat (float noise).
FLAT_QTY_EPS = 1e-9


@dataclass(frozen=True)
class Execution:
    """One broker execution: a single fill of a single order.

    Broker-agnostic by construction — an IBKR trade row or a sim fill parse into
    this shape, so the durable book layer never depends on one adapter package.
    """

    execution_id: str
    order_id: str
    order_ref: str
    conid: int
    symbol: str
    side: OrderSide
    qty: float
    price: float
    commission: float
    ts: pd.Timestamp
    #: The broker's per-execution reported account net (position) after this
    #: fill. Diagnostics only — the book is advanced by OUR fills, never by it.
    account_position: float | None = None


@dataclass(frozen=True)
class BookRow:
    """One scope-owned position keyed by conid; a closed one keeps ``closed_at``.

    ``qty`` is absolute; the side lives on ``side``. Re-apply protection is the
    ``StrategyBook.applied`` execution-id set, not anything on the row.
    """

    scope: str
    conid: int
    symbol: str
    side: str  # "long" | "short"
    qty: float
    entry_price: float
    opened_at: pd.Timestamp | None
    closed_at: pd.Timestamp | None
    stop_loss: float | None
    take_profit: float | None
    tag: str
    order_ref: str

    @property
    def is_open(self) -> bool:
        return self.closed_at is None and self.qty > FLAT_QTY_EPS


@dataclass(frozen=True)
class StrategyBook:
    """The durable rows for one scope plus the applied-execution watermark set.

    ``applied`` (execution ids already folded in) is what makes re-applying the
    trades window a no-op; it is stored per scope so two scopes never share a
    watermark.
    """

    rows: tuple[BookRow, ...] = ()
    applied: frozenset[str] = frozenset()


def is_ours(scope: str, execution: Execution) -> bool:
    """Ownership: the ref's scope segment equals ``scope_tag(scope)`` exactly.

    Delegates to :func:`identity.ref_is_tag` — the SINGLE ownership predicate
    the broker adoption, the protective legs and the pf report also use — so the
    trades attribution (this book-advancing seam) can never drift from the
    identity layer that mints the refs. The live ref is
    ``{scope_tag}-{key_token}-{bar_token}`` (or the legacy one-token
    ``{scope_tag}-{key_token}``), the tokens are dashless, so an exact match on
    the whole tag keeps scope ``momentum`` from claiming refs minted by
    ``momentum-v2`` / ``momentum-2``, and the non-collapsing tag keeps
    ``momentum_v2`` from claiming ``momentum-v2``'s.

    The import is deferred to call time: ``identity`` imports ``OrderIntent``
    from this module, so a top-level import here would close a cycle.
    """
    from src.exec.refs import scope_tag
    from src.live.identity import ref_is_tag

    return ref_is_tag(execution.order_ref, scope_tag(scope))


@dataclass(frozen=True)
class CostProvenance:
    """Which source produced each cost a live run reports (plan §7.3).

    A live run can MIX sources, so this names BOTH sides rather than a single
    tag: the IBKR read path books the broker's exact per-execution commission
    into cash/lots (``bookkeeping``), while order sizing still runs the sim
    commission model (``sizing``) — the broker does not report a fee for an
    order it has not filled yet. A ``sim`` run is modelled on both sides. Two
    explicit fields, never a lone "mixed" token, is what keeps the mix
    unambiguous.
    """

    bookkeeping: CostSource
    sizing: CostSource


#: The all-modelled provenance: a sim run books and sizes from the same model.
MODELLED_COST = CostProvenance(bookkeeping="modelled", sizing="modelled")


def cost_provenance(adapter: str) -> CostProvenance:
    """Cost provenance for the adapter that ran: broker-exact book on IBKR only."""
    if adapter == "ibkr":
        return CostProvenance(bookkeeping="broker_executions", sizing="modelled")
    return MODELLED_COST


@dataclass(frozen=True)
class PortfolioSnapshot:
    """A live broker read: the shared ``PortfolioState`` + when it was read.

    Live deliberately reuses ``PortfolioState``/``Position`` rather than a
    parallel ``LivePortfolio``: one portfolio interface end to end, so
    ``apply_fill`` / ``apply_fills`` / ``equity_of`` apply unchanged to a live
    book. ``as_of`` is the only live-only addition. ``trades`` /
    ``equity_curve`` may be empty on a live read.

    ``warnings`` are advisory read findings the operator should see (a malformed
    feed row, a scope book that disagrees with the account's own net). They are
    NEVER an unsafe condition: a shared account legitimately moves a conid that
    this scope does not own, so a warning must not fail a cycle.
    """

    portfolio: PortfolioState
    as_of: pd.Timestamp
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class LiveSignal:
    """Actionable intent from the screen (mirrors ``ScreenRow``, actionable only).

    ``qty`` is the row's executable share count: > 0 when the strategy sized
    its own open (``ctx.long(..., size=, size_mode=)``), ``0.0`` when the open
    is engine-sized. A ``0.0`` here means "unsized — size at reconcile".
    """

    symbol: str
    action: SignalAction
    score: float
    reasons: tuple[str, ...]
    signal_ts: pd.Timestamp | None
    price: float  # ref price (last close of the decision bar)
    qty: float  # absolute shares; 0.0 = unsized (size from config)
    #: The newest data bar this signal was decided on. It anchors the order cOID
    #: on the live path (``src.live.identity`` — the bar-scoped ref's bar token),
    #: so one decision bar = one attempt and the next bar mints a new ref (INV-2).
    bar_ts: pd.Timestamp | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    #: Target lot for a close, in the LIVE book's id space (conid). The screen
    #: bridge never sets it — a ``ScreenRow`` id is a backtest lot id, which
    #: matches no live lot; absent means "close the symbol's whole owned book".
    position_id: str | None = None
    tag: str = ""


@dataclass(frozen=True)
class OrderIntent:
    """A single order to submit, after reconciliation. Never a batch."""

    symbol: str
    action: ActionType  # long / short / close
    qty: float  # absolute shares, always > 0
    ref_price: float
    reason: str  # e.g. "open long (flat->long)" / "close all lots"
    position_id: str | None = None  # target lot for a close; None = whole symbol
    stop_loss: float | None = None
    take_profit: float | None = None
    tag: str = ""
    #: The decision bar this intent was derived from (see ``LiveSignal.bar_ts``).
    #: The broker cOID is BAR-SCOPED on it (``src.live.identity``): the same bar
    #: always mints the same ref (one attempt per bar), and the next bar mints a
    #: new one (INV-2). Also used for a DAY order's rollover check.
    decision_ts: pd.Timestamp | None = None
    #: The shared order vocabulary. Phase 3 places MKT only; an LMT intent is
    #: refused by the IBKR adapter until carry-over policy exists (phase 4).
    order_type: OrderType = OrderType.MKT
    #: On an OPEN, the scope's funded cash the sizer clamped the quantity against
    #: at decision time (the SAME ``PortfolioView.cash`` reconcile passed to
    #: ``sized_signal``). The IBKR edge re-checks the order notional against it,
    #: so it bounds the DECISION notional: a notional within the tolerance, the
    #: whole-share round-up, a funding close that never fills, and a mis-modelled
    #: commission are all outside what this bound can guarantee. ``None`` on a
    #: close, and on an open from a caller that cannot state it — the edge then
    #: refuses (fail-closed) rather than trading unbounded.
    cash_bound: float | None = None
    #: NEW (Step 2): a reduce child protecting a lot (one leg of an OCA bracket).
    #: Never keyed, never persisted locally, never minted by ``reconcile`` — a
    #: child is minted only after its entry is confirmed filled, so a STOP/LMT
    #: body is built for it and it is not confused with an entry intent.
    protective: bool = False
    #: NEW (Step 2): the LOT's side on a child minted from a confirmed entry
    #: (``F9``: a just-filled lot is not yet in the seeded book, so the child
    #: carries the side itself; ``None`` elsewhere). ONE meaning: the side of the
    #: lot being acted on (``order_side``/``is_buy_fill`` read it the same way);
    #: the wire's reduce BUY/SELL is derived from it, never carried inverted.
    position_side: ActionType | None = None


#: Every ``FeedError.kind`` a value may carry. The ONE definition: ``FeedError``
#: uses it directly and ``feed_error`` validates against it, so the set and the
#: Literal cannot drift apart.
FeedKind = Literal[
    "auth",
    "rate_limit",
    "transport",
    "bad_fixture",
    "stale_data",
    "rejected",
    "unfilled",
    "timeout",
    "unresolved",
    #: The account net and the ledger's booked exposure on a conid disagree: a
    #: fill we cannot see may be live (or our book is ahead of the account). An
    #: OPEN is refused rather than placed on top of an unexplained position. The
    #: same kind carries a refused CLOSE (the account net cannot absorb the
    #: reducing order), so the reducing side surfaces symmetrically.
    "divergence",
    #: An OPEN dropped by a STRUCTURAL cohort rule (no provable shared cash bound,
    #: or a scaled qty flooring to 0 shares) — distinct from a broker ``rejected``,
    #: which is genuine cash exhaustion for this bar and re-mints next cycle.
    "unfunded",
    #: A protective bracket that is not PROVEN resting (refused, unconfirmed, or
    #: absent from the wire for a levelled lot). The lot is NAKED and the cycle
    #: must exit 3 — never a silent ``rejected``-style exit 0 (F2).
    "unprotected",
]

#: Every ``FeedError.kind`` a value may carry, derived from the Literal above.
_FEED_KINDS = frozenset(get_args(FeedKind))


@dataclass(frozen=True)
class FeedError:
    """A typed edge failure (portfolio fetch / order placement / data staleness)."""

    kind: FeedKind
    message: str
    symbol: str | None = None
    #: Shares the order actually filled, when the edge knows the number (``None``
    #: when it does not). A partial fill is a normal outcome rather than a failure
    #: kind, so it travels here and is reported as a shortfall instead of living
    #: only inside ``message``.
    filled_qty: float | None = None


def feed_error(kind: str, message: str, symbol: str | None = None) -> FeedError:
    """Build a typed ``FeedError`` from a client ``ErrorKind`` (a validating identity).

    The client's kinds (``auth``/``rate_limit``/``transport``) are a subset of
    ``FeedError``'s, so this is the ONE definition of the mapping — previously
    duplicated in ``data.ibkr.gateway`` and ``adapters.ibkr.portfolio_source``.
    An unknown kind degrades to ``transport`` (never invent a kind the type
    forbids).

    ``filled_qty`` is NOT a parameter: an edge building a FAILURE never knows a
    share count (no call site passed one), so a site that does keeps
    ``FeedError(filled_qty=…)`` or ``replace(error, filled_qty=…)`` directly.
    """
    resolved = kind if kind in _FEED_KINDS else "transport"
    return FeedError(
        kind=cast("FeedKind", resolved),
        message=message,
        symbol=symbol,
    )


@dataclass(frozen=True)
class BracketIntent:
    """NEW (Step 2): one OCA reduce pair protecting an entry lot.

    ``position_id`` is the parent lot the pair protects; ``sl``/``tp`` are
    ABSOLUTE prices (the strategy's advisory levels); ``side`` is the reduce
    side (opposite of the entry); ``refs`` are the identity layer's two cOIDs.
    Can carry ONE leg (``sl=None`` or ``tp=None``) — the pair is only material
    when both legs ride the same OCA group.
    """

    symbol: str
    position_id: str
    sl: float | None
    tp: float | None
    qty: float
    side: ActionType
    refs: tuple[str, str]


@dataclass(frozen=True)
class LiveConfig:
    """Everything one live cycle needs, resolved from the strategy JSON."""

    strategy_type: str
    symbols: tuple[str, ...]
    initial_capital: float
    strategy_params: dict[str, object]  # screen strategy params; never mutated
    bars: tuple[str, ...]  # bars[0] = signal interval
    warmup: str  # screen warm-up window, e.g. "1y"
    commission: float | None = None  # optional flat override; None -> engine default
    # Execution friction mirroring StrategyConfig; the commission default lives
    # in ``src.exec.friction.resolve_commission`` (one truth for both paths).
    spread_bps: float = 5.0
    slippage_bps: float = 2.0
    # sizing (used only when a LiveSignal.qty == 0.0)
    size_mode: Literal["equity", "cash", "fixed"] = "equity"
    size: float = 0.0
    max_symbol_allocation: float = 1.0
    #: The config's ``name`` — the ``<config_name>`` scope segment.
    config_name: str = ""
    #: Default venue for the universe's symbols, named exactly as the data layer
    #: names it (``symbol.market`` / a universe's ``exchange``) — an IBKR exchange
    #: code such as ``BVME``. A symbol whose series key carries a venue suffix
    #: resolves against that suffix's venue instead, so a mixed universe works
    #: from one config. ``None`` is the historical US path: bare tickers routed
    #: the way they always were.
    exchange: str | None = None


def exec_params_of(config: LiveConfig) -> ExecutionParams:
    """The execution params a live cycle fills with, from its config.

    ONE construction, shared by ``reconcile``'s sizing book and the CLI's sim
    broker, so sizing and settlement agree byte-for-byte (finding L8).
    """
    return create_execution_params(
        ExecutionParamsConfig(
            spread_bps=config.spread_bps,
            slippage_bps=config.slippage_bps,
            fixed_commission=config.commission,
        )
    )


@dataclass(frozen=True)
class SignalSpec:
    """The fields of a live probe ``TradeSignal``, priced at ``price``.

    The ONE shape :func:`src.live.pure.trade_signal` accepts, so every edge that
    builds a probe signal (the sim/IBKR/eToro brokers, ``reconcile``'s sizing
    probe) states the same fields with the same defaults, and none can forget
    ``fill_at_next_open=False``. ``position_side`` is the side the fill acts on,
    feeding the friction lean of a close; opens are decided by ``action`` alone.
    """

    symbol: str
    action: ActionType
    price: float
    qty: float
    ts: pd.Timestamp
    reason: str = ""
    position_id: str | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    tag: str = ""
    position_side: ActionType | None = None


@dataclass(frozen=True)
class SimCohort:
    """The sim-exchange collaborators one cohort settles through.

    ``params`` prices each order and the cohort's commission; ``exchange`` is the
    shared atomic settler (the SAME primitive the backtest uses); ``log``
    receives each order's outcome line; ``ts`` is the cohort's instant (``None``
    = now, the live default).
    """

    params: ExecutionParams
    exchange: SimExchange
    log: Callable[[str], None]
    ts: pd.Timestamp | None = None


@dataclass(frozen=True)
class AdapterBuildRequest:
    """What EVERY adapter factory needs — everything but its own collaborators.

    Shared by ``resolve_adapter`` and all three factories, so a factory takes
    this plus at most its backend-specific extras (``client``, ``store``,
    ``data_db_path``) and no factory needs a fourth parameter. ``cfg`` is the
    strategy's resolved config; ``scope`` is the ownership key the adapter's
    ledger rows and cOIDs are keyed by; ``ledger`` is the cycle's sqlite seam;
    ``dry_run`` refuses placement at the adapter edge (defence in depth, not the
    primary guard); ``log`` is the broker's message seam; ``allow_oth`` lets the
    broker place outside trading hours (IBKR auto-confirms the prompt, eToro
    sends the request; sim ignores it).

    Defined HERE (not in ``adapter.py``) because the adapters must not import the
    module that imports their factories.
    """

    cfg: LiveConfig
    scope: str
    ledger: SqliteLedger
    dry_run: bool
    log: Callable[[str], None]
    allow_oth: bool = False


@dataclass(frozen=True)
class FreshnessCheck:
    """One staleness gate: which universe, how old is too old, and the clock.

    ``symbols`` is the tradeable universe; ``max_age_days <= 0`` disables the
    gate; ``now`` is the cycle clock (a naive value is read as UTC, never as
    local); ``db_path`` is the candle database the newest bar is read from
    (``None`` = the configured default).
    """

    symbols: tuple[str, ...]
    max_age_days: int
    now: pd.Timestamp
    db_path: str | Path | None = None


@dataclass(frozen=True)
class IntentGuardRequest:
    """The exposed-intent guard's inputs: stored vs new audit hash, and the book.

    ``existing_hash`` is the hash already stored on the scope's ``live_strategy``
    row (``None`` = never written); ``new_hash`` is the cycle's
    ``scope.config_hash``; ``exposed`` says the book holds open lots;
    ``removed_symbols`` are the config symbols dropped while their lots are open
    (unconditional refusal); ``accept`` is ``--accept-intent-change`` — it
    overrides a changed hash only, never a removal.
    """

    existing_hash: str | None
    new_hash: str
    exposed: bool
    removed_symbols: tuple[str, ...] = ()
    accept: bool = False
