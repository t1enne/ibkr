"""P2 etoro placement over a moving-state respx fake (captured shapes).

Goal/methodology: categories only (AGENTS §live tests) — fail-closed
pre-read (zero POST), resolver-closed opens on REAL captured metadata,
ambiguous POST settle (placed/unresolved, never re-POSTed), cohort scale
+ lone reject, close-by-pid under resolver failure, flip, dry-run,
pid-namespacing, and a happy open->ledger->close->flat round trip on a
temp sqlite ledger. The fake mutates served portfolio on POST (moving
state) and serves the P2-captured open-response shape; the fake's
metadata rows carry legacy tradability fields the redesigned Q5 gate no
longer consults (a seed-legal stored source + live anchors decide — pinned
against the real captured instruments.json in the adapter tests).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import pandas as pd
import pytest
from httpx import Request, Response

from src.bt.state import ActionType, PortfolioState, Position
from src.exec.types import OrderType
from src.live.adapters.etoro import adapter as etoro_adapter
from src.live.adapters.etoro.adapter import (
    DEMO_ENDPOINTS,
    EtoroAdapter,
    EtoroClient,
    EtoroError,
    build_etoro_adapter,
)
from src.live.adapters.etoro.seed import SeedRow
from src.live.adapters.etoro.tests.conftest import (
    BASE,
    CFG,
    AdapterOpts,
    EtoroEnv,
    MovingBroker,
    RecordingRouter,
    seed_broker_row,
    serve_portfolio,
)
from src.live.adopt import AdoptRow
from src.live.divergence import book_from_executions
from src.live.identity import OrderOutcome
from src.live.ledger import SqliteLedger
from src.live.result import Err, Ok
from src.live.tests.ledgers import live_ledger
from src.live.types import AdapterBuildRequest, OrderIntent

#: Whole module marked slow: every case builds a temp ledger + data DB and runs
#: a full place_cohort plan (~57ms each, 2.6s of `make check`). Same money-path
#: assertions, still run by `make test` / `pytest -q`.
pytestmark = [pytest.mark.asyncio, pytest.mark.slow]

SCOPE = "etoro_momo_breadth_div_us"


@pytest.fixture(autouse=True)
def _no_settle_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settle polls never sleep real time; tests pin read counts instead."""

    async def _noop(_seconds: float) -> None:
        return None

    monkeypatch.setattr(etoro_adapter, "_sleep", _noop)


#: ``_adapter``'s baseline: a live (non-dry) placement adapter over a fresh ledger.
_PLACEMENT_OPTS = AdapterOpts()


def _adapter(
    tmp_path: Path,
    data_db: Path,
    opts: AdapterOpts = _PLACEMENT_OPTS,
) -> EtoroAdapter:
    return build_etoro_adapter(
        AdapterBuildRequest(
            cfg=CFG,
            scope=SCOPE,
            ledger=live_ledger(tmp_path / "ledger.sqlite"),
            dry_run=opts.dry_run,
            log=lambda _m: None,
            allow_oth=opts.allow_oth,
        ),
        EtoroClient(public_key="PUB", user_key="USR"),
        data_db_path=data_db,
    )


def _book(cash: float = 100_000.0) -> PortfolioState:
    return PortfolioState(
        cash=cash, positions={}, trades=(), equity_curve=(), initial_capital=100_000.0
    )


@dataclass(frozen=True)
class _OpenSpec:
    """The order-shape knobs a placement test varies on a long open intent."""

    symbol: str = "SPY"
    qty: float = 1.0
    price: float = 500.0
    bound: float = 100_000.0


_OPEN = _OpenSpec()


def _open(spec: _OpenSpec = _OPEN) -> OrderIntent:
    return OrderIntent(
        symbol=spec.symbol,
        action=ActionType.long,
        qty=spec.qty,
        ref_price=spec.price,
        reason="open long",
        cash_bound=spec.bound,
        stop_loss=490.0,
        take_profit=520.0,
    )


def _short(spec: _OpenSpec = _OPEN) -> OrderIntent:
    return OrderIntent(
        symbol=spec.symbol,
        action=ActionType.short,
        qty=spec.qty,
        ref_price=spec.price,
        reason="open short",
        cash_bound=spec.bound,
    )


def _posts(router: RecordingRouter) -> list[Request]:
    return [r for r in router.posts if isinstance(r, Request)]


def _seed_spy(data_db: Path) -> None:
    # Q5 gate (§D.7): any seed-legal stored source passes when live anchors
    # agree; the live captured-metadata test below pins an anchor mismatch.
    seed_broker_row(data_db, SeedRow("etoro", "SPY", "3000", "capture:2026-12-13"))
    seed_broker_row(data_db, SeedRow("etoro", "QQQ", "3006", "capture:2026-12-13"))


async def test_live_captured_metadata_opens_fail_closed_no_post(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """Stored id disagrees with the live captured search => open Err at the
    Q5 gate, 0 POSTs."""
    seed_broker_row(data_db, SeedRow("etoro", "SPY", "999", "search:2026-12-13"))
    seed_broker_row(data_db, SeedRow("etoro", "QQQ", "3006", "capture:2026-12-13"))
    serve_portfolio(router)
    from src.live.adapters.etoro.tests.conftest import serve_search_and_instruments

    serve_search_and_instruments(router)
    adapter = _adapter(tmp_path, data_db)
    result = await adapter.place_cohort(_book(), (_open(),))
    assert isinstance(result, Ok)
    assert result.value[0].ok is False
    assert result.value[0].error_kind == "rejected"
    assert router.posts == []


async def test_failed_preread_zero_posts(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    router.get(f"{BASE}/trading/info/demo/portfolio").mock(return_value=Response(500))
    adapter = _adapter(tmp_path, data_db)
    result = await adapter.place_cohort(_book(), (_open(),))
    assert isinstance(result, Err)
    assert router.posts == []


async def test_dry_run_zero_posts(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    broker = MovingBroker()
    broker.install(router)
    _seed_spy(data_db)
    adapter = _adapter(tmp_path, data_db, replace(_PLACEMENT_OPTS, dry_run=True))
    result = await adapter.place_cohort(_book(), (_open(),))
    assert isinstance(result, Err)
    assert router.posts == []
    assert broker.positions == []


async def test_happy_open_close_round_trip_ledger(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    broker = MovingBroker()
    broker.install(router)
    _seed_spy(data_db)
    adapter = _adapter(tmp_path, data_db)
    ledger = adapter.ledger
    opened = await adapter.place_cohort(_book(), (_open(_OpenSpec(qty=2.0)),))
    assert isinstance(opened, Ok)
    row = opened.value[0]
    assert row.ok and row.position_id == "etoro:920000001"
    assert row.filled_qty == 2.0
    now = pd.Timestamp.now(tz="UTC")
    ledger.record_results(SCOPE, opened.value, now)
    book = book_from_executions(ledger.executions_of(SCOPE))
    assert set(book.positions) == {"SPY"}
    close = OrderIntent(
        symbol="SPY",
        action=ActionType.close,
        qty=2.0,
        ref_price=500.0,
        reason="close",
        position_id=row.position_id,
    )
    closed = await adapter.place_cohort(book, (close,))
    assert isinstance(closed, Ok) and closed.value[0].ok
    # Modelled close price: captured-rates bid for closing a long (510), never entry 500.
    assert closed.value[0].fill is not None
    assert closed.value[0].fill.executed_price == 510.0
    ledger.record_results(SCOPE, closed.value, now)
    final = book_from_executions(ledger.executions_of(SCOPE))
    assert final.positions == {}
    assert broker.positions == []
    # Ledger cash arithmetic: -1000 open notional -1.06 costs +2*510 modelled close.
    executions = ledger.executions_of(SCOPE)
    assert 100_000.0 + sum(e.cash_delta for e in executions) == pytest.approx(
        100_000.0 - 1000.0 - 1.06 + 1020.0
    )


@pytest.mark.parametrize("mode", ["ambiguous_fill", "ambiguous_none"])
async def test_ambiguous_post_settles_no_retry(
    env: EtoroEnv,
    mode: str,
) -> None:
    tmp_path, data_db, router = env.tmp_path, env.data_db, env.router
    broker = MovingBroker(post_mode=mode)
    broker.install(router)
    _seed_spy(data_db)
    adapter = _adapter(tmp_path, data_db)
    result = await adapter.place_cohort(_book(), (_open(),))
    assert isinstance(result, Ok)
    row = result.value[0]
    posts = [p for p in _posts(router) if p.method == "POST"]
    assert len(posts) == 1  # never re-POSTed same cycle
    if mode == "ambiguous_fill":
        assert row.ok and row.position_id == "etoro:920000001"
    else:
        assert not row.ok and row.outcome is OrderOutcome.UNRESOLVED


async def test_queued_closed_market_open_unresolved(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    broker = MovingBroker(post_mode="queue")
    broker.install(router)
    _seed_spy(data_db)
    adapter = _adapter(tmp_path, data_db)
    result = await adapter.place_cohort(_book(), (_open(),))
    assert isinstance(result, Ok)
    assert result.value[0].outcome is OrderOutcome.UNRESOLVED
    assert broker.positions == [] and len(broker.queued) == 1
    # Queued match stops phase-1 polling: pre-read + initial settle read only.
    assert broker.portfolio_reads == 2


async def test_queued_closed_market_open_pending_with_allow_oth(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """With --allow-oth a closed-market queued open is accepted PENDING.

    Safety: no fill claimed (fill None, no position_id), exactly one POST, and a
    next cycle over the same queued state is PENDING again with zero POSTs.
    """
    broker = MovingBroker(post_mode="queue")
    broker.install(router)
    _seed_spy(data_db)
    adapter = _adapter(tmp_path, data_db, replace(_PLACEMENT_OPTS, allow_oth=True))
    result = await adapter.place_cohort(_book(), (_open(),))
    assert isinstance(result, Ok)
    row = result.value[0]
    assert row.ok is True
    assert row.outcome is OrderOutcome.PENDING
    assert row.fill is None and row.position_id is None
    assert row.filled_qty == 0.0 and row.error_kind is None
    assert "410000001" in row.message
    assert broker.positions == [] and len(broker.queued) == 1
    assert len(_posts_only(router)) == 1

    again = await adapter.place_cohort(_book(), (_open(),))
    assert isinstance(again, Ok)
    assert again.value[0].outcome is OrderOutcome.PENDING
    assert "410000001" in again.value[0].message
    assert len(_posts_only(router)) == 1  # no second POST across the next cycle


async def test_settle_poll_delayed_visibility_finds_lot(
    tmp_path: Path,
    data_db: Path,
    router: RecordingRouter,
) -> None:
    """Flat on the first 2 settle reads, lot on the 3rd => PLACED, 1 POST."""
    broker = MovingBroker()
    broker.flat_reads_after_open = 2
    broker.install(router)
    _seed_spy(data_db)
    adapter = _adapter(tmp_path, data_db)
    result = await adapter.place_cohort(_book(), (_open(),))
    assert isinstance(result, Ok)
    assert result.value[0].ok and result.value[0].position_id == "etoro:920000001"
    assert len([p for p in _posts(router) if p.method == "POST"]) == 1


async def test_settle_poll_exhausted_unresolved_no_repost(
    tmp_path: Path,
    data_db: Path,
    router: RecordingRouter,
) -> None:
    """Always flat across the whole poll => UNRESOLVED, exactly 1 POST ever."""
    broker = MovingBroker(post_mode="ambiguous_none")
    broker.install(router)
    _seed_spy(data_db)
    adapter = _adapter(tmp_path, data_db)
    result = await adapter.place_cohort(_book(), (_open(),))
    assert isinstance(result, Ok)
    row = result.value[0]
    assert not row.ok and row.outcome is OrderOutcome.UNRESOLVED
    assert len([p for p in _posts(router) if p.method == "POST"]) == 1
    # pre-read + 5 reconcile reads (immediate + one per backoff delay), all GETs.
    assert len(etoro_adapter._RECONCILE_BACKOFF_S) + 1 == 5
    assert broker.portfolio_reads == 1 + 1 + len(etoro_adapter._RECONCILE_BACKOFF_S)


async def test_armed_settle_delayed_attach_books_placed(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """Lot visible first, inline SL/TP on a later read => PLACED, 1 POST, booked."""
    broker = MovingBroker()
    broker.attach_lag_reads = 2
    broker.install(router)
    _seed_spy(data_db)
    adapter = _adapter(tmp_path, data_db)
    result = await adapter.place_cohort(_book(), (_open(),))
    assert isinstance(result, Ok)
    row = result.value[0]
    assert row.ok and row.outcome is not OrderOutcome.UNPROTECTED
    assert row.position_id == "etoro:920000001" and row.filled_qty == 1.0
    assert row.fill is not None
    assert len(_posts_only(router)) == 1  # never re-POSTed across the attach poll
    adapter.ledger.record_results(SCOPE, result.value, pd.Timestamp.now(tz="UTC"))
    booked = book_from_executions(adapter.ledger.executions_of(SCOPE))
    assert set(booked.positions) == {"SPY"}
    lot = booked.positions["SPY"][0]
    assert lot.position_id == row.position_id and lot.qty == 1.0
    assert booked.cash < 100_000.0  # the fill's notional booked against cash


async def test_armed_settle_read_failure_mid_poll_recovers(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """A failed reconcile read changes nothing: attempt continues, then PLACED."""
    broker = MovingBroker()
    broker.attach_lag_reads = 1
    broker.next_statuses = [200, 200, 500, 200]
    broker.install(router)
    _seed_spy(data_db)
    adapter = _adapter(tmp_path, data_db)
    result = await adapter.place_cohort(_book(), (_open(),))
    assert isinstance(result, Ok)
    row = result.value[0]
    assert row.ok and row.position_id == "etoro:920000001" and row.fill is not None
    assert len(_posts_only(router)) == 1
    assert broker.portfolio_reads == 4  # pre-read, attempt, failed, recovered


async def test_reconcile_all_reads_fail_unresolved(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """All five reconcile reads fail => UNRESOLVED, never re-POSTed."""
    broker = MovingBroker()
    broker.next_statuses = [200, 500, 500, 500, 500, 500]
    broker.install(router)
    _seed_spy(data_db)
    result = await _adapter(tmp_path, data_db).place_cohort(_book(), (_open(),))
    assert isinstance(result, Ok)
    row = result.value[0]
    assert not row.ok and row.outcome is OrderOutcome.UNRESOLVED
    assert row.fill is None and row.position_id is None
    assert len(_posts_only(router)) == 1
    assert broker.portfolio_reads == 1 + 1 + len(etoro_adapter._RECONCILE_BACKOFF_S)


async def test_batch_opens_single_reconcile_delayed_attach(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """All opens POST first; ONE reconcile pass settles both after attach."""
    broker = MovingBroker()
    broker.attach_lag_reads = 1
    broker.install(router)
    _seed_spy(data_db)
    adapter = _adapter(tmp_path, data_db)
    intents = (_open(), _open(_OpenSpec(symbol="QQQ")))
    result = await adapter.place_cohort(_book(), intents)
    assert isinstance(result, Ok)
    rows = result.value
    assert [r.ok for r in rows] == [True, True]
    assert len({r.position_id for r in rows}) == 2
    assert len(_posts_only(router)) == 2  # one POST each, never re-POSTed
    # Both POSTs saw only the pre-read (1): no settle read between them.
    assert broker.post_read_counts == [1, 1]
    # pre-read + attempt-1 read (lagged) + attempt-2 read (attached) = 3.
    assert broker.portfolio_reads == 3


async def test_batch_opens_adjudicates_each_leg(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """One batch, per-leg verdicts: unarmed leg PLACED, unattached armed leg
    UNPROTECTED after the 5-attempt budget."""
    broker = MovingBroker()
    broker.attach_rates = False
    broker.install(router)
    _seed_spy(data_db)
    intents = (_short(), _open(_OpenSpec(symbol="QQQ")))
    result = await _adapter(tmp_path, data_db).place_cohort(_book(), intents)
    assert isinstance(result, Ok)
    unarmed, armed = result.value
    assert unarmed.ok and unarmed.position_id == "etoro:920000001"
    assert armed.outcome is OrderOutcome.UNPROTECTED
    assert armed.position_id == "etoro:920000002" and armed.fill is not None
    assert len(_posts_only(router)) == 2
    assert broker.post_read_counts == [1, 1]
    assert broker.portfolio_reads == 1 + 1 + len(etoro_adapter._RECONCILE_BACKOFF_S)


async def test_armed_short_settle_delayed_attach_books_placed(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """Armed SHORT uses the same attach poll: delayed SL/TP => PLACED."""
    broker = MovingBroker()
    broker.attach_lag_reads = 1
    broker.install(router)
    _seed_spy(data_db)
    intent = replace(_short(), stop_loss=530.0, take_profit=470.0)
    result = await _adapter(tmp_path, data_db).place_cohort(_book(), (intent,))
    assert isinstance(result, Ok)
    row = result.value[0]
    assert row.ok and row.position_id == "etoro:920000001" and row.filled_qty == 1.0
    assert len(_posts_only(router)) == 1
    assert broker.positions[0]["isBuy"] is False


async def test_close_by_pid_with_resolver_down(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """Search 500 blocks opens, never exits: close still POSTs by pid."""
    broker = MovingBroker(search_status=500)
    broker.install(router)
    _seed_spy(data_db)
    broker.positions.append(
        {
            "positionID": 920000009,
            "instrumentID": 3000,
            "isBuy": True,
            "amount": 1000.0,
            "leverage": 1,
            "openRate": 500.0,
            "units": 2.0,
            "takeProfitRate": 520.0,
            "stopLossRate": 490.0,
        }
    )
    adapter = _adapter(tmp_path, data_db)
    from src.bt.state import Position

    lot = Position(
        symbol="SPY",
        qty=2.0,
        entry_price=500.0,
        entry_time=pd.Timestamp.now(tz="UTC"),
        stop_loss=490.0,
        take_profit=520.0,
        last_price=500.0,
        type=ActionType.long,
        position_id="etoro:920000009",
    )
    book = PortfolioState(
        cash=1.0,
        positions={"SPY": (lot,)},
        trades=(),
        equity_curve=(),
        initial_capital=1.0,
    )
    close = OrderIntent(
        symbol="SPY",
        action=ActionType.close,
        qty=2.0,
        ref_price=500.0,
        reason="close",
        position_id="etoro:920000009",
    )
    blocked_open = _open(_OpenSpec(symbol="QQQ", qty=1.0))
    result = await adapter.place_cohort(book, (close, blocked_open))
    assert isinstance(result, Ok)
    by_symbol = {r.intent.symbol: r for r in result.value}
    assert by_symbol["SPY"].ok  # close landed despite resolver 500
    assert not by_symbol["QQQ"].ok  # open blocked, no POST for it
    assert broker.positions == []
    posts = [p for p in _posts(router) if p.method == "POST"]
    assert len(posts) == 1 and posts[0].url.path.endswith("/920000009")


async def test_cohort_scale_and_lone_reject(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    broker = MovingBroker()
    broker.install(router)
    _seed_spy(data_db)
    adapter = _adapter(tmp_path, data_db)
    # Two opens over one shared bound: scaled by cohort_cash_scale.
    a = _open(_OpenSpec("SPY", qty=100.0, price=500.0, bound=10_000.0))
    b = _open(_OpenSpec("QQQ", qty=100.0, price=500.0, bound=10_000.0))
    result = await adapter.place_cohort(_book(cash=10_000.0), (a, b))
    assert isinstance(result, Ok)
    assert all(r.ok for r in result.value)
    qtys = sorted(
        float(p["units"])
        for p in broker.positions
        if isinstance(p["units"], (int, float))
    )
    assert qtys[0] < 100.0 and qtys[0] == qtys[1]  # equal scale, floored 4dp
    # Lone open over its bound: refused, no POST.
    lone = await adapter.place_cohort(
        _book(), (_open(_OpenSpec("SPY", qty=100.0, bound=1_000.0)),)
    )
    assert isinstance(lone, Ok) and not lone.value[0].ok
    assert len([p for p in _posts(router) if p.method == "POST"]) == 2


async def test_flip_close_then_open_same_symbol(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    broker = MovingBroker()
    broker.install(router)
    _seed_spy(data_db)
    broker.positions.append(
        {
            "positionID": 920000020,
            "instrumentID": 3000,
            "isBuy": True,
            "amount": 1000.0,
            "leverage": 1,
            "openRate": 500.0,
            "units": 2.0,
            "takeProfitRate": 0.0,
            "stopLossRate": 0.0,
        }
    )
    from src.bt.state import Position

    lot = Position(
        symbol="SPY",
        qty=2.0,
        entry_price=500.0,
        entry_time=pd.Timestamp.now(tz="UTC"),
        stop_loss=None,
        take_profit=None,
        last_price=500.0,
        type=ActionType.long,
        position_id="etoro:920000020",
    )
    book = PortfolioState(
        cash=1.0,
        positions={"SPY": (lot,)},
        trades=(),
        equity_curve=(),
        initial_capital=1.0,
    )
    close = OrderIntent(
        symbol="SPY",
        action=ActionType.close,
        qty=2.0,
        ref_price=500.0,
        reason="flip close",
        position_id="etoro:920000020",
    )
    result = await _adapter(tmp_path, data_db).place_cohort(book, (close, _open()))
    assert isinstance(result, Ok)
    assert all(r.ok for r in result.value)
    assert [p["positionID"] for p in broker.positions] == [920000001]


async def test_cancel_market_open_by_order_id(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    broker = MovingBroker(post_mode="queue")
    broker.install(router)
    _seed_spy(data_db)
    broker.queued.append(
        {
            "orderID": 410000777,
            "instrumentID": 3000,
            "isBuy": True,
            "amountInUnits": 1.0,
            "amount": 500.0,
            "totalExternalCosts": 1.0,
        }
    )
    adapter = _adapter(tmp_path, data_db)
    result = await adapter.cancel_order("410000777")
    assert isinstance(result, Ok)
    assert broker.queued == []


def _lot(pid: str, qty: float = 2.0, symbol: str = "SPY") -> Position:
    return Position(
        symbol=symbol,
        qty=qty,
        entry_price=500.0,
        entry_time=pd.Timestamp.now(tz="UTC"),
        stop_loss=490.0,
        take_profit=520.0,
        last_price=500.0,
        type=ActionType.long,
        position_id=pid,
    )


def _book_with(lot: Position) -> PortfolioState:
    return PortfolioState(
        cash=1.0,
        positions={lot.symbol: (lot,)},
        trades=(),
        equity_curve=(),
        initial_capital=1.0,
    )


def _broker_pos(pid: int, units: float = 2.0, iid: int = 3000) -> dict[str, object]:
    return {
        "positionID": pid,
        "instrumentID": iid,
        "isBuy": True,
        "amount": units * 500.0,
        "leverage": 1,
        "openRate": 500.0,
        "units": units,
        "takeProfitRate": 520.0,
        "stopLossRate": 490.0,
    }


def _posts_only(router: RecordingRouter) -> list[Request]:
    return [p for p in _posts(router) if p.method == "POST"]


def _seed_lot(ledger: SqliteLedger, scope: str, lot_key: str) -> None:
    """Book one OPEN SPY lot (2 units at 500) into *scope*'s fill fold."""
    ledger.adopt_executions(
        scope,
        (
            AdoptRow(
                symbol="SPY",
                lot_key=lot_key,
                side="BUY",
                qty=2.0,
                price=500.0,
                cash_delta=-1000.0,
                execution_id=f"seed-{scope}-{lot_key}",
            ),
        ),
    )


async def test_open_guard_accounts_for_a_sibling_scopes_lot(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """R: two eToro scopes on one instrument, account net == sum -> the open lands.

    Mutation: sum only THIS scope's booked lots (or compare the account against
    the scope's own book) -> the sibling's lot reads as unexplained and the open
    is refused with DIVERGENCE.
    """
    broker = MovingBroker()
    broker.install(router)
    _seed_spy(data_db)
    broker.positions.extend((_broker_pos(910000001), _broker_pos(910000002)))
    adapter = _adapter(tmp_path, data_db)
    _seed_lot(adapter.ledger, SCOPE, "etoro:910000001")
    _seed_lot(adapter.ledger, "etoro_sibling_bbbb2222", "etoro:910000002")

    result = await adapter.place_cohort(_book(), (_open(),))

    assert isinstance(result, Ok)
    assert result.value[0].ok, result.value[0].message
    assert len(_posts_only(router)) == 1


async def test_open_guard_refuses_a_humans_extra_lot_on_the_same_instrument(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """R: our booked lot is explained, a human's extra pid on SPY is not.

    The account holds our pid AND a manual one, so the residual is the human's
    lot: the open must still refuse with DIVERGENCE and POST nothing.
    Mutation: drop the residual check and the open is sent on top of it.
    """
    broker = MovingBroker()
    broker.install(router)
    _seed_spy(data_db)
    broker.positions.extend((_broker_pos(910000001), _broker_pos(910000099)))
    adapter = _adapter(tmp_path, data_db)
    _seed_lot(adapter.ledger, SCOPE, "etoro:910000001")

    result = await adapter.place_cohort(_book(), (_open(),))

    assert isinstance(result, Ok)
    assert result.value[0].outcome is OrderOutcome.DIVERGENCE
    assert _posts_only(router) == []


async def test_open_guard_divergence_refuses_zero_posts(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    broker = MovingBroker()
    broker.install(router)
    _seed_spy(data_db)
    broker.positions.append(_broker_pos(920000030))  # broker net 2 vs book 0
    result = await _adapter(tmp_path, data_db).place_cohort(_book(), (_open(),))
    assert isinstance(result, Ok)
    assert result.value[0].outcome is OrderOutcome.DIVERGENCE
    assert _posts_only(router) == []


async def test_close_guard_foreign_pid_refuses_zero_posts(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    broker = MovingBroker()
    broker.install(router)
    _seed_spy(data_db)
    broker.positions.append(_broker_pos(920000031))
    close = OrderIntent(
        symbol="SPY",
        action=ActionType.close,
        qty=2.0,
        ref_price=500.0,
        reason="close foreign",
        position_id="etoro:920000031",  # live pid, but not owned by this book
    )
    result = await _adapter(tmp_path, data_db).place_cohort(_book(), (close,))
    assert isinstance(result, Ok) and not result.value[0].ok
    assert _posts_only(router) == []


@pytest.mark.parametrize("pid", ["920000032", 920000032])
async def test_close_guard_unprefixed_pid_fails_closed(
    env: EtoroEnv,
    pid: object,
) -> None:
    tmp_path, data_db, router = env.tmp_path, env.data_db, env.router
    broker = MovingBroker()
    broker.install(router)
    _seed_spy(data_db)
    broker.positions.append(_broker_pos(920000032))
    close = OrderIntent(
        symbol="SPY",
        action=ActionType.close,
        qty=2.0,
        ref_price=500.0,
        reason="close bare pid",
        position_id=cast(str, pid),
    )
    book = _book_with(_lot(cast(str, pid)))
    result = await _adapter(tmp_path, data_db).place_cohort(book, (close,))
    assert isinstance(result, Ok) and not result.value[0].ok
    assert _posts_only(router) == []


@pytest.mark.parametrize(
    "intent",
    [
        replace(_open(), order_type=OrderType.LMT),
        replace(_open(), protective=True),
    ],
    ids=["lmt", "protective"],
)
async def test_validate_refusals_zero_posts(
    env: EtoroEnv,
    intent: OrderIntent,
) -> None:
    tmp_path, data_db, router = env.tmp_path, env.data_db, env.router
    broker = MovingBroker()
    broker.install(router)
    _seed_spy(data_db)
    result = await _adapter(tmp_path, data_db).place_cohort(_book(), (intent,))
    assert isinstance(result, Ok) and not result.value[0].ok
    assert result.value[0].outcome is OrderOutcome.REJECTED
    assert _posts_only(router) == []


async def test_short_missing_cash_bound_rejected_zero_posts(env: EtoroEnv) -> None:
    tmp_path, data_db, router = env.tmp_path, env.data_db, env.router
    broker = MovingBroker()
    broker.install(router)
    _seed_spy(data_db)
    result = await _adapter(tmp_path, data_db).place_cohort(
        _book(), (replace(_short(), cash_bound=None),)
    )
    assert isinstance(result, Ok) and not result.value[0].ok
    assert result.value[0].outcome is OrderOutcome.REJECTED
    assert "cash_bound" in result.value[0].message
    assert _posts_only(router) == []


@pytest.mark.parametrize(
    "meta",
    [None, (False, False), (True, True)],
    ids=["absent-flags", "buy-disabled", "delisted"],
)
async def test_short_metadata_gate_refuses_zero_posts(
    env: EtoroEnv,
    meta: tuple[bool, bool] | None,
) -> None:
    tmp_path, data_db, router = env.tmp_path, env.data_db, env.router
    broker = MovingBroker()
    broker.short_meta["SPY"] = meta
    broker.install(router)
    _seed_spy(data_db)
    result = await _adapter(tmp_path, data_db).place_cohort(_book(), (_short(),))
    assert isinstance(result, Ok) and not result.value[0].ok
    assert result.value[0].outcome is OrderOutcome.REJECTED
    assert "short" in result.value[0].message
    assert _posts_only(router) == []


async def test_short_metadata_read_failure_refuses_zero_posts(
    env: EtoroEnv,
) -> None:
    tmp_path, data_db, router = env.tmp_path, env.data_db, env.router
    broker = MovingBroker()
    broker.metadata_status = 500
    broker.install(router)
    _seed_spy(data_db)
    result = await _adapter(tmp_path, data_db).place_cohort(_book(), (_short(),))
    assert isinstance(result, Ok) and not result.value[0].ok
    assert result.value[0].outcome is OrderOutcome.REJECTED
    assert "short metadata read failed" in result.value[0].message
    assert _posts_only(router) == []


async def test_open_wire_body_exact_keys_unarmed(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    broker = MovingBroker()
    broker.install(router)
    _seed_spy(data_db)
    intent = replace(_open(), stop_loss=None, take_profit=None)
    result = await _adapter(tmp_path, data_db).place_cohort(_book(), (intent,))
    assert isinstance(result, Ok) and result.value[0].ok
    posts = _posts_only(router)
    assert len(posts) == 1
    body = json.loads(posts[0].content.decode())
    assert set(body) == {"InstrumentID", "IsBuy", "Leverage", "AmountInUnits"}
    assert body["Leverage"] == 1


async def test_short_unarmed_wire_body_exact_keys(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    broker = MovingBroker()
    broker.install(router)
    _seed_spy(data_db)
    result = await _adapter(tmp_path, data_db).place_cohort(_book(), (_short(),))
    assert isinstance(result, Ok)
    row = result.value[0]
    assert row.ok and row.position_id == "etoro:920000001" and row.filled_qty == 1.0
    posts = _posts_only(router)
    assert len(posts) == 1
    body = json.loads(posts[0].content.decode())
    assert set(body) == {"InstrumentID", "IsBuy", "Leverage", "AmountInUnits"}
    assert body["IsBuy"] is False and body["Leverage"] == 1
    assert body["AmountInUnits"] == 1.0 and body["InstrumentID"] == 3000
    assert broker.positions[0]["isBuy"] is False


async def test_short_armed_inline_sl_tp_body_and_settle(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    broker = MovingBroker()
    broker.install(router)
    _seed_spy(data_db)
    intent = replace(_short(), stop_loss=530.0, take_profit=470.0)
    result = await _adapter(tmp_path, data_db).place_cohort(_book(), (intent,))
    assert isinstance(result, Ok) and result.value[0].ok
    body = json.loads(_posts_only(router)[0].content.decode())
    assert body["IsBuy"] is False
    assert body["StopLossRate"] == 530.0 and body["TakeProfitRate"] == 470.0
    pos = broker.positions[0]
    assert pos["isBuy"] is False
    assert pos["stopLossRate"] == 530.0 and pos["takeProfitRate"] == 470.0


async def test_short_queued_unresolved_no_fill(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    broker = MovingBroker(post_mode="queue")
    broker.install(router)
    _seed_spy(data_db)
    result = await _adapter(tmp_path, data_db).place_cohort(_book(), (_short(),))
    assert isinstance(result, Ok)
    row = result.value[0]
    assert not row.ok and row.outcome is OrderOutcome.UNRESOLVED
    assert row.fill is None and row.position_id is None
    assert broker.positions == [] and broker.queued[0]["isBuy"] is False
    assert len(_posts_only(router)) == 1


async def test_short_queued_pending_with_allow_oth(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    broker = MovingBroker(post_mode="queue")
    broker.install(router)
    _seed_spy(data_db)
    adapter = _adapter(tmp_path, data_db, replace(_PLACEMENT_OPTS, allow_oth=True))
    result = await adapter.place_cohort(_book(), (_short(),))
    assert isinstance(result, Ok)
    row = result.value[0]
    assert row.ok is True and row.outcome is OrderOutcome.PENDING
    assert row.fill is None and row.position_id is None and row.filled_qty == 0.0
    assert broker.queued[0]["isBuy"] is False
    assert len(_posts_only(router)) == 1
    again = await adapter.place_cohort(_book(), (_short(),))
    assert isinstance(again, Ok) and again.value[0].outcome is OrderOutcome.PENDING
    assert len(_posts_only(router)) == 1


async def test_short_broker_reject_is_rejected_no_fill(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    broker = MovingBroker(post_mode="reject")
    broker.install(router)
    _seed_spy(data_db)
    result = await _adapter(tmp_path, data_db).place_cohort(_book(), (_short(),))
    assert isinstance(result, Ok)
    row = result.value[0]
    assert not row.ok and row.outcome is OrderOutcome.REJECTED
    assert row.fill is None and row.position_id is None
    assert row.error_kind == "rejected"
    assert broker.positions == [] and broker.queued == []
    assert len(_posts_only(router)) == 1


@pytest.mark.parametrize(
    "mode,placed",
    [("ambiguous_fill", True), ("ambiguous_none", False)],
    ids=["settled-fill", "settled-unresolved"],
)
async def test_short_ambiguous_settles_no_retry(
    env: EtoroEnv,
    mode: str,
    placed: bool,
) -> None:
    tmp_path, data_db, router = env.tmp_path, env.data_db, env.router
    broker = MovingBroker(post_mode=mode)
    broker.install(router)
    _seed_spy(data_db)
    result = await _adapter(tmp_path, data_db).place_cohort(_book(), (_short(),))
    assert isinstance(result, Ok)
    row = result.value[0]
    assert len(_posts_only(router)) == 1
    if placed:
        assert row.ok and row.position_id == "etoro:920000001"
        assert row.filled_qty == 1.0 and broker.positions[0]["isBuy"] is False
    else:
        assert not row.ok and row.outcome is OrderOutcome.UNRESOLVED
        assert row.fill is None and broker.positions == []


async def test_short_open_close_by_pid_round_trip_ledger(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    broker = MovingBroker()
    broker.install(router)
    _seed_spy(data_db)
    adapter = _adapter(tmp_path, data_db)
    ledger = adapter.ledger
    opened = await adapter.place_cohort(_book(), (_short(_OpenSpec(qty=2.0)),))
    assert isinstance(opened, Ok)
    row = opened.value[0]
    assert row.ok and row.position_id == "etoro:920000001"
    ledger.record_results(SCOPE, opened.value, pd.Timestamp.now(tz="UTC"))
    book = book_from_executions(ledger.executions_of(SCOPE))
    (lot,) = book.positions["SPY"]
    assert lot.type is ActionType.short and lot.position_id == row.position_id
    close = OrderIntent(
        symbol="SPY",
        action=ActionType.close,
        qty=2.0,
        ref_price=500.0,
        reason="close short",
        position_id=row.position_id,
    )
    closed = await adapter.place_cohort(book, (close,))
    assert isinstance(closed, Ok) and closed.value[0].ok
    assert closed.value[0].fill is not None
    assert closed.value[0].fill.executed_price == 511.0
    ledger.record_results(SCOPE, closed.value, pd.Timestamp.now(tz="UTC"))
    final = book_from_executions(ledger.executions_of(SCOPE))
    assert final.positions == {} and broker.positions == []


async def test_partial_units_books_actual_no_topup(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    broker = MovingBroker(post_mode="partial")
    broker.install(router)
    _seed_spy(data_db)
    result = await _adapter(tmp_path, data_db).place_cohort(
        _book(), (_open(_OpenSpec(qty=2.0)),)
    )
    assert isinstance(result, Ok)
    assert result.value[0].ok and result.value[0].filled_qty == 1.0
    assert len(_posts_only(router)) == 1


async def test_scale_to_zero_unfunded(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    broker = MovingBroker()
    broker.install(router)
    _seed_spy(data_db)
    # The shared bound must cover the ~0.0100 commission reserve (two 0.001-qty
    # legs under the IBKR fixed cap) yet scale below 0.1 so the 4dp floor zeroes
    # each 0.001 qty; 0.05 leaves margin on both sides.
    a = _open(_OpenSpec("SPY", qty=0.001, price=500.0, bound=0.05))
    b = _open(_OpenSpec("QQQ", qty=0.001, price=500.0, bound=0.05))
    result = await _adapter(tmp_path, data_db).place_cohort(_book(), (a, b))
    assert isinstance(result, Ok)
    assert all(r.outcome is OrderOutcome.UNFUNDED for r in result.value)
    assert _posts_only(router) == []


async def test_close_fail_drops_opens(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    broker = MovingBroker()
    broker.install(router)
    _seed_spy(data_db)
    # Book lot pid absent from fresh portfolio: close refuses, open dropped.
    book = _book_with(_lot("etoro:920000033"))
    close = OrderIntent(
        symbol="SPY",
        action=ActionType.close,
        qty=2.0,
        ref_price=500.0,
        reason="close missing pid",
        position_id="etoro:920000033",
    )
    result = await _adapter(tmp_path, data_db).place_cohort(
        book, (close, _open(_OpenSpec(symbol="QQQ")))
    )
    assert isinstance(result, Ok)
    assert not result.value[0].ok and not result.value[1].ok
    assert _posts_only(router) == []


async def test_queued_duplicate_guard_no_second_post(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    broker = MovingBroker()
    broker.install(router)
    _seed_spy(data_db)
    broker.queued.append(
        {
            "orderID": 410000900,
            "instrumentID": 3000,
            "isBuy": True,
            "amountInUnits": 1.0,
            "amount": 500.0,
            "totalExternalCosts": 1.0,
        }
    )
    result = await _adapter(tmp_path, data_db).place_cohort(_book(), (_open(),))
    assert isinstance(result, Ok)
    assert result.value[0].outcome is OrderOutcome.UNRESOLVED
    assert _posts_only(router) == []


async def test_queued_duplicate_guard_allow_oth_is_pending_no_post(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    broker = MovingBroker()
    broker.install(router)
    _seed_spy(data_db)
    broker.queued.append(
        {
            "orderID": 410000901,
            "instrumentID": 3000,
            "isBuy": True,
            "amountInUnits": 1.0,
            "amount": 500.0,
            "totalExternalCosts": 1.0,
        }
    )
    result = await _adapter(
        tmp_path, data_db, replace(_PLACEMENT_OPTS, allow_oth=True)
    ).place_cohort(_book(), (_open(),))
    assert isinstance(result, Ok)
    row = result.value[0]
    assert row.ok is True and row.outcome is OrderOutcome.PENDING
    assert row.fill is None and row.position_id is None
    assert "410000901" in row.message
    assert _posts_only(router) == []


@pytest.mark.parametrize("attached", [True, False], ids=["attached", "unattached"])
async def test_armed_settle_attached_ok_unattached_unprotected(
    env: EtoroEnv,
    attached: bool,
) -> None:
    tmp_path, data_db, router = env.tmp_path, env.data_db, env.router
    broker = MovingBroker()
    broker.attach_rates = attached
    broker.install(router)
    _seed_spy(data_db)
    result = await _adapter(tmp_path, data_db).place_cohort(_book(), (_open(),))
    assert isinstance(result, Ok)
    row = result.value[0]
    assert row.position_id == "etoro:920000001" and row.fill is not None
    assert row.filled_qty == 1.0
    if attached:
        assert row.ok
        assert broker.portfolio_reads == 2  # pre-read + immediate reconcile read
    else:
        assert not row.ok and row.outcome is OrderOutcome.UNPROTECTED
        # pre-read + 5 reconcile reads (immediate + one per backoff delay).
        assert broker.portfolio_reads == 1 + 1 + len(etoro_adapter._RECONCILE_BACKOFF_S)
    assert len(_posts_only(router)) == 1  # never re-POSTed on the reconcile wait


async def test_armed_settle_rounded_broker_rates_attach(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """Regression (live WDAY): raw computed SL/TP that the broker stores at
    2dp still attach on the first reconcile read, never UNPROTECTED.

    The fake serves position rates rounded like the captured rows; the old
    abs_tol=1e-9 compare read the tick rounding as UNPROTECTED and dropped
    the booking.
    """
    broker = MovingBroker()
    broker.install(router)
    _seed_spy(data_db)
    adapter = _adapter(tmp_path, data_db)
    intent = replace(
        _open(),
        stop_loss=489.3764971234,  # broker row serves 489.38
        take_profit=519.62431234,  # broker row serves 519.62
    )
    result = await adapter.place_cohort(_book(), (intent,))
    assert isinstance(result, Ok)
    row = result.value[0]
    assert row.ok and row.outcome is not OrderOutcome.UNPROTECTED
    assert row.position_id == "etoro:920000001" and row.filled_qty == 1.0
    assert broker.portfolio_reads == 2  # pre-read + immediate reconcile read
    assert len(_posts_only(router)) == 1


async def test_close_unpriced_unresolved_no_fill_lot_stays(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    broker = MovingBroker()
    broker.rates_by_id = {}
    broker.install(router)
    _seed_spy(data_db)
    broker.positions.append(_broker_pos(920000034))
    adapter = _adapter(tmp_path, data_db)
    book = _book_with(_lot("etoro:920000034"))
    close = OrderIntent(
        symbol="SPY",
        action=ActionType.close,
        qty=2.0,
        ref_price=500.0,
        reason="close unpriced",
        position_id="etoro:920000034",
    )
    result = await adapter.place_cohort(book, (close,))
    assert isinstance(result, Ok)
    row = result.value[0]
    assert not row.ok and row.outcome is OrderOutcome.UNRESOLVED and row.fill is None
    adapter.ledger.record_results(SCOPE, result.value, pd.Timestamp.now(tz="UTC"))
    folded = book_from_executions(adapter.ledger.executions_of(SCOPE))
    assert (
        folded.positions == {}
    )  # no fill recorded: nothing folded in (lot unclosed in ledger)
    assert sum(e.cash_delta for e in adapter.ledger.executions_of(SCOPE)) == 0.0


async def test_client_profile_gates_writes_and_addresses_its_paths(
    router: RecordingRouter,
) -> None:
    """Regression: the injected profile gates writes and supplies every path."""
    blocked = EtoroClient(
        public_key="PUB",
        user_key="USR",
        endpoints=replace(DEMO_ENDPOINTS, placement_allowed=False),
    )
    with pytest.raises(EtoroError):
        await blocked.open_by_units({"InstrumentID": 3000})
    with pytest.raises(EtoroError):
        await blocked.close_position("910000001", 3000, None)
    with pytest.raises(EtoroError):
        await blocked.cancel_market_open("400000001")
    assert router.posts == []

    injected = "/trading/execution/x/market-open-orders/by-units"
    client = EtoroClient(
        public_key="PUB",
        user_key="USR",
        endpoints=replace(DEMO_ENDPOINTS, open_by_units=injected),
    )
    with pytest.raises(EtoroError):
        await client.open_by_units({"InstrumentID": 3000})
    requests = cast(list[Request], router.posts)
    assert [str(req.url) for req in requests] == [f"{BASE}{injected}"]


@pytest.mark.parametrize(
    "mode,ok",
    [("ambiguous_gone", True), ("ambiguous_present", False)],
    ids=["gone-ok", "present-unresolved"],
)
async def test_cancel_ambiguous_delete_reread_confirms(
    env: EtoroEnv,
    mode: str,
    ok: bool,
) -> None:
    tmp_path, data_db, router = env.tmp_path, env.data_db, env.router
    broker = MovingBroker(post_mode="queue")
    broker.delete_mode = mode
    broker.install(router)
    _seed_spy(data_db)
    broker.queued.append(
        {
            "orderID": 410000777,
            "instrumentID": 3000,
            "isBuy": True,
            "amountInUnits": 1.0,
            "amount": 500.0,
            "totalExternalCosts": 1.0,
        }
    )
    result = await _adapter(tmp_path, data_db).cancel_order("410000777")
    if ok:
        assert isinstance(result, Ok)
    else:
        assert isinstance(result, Err) and result.error.kind == "unresolved"


# --- Pre-POST price-sanity guard (docs/etoro-btc-tape-diagnosis.md §5c) --------
# The sizing price is the DB close the engine read; if it disagrees with the
# live broker mid the intent sizes a different underlying (the BTC/ETF case:
# 20.47 vs 47958 = 99.96% off). Each test pins POST count, not just the row.


async def test_price_guard_matching_mid_posts(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """DB close 500 vs live mid 510.5 (2.06% off) => POST happens."""
    broker = MovingBroker()  # rates 3000 = 510/511 => mid 510.5
    broker.install(router)
    _seed_spy(data_db)
    result = await _adapter(tmp_path, data_db).place_cohort(_book(), (_open(),))
    assert isinstance(result, Ok)
    assert result.value[0].ok
    assert len([p for p in _posts(router) if p.method == "POST"]) == 1


async def test_price_guard_wrong_instrument_rejects_zero_posts(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """BTC/ETF case: sizing price 20.47 vs mid 47958.3 => REJECTED, 0 POSTs."""
    broker = MovingBroker()
    broker.rates_by_id = {3000: (47958.0, 47958.6)}
    broker.install(router)
    _seed_spy(data_db)
    result = await _adapter(tmp_path, data_db).place_cohort(
        _book(), (_open(_OpenSpec(qty=0.01, price=20.47)),)
    )
    assert isinstance(result, Ok)
    row = result.value[0]
    assert not row.ok and row.outcome is OrderOutcome.REJECTED
    assert row.error_kind == "rejected"
    assert "20.47" in row.message and "47958.3" in row.message
    assert (
        "off by 1 > 0.05" in row.message
    )  # the ratio at 2 dp, reported not just implied
    assert [p for p in _posts(router) if p.method == "POST"] == []


async def test_price_guard_missing_rate_rejects_zero_posts(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """No quote for the instrument => refuse, never place blind."""
    broker = MovingBroker()
    broker.rates_by_id = {}
    broker.install(router)
    _seed_spy(data_db)
    result = await _adapter(tmp_path, data_db).place_cohort(_book(), (_open(),))
    assert isinstance(result, Ok)
    row = result.value[0]
    assert not row.ok and row.outcome is OrderOutcome.REJECTED
    assert "no usable broker rate" in row.message
    assert [p for p in _posts(router) if p.method == "POST"] == []


async def test_price_guard_rates_read_failure_rejects_zero_posts(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """A failed rates read is not a pass: zero POSTs."""
    broker = MovingBroker()
    broker.install(router)
    router.get(f"{BASE}/market-data/instruments/rates").mock(return_value=Response(500))
    _seed_spy(data_db)
    result = await _adapter(tmp_path, data_db).place_cohort(_book(), (_open(),))
    assert isinstance(result, Ok)
    row = result.value[0]
    assert not row.ok and row.outcome is OrderOutcome.REJECTED
    assert "rates read failed" in row.message
    assert [p for p in _posts(router) if p.method == "POST"] == []


@pytest.mark.parametrize(
    ("ref_price", "posts"),
    [(524.9, 1), (525.1, 0)],
    ids=["inside-5pct", "outside-5pct"],
)
async def test_price_guard_session_boundary_pinned(
    env: EtoroEnv,
    ref_price: float,
    posts: int,
) -> None:
    """mid 500 (bid=ask=500): 4.98% passes, 5.02% refuses — 5% session line."""
    tmp_path, data_db, router = env.tmp_path, env.data_db, env.router
    broker = MovingBroker()
    broker.rates_by_id = {3000: (500.0, 500.0)}
    broker.install(router)
    _seed_spy(data_db)
    result = await _adapter(tmp_path, data_db).place_cohort(
        _book(), (_open(_OpenSpec(qty=1.0, price=ref_price, bound=100_000.0)),)
    )
    assert isinstance(result, Ok)
    assert len([p for p in _posts(router) if p.method == "POST"]) == posts
    assert result.value[0].ok is bool(posts)


@pytest.mark.parametrize(
    ("ref_price", "posts"),
    ([(549.0, 1), (562.0, 0)]),
    ids=["inside-10pct", "outside-10pct"],
)
async def test_price_guard_crypto_boundary_pinned(
    env: EtoroEnv,
    ref_price: float,
    posts: int,
) -> None:
    """instrumentTypeID 10 (crypto-class, 24/7) gets the 10% line, not 5%."""
    tmp_path, data_db, router = env.tmp_path, env.data_db, env.router
    broker = MovingBroker()  # 3006 rates 510/511 => mid 510.5
    broker.types_by_id[3006] = 10
    broker.install(router)
    _seed_spy(data_db)
    result = await _adapter(tmp_path, data_db).place_cohort(
        _book(), (_open(_OpenSpec(symbol="QQQ", qty=1.0, price=ref_price)),)
    )
    assert isinstance(result, Ok)
    assert len([p for p in _posts(router) if p.method == "POST"]) == posts
    assert result.value[0].ok is bool(posts)


@pytest.mark.parametrize(
    ("bid", "ask"),
    [(500.0, 499.0), (0.0, 500.0)],
    ids=["crossed", "zero-bid"],
)
async def test_price_guard_crossed_or_zero_quote_rejects_zero_posts(
    env: EtoroEnv,
    bid: float,
    ask: float,
) -> None:
    """An inverted or non-positive quote is unusable, not a pass: 0 POSTs."""
    tmp_path, data_db, router = env.tmp_path, env.data_db, env.router
    broker = MovingBroker()
    broker.rates_by_id = {3000: (bid, ask)}
    broker.install(router)
    _seed_spy(data_db)
    result = await _adapter(tmp_path, data_db).place_cohort(_book(), (_open(),))
    assert isinstance(result, Ok)
    row = result.value[0]
    assert not row.ok and row.outcome is OrderOutcome.REJECTED
    assert "no usable broker rate" in row.message
    assert [p for p in _posts(router) if p.method == "POST"] == []


@pytest.mark.parametrize(
    ("type_id", "posts"),
    [(None, 0), ("10", 1)],
    ids=["absent-type-strict-5pct", "stringified-10-gets-10pct"],
)
async def test_price_guard_unknown_type_strict_boundary_pinned(
    env: EtoroEnv,
    type_id: int | str | None,
    posts: int,
) -> None:
    """7.5% off mid negotiates the band: an absent type stays strict (5%,
    refuses) while a stringified "10" still earns the 10% crypto band."""
    tmp_path, data_db, router = env.tmp_path, env.data_db, env.router
    broker = MovingBroker()  # 3006 rates 510/511 => mid 510.5
    broker.types_by_id[3006] = type_id
    broker.install(router)
    _seed_spy(data_db)
    result = await _adapter(tmp_path, data_db).place_cohort(
        _book(), (_open(_OpenSpec(symbol="QQQ", qty=1.0, price=549.0)),)
    )
    assert isinstance(result, Ok)
    assert len([p for p in _posts(router) if p.method == "POST"]) == posts
    assert result.value[0].ok is bool(posts)


async def test_price_guard_nan_ref_price_rejects_zero_posts(
    tmp_path: Path, data_db: Path, router: RecordingRouter
) -> None:
    """A NaN ref price passes every compare gate (`nan > tol` is False); it
    must still be refused, never sized into an order."""
    broker = MovingBroker()
    broker.install(router)
    _seed_spy(data_db)
    result = await _adapter(tmp_path, data_db).place_cohort(
        _book(), (_open(_OpenSpec(qty=1.0, price=float("nan"))),)
    )
    assert isinstance(result, Ok)
    row = result.value[0]
    assert not row.ok and row.outcome is OrderOutcome.REJECTED
    assert "non-finite price" in row.message
    assert [p for p in _posts(router) if p.method == "POST"] == []
