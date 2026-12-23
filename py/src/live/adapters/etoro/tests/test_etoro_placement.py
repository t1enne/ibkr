"""P2 etoro placement over a moving-state respx fake (captured shapes)."""

from __future__ import annotations

import json
from collections import namedtuple
from dataclasses import replace
from pathlib import Path
from typing import cast

import pandas as pd
import pytest
from httpx import Request, Response

from src.bt.state import ActionType, Position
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
)
from src.live.adopt import AdoptRow
from src.live.divergence import book_from_executions
from src.live.identity import OrderOutcome
from src.live.ledger import SqliteLedger
from src.live.pure import OrderResult
from src.live.result import Err, Ok
from src.live.tests.fakes import CohortResult
from src.live.tests.fakes import book as _book
from src.live.tests.ledgers import live_ledger
from src.live.types import AdapterBuildRequest, OrderIntent

pytestmark = [pytest.mark.asyncio, pytest.mark.slow]

SCOPE = "etoro_momo_breadth_div_us"
_PLACEMENT_OPTS = AdapterOpts()


async def _no_sleep(_seconds: float) -> None:
    return None


def _adapter(
    tmp_path: Path, data_db: Path, opts: AdapterOpts = _PLACEMENT_OPTS
) -> EtoroAdapter:
    adapter = build_etoro_adapter(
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
    return replace(adapter, _sleep_fn=_no_sleep)


_OpenSpec = namedtuple(
    "_OpenSpec", "symbol qty price bound", defaults=("SPY", 1.0, 500.0, 100_000.0)
)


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


def _close(pid: str, reason: str = "close") -> OrderIntent:
    return OrderIntent(
        symbol="SPY",
        action=ActionType.close,
        qty=2.0,
        ref_price=500.0,
        reason=reason,
        position_id=pid,
    )


def _posts_only(router: RecordingRouter) -> list[Request]:
    """Every recorded POST, as its request object (a DELETE never counts)."""
    return [r for r in router.posts if isinstance(r, Request) and r.method == "POST"]


def _ok(result: CohortResult) -> tuple[OrderResult, ...]:
    """The rows of an ``Ok`` cohort read; a non-``Ok`` fails the test here."""
    assert isinstance(result, Ok)
    return result.value


def _one(result: CohortResult) -> OrderResult:
    """The single row of an ``Ok`` cohort read."""
    return _ok(result)[0]


def _seed_spy(data_db: Path) -> None:
    seed_broker_row(data_db, SeedRow("etoro", "SPY", "3000", "capture:2026-12-13"))
    seed_broker_row(data_db, SeedRow("etoro", "QQQ", "3006", "capture:2026-12-13"))


_Live = namedtuple("_Live", "broker adapter router")


def _live(
    env: EtoroEnv,
    broker: MovingBroker | None = None,
    opts: AdapterOpts = _PLACEMENT_OPTS,
) -> _Live:
    chosen = broker if broker is not None else MovingBroker()
    chosen.install(env.router)
    _seed_spy(env.data_db)
    return _Live(chosen, _adapter(env.tmp_path, env.data_db, opts), env.router)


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


def _queued_order(oid: int, iid: int = 3000, is_buy: bool = True) -> dict[str, object]:
    return {
        "orderID": oid,
        "instrumentID": iid,
        "isBuy": is_buy,
        "amountInUnits": 1.0,
        "amount": 500.0,
        "totalExternalCosts": 1.0,
    }


def _seed_lot(ledger: SqliteLedger, scope: str, lot_key: str) -> None:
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


@pytest.mark.parametrize("dry_run", [False, True], ids=["live", "dry"])
async def test_preread_failure_or_dry_run_zero_posts(
    env: EtoroEnv, dry_run: bool
) -> None:
    """A failed pre-read and a dry-run both refuse placement with zero POSTs."""
    if dry_run:
        adapter = _live(env, opts=replace(_PLACEMENT_OPTS, dry_run=True)).adapter
    else:
        env.router.get(f"{BASE}/trading/info/demo/portfolio").mock(
            return_value=Response(500)
        )
        adapter = _adapter(env.tmp_path, env.data_db)
    assert isinstance(await adapter.place_cohort(_book(), (_open(),)), Err)
    assert env.router.posts == []


_RoundCase = namedtuple("_RoundCase", "is_buy close_price")


_ROUNDS = (_RoundCase(True, 510.0), _RoundCase(False, 511.0))


@pytest.mark.parametrize("case", _ROUNDS, ids=["long", "short"])
async def test_open_close_round_trip_ledger(env: EtoroEnv, case: _RoundCase) -> None:
    """Open fills, ledger folds, modelled close empties book and broker."""
    live = _live(env)
    adapter = live.adapter
    intent = _open(_OpenSpec(qty=2.0)) if case.is_buy else _short(_OpenSpec(qty=2.0))
    rows = _ok(await adapter.place_cohort(_book(), (intent,)))
    row = rows[0]
    assert row.ok and row.position_id == "etoro:920000001" and row.filled_qty == 2.0
    assert json.loads(_posts_only(live.router)[0].content)["Leverage"] == 1
    now = pd.Timestamp.now(tz="UTC")
    adapter.ledger.record_results(SCOPE, rows, now)
    book = book_from_executions(adapter.ledger.executions_of(SCOPE))
    (lot,) = book.positions["SPY"]
    assert lot.position_id == row.position_id
    assert lot.type is (ActionType.long if case.is_buy else ActionType.short)
    closed = await adapter.place_cohort(book, (_close(row.position_id),))
    assert isinstance(closed, Ok) and closed.value[0].ok
    assert closed.value[0].fill is not None
    assert closed.value[0].fill.executed_price == case.close_price
    adapter.ledger.record_results(SCOPE, closed.value, now)
    assert book_from_executions(adapter.ledger.executions_of(SCOPE)).positions == {}
    assert live.broker.positions == []
    if case.is_buy:
        executions = adapter.ledger.executions_of(SCOPE)
        assert 100_000.0 + sum(e.cash_delta for e in executions) == pytest.approx(
            100_000.0 - 1000.0 - 1.06 + 1020.0
        )


_QueueCase = namedtuple("_QueueCase", "is_buy allow_oth pending")


_QUEUES = (
    _QueueCase(True, False, False),
    _QueueCase(True, True, True),
    _QueueCase(False, False, False),
    _QueueCase(False, True, True),
)


@pytest.mark.parametrize(
    "case",
    _QUEUES,
    ids=["long-unresolved", "long-pending", "short-unresolved", "short-pending"],
)
async def test_queued_closed_market_open(env: EtoroEnv, case: _QueueCase) -> None:
    """A queued open is UNRESOLVED (no fill); --allow-oth makes it PENDING."""
    live = _live(
        env,
        MovingBroker(post_mode="queue"),
        replace(_PLACEMENT_OPTS, allow_oth=case.allow_oth),
    )
    adapter = live.adapter
    intent = _open() if case.is_buy else _short()
    row = _one(await adapter.place_cohort(_book(), (intent,)))
    assert row.outcome is (
        OrderOutcome.PENDING if case.pending else OrderOutcome.UNRESOLVED
    )
    assert live.broker.positions == [] and len(live.broker.queued) == 1
    assert live.broker.queued[0]["isBuy"] is case.is_buy
    assert len(_posts_only(live.router)) == 1
    if case.pending:
        assert row.ok is True and row.fill is None and row.position_id is None
        assert row.filled_qty == 0.0 and row.error_kind is None
        assert "410000001" in row.message
        again = _one(await adapter.place_cohort(_book(), (intent,)))
        assert again.outcome is OrderOutcome.PENDING
        assert "410000001" in again.message
        assert len(_posts_only(live.router)) == 1
    else:
        assert not row.ok and row.fill is None and row.position_id is None
        assert live.broker.portfolio_reads == 2


_AttachCase = namedtuple("_AttachCase", "is_buy lag sl tp", defaults=(None, None))


_ATTACH = (
    _AttachCase(True, 2),
    _AttachCase(True, 1),
    _AttachCase(True, 0, sl=489.3764971234, tp=519.62431234),
    _AttachCase(False, 1, sl=530.0, tp=470.0),
)


@pytest.mark.parametrize(
    "case",
    _ATTACH,
    ids=["delayed-lot", "delayed-attach", "rounded-rates", "short-attach"],
)
async def test_armed_settle_delayed_visibility_and_attach(
    env: EtoroEnv, case: _AttachCase
) -> None:
    """Delayed lot/attach and rounded broker rates settle PLACED, 1 POST."""
    broker = MovingBroker()
    if case.is_buy and case.lag == 2:
        broker.flat_reads_after_open = case.lag
    else:
        broker.attach_lag_reads = case.lag
    live = _live(env, broker)
    adapter = live.adapter
    based = _open() if case.is_buy else _short()
    intent = (
        based
        if case.sl is None
        else replace(based, stop_loss=case.sl, take_profit=case.tp)
    )
    rows = _ok(await adapter.place_cohort(_book(), (intent,)))
    row = rows[0]
    assert row.ok and row.outcome is not OrderOutcome.UNPROTECTED
    assert row.position_id == "etoro:920000001" and row.filled_qty == 1.0
    assert row.fill is not None
    assert len(_posts_only(live.router)) == 1
    assert live.broker.portfolio_reads == 2 + case.lag
    assert live.broker.positions[0]["isBuy"] is case.is_buy
    adapter.ledger.record_results(SCOPE, rows, pd.Timestamp.now(tz="UTC"))
    booked = book_from_executions(adapter.ledger.executions_of(SCOPE))
    assert set(booked.positions) == {"SPY"}
    assert booked.cash < 100_000.0


async def test_reconcile_poll_survives_one_failed_read(env: EtoroEnv) -> None:
    """A failed reconcile read changes nothing: polling continues, then PLACED."""
    broker = MovingBroker()
    broker.attach_lag_reads = 1
    broker.next_statuses = [200, 200, 500, 200]
    live = _live(env, broker)
    row = _one(await live.adapter.place_cohort(_book(), (_open(),)))
    assert row.ok and row.position_id == "etoro:920000001" and row.fill is not None
    assert len(_posts_only(live.router)) == 1
    assert live.broker.portfolio_reads == 4


_BatchCase = namedtuple("_BatchCase", "attach_rates attach_lag protected")


_BATCHES = (
    _BatchCase(True, 0, True),
    _BatchCase(True, 1, True),
    _BatchCase(False, 0, False),
)


@pytest.mark.parametrize(
    "case", _BATCHES, ids=["attached", "delayed-attach", "unattached"]
)
async def test_batch_opens_single_reconcile_each_leg(
    env: EtoroEnv, case: _BatchCase
) -> None:
    """All opens POST first; ONE reconcile pass adjudicates each leg."""
    broker = MovingBroker()
    broker.attach_rates = case.attach_rates
    broker.attach_lag_reads = case.attach_lag
    live = _live(env, broker)
    intents = (_short(), _open(_OpenSpec(symbol="QQQ")))
    unarmed, armed = _ok(await live.adapter.place_cohort(_book(), intents))
    assert unarmed.ok and unarmed.position_id == "etoro:920000001"
    assert armed.position_id == "etoro:920000002" and armed.fill is not None
    assert armed.filled_qty == 1.0
    if case.protected:
        assert armed.ok and armed.outcome is not OrderOutcome.UNPROTECTED
        assert live.broker.portfolio_reads == 2 + case.attach_lag
    else:
        assert not armed.ok and armed.outcome is OrderOutcome.UNPROTECTED
        assert live.broker.portfolio_reads == 1 + 1 + len(
            etoro_adapter._RECONCILE_BACKOFF_S
        )
    assert len(_posts_only(live.router)) == 2
    assert live.broker.post_read_counts == [1, 1]


async def test_close_by_pid_with_resolver_down(env: EtoroEnv) -> None:
    """Search 500 blocks opens, never exits: close still POSTs by pid."""
    live = _live(env, MovingBroker(search_status=500))
    live.broker.positions.append(_broker_pos(920000009))
    book = _book(_lot("etoro:920000009"))
    blocked_open = _open(_OpenSpec(symbol="QQQ", qty=1.0))
    rows = _ok(
        await live.adapter.place_cohort(book, (_close("etoro:920000009"), blocked_open))
    )
    by_symbol = {r.intent.symbol: r for r in rows}
    assert by_symbol["SPY"].ok and not by_symbol["QQQ"].ok
    assert live.broker.positions == []
    posts = _posts_only(live.router)
    assert len(posts) == 1 and posts[0].url.path.endswith("/920000009")


async def test_cohort_scale_and_lone_reject(env: EtoroEnv) -> None:
    """Two opens over one shared bound scale; a lone open over its bound refuses."""
    live = _live(env)
    a = _open(_OpenSpec("SPY", qty=100.0, price=500.0, bound=10_000.0))
    b = _open(_OpenSpec("QQQ", qty=100.0, price=500.0, bound=10_000.0))
    result = await live.adapter.place_cohort(_book(cash=10_000.0), (a, b))
    assert isinstance(result, Ok) and all(r.ok for r in result.value)
    qtys = sorted(
        float(p["units"])
        for p in live.broker.positions
        if isinstance(p["units"], (int, float))
    )
    assert qtys[0] < 100.0 and qtys[0] == qtys[1]
    lone = _one(
        await live.adapter.place_cohort(
            _book(), (_open(_OpenSpec("SPY", qty=100.0, bound=1_000.0)),)
        )
    )
    assert not lone.ok
    assert len(_posts_only(live.router)) == 2


async def test_flip_close_then_open_same_symbol(env: EtoroEnv) -> None:
    """A close->open flip on one symbol ends with the fresh open lot only."""
    live = _live(env)
    live.broker.positions.append(_broker_pos(920000020))
    book = _book(_lot("etoro:920000020"))
    result = await live.adapter.place_cohort(
        book, (_close("etoro:920000020", "flip close"), _open())
    )
    assert isinstance(result, Ok) and all(r.ok for r in result.value)
    assert [p["positionID"] for p in live.broker.positions] == [920000001]


_OpenGuardCase = namedtuple("_OpenGuardCase", "pids seeds posts")


_OPEN_GUARDS = (
    _OpenGuardCase(
        (910000001, 910000002),
        ((SCOPE, "etoro:910000001"), ("etoro_sibling_bbbb2222", "etoro:910000002")),
        1,
    ),
    _OpenGuardCase((910000001, 910000099), ((SCOPE, "etoro:910000001"),), 0),
    _OpenGuardCase((920000030,), (), 0),
)


@pytest.mark.parametrize(
    "case",
    _OPEN_GUARDS,
    ids=["sibling-owned", "human-extra-lot", "unexplained-broker-net"],
)
async def test_open_guard_ownership(env: EtoroEnv, case: _OpenGuardCase) -> None:
    """Open lands only when the broker net is explained by owned fill folds."""
    live = _live(env)
    live.broker.positions.extend(_broker_pos(pid) for pid in case.pids)
    for scope, lot_key in case.seeds:
        _seed_lot(live.adapter.ledger, scope, lot_key)
    row = _one(await live.adapter.place_cohort(_book(), (_open(),)))
    if case.posts:
        assert row.ok, row.message
        assert len(_posts_only(live.router)) == 1
    else:
        assert row.outcome is OrderOutcome.DIVERGENCE
        assert _posts_only(live.router) == []


_CloseGuardCase = namedtuple("_CloseGuardCase", "pid booked")


_CLOSE_GUARDS = (
    _CloseGuardCase("etoro:920000031", False),
    _CloseGuardCase("920000032", True),
    _CloseGuardCase(920000032, True),
)


@pytest.mark.parametrize(
    "case",
    _CLOSE_GUARDS,
    ids=["foreign-pid", "bare-str-pid", "bare-int-pid"],
)
async def test_close_guard_refuses_foreign_or_bare_pid(
    env: EtoroEnv, case: _CloseGuardCase
) -> None:
    """A close for an unowned or unprefixed pid fails closed, zero POSTs."""
    live = _live(env)
    broker_pid = int(str(case.pid).rsplit(":", 1)[-1])
    live.broker.positions.append(_broker_pos(broker_pid))
    book = _book(_lot(cast(str, case.pid))) if case.booked else _book()
    intent = _close(cast(str, case.pid), "close guard")
    row = _one(await live.adapter.place_cohort(book, (intent,)))
    assert not row.ok
    assert _posts_only(live.router) == []


_RefusalCase = namedtuple("_RefusalCase", "intent needle", defaults=(None,))


_REFUSALS = (
    _RefusalCase(replace(_open(), order_type=OrderType.LMT)),
    _RefusalCase(replace(_open(), protective=True)),
    _RefusalCase(replace(_short(), cash_bound=None), "cash_bound"),
)


@pytest.mark.parametrize("case", _REFUSALS, ids=["lmt", "protective", "short-no-bound"])
async def test_validate_refusals_zero_posts(env: EtoroEnv, case: _RefusalCase) -> None:
    """Unsupported order shape refuses as REJECTED, zero POSTs."""
    live = _live(env)
    row = _one(await live.adapter.place_cohort(_book(), (case.intent,)))
    assert not row.ok and row.outcome is OrderOutcome.REJECTED
    if case.needle is not None:
        assert case.needle in row.message
    assert _posts_only(live.router) == []


_ShortMetaCase = namedtuple(
    "_ShortMetaCase", "meta status needle", defaults=(200, "short")
)


_SHORT_META = (
    _ShortMetaCase(None),
    _ShortMetaCase((False, False)),
    _ShortMetaCase((True, True)),
    _ShortMetaCase(None, 500, "short metadata read failed"),
)


@pytest.mark.parametrize(
    "case",
    _SHORT_META,
    ids=["absent-flags", "buy-disabled", "delisted", "read-failure"],
)
async def test_short_metadata_gate_refuses_zero_posts(
    env: EtoroEnv, case: _ShortMetaCase
) -> None:
    """Short preflight requires explicit tradability metadata; else rejected."""
    broker = MovingBroker()
    broker.short_meta["SPY"] = case.meta
    broker.metadata_status = case.status
    live = _live(env, broker)
    row = _one(await live.adapter.place_cohort(_book(), (_short(),)))
    assert not row.ok and row.outcome is OrderOutcome.REJECTED
    assert case.needle in row.message
    assert _posts_only(live.router) == []


_PostCase = namedtuple(
    "_PostCase", "is_buy mode outcome ok fail_reads", defaults=(False,)
)


_POST_CASES = (
    _PostCase(True, "ambiguous_fill", OrderOutcome.PLACED, True),
    _PostCase(True, "ambiguous_none", OrderOutcome.UNRESOLVED, False),
    _PostCase(True, "ambiguous_none", OrderOutcome.UNRESOLVED, False, True),
    _PostCase(False, "ambiguous_fill", OrderOutcome.PLACED, True),
    _PostCase(False, "ambiguous_none", OrderOutcome.UNRESOLVED, False),
    _PostCase(False, "reject", OrderOutcome.REJECTED, False),
)


@pytest.mark.parametrize(
    "case",
    _POST_CASES,
    ids=[
        "long-fill",
        "long-none",
        "long-all-reads-fail",
        "short-fill",
        "short-none",
        "short-reject",
    ],
)
async def test_post_outcome_modes(env: EtoroEnv, case: _PostCase) -> None:
    """Ambiguous POST settles by re-read, never retries; reject is no fill."""
    broker = MovingBroker(post_mode=case.mode)
    if case.fail_reads:
        broker.next_statuses = [200, 500, 500, 500, 500, 500]
    live = _live(env, broker)
    intent = _open() if case.is_buy else _short()
    row = _one(await live.adapter.place_cohort(_book(), (intent,)))
    assert len(_posts_only(live.router)) == 1
    assert row.outcome is case.outcome
    if case.outcome is OrderOutcome.REJECTED:
        assert not row.ok and row.fill is None and row.position_id is None
        assert row.error_kind == "rejected"
        assert live.broker.positions == [] and live.broker.queued == []
    elif case.ok:
        assert row.ok and row.position_id == "etoro:920000001"
        assert row.filled_qty == 1.0
        assert live.broker.positions[0]["isBuy"] is case.is_buy
    else:
        assert not row.ok and row.fill is None and row.position_id is None
        assert live.broker.positions == []
        if case.fail_reads:
            assert live.broker.portfolio_reads == 1 + 1 + len(
                etoro_adapter._RECONCILE_BACKOFF_S
            )


async def test_partial_units_books_actual_no_topup(env: EtoroEnv) -> None:
    """A partial fill books the actual units and never tops up."""
    live = _live(env, MovingBroker(post_mode="partial"))
    row = _one(await live.adapter.place_cohort(_book(), (_open(_OpenSpec(qty=2.0)),)))
    assert row.ok and row.filled_qty == 1.0
    assert len(_posts_only(live.router)) == 1


async def test_scale_to_zero_unfunded(env: EtoroEnv) -> None:
    """Scaled cohort rounding to zero qty is UNFUNDED, zero POSTs."""
    live = _live(env)
    a = _open(_OpenSpec("SPY", qty=0.001, price=500.0, bound=0.05))
    b = _open(_OpenSpec("QQQ", qty=0.001, price=500.0, bound=0.05))
    rows = _ok(await live.adapter.place_cohort(_book(), (a, b)))
    assert all(r.outcome is OrderOutcome.UNFUNDED for r in rows)
    assert _posts_only(live.router) == []


async def test_close_fail_drops_opens(env: EtoroEnv) -> None:
    """A close whose pid is absent refuses and drops the paired open."""
    live = _live(env)
    book = _book(_lot("etoro:920000033"))
    closed, opened = _ok(
        await live.adapter.place_cohort(
            book,
            (
                _close("etoro:920000033", "close missing pid"),
                _open(_OpenSpec(symbol="QQQ")),
            ),
        )
    )
    assert not closed.ok and not opened.ok
    assert _posts_only(live.router) == []


@pytest.mark.parametrize("allow_oth", [False, True], ids=["unresolved", "pending"])
async def test_queued_duplicate_guard_no_second_post(
    env: EtoroEnv, allow_oth: bool
) -> None:
    """A matching queued order blocks a duplicate POST; --allow-oth is PENDING."""
    live = _live(env, opts=replace(_PLACEMENT_OPTS, allow_oth=allow_oth))
    live.broker.queued.append(_queued_order(410000901))
    row = _one(await live.adapter.place_cohort(_book(), (_open(),)))
    if allow_oth:
        assert row.ok is True and row.outcome is OrderOutcome.PENDING
        assert row.fill is None and row.position_id is None
        assert "410000901" in row.message
    else:
        assert row.outcome is OrderOutcome.UNRESOLVED
    assert _posts_only(live.router) == []


async def test_close_unpriced_unresolved_no_fill_lot_stays(env: EtoroEnv) -> None:
    """A close with no usable rates is UNRESOLVED and folds no fill."""
    broker = MovingBroker()
    broker.rates_by_id = {}
    live = _live(env, broker)
    live.broker.positions.append(_broker_pos(920000034))
    book = _book(_lot("etoro:920000034"))
    rows = _ok(
        await live.adapter.place_cohort(book, (_close("etoro:920000034", "unpriced"),))
    )
    row = rows[0]
    assert not row.ok and row.outcome is OrderOutcome.UNRESOLVED and row.fill is None
    live.adapter.ledger.record_results(SCOPE, rows, pd.Timestamp.now(tz="UTC"))
    folded = book_from_executions(live.adapter.ledger.executions_of(SCOPE))
    assert folded.positions == {}
    assert sum(e.cash_delta for e in live.adapter.ledger.executions_of(SCOPE)) == 0.0


async def test_client_profile_gates_writes_and_addresses_its_paths(
    router: RecordingRouter,
) -> None:
    """The injected profile gates writes and supplies every path."""
    blocked = EtoroClient(
        public_key="PUB",
        user_key="USR",
        endpoints=replace(DEMO_ENDPOINTS, placement_allowed=False),
    )
    for call in (
        blocked.open_by_units({"InstrumentID": 3000}),
        blocked.close_position("910000001", 3000, None),
        blocked.cancel_market_open("400000001"),
    ):
        with pytest.raises(EtoroError):
            await call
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
    ("mode", "ok"),
    [("ambiguous_gone", True), ("ambiguous_present", False)],
    ids=["gone-ok", "present-unresolved"],
)
async def test_cancel_ambiguous_delete_reread_confirms(
    env: EtoroEnv, mode: str, ok: bool
) -> None:
    """An ambiguous DELETE settles by re-reading ordersForOpen."""
    broker = MovingBroker(post_mode="queue")
    broker.delete_mode = mode
    live = _live(env, broker)
    live.broker.queued.append(_queued_order(410000777))
    result = await live.adapter.cancel_order("410000777")
    if ok:
        assert isinstance(result, Ok) and live.broker.queued == []
    else:
        assert isinstance(result, Err) and result.error.kind == "unresolved"


_PriceCase = namedtuple(
    "_PriceCase",
    "price qty symbol rates type_id posts needles rates_fail",
    defaults=(1.0, "SPY", None, 6, 1, (), False),
)


_PRICES = (
    # mid 500: 4.98% passes, 5.02% refuses; crypto type 10 gets the 10% line.
    _PriceCase(500.0),
    _PriceCase(524.9, rates=((3000, (500.0, 500.0)),)),
    _PriceCase(525.1, rates=((3000, (500.0, 500.0)),), posts=0),
    _PriceCase(549.0, symbol="QQQ", type_id=10),
    _PriceCase(562.0, symbol="QQQ", type_id=10, posts=0),
    _PriceCase(549.0, symbol="QQQ", type_id=None, posts=0),
    _PriceCase(549.0, symbol="QQQ", type_id="10"),
    # A wrong-instrument, crossed or zero-bid quote and a NaN price all refuse.
    _PriceCase(
        20.47,
        qty=0.01,
        rates=((3000, (47958.0, 47958.6)),),
        posts=0,
        needles=("20.47", "47958.3", "off by 1 > 0.05"),
    ),
    _PriceCase(500.0, rates=(), posts=0, needles=("no usable broker rate",)),
    _PriceCase(
        500.0,
        rates=((3000, (500.0, 499.0)),),
        posts=0,
        needles=("no usable broker rate",),
    ),
    _PriceCase(
        500.0,
        rates=((3000, (0.0, 500.0)),),
        posts=0,
        needles=("no usable broker rate",),
    ),
    _PriceCase(float("nan"), posts=0, needles=("non-finite price",)),
    _PriceCase(500.0, posts=0, needles=("rates read failed",), rates_fail=True),
)


@pytest.mark.parametrize(
    "case",
    _PRICES,
    ids=[
        "matching-mid",
        "session-inside",
        "session-outside",
        "crypto-inside",
        "crypto-outside",
        "unknown-type-strict",
        "stringified-10",
        "wrong-instrument",
        "missing-rate",
        "crossed",
        "zero-bid",
        "nan-price",
        "rates-read-failure",
    ],
)
async def test_price_guard_bands_and_unusable_quotes(
    env: EtoroEnv, case: _PriceCase
) -> None:
    """A price inside its instrument's band passes; outside, unquoted or NaN refuses."""
    broker = MovingBroker()
    if case.rates is not None:
        broker.rates_by_id = dict(case.rates)
    broker.types_by_id[3006] = case.type_id
    live = _live(env, broker)
    if case.rates_fail:
        live.router.get(f"{BASE}/market-data/instruments/rates").mock(
            return_value=Response(500)
        )
    row = _one(
        await live.adapter.place_cohort(
            _book(),
            (_open(_OpenSpec(symbol=case.symbol, qty=case.qty, price=case.price)),),
        )
    )
    assert len(_posts_only(live.router)) == case.posts
    assert row.ok is bool(case.posts)
    if not case.posts:
        assert row.outcome is OrderOutcome.REJECTED
        assert row.error_kind == "rejected"
    for needle in case.needles:
        assert needle in row.message
