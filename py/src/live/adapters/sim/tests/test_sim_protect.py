"""Step 4: the sim BROKER's bracket side — pair rests, fires, replaces."""

from __future__ import annotations

from collections import namedtuple
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import pandas as pd
import pytest

from src.bt.state import ActionType, PortfolioState
from src.exec.refs import scope_tag
from src.exec.types import OrderType
from src.live.adapters.sim.adapter import (
    SimAdapter,
    build_account_book,
    build_sim_adapter,
)
from src.live.adapters.sim.protect import (
    BracketPlacement,
    BracketScope,
    apply_bracket,
    resting_rows,
    sim_resting_legs,
)
from src.live.adapters.sim.store import SimBook, SimBookStore, synthetic_conid
from src.live.identity import OrderOutcome
from src.live.ledger import SqliteLedger
from src.live.pipeline import CycleInputs, run_cycle
from src.live.protect import kind_of
from src.live.pure import OrderResult
from src.live.result import Err, Ok
from src.live.tests.env import live_config, make_candle_db
from src.live.tests.ledgers import live_ledger
from src.live.types import AdapterBuildRequest, LiveSignal, OrderIntent

TS = cast("pd.Timestamp", pd.Timestamp("2024-06-03T14:30:00Z"))
SCOPE = "sim_t_protect"
TAG = scope_tag(SCOPE)
CONID = synthetic_conid("AAPL")
_NO_LOG: Callable[[str], None] = lambda _m: None
_SCOPE = BracketScope(scope_tag=TAG, log=_NO_LOG)
_PLACEMENT = BracketPlacement(scope=_SCOPE, conid=CONID, anchor=TS)


_CFG = live_config(strategy_type="m")


def _child(
    *,
    kind: str,
    level: float,
    position_side: ActionType = ActionType.long,
) -> OrderIntent:
    return OrderIntent(
        symbol="AAPL",
        action=ActionType.close,
        qty=10.0,
        ref_price=level,
        reason=f"protect AAPL {kind}",
        position_id="L1",
        stop_loss=level if kind == "stop" else None,
        take_profit=level if kind == "take_profit" else None,
        decision_ts=TS,
        order_type=OrderType.STP if kind == "stop" else OrderType.LMT,
        protective=True,
        position_side=position_side,
    )


def _pair(*, sl: float = 92.0, tp: float = 108.0) -> tuple[OrderIntent, OrderIntent]:
    return (_child(kind="stop", level=sl), _child(kind="take_profit", level=tp))


def _lot_book(qty: float, mark: float = 100.0) -> SimBook:
    """A funded sim book holding one lot: *qty*'s sign picks the side."""
    return SimBook(
        account="SIM",
        summary={"totalcashvalue": {"amount": 99_000.0, "currency": "USD"}},
        positions=(
            {
                "conid": CONID,
                "position_id": "L1",
                "contractDesc": "AAPL",
                "position": qty,
                "side": "long" if qty > 0 else "short",
                "avgCost": 100.0,
                "mktPrice": mark,
                "currency": "USD",
            },
        ),
    )


def _request(ledger: SqliteLedger, *, dry_run: bool = False) -> AdapterBuildRequest:
    return AdapterBuildRequest(
        cfg=_CFG, scope=SCOPE, ledger=ledger, dry_run=dry_run, log=_NO_LOG
    )


def _adapter(ledger: SqliteLedger, store: SimBookStore) -> SimAdapter:
    return build_sim_adapter(_request(ledger), store=store)


def _open_long_with_levels() -> OrderIntent:
    """The entry reconcile mints for a level-carrying long."""
    return OrderIntent(
        symbol="AAPL",
        action=ActionType.long,
        qty=10.0,
        ref_price=100.0,
        reason="open long (flat->long)",
        stop_loss=92.0,
        take_profit=108.0,
        decision_ts=TS,
    )


def _num(row: dict[str, object], key: str) -> float:
    return float(cast("float", row[key]))


def _summary_cash(book: SimBook) -> float:
    return _num(cast("dict[str, object]", book.summary["totalcashvalue"]), "amount")


def _pair_book(mark: float) -> SimBook:
    """The broker's view after a pair rests: parent lot + both legs."""
    book = _lot_book(10.0, mark=mark)
    results, resting = apply_bracket(book, _pair(), _PLACEMENT)
    assert len(results) == 2
    return resting


def _lone_sl_book(mark: float = 100.0) -> SimBook:
    """The broker's view for a STOP-ONLY lot: parent lot + ONE resting ``sl``."""
    book = _lot_book(10.0, mark=mark)
    results, resting = apply_bracket(
        book, (_child(kind="stop", level=92.0),), _PLACEMENT
    )
    assert len(results) == 1
    return resting


def _long_signals(
    _path: str = "",
    _max_age: int | None = None,
    *,
    book: PortfolioState | None = None,
) -> tuple[LiveSignal, ...]:
    _ = book
    return (
        LiveSignal(
            symbol="AAPL",
            action="long",
            score=1.0,
            reasons=(),
            signal_ts=TS,
            price=100.0,
            qty=10.0,
            stop_loss=92.0,
            take_profit=108.0,
        ),
    )


@dataclass(frozen=True)
class _Env:
    ledger: SqliteLedger
    store: SimBookStore
    db_path: Path

    def run(
        self,
        source: Callable[..., tuple[LiveSignal, ...]] = _long_signals,
        *,
        pre_place: Callable[[], None] | None = None,
        dry_run: bool = False,
    ):
        return run_cycle(
            CycleInputs(
                config=_CFG,
                adapter=build_sim_adapter(
                    _request(self.ledger, dry_run=dry_run), store=self.store
                ),
                ledger=self.ledger,
                strategy_id="S1",
                scope=SCOPE,
                config_path="x.json",
                max_age_days=0,
                dry_run=dry_run,
                db_path=self.db_path,
                now=TS,
                signal_source=source,
                pre_place=pre_place,
            )
        )


def _env(tmp_path: Path) -> _Env:
    db = tmp_path / "c.sqlite"
    make_candle_db(db, "AAPL", TS)
    return _Env(
        live_ledger(tmp_path / "l.sqlite"), SimBookStore(tmp_path / "sim.json"), db
    )


@pytest.mark.asyncio
async def test_a_confirmed_entry_rests_a_pair_once(tmp_path: Path) -> None:
    """Entry rests one OCA pair; a second cycle re-reads, never duplicates."""
    env = _env(tmp_path)
    adapter = _adapter(env.ledger, env.store)
    placed = await adapter.place_cohort(
        build_account_book(env.store, _request(env.ledger)),
        (_open_long_with_levels(),),
    )
    assert isinstance(placed, Ok)
    results = cast("tuple[OrderResult, ...]", placed.value)
    assert len(results) == 3
    children = [r for r in results if r.intent.protective]
    assert len(children) == 2
    assert all(r.ok and r.outcome is OrderOutcome.PLACED for r in children)
    pair = resting_rows(env.store.read(SCOPE), scope_tag=TAG, conid=CONID)
    assert pair is not None
    stop, take = pair
    assert stop.level == 92.0 and take.level == 108.0
    assert stop.status.upper() == "SUBMITTED" and take.status.upper() == "SUBMITTED"
    assert stop.side == take.side == "SELL"
    assert stop.order_ref.startswith(f"{TAG}-")
    assert take.order_ref != stop.order_ref
    again = await adapter.place_cohort(
        build_account_book(env.store, _request(env.ledger)),
        (_open_long_with_levels(),),
    )
    assert isinstance(again, Ok)
    assert resting_rows(env.store.read(SCOPE), scope_tag=TAG, conid=CONID) is not None
    assert len(env.store.read(SCOPE).orders) == 2


_FireCase = namedtuple("_FireCase", "book is_long")


def _short_fire_book() -> SimBook:
    book = _lot_book(-10.0, 130.0)
    children = (
        _child(kind="stop", level=128.0, position_side=ActionType.short),
        _child(kind="take_profit", level=80.0, position_side=ActionType.short),
    )
    results, resting = apply_bracket(book, children, _PLACEMENT)
    assert len(results) == 2
    return resting


_FIRES = (_FireCase(_pair_book(mark=88.0), True), _FireCase(_short_fire_book(), False))


@pytest.mark.parametrize("case", _FIRES, ids=["long-credit", "short-debit"])
@pytest.mark.asyncio
async def test_a_breached_stop_fires_reduces_and_moves_cash(
    tmp_path: Path, case: _FireCase
) -> None:
    """A breached stop fires, cancels sibling, reduces lot, signed cash moves."""
    env = _env(tmp_path)
    env.store.write(SCOPE, case.book)
    resynced = await _adapter(env.ledger, env.store).resync()
    assert isinstance(resynced, Ok)
    fired = [
        r for r in cast("tuple[OrderResult, ...]", resynced.value) if r.fill is not None
    ]
    assert len(fired) == 1
    book = env.store.read(SCOPE)
    assert _num(dict(book.positions[0]), "position") == 0.0
    assert len(book.orders) == 1
    if case.is_long:
        assert fired[0].intent.position_side is ActionType.long
        assert _summary_cash(book) > 99_000.0
        (fired_row,) = book.orders
        assert fired_row["status"] == "Cancelled"
        (trade,) = book.trades
        assert trade["side"] == "S" and _num(dict(trade), "size") == 10.0
    else:
        assert _summary_cash(book) < 99_000.0


def test_replace_cancels_both_legs_then_rests_the_new_pair() -> None:
    book = _lot_book(10.0)
    _, resting = apply_bracket(book, _pair(), _PLACEMENT)
    old = resting_rows(resting, scope_tag=TAG, conid=CONID)
    assert old is not None
    old_refs = {leg.order_ref for leg in old}
    results, replaced = apply_bracket(resting, _pair(sl=94.0, tp=106.0), _PLACEMENT)
    assert len(results) == 2
    new = resting_rows(replaced, scope_tag=TAG, conid=CONID)
    assert new is not None
    new_stop, new_take = new
    assert new_stop.level == 94.0 and new_take.level == 106.0
    assert all(leg.order_ref not in old_refs for leg in new)
    assert len(replaced.orders) == 2


def test_replace_of_a_lone_sl_replaces_that_one_leg() -> None:
    """A stop-only lot's lone leg is REPLACEd, never duplicated."""
    resting = _lone_sl_book()
    old = sim_resting_legs(resting, scope_tag=TAG, conid=CONID)
    assert [kind_of(leg) for leg in old] == ["stop"]
    results, replaced = apply_bracket(
        resting, (_child(kind="stop", level=94.0),), _PLACEMENT
    )
    assert len(results) == 1
    new = sim_resting_legs(replaced, scope_tag=TAG, conid=CONID)
    assert [kind_of(leg) for leg in new] == ["stop"]
    assert new[0].level == 94.0
    assert new[0].order_ref != old[0].order_ref
    assert len(replaced.orders) == 1


@pytest.mark.asyncio
async def test_a_fired_stop_advances_the_durable_fold_without_diverging(
    tmp_path: Path,
) -> None:
    """Cycle 2's resync fires the stop; its fill lands so cycle 3 stays clean."""
    env = _env(tmp_path)
    first = await env.run()
    assert first.divergences == ()
    assert resting_rows(env.store.read(SCOPE), scope_tag=TAG, conid=CONID) is not None
    book = env.store.read(SCOPE)
    positions = [dict(r) for r in book.positions]
    positions[0]["mktPrice"] = 88.0
    env.store.write(
        SCOPE,
        replace(book, positions=tuple(positions)),
    )
    fired = await env.run()
    assert any(r.fill is not None for r in fired.results)
    assert fired.divergences == ()
    assert not fired.is_unsafe()
    assert env.ledger.executions_of(SCOPE)
    assert env.ledger.cash_of(SCOPE, 100_000.0) > 98_999.0
    third = await env.run()
    assert third.divergences == ()


@pytest.mark.asyncio
async def test_dry_run_places_no_pair_and_writes_no_json(tmp_path: Path) -> None:
    env = _env(tmp_path)
    adapter = build_sim_adapter(_request(env.ledger, dry_run=True), store=env.store)
    placed = await adapter.place_cohort(
        build_account_book(env.store, _request(env.ledger)),
        (_open_long_with_levels(),),
    )
    assert isinstance(placed, Err)
    assert env.store.read(SCOPE).orders == ()
    assert not env.store.path.exists()


@pytest.mark.asyncio
async def test_backstop_reports_a_lot_resting_nothing_as_unprotected(
    tmp_path: Path,
) -> None:
    """A lot whose bracket vanished must surface UNPROTECTED, not exit 0."""
    env = _env(tmp_path)
    await env.run()
    assert resting_rows(env.store.read(SCOPE), scope_tag=TAG, conid=CONID) is not None
    env.store.write(SCOPE, replace(env.store.read(SCOPE), orders=()))
    second = await env.run()
    assert second.is_unsafe()
    assert any(r.outcome is OrderOutcome.UNPROTECTED for r in second.results)


@pytest.mark.asyncio
async def test_guard_refusal_fires_no_stop_and_mutates_nothing(
    tmp_path: Path,
) -> None:
    """A raising ``pre_place`` guard aborts BEFORE any mutating resync."""
    from src.live.cycle import BotLiveRefusal

    env = _env(tmp_path)
    env.store.write(SCOPE, _pair_book(mark=88.0))
    before = env.store.path.read_bytes()
    assert env.ledger.executions_of(SCOPE) == ()

    def guard() -> None:
        raise BotLiveRefusal("bot appeared")

    with pytest.raises(BotLiveRefusal, match="bot appeared"):
        await env.run(pre_place=guard)
    assert env.store.path.read_bytes() == before
    book = env.store.read(SCOPE)
    (lot_row,) = book.positions
    assert _num(dict(lot_row), "position") == 10.0
    assert len(book.orders) == 2
    assert book.trades == ()
    assert env.ledger.executions_of(SCOPE) == ()
