"""Tests for the live cycle engine: the freshness gate and ``run_cycle``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import httpx
import pandas as pd
import pytest
import respx

from src.bt.state import ActionType, PortfolioState
from src.data.ibkr.client import IbkrClient, IbkrClientConfig
from src.exec.refs import scope_tag
from src.live.adapter import LiveAdapter
from src.live.adapters.ibkr.adapter import build_ibkr_adapter
from src.live.adapters.sim.adapter import SimAdapter, build_sim_adapter
from src.live.adapters.sim.store import SimBook, SimBookStore
from src.live.book import ownership_table
from src.live.cycle import exit_code_of
from src.live.divergence import book_from_executions, guard_divergence
from src.live.lease import CycleInProgressError
from src.live.ledger import SqliteLedger
from src.live.pipeline import CycleInputs, CycleLedger, SignalSource, run_cycle
from src.live.pure import OrderResult
from src.live.report import CycleReport
from src.live.result import Ok
from src.live.tests.env import (
    IBKR_BASE,
    DataSeed,
    LivePaths,
    live_config,
    make_candle_db,
    payload,
    response,
    seed_data_db,
    tables_of,
)
from src.live.tests.fakes import (
    TS,
    ErrCohortFake,
    FakeAdapter,
    FakeOptions,
    book,
    lot,
    placed_result,
    signal_source,
)
from src.live.tests.ledgers import live_ledger
from src.live.types import (
    AdapterBuildRequest,
    LiveConfig,
    LiveSignal,
    OrderIntent,
    PortfolioSnapshot,
    SignalAction,
)

CLOSED = cast("pd.Timestamp", pd.Timestamp("2024-06-02 12:00", tz="UTC"))

CFG = live_config()

_FAKE_OPTIONS = FakeOptions()
LONG_10: tuple[tuple[SignalAction, float], ...] = (("long", 10.0),)
CLOSE: tuple[tuple[SignalAction, float], ...] = (("close", 0.0),)


def signal(action: SignalAction, qty: float = 0.0, symbol: str = "AAPL") -> LiveSignal:
    return LiveSignal(
        symbol=symbol,
        action=action,
        score=1.0,
        reasons=(),
        signal_ts=TS,
        price=100.0,
        qty=qty,
    )


def _open_result(pid: str) -> OrderResult:
    """An OK open fill minting ``<pid>:open`` — seeds ownership of *pid*."""
    intent = OrderIntent(
        symbol="AAPL",
        action=ActionType.long,
        qty=10.0,
        ref_price=100.0,
        reason="seed",
    )
    return placed_result(intent, pid)


@dataclass(frozen=True)
class _Case:
    """One scripted cycle: its temp dir, ledger, adapter, clock and signals."""

    root: Path
    adapter: LiveAdapter
    ledger: CycleLedger
    config: LiveConfig = CFG
    strategy_id: str = "S1"
    scope: str = "S1"
    now: pd.Timestamp = TS
    signals: tuple[tuple[SignalAction, float], ...] = LONG_10
    source: SignalSource | None = None
    db: Path | None = None
    dry_run: bool = False
    allow_oth: bool = False
    pre_place: Callable[[], None] | None = None


def _inputs(case: _Case) -> CycleInputs:
    """The cycle inputs *case* describes, on a fresh one-ticker candle file."""
    db = case.db
    if db is None:
        db = case.root / "c.sqlite"
        if not db.exists():
            make_candle_db(db, "AAPL", case.now)
    return CycleInputs(
        config=case.config,
        adapter=case.adapter,
        ledger=case.ledger,
        strategy_id=case.strategy_id,
        scope=case.scope,
        config_path="x.json",
        now=case.now,
        db_path=db,
        dry_run=case.dry_run,
        allow_oth=case.allow_oth,
        pre_place=case.pre_place,
        signal_source=case.source or signal_source(case.signals, TS),
    )


async def _cycle(case: _Case) -> CycleReport:
    return await run_cycle(_inputs(case))


@pytest.mark.asyncio
async def test_sim_ownership_survives_a_config_hash_change(tmp_path: Path) -> None:
    """A parameter edit re-mints the strategy id; ownership is the stable scope."""
    ledger = live_ledger(tmp_path / "l.sqlite")
    ledger.record_results("momentum", (_open_result("L1"),), TS)
    sim = replace(_FAKE_OPTIONS, ownership=ownership_table("sim"))
    report = await _cycle(
        _Case(
            tmp_path,
            FakeAdapter(book(lot("L1")), sim),
            ledger,
            strategy_id="hash-after-edit",
            scope="momentum",
            signals=CLOSE,
        )
    )
    assert [i.position_id for i in report.intents] == ["L1"]


@pytest.mark.asyncio
async def test_run_cycle_refuses_when_a_cycle_lease_is_held(tmp_path: Path) -> None:
    """A cron overlap / racing human run must refuse to start, not both place."""
    ledger = live_ledger(tmp_path / "l.sqlite")
    with ledger.cycle_lease("S1"), pytest.raises(CycleInProgressError):
        await _cycle(_Case(tmp_path, FakeAdapter(book()), ledger))


@pytest.mark.asyncio
async def test_dry_run_takes_no_lease(tmp_path: Path) -> None:
    """A read-only run must never be blocked by a live cycle holding the lease."""
    ledger = live_ledger(tmp_path / "l.sqlite")
    with ledger.cycle_lease("S1"):
        report = await _cycle(
            _Case(tmp_path, FakeAdapter(book()), ledger, dry_run=True)
        )
    assert [i.action for i in report.intents] == [ActionType.long]


@pytest.mark.asyncio
async def test_pre_place_runs_inside_lease_before_placement(tmp_path: Path) -> None:
    """Cat 6: ``pre_place`` runs under the cycle lease; raising places nothing."""
    from src.live.cycle import BotLiveRefusal

    path = tmp_path / "l.sqlite"
    adapter = FakeAdapter(book())
    held: list[bool] = []

    def guard() -> None:
        try:
            with SqliteLedger(path).cycle_lease("S1"):
                held.append(False)
        except CycleInProgressError:
            held.append(True)
        raise BotLiveRefusal("bot appeared")

    with pytest.raises(BotLiveRefusal, match="bot appeared"):
        await _cycle(_Case(tmp_path, adapter, live_ledger(path), pre_place=guard))
    assert held == [True]
    assert adapter.placed == []


@pytest.mark.asyncio
async def test_sim_unnamed_open_records_nothing(tmp_path: Path) -> None:
    """A lot the broker did not name can never be targeted by a close: not owned."""
    ledger = live_ledger(tmp_path / "l.sqlite")
    unnamed = replace(
        _FAKE_OPTIONS, ownership=ownership_table("sim"), pid_of=lambda _i: None
    )
    report = await _cycle(_Case(tmp_path, FakeAdapter(book(), unnamed), ledger))
    assert report.results[0].ok
    assert ledger.ownership_of("S1").lot_ids == frozenset()


@respx.mock
@pytest.mark.asyncio
async def test_ibkr_cycle_book_is_fold_derived_not_the_account_book(
    tmp_path: Path,
) -> None:
    """IBKR's cycle book is our fill fold; the account positions are not the book."""
    scope = "ibkr_cycle_fold_aaaa1111"
    positions = cast(
        "tuple[dict[str, object], ...]", payload("ibkr_gateway.json", "cycle_positions")
    )
    trade = dict(
        cast("list[dict[str, object]]", payload("ibkr_gateway.json", "cycle_trades"))[0]
    )
    trade["order_ref"] = f"{scope_tag(scope)}-1a2b3c4d"
    respx.get(f"{IBKR_BASE}portfolio/DU1/summary").mock(
        return_value=response("ibkr_gateway.json", "summary")
    )
    respx.post(f"{IBKR_BASE}portfolio/DU1/positions/invalidate").mock(
        return_value=response("ibkr_gateway.json", "empty_summary")
    )
    respx.get(f"{IBKR_BASE}portfolio/DU1/positions/0").mock(
        return_value=httpx.Response(200, json=list(positions))
    )
    trades = [trade]
    respx.get(f"{IBKR_BASE}iserver/account/trades").mock(
        return_value=httpx.Response(200, json=trades)
    )
    ledger = live_ledger(tmp_path / "l.sqlite")
    client = IbkrClient(IbkrClientConfig(base_url=IBKR_BASE, account="DU1"))
    adapter = build_ibkr_adapter(
        AdapterBuildRequest(
            cfg=CFG, scope=scope, ledger=ledger, dry_run=False, log=lambda _m: None
        ),
        client,
    )
    try:
        fetched = await adapter.read_book()
    finally:
        await client.aclose()

    assert isinstance(fetched, Ok)
    snapshot = cast("PortfolioSnapshot", fetched.value)
    assert list(snapshot.portfolio.positions) == ["AAPL"]
    (position,) = snapshot.portfolio.positions["AAPL"]
    assert (position.position_id, position.qty) == ("265598", 10.0)
    ours = book_from_executions(ledger.executions_of(scope))
    assert guard_divergence(ours, snapshot.portfolio) == ()


@pytest.mark.asyncio
async def test_sim_rejected_close_records_nothing(tmp_path: Path) -> None:
    """A rejected close records NOTHING: the lot stays owned for a later cycle."""
    ledger = live_ledger(tmp_path / "l.sqlite")
    ledger.record_results("S1", (_open_result("L1"),), TS)
    refusing = replace(
        _FAKE_OPTIONS, ownership=ownership_table("sim"), reject=frozenset({"AAPL"})
    )
    await _cycle(
        _Case(tmp_path, FakeAdapter(book(lot("L1")), refusing), ledger, signals=CLOSE)
    )
    assert ledger.ownership_of("S1").lot_ids == frozenset({"L1"})


@pytest.mark.asyncio
async def test_dry_run_writes_nothing(tmp_path: Path) -> None:
    """A read-only cycle writes NOTHING — not a row, not a byte of schema."""
    ledger = SqliteLedger(tmp_path / "l.sqlite")
    adapter = FakeAdapter(book())
    report = await _cycle(_Case(tmp_path, adapter, ledger, dry_run=True))

    assert [i.action for i in report.intents] == [ActionType.long]
    assert report.results == ()
    assert adapter.placed == []
    assert tables_of(tmp_path / "l.sqlite") == set()


@pytest.mark.asyncio
async def test_run_cycle_cohort_error_is_surfaced_not_silently_empty(
    tmp_path: Path,
) -> None:
    """A cohort-level ``Err`` must reach the report, not read as "0 orders" (M1)."""
    ledger = live_ledger(tmp_path / "l.sqlite")
    report = await _cycle(_Case(tmp_path, ErrCohortFake(book()), ledger))
    assert report.results == ()
    assert report.placement_error is not None
    assert report.placement_error.kind == "transport"
    assert "cohort refused" in report.placement_error.message


@pytest.mark.asyncio
async def test_dry_run_never_resyncs(tmp_path: Path) -> None:
    """resync persists state, which a read-only run must not do."""
    ledger = live_ledger(tmp_path / "l.sqlite")
    adapter = FakeAdapter(book())
    await _cycle(_Case(tmp_path, adapter, ledger, dry_run=True))
    assert adapter.resynced == 0


# --- the real sim adapter through the cycle (the seam, end to end) ----------


def _sim_adapter(
    ledger: SqliteLedger,
    scope: str,
    root: Path,
) -> SimAdapter:
    return build_sim_adapter(
        AdapterBuildRequest(
            cfg=CFG, scope=scope, ledger=ledger, dry_run=False, log=lambda _m: None
        ),
        store=SimBookStore(root / "sim.json"),
    )


@pytest.mark.asyncio
async def test_a_sim_close_settles_and_leaves_the_book_flat(tmp_path: Path) -> None:
    """A close through the adapter+ledger round trip empties the book."""
    ledger = live_ledger(tmp_path / "l.sqlite")
    scope = "sim_momentum_1a2b3c4d"

    await _cycle(
        _Case(tmp_path, _sim_adapter(ledger, scope, tmp_path), ledger, scope=scope)
    )
    assert ledger.ownership_of(scope).lot_ids != frozenset()

    closed = await _cycle(
        _Case(
            tmp_path,
            _sim_adapter(ledger, scope, tmp_path),
            ledger,
            scope=scope,
            signals=CLOSE,
        )
    )
    assert [i.action for i in closed.intents] == [ActionType.close]
    assert [r.ok for r in closed.results] == [True]
    assert ledger.ownership_of(scope).lot_ids == frozenset()


@pytest.mark.asyncio
async def test_a_hand_edited_account_lot_is_a_divergence_and_unsafe(
    tmp_path: Path,
) -> None:
    """The sim divergence path: our fill fold vs the JSON account book disagree."""
    ledger = live_ledger(tmp_path / "l.sqlite")
    scope = "sim_momentum_1a2b3c4d"
    SimBookStore(tmp_path / "sim.json").write(
        scope,
        SimBook(
            account="SIM",
            positions=(
                {
                    "conid": 265598,
                    "position_id": "HAND_1",
                    "contractDesc": "AAPL",
                    "position": 5.0,
                    "avgCost": 100.0,
                    "mktPrice": 100.0,
                    "currency": "USD",
                },
            ),
        ),
    )

    report = await _cycle(
        _Case(
            tmp_path,
            _sim_adapter(ledger, scope, tmp_path),
            ledger,
            scope=scope,
            signals=CLOSE,
        )
    )
    assert [d.position_id for d in report.divergences] == ["HAND_1"]
    assert report.divergences[0].kind == "missing_ours"
    assert report.is_unsafe()


@pytest.mark.asyncio
async def test_closed_venue_skips_placement_and_exits_clean(tmp_path: Path) -> None:
    """A closed venue skips its symbol, places nothing and exits 0."""
    ledger = live_ledger(tmp_path / "l.sqlite")
    adapter = FakeAdapter(book())
    report = await _cycle(_Case(tmp_path, adapter, ledger, now=CLOSED))

    assert [i.symbol for i in report.intents] == ["AAPL"]
    assert adapter.placed == []
    assert "place" not in adapter.events
    assert report.results == ()
    assert [s.intent.symbol for s in report.skipped] == ["AAPL"]
    assert report.skipped[0].next_open == pd.Timestamp("2024-06-03 13:30", tz="UTC")
    assert not report.is_unsafe()
    assert exit_code_of(report, False) == 0


@pytest.mark.asyncio
async def test_allow_oth_bypasses_closed_venue_precheck(tmp_path: Path) -> None:
    """``allow_oth`` is the documented escape hatch past the venue gate."""
    ledger = live_ledger(tmp_path / "l.sqlite")
    adapter = FakeAdapter(book())
    report = await _cycle(_Case(tmp_path, adapter, ledger, now=CLOSED, allow_oth=True))
    assert [p.symbol for p in adapter.placed] == ["AAPL"]
    assert report.skipped == ()
    assert [r.ok for r in report.results] == [True]


@pytest.mark.asyncio
async def test_venue_precheck_is_per_symbol_not_one_global_flag(
    live_env: LivePaths,
) -> None:
    """A closed venue skips ITS symbol only; the same cycle still places the US leg."""
    ts = cast("pd.Timestamp", pd.Timestamp("2026-04-06 15:00", tz="UTC"))
    symbols = ("AAPL", "ENI.MI")
    seed_data_db(
        live_env.data_db,
        DataSeed(
            symbols=(("AAPL", "SMART"), ("ENI.MI", "BVME")),
            candle_tickers=symbols,
            newest_ms=int(ts.timestamp() * 1000),
        ),
    )

    def source(
        config_path: str,
        max_age_days: int | None = None,
        *,
        book: PortfolioState | None = None,
    ) -> tuple[LiveSignal, ...]:
        return tuple(signal("long", 10.0, symbol) for symbol in symbols)

    adapter = FakeAdapter(book())
    report = await _cycle(
        _Case(
            live_env.root,
            adapter,
            SqliteLedger(live_env.live_db),
            config=replace(CFG, symbols=symbols),
            now=ts,
            source=source,
            db=live_env.data_db,
        )
    )
    assert [p.symbol for p in adapter.placed] == ["AAPL"]
    assert [s.intent.symbol for s in report.skipped] == ["ENI.MI"]
    assert report.skipped[0].market == "BVME"
    assert report.skipped[0].next_open == pd.Timestamp("2026-04-07 07:00", tz="UTC")
    assert not report.is_unsafe()


pytestmark = pytest.mark.db
