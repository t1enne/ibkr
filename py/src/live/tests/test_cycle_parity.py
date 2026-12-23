"""Cycle parity + manual-run bot refusal (the unified ``CycleRequest``)."""

from __future__ import annotations

import json
import time
from contextlib import AbstractContextManager, nullcontext

import pandas as pd
import pytest

from src.data.venue import MARKET_CALENDARS
from src.data.xcal import venue_open_on
from src.live.adapters.sim.store import SimBook, SimBookStore, resolve_sim_book_path
from src.live.capabilities import capabilities_of
from src.live.cli import _config_scope
from src.live.cycle import BotLiveRefusal, CycleRequest, run_live_cycle
from src.live.freshness import StaleDataError
from src.live.ledger import SqliteLedger
from src.live.options import LiveOptions
from src.live.ports import BotStateView, LifeStamp, RegistryPort
from src.live.run_once import RunOnceRequest, load_strat_config, run_once
from src.live.scope import config_hash as intent_config_hash
from src.live.tests.env import (
    DataSeed,
    LivePaths,
    LotSeed,
    seed_data_db,
    seed_open_lot,
    strategy_config,
    write_strategy_config,
)
from src.live.tests.ledgers import SeedSpec, seed_strategy
from src.live.types import LiveSignal

_OPTIONS = LiveOptions(adapter="sim", dry_run=True)
#: A non-dry run: the manual-run registration (bot-live refusal) only happens
#: when the cycle may write, so those pins need the writing shape.
_LIVE_OPTIONS = LiveOptions(adapter="sim")


def _fresh_env(paths: LivePaths, age_days: float = 0.0) -> str:
    """A temp candle tape *age_days* old plus a config; returns the config path."""
    seed_data_db(
        paths.data_db,
        DataSeed(
            candle_tickers=("AAPL",),
            newest_ms=int(time.time() * 1000 - age_days * 86_400_000),
        ),
    )
    return write_strategy_config(paths.root)


def _variant(paths: LivePaths, sub: str, **overrides: object) -> str:
    """A config with the SAME stem (so the same scope) in its own directory."""
    target = paths.root / sub / "live_config.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(strategy_config(**overrides)))
    return str(target)


class _Record:
    def __init__(self, state: BotStateView) -> None:
        self.state: BotStateView = state


class _FakeRegistry(RegistryPort):
    """A RegistryPort fake: ``live`` state makes the manual-run guard refuse."""

    def __init__(self, state: BotStateView) -> None:
        self._state = state
        self.writes = 0

    def probe(self, scope: str) -> _Record | None:
        return _Record(self._state)

    def write_pid_record(self, life: LifeStamp, config_path: str) -> None:
        self.writes += 1

    def record_exit_code(self, life: LifeStamp, code: int) -> bool:
        return True

    def claim(self, scope: str) -> AbstractContextManager[None]:
        return nullcontext()


class _FlipRegistry(_FakeRegistry):
    """Reads exited at claim time, live at the in-lease re-probe."""

    def __init__(self) -> None:
        super().__init__("exited")
        self.probes = 0

    def probe(self, scope: str) -> _Record:
        self.probes += 1
        return _Record("exited" if self.probes == 1 else "live")


def test_live_and_bot_shaped_requests_agree(live_env: LivePaths) -> None:
    """Same request, two entry shapes → identical outcome + identical report."""
    path = _fresh_env(live_env)
    live = run_live_cycle(
        CycleRequest(
            config_path=path,
            options=_OPTIONS,
            manual=True,
            registry=_FakeRegistry("exited"),
        )
    )
    bot = run_live_cycle(CycleRequest(config_path=path, options=_OPTIONS))
    assert live.scope == bot.scope
    assert live.exit_code == bot.exit_code == 0
    assert live.report is not None and bot.report is not None
    assert live.report.intents == bot.report.intents
    assert live.report.results == bot.report.results


def test_both_shapes_use_the_bar_derived_max_age(live_env: LivePaths) -> None:
    """1d bars → max_age 2 through the ONE rule (no 5-day live default)."""
    path = _fresh_env(live_env, age_days=5.0)
    for request in (
        CycleRequest(
            config_path=path,
            options=_OPTIONS,
            manual=True,
            registry=_FakeRegistry("exited"),
        ),
        CycleRequest(config_path=path, options=_OPTIONS),
    ):
        with pytest.raises(StaleDataError, match=r"old \(> 2d\)"):
            run_live_cycle(request)


def test_manual_run_refused_while_bot_live(live_env: LivePaths) -> None:
    """Category 6: Decision 4 — live row + manual run → refuse, place nothing."""
    path = _fresh_env(live_env)
    registry = _FakeRegistry("live")
    with pytest.raises(BotLiveRefusal):
        run_once(
            RunOnceRequest(config_path=path, options=_LIVE_OPTIONS, registry=registry)
        )
    assert registry.writes == 0  # nothing placed, no row stamped
    assert (
        SqliteLedger(live_env.live_db).executions_of(_config_scope(path, "sim")) == ()
    )
    # The explicit override proceeds.
    code = run_once(
        RunOnceRequest(
            config_path=path,
            options=_LIVE_OPTIONS,
            registry=registry,
            force_with_bot=True,
        )
    )
    assert code == 0


def test_bot_live_appearing_after_claim_refuses_before_placement(
    live_env: LivePaths,
) -> None:
    """Cat 6: bot becomes live after the claim probe → in-lease re-probe refuses."""
    path = _fresh_env(live_env)
    with pytest.raises(BotLiveRefusal, match="live under a bot"):
        run_once(
            RunOnceRequest(
                config_path=path,
                options=_LIVE_OPTIONS,
                registry=_FlipRegistry(),
            )
        )
    assert (
        SqliteLedger(live_env.live_db).executions_of(_config_scope(path, "sim")) == ()
    )


def _seed_exposed(paths: LivePaths, stored_hash: str) -> None:
    """A scope holding one open lot, with *stored_hash* as its audit identity."""
    scope = _config_scope(write_strategy_config(paths.root), "sim")
    ledger = SqliteLedger(paths.live_db)
    seed_strategy(ledger, SeedSpec(scope, 50000.0, stored_hash, "live_test"))
    seed_open_lot(ledger, scope, LotSeed(pid="L1"))
    SimBookStore(resolve_sim_book_path()).write(
        scope,
        SimBook(
            account="SIM",
            summary={"totalcashvalue": {"amount": ledger.cash_of(scope, 0.0)}},
            positions=(
                {
                    "conid": 1,
                    "position_id": "L1",
                    "contractDesc": "AAPL",
                    "position": 10.0,
                    "avgCost": 100.0,
                    "mktPrice": 100.0,
                    "side": "long",
                },
            ),
        ),
    )


def test_friction_edit_while_exposed_proceeds_intent_edit_refuses(
    live_env: LivePaths,
) -> None:
    """Cats 1/2: friction-only edit proceeds; intent edit refuses exit 3."""
    base = _fresh_env(live_env)
    stored = intent_config_hash(load_strat_config(base))
    _seed_exposed(live_env, stored)
    friction = _variant(
        live_env, "friction", commission=0.99, initial_capital=12345, name="renamed"
    )
    ok = run_live_cycle(CycleRequest(config_path=friction, options=_OPTIONS))
    assert ok.exit_code == 0 and ok.report is not None and ok.refusal is None

    intent = _variant(live_env, "intent", warmup="200d")
    refused = run_live_cycle(CycleRequest(config_path=intent, options=_OPTIONS))
    assert refused.exit_code == 3 and refused.report is None
    assert refused.refusal is not None
    assert refused.refusal.old_hash == stored


def test_dry_preview_reports_intent_refusal(live_env: LivePaths) -> None:
    """Cats 1/2: dry exposed+intent-changed previews the SAME exit-3 refusal."""
    base = _fresh_env(live_env)
    stored = intent_config_hash(load_strat_config(base))
    _seed_exposed(live_env, stored)
    intent = _variant(live_env, "intent", warmup="200d")
    ledger = SqliteLedger(live_env.live_db)
    scope = _config_scope(intent, "sim")
    fills_before = ledger.executions_count_of(scope)

    dry = run_live_cycle(CycleRequest(config_path=intent, options=_OPTIONS))

    assert dry.exit_code == 3 and dry.report is None
    assert dry.refusal is not None
    assert dry.refusal.old_hash == stored
    assert dry.refusal.new_hash == intent_config_hash(load_strat_config(intent))
    assert ledger.executions_count_of(scope) == fills_before
    assert ledger.audit_hash_of(scope) == stored


class _SyncSpy:
    """The sync port spy: a call is counted; nothing touches the network."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, cfg: object, *, today: object) -> None:
        self.calls += 1


def test_sync_runs_once_and_a_stale_tape_still_refuses(
    live_env: LivePaths,
) -> None:
    spy = _SyncSpy()
    path = _fresh_env(live_env, age_days=5.0)
    with pytest.raises(StaleDataError, match=r"old \(> 2d\)"):
        run_live_cycle(CycleRequest(config_path=path, options=_LIVE_OPTIONS, sync=spy))
    assert spy.calls == 1


def test_sync_runs_once_and_a_fresh_tape_proceeds(live_env: LivePaths) -> None:
    spy = _SyncSpy()
    path = _fresh_env(live_env)
    outcome = run_live_cycle(
        CycleRequest(config_path=path, options=_LIVE_OPTIONS, sync=spy)
    )
    assert outcome.exit_code == 0
    assert spy.calls == 1


def _long_eni(*_args: object, **_kwargs: object) -> tuple[LiveSignal, ...]:
    return (LiveSignal("ENI.MI", "long", 1.0, (), None, 100.0, 10.0),)


def test_allow_oth_reaches_cycle_only_when_adapter_honours_it(
    live_env: LivePaths,
) -> None:
    now = pd.Timestamp.now(tz="UTC")
    market = next(m for m in MARKET_CALENDARS if not venue_open_on(now, m))
    seed = DataSeed((("ENI.MI", market),), (), ("ENI.MI",), int(time.time() * 1000))
    seed_data_db(live_env.data_db, seed)
    path = write_strategy_config(live_env.root, symbols=["ENI.MI"], exchange=market)
    outcome = run_live_cycle(
        CycleRequest(
            config_path=path,
            options=LiveOptions(adapter="sim", allow_oth=True, dry_run=True),
            signal_source=_long_eni,
        )
    )
    assert capabilities_of("sim").honours_allow_oth is False
    assert outcome.exit_code == 0
    assert outcome.report is not None and outcome.report.skipped
