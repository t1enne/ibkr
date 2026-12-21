"""Cycle parity + manual-run bot refusal (the unified ``CycleRequest``).

Categories (AGENTS.md ``src/live`` eligibility): exit contract (2), money/book
outcomes (3), durability (6), reconcile posture (7). What is pinned:

* the SAME ``CycleRequest`` built the live way (manual, registry-stamping) and
  the bot way (non-manual) yields identical exit code, intents and results —
  divergence between entry points was the original complaint;
* both entry points resolve the SAME bar-derived ``max_age`` (the one
  ``effective_max_age`` rule), never a per-entry replacement;
* a manual run refused while its bot is live exits before any placement
  (Decision 4), and ``force_with_bot`` is the explicit override.

Methodology: the pipeline's ``run_cycle`` is replaced with a scripted report
(the same seam ``test_cli`` uses) behind a fake ledger/registry; assertions
are on outcomes and the kwargs the cycle received, not on rendering or wiring
shape. The fake cycle returning a fixed report makes this a parity pin over
the composition, not over placement (placement is pinned in ``test_engine``).
"""

from __future__ import annotations

import json
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pandas as pd
import pytest

from src.bt.state import ActionType, PortfolioState
from src.live.adapter import LiveAdapter
from src.live.cycle import BotLiveRefusal, CycleRequest, run_live_cycle
from src.live.options import LiveOptions
from src.live.pipeline import CycleInputs
from src.live.ports import BotStateView, LifeStamp, RegistryPort
from src.live.pure import OrderResult
from src.live.report import CycleReport
from src.live.run_once import RunOnceRequest, load_strat_config, run_once
from src.live.scope import config_hash as intent_config_hash
from src.live.types import ExecutionRecord, LiveSignal, OrderIntent

TS = cast("pd.Timestamp", pd.Timestamp("2024-06-03"))

CONFIG = {
    "name": "parity",
    "strategy_type": "vwatr_div_dsl",
    "symbols": ["AAPL"],
    "initial_capital": 50000,
    "commission": 0.05,
    "warmup": "300d",
    "trading_start": "2020-09-01",
    "trading_end": "2026-09-01",
    "bars": ["1d"],
    "strategy_params": {"vwatr_period": 14},
}


def _write(tmp_path: Path) -> str:
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(CONFIG))
    return str(path)


def _report() -> CycleReport:
    intent = OrderIntent(
        symbol="AAPL",
        action=ActionType.long,
        qty=10.0,
        ref_price=100.0,
        reason="open long (flat->long)",
    )
    signal = LiveSignal(
        symbol="AAPL",
        action="long",
        score=0.9,
        reasons=("x",),
        signal_ts=TS,
        price=100.0,
        qty=0.0,
    )
    return CycleReport(
        as_of=TS,
        signals=(signal,),
        intents=(intent,),
        results=(OrderResult(intent=intent, fill=None, ok=True, position_id="L1"),),
        portfolio_before=PortfolioState(
            cash=49000.0,
            positions={},
            trades=(),
            equity_curve=(),
            initial_capital=50000.0,
        ),
    )


class _FakeLedger:
    def audit_hash_of(self, *a: object, **k: object) -> None:
        return None

    def ensure_strategy(self, *a: object, **k: object) -> None: ...


class _ExposedLedger:
    """Stored intent hash + one OPEN AAPL lot (the guard's exposed case)."""

    def __init__(self, stored: str) -> None:
        self._stored = stored
        self.ensured: list[tuple[object, ...]] = []

    def audit_hash_of(self, *a: object, **k: object) -> str:
        return self._stored

    def ensure_strategy(self, *a: object, **k: object) -> None:
        self.ensured.append(a)

    def executions_of(self, scope: str) -> tuple[ExecutionRecord, ...]:
        return (
            ExecutionRecord(
                scope=scope,
                execution_id="e1",
                conid=None,
                symbol="AAPL",
                side="BUY",
                qty=10.0,
                price=100.0,
                commission=1.0,
                cash_delta=-1001.0,
                ts=TS,
                position_id="L1",
            ),
        )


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

    @contextmanager
    def claim(self, scope: str) -> Generator[None]:
        yield None


def _install(
    monkeypatch: pytest.MonkeyPatch,
    seen: dict[str, object],
    ledger: object = None,
) -> None:
    fake = ledger if ledger is not None else _FakeLedger()
    monkeypatch.setattr("src.live.run_once.SqliteLedger", lambda *a, **k: fake)

    async def fake_cycle(inputs: CycleInputs) -> CycleReport:
        seen.update(
            {"max_age_days": inputs.max_age_days, "allow_oth": inputs.allow_oth}
        )
        # Mimic the pipeline contract: the in-lease guard runs BEFORE
        # placement, so a refusal here means nothing was placed (calls 0).
        if callable(inputs.pre_place):
            inputs.pre_place()
        calls = seen.get("calls", 0)
        seen["calls"] = calls + 1 if isinstance(calls, int) else 1
        return _report()

    monkeypatch.setattr("src.live.run_once.run_cycle", fake_cycle)


def test_live_and_bot_shaped_requests_agree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same request, two entry shapes → identical outcome + identical max_age."""
    _install(monkeypatch, {})
    path = _write(tmp_path)
    options = LiveOptions(adapter="sim")
    live = run_live_cycle(
        CycleRequest(
            config_path=path,
            options=options,
            manual=True,
            registry=_FakeRegistry("exited"),
        )
    )
    bot = run_live_cycle(CycleRequest(config_path=path, options=options))
    assert live.scope == bot.scope
    assert live.exit_code == bot.exit_code == 0
    assert live.report is not None and bot.report is not None
    assert live.report.intents == bot.report.intents
    assert live.report.results == bot.report.results


def test_both_shapes_use_the_bar_derived_max_age(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1d bars → max_age 2 through the ONE rule (no 5-day live default)."""
    seen: dict[str, object] = {}
    _install(monkeypatch, seen)
    path = _write(tmp_path)
    run_live_cycle(CycleRequest(config_path=path, options=LiveOptions(adapter="sim")))
    assert seen["max_age_days"] == 2


def test_manual_run_refused_while_bot_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Category 6: Decision 4 — live row + manual run → refuse, place nothing."""
    seen: dict[str, object] = {}
    _install(monkeypatch, seen)
    path = _write(tmp_path)
    registry = _FakeRegistry("live")
    with pytest.raises(BotLiveRefusal):
        run_once(
            RunOnceRequest(
                config_path=path,
                options=LiveOptions(adapter="sim"),
                registry=registry,
            )
        )
    assert seen.get("calls", 0) == 0
    # The explicit override proceeds.
    code = run_once(
        RunOnceRequest(
            config_path=path,
            options=LiveOptions(adapter="sim"),
            registry=registry,
            force_with_bot=True,
        )
    )
    assert code == 0
    assert seen["calls"] == 1


class _FlipRegistry(_FakeRegistry):
    """Reads exited at claim time, live at the in-lease re-probe."""

    def __init__(self) -> None:
        super().__init__("exited")
        self.probes = 0

    def probe(self, scope: str) -> _Record:
        self.probes += 1
        return _Record("exited" if self.probes == 1 else "live")


def _write_variant(tmp_path: Path, sub: str, **over: object) -> str:
    path = tmp_path / sub / "cfg.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**CONFIG, **over}))
    return str(path)


def test_friction_edit_while_exposed_proceeds_intent_edit_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cats 1/2: friction-only edit proceeds; intent edit refuses exit 3.

    Characterization of the fix: the guard now diffs INTENT hashes, so a
    fees/capital/name edit is not an intent change even while exposed.
    """
    base = _write(tmp_path)
    stored = intent_config_hash(load_strat_config(base))
    ledger = _ExposedLedger(stored)
    seen: dict[str, object] = {}
    _install(monkeypatch, seen, ledger)
    friction = _write_variant(
        tmp_path, "friction", commission=0.99, initial_capital=12345, name="renamed"
    )
    ok = run_live_cycle(
        CycleRequest(config_path=friction, options=LiveOptions(adapter="sim"))
    )
    assert ok.exit_code == 0 and ok.report is not None and ok.refusal is None
    assert seen["calls"] == 1

    intent = _write_variant(tmp_path, "intent", warmup="200d")
    refused = run_live_cycle(
        CycleRequest(config_path=intent, options=LiveOptions(adapter="sim"))
    )
    assert refused.exit_code == 3 and refused.report is None
    assert refused.refusal is not None
    assert refused.refusal.old_hash == stored
    assert seen["calls"] == 1  # unchanged: nothing placed for the refusal


def test_dry_preview_reports_intent_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cats 1/2: dry exposed+intent-changed previews the SAME exit-3 refusal.

    Characterization: dry writes nothing and takes no lease (no strategy
    row, no cycle), but the refusal outcome/fields/exit match non-dry.
    """
    base = _write(tmp_path)
    stored = intent_config_hash(load_strat_config(base))
    ledger = _ExposedLedger(stored)
    seen: dict[str, object] = {}
    _install(monkeypatch, seen, ledger)
    intent = _write_variant(tmp_path, "intent", warmup="200d")
    dry = run_live_cycle(
        CycleRequest(
            config_path=intent,
            options=LiveOptions(adapter="sim", dry_run=True),
        )
    )
    assert dry.exit_code == 3 and dry.report is None
    assert dry.refusal is not None
    assert dry.refusal.old_hash == stored
    assert dry.refusal.new_hash == intent_config_hash(load_strat_config(intent))
    assert seen.get("calls", 0) == 0
    assert ledger.ensured == []


def test_bot_live_appearing_after_claim_refuses_before_placement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cat 6: bot becomes live after the claim probe → in-lease re-probe refuses."""
    seen: dict[str, object] = {}
    _install(monkeypatch, seen)
    path = _write(tmp_path)
    with pytest.raises(BotLiveRefusal, match="live under a bot"):
        run_once(
            RunOnceRequest(
                config_path=path,
                options=LiveOptions(adapter="sim"),
                registry=_FlipRegistry(),
            )
        )
    assert seen.get("calls", 0) == 0


@dataclass(frozen=True)
class _AllowOthCase:
    adapter: str
    expected: bool


@pytest.mark.parametrize(
    "case",
    [
        _AllowOthCase("ibkr", True),
        _AllowOthCase("etoro", True),
        _AllowOthCase("sim", False),
    ],
)
def test_allow_oth_reaches_cycle_only_when_adapter_honours_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: _AllowOthCase,
) -> None:
    seen: dict[str, object] = {}
    _install(monkeypatch, seen)
    monkeypatch.setattr(
        "src.live.run_once._build_backend",
        lambda *a, **k: (cast("LiveAdapter", object()), None),
    )
    path = _write(tmp_path)
    outcome = run_live_cycle(
        CycleRequest(
            config_path=path,
            options=LiveOptions(adapter=case.adapter, allow_oth=True, dry_run=True),
        )
    )
    assert outcome.exit_code == 0
    assert seen["allow_oth"] is case.expected
