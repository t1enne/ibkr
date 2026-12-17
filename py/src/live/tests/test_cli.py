"""Critical-path tests for the live CLI: exit contract, scope/adapter, dry-run.

Rendering/format tests are deliberately absent: the report's wording and layout
are not behaviour. What is pinned here is the machine contract (exit codes), the
scope resolution two adapters must never share, ``--allow-unsafe`` naming what it
suppressed, and a dry run writing nothing.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from pathlib import Path
from typing import cast

import pandas as pd
import pytest
from click.testing import CliRunner
from click.testing import Result as CliResult

from src.bt.state import ActionType, PortfolioState
from src.exec.refs import scope_tag
from src.live.cli import (
    _config_scope,
    live_cancel,
    live_group,
    load_strat_config,
)
from src.live.divergence import Divergence
from src.live.freshness import assert_data_fresh
from src.live.identity import OrderOutcome
from src.live.options import LiveOptions, effective_max_age
from src.live.pure import OrderResult
from src.live.report import CycleReport
from src.live.tests.ledgers import live_ledger
from src.live.tests.test_engine import make_candle_db
from src.live.types import (
    FeedError,
    LiveConfig,
    LiveSignal,
    OrderIntent,
    PortfolioSnapshot,
)

TS = cast("pd.Timestamp", pd.Timestamp("2024-06-03"))

BASE_CONFIG = {
    "name": "cli_test",
    "strategy_type": "vwatr_div_dsl",
    "symbols": ["AAPL", "MSFT"],
    "initial_capital": 50000,
    "commission": 0.05,
    "warmup": "300d",
    "trading_start": "2020-09-01",
    "trading_end": "2026-09-01",
    "bars": ["1d"],
    "strategy_params": {"vwatr_period": 14},
}


def write_config(path: Path, **live_keys: object) -> str:
    """Write a valid strategy config plus live-only keys; return its path."""
    doc = {**BASE_CONFIG, **live_keys}
    target = path / "live_config.json"
    target.write_text(json.dumps(doc))
    return str(target)


def _signal() -> LiveSignal:
    return LiveSignal(
        symbol="AAPL",
        action="long",
        score=0.9,
        reasons=("mfi",),
        signal_ts=TS,
        price=100.0,
        qty=0.0,
    )


def _intent() -> OrderIntent:
    return OrderIntent(
        symbol="AAPL",
        action=ActionType.long,
        qty=10.0,
        ref_price=100.0,
        reason="open long (flat->long)",
    )


def _report() -> CycleReport:
    intent = _intent()
    portfolio = PortfolioState(
        cash=49000.0,
        positions={},
        trades=(),
        equity_curve=(),
        initial_capital=50000.0,
    )
    return CycleReport(
        as_of=TS,
        signals=(_signal(),),
        intents=(intent,),
        results=(OrderResult(intent=intent, fill=None, ok=True, position_id="L1"),),
        portfolio_before=portfolio,
    )


def _unsafe_result(outcome: OrderOutcome) -> OrderResult:
    return OrderResult(
        intent=_intent(),
        fill=None,
        ok=False,
        message="x",
        outcome=outcome,
        error_kind=outcome.value,
    )


# --- scope resolution + adapter selection (INV-5) ---------------------------


# --- load_live_config -------------------------------------------------------


# --- exit code (cron must see an unsafe cycle) -------------------------------


def _invoke_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    report: CycleReport,
    *extra: str,
) -> CliResult:
    """Run one CLI cycle with a scripted report, returning the CliRunner result."""

    class FakeLedger:
        def audit_hash_of(self, *a: object, **k: object) -> None:
            return None

        def ensure_strategy(self, *a: object, **k: object) -> None: ...

    async def fake_cycle(*a: object, **k: object) -> CycleReport:
        return report

    monkeypatch.setattr("src.live.run_once.SqliteLedger", lambda *a, **k: FakeLedger())
    monkeypatch.setattr("src.live.run_once.run_cycle", fake_cycle)
    path = write_config(tmp_path)
    return CliRunner().invoke(live_group, ["run", path, *extra])


def test_live_run_missing_file_exits_two(tmp_path: Path) -> None:
    """A nonexistent CONFIG_PATH is a usage error (click exits 2)."""
    out = CliRunner().invoke(live_group, ["run", str(tmp_path / "nope.json")])
    assert out.exit_code == 2


def test_live_run_bad_configured_adapter_exits_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``[live]`` adapter typo exits 1 with a message, never a traceback.

    The type IS a correct string, so only the merge can refuse it — and it must
    refuse through the CLI's config-error path so a cron line sees exit 1.
    """
    settings = tmp_path / "config.toml"
    settings.write_text('[live]\nadapter = "smi"\n')
    # ``CONFIG_PATH`` is resolved at import, so patching the attribute is the only
    # way to point one test at its own file.
    monkeypatch.setattr("src.config.CONFIG_PATH", settings)
    config = tmp_path / "strategy.json"
    config.write_text(json.dumps(BASE_CONFIG))
    out = CliRunner().invoke(live_group, ["run", str(config), "--dry-run"])
    assert out.exit_code == 1, out.output
    assert "adapter must be one of" in out.output


def test_clean_cycle_exits_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = _invoke_run(tmp_path, monkeypatch, _report())
    assert out.exit_code == 0, out.output


def test_placement_error_exits_three(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = replace(
        _report(), placement_error=FeedError(kind="transport", message="refused")
    )
    out = _invoke_run(tmp_path, monkeypatch, report)
    assert out.exit_code == 3, out.output


def test_resync_error_exits_three(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = replace(
        _report(), resync_error=FeedError(kind="transport", message="open_orders")
    )
    out = _invoke_run(tmp_path, monkeypatch, report)
    assert out.exit_code == 3, out.output


@pytest.mark.parametrize(
    "outcome",
    [
        OrderOutcome.UNRESOLVED,
        OrderOutcome.WEDGED,
        OrderOutcome.TIMEOUT,
        OrderOutcome.DIVERGENCE,
        OrderOutcome.UNFUNDED,
    ],
)
def test_unknown_or_stuck_order_exits_three(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: OrderOutcome
) -> None:
    report = replace(_report(), results=(_unsafe_result(outcome),))
    out = _invoke_run(tmp_path, monkeypatch, report)
    assert out.exit_code == 3, out.output


def test_a_refused_close_exits_three(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D3: a refused CLOSE is a book divergence, so it must not exit 0."""
    report = replace(_report(), results=(_unsafe_result(OrderOutcome.DIVERGENCE),))
    out = _invoke_run(tmp_path, monkeypatch, report)
    assert out.exit_code == 3, out.output


def test_an_all_opens_dropped_cohort_exits_three(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D3: a STRUCTURAL cohort drop recurs every cycle, so it must not exit 0."""
    report = replace(_report(), results=(_unsafe_result(OrderOutcome.UNFUNDED),))
    out = _invoke_run(tmp_path, monkeypatch, report)
    assert out.exit_code == 3, out.output


def test_a_plain_refused_open_still_exits_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D3 boundary: a genuine broker refusal on an OPEN stays honest and safe."""
    report = replace(_report(), results=(_unsafe_result(OrderOutcome.REJECTED),))
    out = _invoke_run(tmp_path, monkeypatch, report)
    assert out.exit_code == 0, out.output


def test_allow_unsafe_suppresses_the_nonzero_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = replace(_report(), results=(_unsafe_result(OrderOutcome.WEDGED),))
    out = _invoke_run(tmp_path, monkeypatch, report, "--allow-unsafe")
    assert out.exit_code == 0, out.output


def test_allow_unsafe_emits_a_note_naming_the_suppressed_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D2: forcing exit 0 must not silence the contract — the note names what it hid.

    The note is DERIVED from the report, so it names the outcome that actually
    occurred (here a structural open drop and a refused close) rather than a
    fixed string, and it goes to stderr so stdout stays the parseable report.
    """
    report = replace(
        _report(),
        results=(
            _unsafe_result(OrderOutcome.UNFUNDED),
            _unsafe_result(OrderOutcome.DIVERGENCE),
        ),
    )
    out = _invoke_run(tmp_path, monkeypatch, report, "--allow-unsafe")
    assert out.exit_code == 0, out.output
    assert "allow-unsafe suppressed" in out.stderr
    assert OrderOutcome.UNFUNDED.value in out.stderr
    assert OrderOutcome.DIVERGENCE.value in out.stderr
    # A healthy outcome the cycle did not produce must NOT be named.
    assert OrderOutcome.TIMEOUT.value not in out.stderr


def test_allow_unsafe_names_a_divergence_in_the_suppression_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A book disagreement is an exit-3 reason; forcing exit 0 must still name it.

    ``unsafe_outcomes`` derived its list from placement/resync errors and order
    outcomes only, so a divergence-only cycle run with ``--allow-unsafe`` printed
    an EMPTY suppressed-outcomes list — silencing exactly the alert the oracle
    exists to raise.
    """
    out = _invoke_run(tmp_path, monkeypatch, _divergent_report(), "--allow-unsafe")
    assert out.exit_code == 0, out.output
    assert "divergence:AAPL:L1:qty_mismatch" in out.stderr


def test_is_unsafe_predicate_covers_errors_and_outcomes() -> None:
    assert not _report().is_unsafe()
    assert (
        replace(_report(), results=(_unsafe_result(OrderOutcome.REJECTED),)).is_unsafe()
        is False
    )
    assert replace(
        _report(), placement_error=FeedError(kind="transport", message="x")
    ).is_unsafe()
    # Advisory warnings are never unsafe (item 8 policy: a shared account can
    # move a conid this scope does not own, so it must not fail a cycle).
    assert (
        replace(_report(), warnings=("account/our-book mismatch",)).is_unsafe() is False
    )


# --- dry-run: writes nothing, takes no lease (durability INV-6) --------------


class _FakeAdapter:
    """A ``LiveAdapter`` double whose placements are recorded, never priced."""

    def __init__(self) -> None:
        self.placed: list[OrderIntent] = []
        self.owns_book = True
        self.scope = "S1"

    async def read_book(self):
        from src.live.result import Ok

        book = PortfolioState(
            cash=50000.0,
            positions={},
            trades=(),
            equity_curve=(),
            initial_capital=50000.0,
        )
        return Ok(PortfolioSnapshot(book, TS))

    async def resync(self):
        from src.live.result import Ok

        return Ok(())

    async def attest_protection(self, book):
        from src.live.result import Ok

        return Ok(())

    async def place(self, book, intent):
        from src.live.result import Ok

        self.placed.append(intent)
        return Ok(OrderResult(intent=intent, fill=None, ok=True))

    async def place_cohort(self, book, intents):
        from src.live.result import Ok

        results: list[OrderResult] = []
        for intent in intents:
            placed = await self.place(book, intent)
            results.append(cast("OrderResult", placed.value))
        return Ok(tuple(results))

    async def cancel_order(self, order_id: str):
        from src.live.result import Ok

        return Ok(None)

    async def close(self):
        from src.live.result import Ok

        return Ok(None)


class _RecordingLedger:
    """A ledger double that records every write a cycle makes (none on a dry run)."""

    def __init__(self) -> None:
        self.touched = 0
        self.recorded: list[tuple[OrderResult, ...]] = []
        self.leases: list[str] = []
        self.pruned = 0

    def ensure_strategy(self, *a: object, **k: object) -> None: ...

    def prune(self, before: pd.Timestamp) -> int:
        self.pruned += 1
        return 0

    def touch_cycle(self, scope: str, at: pd.Timestamp) -> None:
        self.touched += 1

    def cycle_lease(self, scope: str = "") -> AbstractContextManager[None]:
        self.leases.append(scope)
        return nullcontext()

    def owned_ids(self, scope: str) -> frozenset[str]:
        return frozenset()

    def executions_of(self, scope: str):
        return ()

    def record_results(self, scope: str, results, now: pd.Timestamp) -> None:
        self.recorded.append(results)


def _dry_cfg() -> LiveConfig:
    return LiveConfig(
        strategy_type="vwatr_div_dsl",
        symbols=("AAPL",),
        initial_capital=50000.0,
        strategy_params={},
        bars=("1d",),
        warmup="300d",
        size=0.5,
    )


@pytest.mark.asyncio
async def test_run_cycle_dry_run_places_nothing() -> None:
    from src.live.pipeline import run_cycle

    ledger = _RecordingLedger()
    adapter = _FakeAdapter()

    def source_fn(
        config_path: str,
        max_age_days: int | None = None,
        *,
        book: PortfolioState | None = None,
    ):
        return (_signal(),)

    report = await run_cycle(
        _dry_cfg(),
        adapter,
        ledger=ledger,
        strategy_id="S1",
        scope="S1",
        config_path="x.json",
        max_age_days=0,
        dry_run=True,
        now=TS,
        signal_source=source_fn,
    )

    assert [i.action for i in report.intents] == [ActionType.long]  # decided
    assert report.results == ()  # but nothing placed
    assert adapter.placed == []
    assert ledger.recorded == []
    assert ledger.leases == []  # a read-only run takes no lease at all
    assert ledger.touched == 0 and ledger.pruned == 0  # write-free: not even the stamp


def _row_counts(db: Path) -> dict[str, int]:
    """Row counts per live table; a missing table counts as zero."""
    con = sqlite3.connect(db)
    try:
        tables = [
            r[0]
            for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
        ]
        return {
            name: con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
            for name in tables
        }
    finally:
        con.close()


def test_dry_run_leaves_every_row_count_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read-only cycle writes NOTHING: not one row moves across the whole store.

    Asserted by row counts before vs after (behaviour), not by matching DDL
    strings: a dry run must be indistinguishable from never having run.
    """
    db = tmp_path / "live.sqlite"
    ledger = live_ledger(db)
    ledger.ensure_strategy(
        "h", "sim_cli_test_1a2b3c4d", "n", 50000.0
    )  # pre-existing row
    before = _row_counts(db)

    async def fake_cycle(*a: object, **k: object) -> CycleReport:
        return _report()

    monkeypatch.setattr(
        "src.live.run_once.SqliteLedger", lambda *a, **k: live_ledger(db)
    )
    monkeypatch.setattr("src.live.run_once.run_cycle", fake_cycle)
    path = write_config(tmp_path, adapter="sim")
    out = CliRunner().invoke(live_group, ["run", path, "--dry-run"])
    assert out.exit_code == 0, out.output

    assert _row_counts(db) == before
    assert not (
        db.parent / f"{db.name}.{scope_tag(_config_scope(path, 'sim'))}.cycle.lock"
    ).exists()


def test_ibkr_dry_run_adapter_still_refuses_to_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Defence in depth: the dry-run adapter refuses even if the CLI guard is skipped."""
    import asyncio

    from src.bt.state import PortfolioState
    from src.live.adapters.ibkr.adapter import IbkrAdapter
    from src.live.result import Err

    seen: dict[str, object] = {}

    class _Client:
        async def resolve_account(self) -> str:
            return "DU1234567"

    class _Gateway:
        def __init__(self, *a: object, **k: object) -> None:
            self.client = _Client()

        async def aclose(self) -> None:
            return None

    class FakeLedger:
        def audit_hash_of(self, *a: object, **k: object) -> None:
            return None

        def ensure_strategy(self, *a: object, **k: object) -> None: ...

        def prune(self, *a: object, **k: object) -> int:
            return 0

    monkeypatch.setattr("src.live.run_once.IbkrGateway", _Gateway)
    monkeypatch.setattr("src.live.run_once.IbkrClient", lambda *a, **k: object())
    monkeypatch.setattr(
        "src.live.adapters.ibkr.adapter.IbkrPortfolioSource", lambda *a, **k: object()
    )
    monkeypatch.setattr("src.live.run_once.SqliteLedger", lambda *a, **k: FakeLedger())

    async def fake_cycle(*a: object, **k: object) -> CycleReport:
        seen["adapter"] = a[1]
        return _report()

    monkeypatch.setattr("src.live.run_once.run_cycle", fake_cycle)
    path = write_config(tmp_path, broker="ibkr")
    out = CliRunner().invoke(
        live_group, ["run", path, "--dry-run", "--adapter", "ibkr"]
    )
    assert out.exit_code == 0, out.output
    adapter = seen["adapter"]
    assert isinstance(adapter, IbkrAdapter)
    flat = PortfolioState(
        cash=50000.0, positions={}, trades=(), equity_curve=(), initial_capital=50000.0
    )
    placed = asyncio.run(adapter.place(flat, _intent()))
    assert isinstance(placed, Err)
    assert cast("FeedError", placed.error).kind == "auth"


def test_sim_adapter_refuses_to_place_on_a_dry_run() -> None:
    """The sim adapter refuses too: a construction bug cannot place on a dry run."""
    import asyncio

    from src.bt.state import PortfolioState
    from src.live.adapters.sim.adapter import build_sim_adapter
    from src.live.result import Err

    adapter = build_sim_adapter(
        _dry_cfg(),
        "sim_x_1",
        live_ledger(tempfile.mkdtemp() + "/l.sqlite"),
        True,
        lambda _m: None,
    )
    flat = PortfolioState(
        cash=50000.0, positions={}, trades=(), equity_curve=(), initial_capital=50000.0
    )
    placed = asyncio.run(adapter.place(flat, _intent()))
    assert isinstance(placed, Err)
    assert cast("FeedError", placed.error).kind == "auth"


def _divergent_report() -> CycleReport:
    """A report whose ONLY unsafe reason is a book disagreement."""
    return replace(
        _report(),
        divergences=(
            Divergence(
                symbol="AAPL",
                position_id="L1",
                ours_qty=10.0,
                account_qty=4.0,
                kind="qty_mismatch",
            ),
        ),
    )


def test_a_divergence_makes_the_cycle_unsafe() -> None:
    # Regression: a divergence-driven cycle must report is_unsafe (exit 3 at the
    # CLI), and its ``--allow-unsafe`` counterpart must name the suppressed reason
    # — see ``test_allow_unsafe_names_a_divergence_in_the_suppression_note``. The
    # JSON report's key shape is rendering, not behaviour: not pinned here.
    assert _divergent_report().is_unsafe()


def _invoke_with_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    settings: str,
    *extra: str,
) -> tuple[CliResult, dict[str, object]]:
    """Run one cycle with a ``[live]`` table, capturing what the cycle received."""
    seen: dict[str, object] = {}

    class FakeLedger:
        def audit_hash_of(self, *a: object, **k: object) -> None:
            return None

        def ensure_strategy(self, *a: object, **k: object) -> None:
            seen["ensured"] = True

    async def fake_cycle(*a: object, **kwargs: object) -> CycleReport:
        seen.update(kwargs)
        return _report()

    config = tmp_path / "config.toml"
    config.write_text(settings)
    monkeypatch.setattr("src.config.CONFIG_PATH", config)
    monkeypatch.setattr("src.live.run_once.SqliteLedger", lambda *a, **k: FakeLedger())
    monkeypatch.setattr("src.live.run_once.run_cycle", fake_cycle)
    path = write_config(tmp_path)
    return CliRunner().invoke(live_group, ["run", path, *extra]), seen


def test_live_dry_run_comes_from_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``[live] dry_run = true`` promotes an ordinary run to a dry run.

    Pinned because the failure mode is the dangerous direction: the cycle would
    PLACE. A dry run must also write no strategy row.
    """
    out, seen = _invoke_with_settings(tmp_path, monkeypatch, "[live]\ndry_run = true\n")
    assert out.exit_code == 0, out.output
    assert seen["dry_run"] is True
    assert "ensured" not in seen


def test_live_max_age_comes_from_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``[live] max_age`` sets the staleness gate (``[bot] max_age`` does not)."""
    out, seen = _invoke_with_settings(
        tmp_path, monkeypatch, "[live]\nmax_age = 3\n[bot]\nmax_age = 40\n"
    )
    assert out.exit_code == 0, out.output
    assert seen["max_age_days"] == 3


def test_live_format_comes_from_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``[live] format = "json"`` emits the machine document."""
    out, _ = _invoke_with_settings(tmp_path, monkeypatch, '[live]\nformat = "json"\n')
    assert out.exit_code == 0, out.output
    # The report is followed by the run's log line, so parse the document only.
    document = out.output[: out.output.index("\n}") + 2]
    assert json.loads(document)["scope"]


# --- manual close resolves the SAME freshness gate as a cycle ----------------

#: Frozen clock for the gate below. The tape it is compared against is OLDER
#: than the bar-derived gate of a daily config (2 days) and YOUNGER than a
#: ``[live] max_age`` of 7 — so the two resolutions disagree, loudly.
GATE_NOW = cast("pd.Timestamp", pd.Timestamp("2024-06-03T15:00:00Z"))
STALE_TAPE = cast("pd.Timestamp", GATE_NOW - pd.Timedelta(days=3))


def _manual_close_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: str, *extra: str
) -> tuple[CliResult, dict[str, object]]:
    """Run ``live flatten`` against a 3-day-old tape; report the gate it used.

    Only the cycle BODY is scripted (the seam this module already fakes): the
    options reach it through the production merge, and the fake turns them into
    a verdict with the PRODUCTION gate — :func:`effective_max_age` on the real
    strategy config, then :func:`assert_data_fresh` on a real stale candle book.
    So exit 0-vs-1 here is decided by the command's own resolution, not by the
    fake.
    """
    seen: dict[str, object] = {}
    path = write_config(tmp_path)
    stale = tmp_path / "candles.sqlite"
    make_candle_db(stale, "AAPL", STALE_TAPE)

    class FakeLedger:
        def owned_ids(self, scope: str) -> frozenset[str]:
            return frozenset()

    def fake_run_once(config_path: str, *, options: LiveOptions, **_kw: object) -> int:
        cfg = load_strat_config(config_path)
        kept = effective_max_age(cfg, options)
        seen["max_age_days"] = kept
        assert_data_fresh(cfg.symbols, kept, GATE_NOW, stale)
        return 0

    config = tmp_path / "config.toml"
    config.write_text(settings)
    monkeypatch.setattr("src.config.CONFIG_PATH", config)
    monkeypatch.setattr("src.live.cli.SqliteLedger", lambda *a, **k: FakeLedger())
    monkeypatch.setattr("src.live.cli.run_once", fake_run_once)
    out = CliRunner().invoke(
        live_group, ["flatten", path, "--scope", _config_scope(path, "sim"), *extra]
    )
    return out, seen


@pytest.mark.db
def test_live_flatten_reads_the_staleness_gate_from_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``[live] max_age`` reaches a CLOSE, exactly as it reaches a cycle.

    Regression: ``flatten``/``close`` built a bare ``LiveOptions``, so the file's
    ``max_age`` never arrived, the gate fell back to the bar-derived 2 days, and a
    3-day-old tape refused every close. A book that cannot be closed is the one
    state an operator must never be locked into.
    """
    out, seen = _manual_close_gate(tmp_path, monkeypatch, "[live]\nmax_age = 7\n")

    assert out.exit_code == 0, out.output
    assert seen["max_age_days"] == 7


@pytest.mark.db
def test_live_flatten_refuses_a_tape_staler_than_its_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same path still REFUSES when the configured gate is tighter than the
    tape: honouring the file must not degrade into ignoring the gate."""
    out, _ = _manual_close_gate(tmp_path, monkeypatch, "[live]\nmax_age = 2\n")

    assert out.exit_code == 1, out.output
    assert "old (> 2d)" in out.output


@pytest.mark.db
def test_a_max_age_flag_beats_the_file_for_a_manual_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Precedence is one level, the same as ``live run``: flag > file > derived."""
    out, seen = _manual_close_gate(
        tmp_path, monkeypatch, "[live]\nmax_age = 2\n", "--max-age", "7"
    )

    assert out.exit_code == 0, out.output
    assert seen["max_age_days"] == 7


@pytest.mark.db
def test_a_manual_close_and_a_cycle_resolve_the_same_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One resolution, two entry points: the SAME file yields the SAME days.

    This is the bug in one assertion — a second resolution is how they diverged.
    """
    settings = "[live]\nmax_age = 7\n"
    run, cycle_seen = _invoke_with_settings(tmp_path, monkeypatch, settings)

    assert run.exit_code == 0, run.output

    _, close_seen = _manual_close_gate(tmp_path, monkeypatch, settings)
    assert close_seen["max_age_days"] == cycle_seen["max_age_days"]


# --- venue wiring (P5) ------------------------------------------------------


def test_a_live_config_declares_its_universe_venue(tmp_path: Path) -> None:
    """``exchange`` is a live-only key: it reaches ``LiveConfig`` from the JSON."""
    path = write_config(tmp_path, symbols=["ENI.MI"], exchange="bvme")

    cfg = load_strat_config(path)

    assert cfg.exchange == "BVME"
    assert cfg.symbols == ("ENI.MI",)


def test_a_config_without_a_venue_is_the_us_path(tmp_path: Path) -> None:
    assert load_strat_config(write_config(tmp_path)).exchange is None


def test_an_empty_venue_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exchange must be a non-empty venue code"):
        load_strat_config(write_config(tmp_path, exchange="  "))


def test_the_ibkr_adapter_wires_the_venue_into_both_edges(tmp_path: Path) -> None:
    """Broker and source get the SAME venue + symbol map: one translation truth."""
    from src.data.ibkr.client import IbkrClient
    from src.live.adapters.ibkr.adapter import build_ibkr_adapter
    from src.live.ledger import SqliteLedger

    cfg = LiveConfig(
        strategy_type="vwatr_div_dsl",
        symbols=("ENI.MI", "AAPL"),
        initial_capital=50000.0,
        strategy_params={},
        bars=("1d",),
        warmup="300d",
        exchange="BVME",
    )
    adapter = build_ibkr_adapter(
        cfg,
        scope="s",
        ledger=SqliteLedger(tmp_path / "l.sqlite"),
        client=IbkrClient(base_url="https://localhost:5000/v1/api/"),
        dry_run=True,
        log=lambda _m: None,
    )

    assert adapter.broker._venue_of("ENI.MI") == "BVME"  # suffix's venue
    assert adapter.broker._venue_of("AAPL") == "BVME"  # the universe default
    assert adapter.broker._symbols.broker_of("ENI.MI") == "ENI"
    assert adapter.source.symbols.key_of("ENI") == "ENI.MI"


@pytest.mark.parametrize("adapter", ["sim", "etoro"])
def test_live_cancel_refuses_non_ibkr_scopes_without_building_a_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, adapter: str
) -> None:
    """A non-ibkr ``live cancel`` exits 1 and never builds a backend.

    The etoro case pins the explicit eToro refusal; the sim case is a
    characterisation guard on the unchanged sim refusal.
    """
    cfg = write_config(tmp_path)
    scope = f"{adapter}_live_config"
    ref = f"{scope_tag(scope)}-00000000"
    builds: list[object] = []

    def record(*args: object, **kwargs: object) -> object:
        builds.append((args, kwargs))
        raise AssertionError("_build_backend must not run for a refused scope")

    monkeypatch.setattr("src.live.cli._build_backend", record)
    result = CliRunner().invoke(
        live_cancel, [cfg, "--scope", scope, "--order-ref", ref]
    )
    assert result.exit_code == 1
    assert builds == []
    if adapter == "etoro":
        assert "etoro" in result.stderr
