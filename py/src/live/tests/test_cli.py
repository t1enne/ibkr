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
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import pandas as pd
import pytest
from click.testing import CliRunner
from click.testing import Result as CliResult

from src.bt.state import ActionType, FillEvent, PortfolioState, Position
from src.config import read_live_config
from src.db.models.broker_symbol import BROKER_SYMBOL_DDL
from src.exec.refs import scope_tag
from src.live.cli import (
    _config_scope,
    live_cancel,
    live_group,
    load_strat_config,
)
from src.live.cycle import exit_code_of
from src.live.divergence import Divergence
from src.live.identity import OrderOutcome
from src.live.ledger import SqliteLedger, StrategySeed
from src.live.options import (
    LiveOptionOverrides,
    LiveOptions,
    effective_max_age,
    merge_live_options,
)
from src.live.pipeline import CycleInputs, _targets_of, run_cycle
from src.live.pure import OrderResult, intent_to_signal
from src.live.report import CycleReport, unsafe_outcomes
from src.live.tests.ledgers import live_ledger
from src.live.tests.test_engine import make_candle_db
from src.live.types import (
    AdapterBuildRequest,
    FeedError,
    LiveConfig,
    LiveSignal,
    OrderIntent,
)

TS = cast("pd.Timestamp", pd.Timestamp("2024-06-03 15:00"))


@dataclass(frozen=True)
class _CliEnv:
    """Temp-dir + monkeypatch pair the CLI helpers drive."""

    tmp_path: Path
    monkeypatch: pytest.MonkeyPatch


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


#: Exit-code rule: ``run_once`` returns ``exit_code_of(report, allow_unsafe)`` and
#: both CLIs turn that code into the process exit (the CLI plumbing is pinned
#: end-to-end below). These tests pin the rule over real report values.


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


def test_clean_cycle_exits_zero() -> None:
    assert exit_code_of(_report(), False) == 0


def test_placement_error_exits_three() -> None:
    report = replace(
        _report(), placement_error=FeedError(kind="transport", message="refused")
    )
    assert exit_code_of(report, False) == 3


def test_resync_error_exits_three() -> None:
    report = replace(
        _report(), resync_error=FeedError(kind="transport", message="open_orders")
    )
    assert exit_code_of(report, False) == 3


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
def test_unknown_or_stuck_order_exits_three(outcome: OrderOutcome) -> None:
    report = replace(_report(), results=(_unsafe_result(outcome),))
    assert exit_code_of(report, False) == 3


def test_a_refused_close_exits_three() -> None:
    """D3: a refused CLOSE is a book divergence, so it must not exit 0."""
    report = replace(_report(), results=(_unsafe_result(OrderOutcome.DIVERGENCE),))
    assert exit_code_of(report, False) == 3


def test_an_all_opens_dropped_cohort_exits_three() -> None:
    """D3: a STRUCTURAL cohort drop recurs every cycle, so it must not exit 0."""
    report = replace(_report(), results=(_unsafe_result(OrderOutcome.UNFUNDED),))
    assert exit_code_of(report, False) == 3


def test_a_plain_refused_open_still_exits_zero() -> None:
    """D3 boundary: a genuine broker refusal on an OPEN stays honest and safe."""
    report = replace(_report(), results=(_unsafe_result(OrderOutcome.REJECTED),))
    assert exit_code_of(report, False) == 0


def test_pending_result_is_safe_and_exits_zero(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An accepted PENDING order claims no fill and is not an unsafe outcome."""
    pending = OrderResult(
        intent=_intent(),
        fill=None,
        ok=True,
        message="accepted pending",
        outcome=OrderOutcome.PENDING,
        filled_qty=0.0,
    )
    report = replace(_report(), results=(pending,))
    assert report.is_unsafe() is False
    assert unsafe_outcomes(report) == ()
    assert exit_code_of(report, False) == 0
    assert exit_code_of(report, True) == 0
    assert capsys.readouterr().err == ""


def test_allow_unsafe_suppresses_the_nonzero_exit() -> None:
    report = replace(_report(), results=(_unsafe_result(OrderOutcome.WEDGED),))
    assert exit_code_of(report, True) == 0


def test_allow_unsafe_emits_a_note_naming_the_suppressed_outcome(
    capsys: pytest.CaptureFixture[str],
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
    assert exit_code_of(report, True) == 0
    err = capsys.readouterr().err
    assert "allow-unsafe suppressed" in err
    assert OrderOutcome.UNFUNDED.value in err
    assert OrderOutcome.DIVERGENCE.value in err
    # A healthy outcome the cycle did not produce must NOT be named.
    assert OrderOutcome.TIMEOUT.value not in err


def test_allow_unsafe_names_a_divergence_in_the_suppression_note(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A book disagreement is an exit-3 reason; forcing exit 0 must still name it.

    ``unsafe_outcomes`` derived its list from placement/resync errors and order
    outcomes only, so a divergence-only cycle run with ``--allow-unsafe`` printed
    an EMPTY suppressed-outcomes list — silencing exactly the alert the oracle
    exists to raise.
    """
    assert exit_code_of(_divergent_report(), True) == 0
    assert "divergence:AAPL:L1:qty_mismatch" in capsys.readouterr().err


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
async def test_run_cycle_dry_run_places_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.live.adapters.sim.adapter import build_sim_adapter
    from src.live.adapters.sim.store import resolve_sim_book_path

    monkeypatch.setattr("src.db.path.LIVE_DB_PATH", tmp_path / "live.db")
    ledger = live_ledger(tmp_path / "live.db")
    adapter = build_sim_adapter(
        AdapterBuildRequest(
            cfg=_dry_cfg(),
            scope="S1",
            ledger=ledger,
            dry_run=True,
            log=lambda _m: None,
        )
    )

    def source_fn(
        config_path: str,
        max_age_days: int | None = None,
        *,
        book: PortfolioState | None = None,
    ) -> tuple[LiveSignal, ...]:
        return (_signal(),)

    report = await run_cycle(
        CycleInputs(
            config=_dry_cfg(),
            adapter=adapter,
            ledger=ledger,
            strategy_id="S1",
            scope="S1",
            config_path="x.json",
            max_age_days=0,
            dry_run=True,
            now=TS,
            signal_source=source_fn,
        )
    )

    assert [i.action for i in report.intents] == [ActionType.long]  # decided
    assert report.results == ()  # but nothing placed
    assert ledger.executions_of("S1") == ()  # nothing recorded
    assert ledger.scopes_of_store() == ()  # no strategy row
    assert not resolve_sim_book_path().exists()  # nothing written to the broker book
    # a read-only run takes no lease at all
    assert not (tmp_path / f"live.db.{scope_tag('S1')}.cycle.lock").exists()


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


def _settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str = "") -> Path:
    """Point ``config.toml`` at a test-owned file (the file edge)."""
    path = tmp_path / "config.toml"
    path.write_text(text)
    monkeypatch.setattr("src.config.CONFIG_PATH", path)
    return path


def _flat_scope(path: str) -> str:
    """The sim scope ``live flatten --scope`` must be given for *path*."""
    return _config_scope(path, "sim")


def test_dry_run_leaves_every_row_count_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read-only cycle writes NOTHING: not one row moves across the whole store.

    Asserted by row counts before vs after (behaviour), not by matching DDL
    strings: a dry run must be indistinguishable from never having run.
    """
    db = tmp_path / "live.sqlite"
    monkeypatch.setattr("src.db.path.LIVE_DB_PATH", db)
    _settings(tmp_path, monkeypatch)
    ledger = live_ledger(db)
    ledger.ensure_strategy(
        StrategySeed(
            strategy_id="h",
            scope="sim_cli_test_1a2b3c4d",
            name="n",
            initial_capital=50000.0,
        )
    )  # pre-existing row
    before = _row_counts(db)
    path = write_config(tmp_path)
    scope = _flat_scope(path)
    out = CliRunner().invoke(
        live_group,
        ["flatten", path, "--scope", scope, "--dry-run", "--max-age", "0"],
    )
    assert out.exit_code == 0, out.output

    assert _row_counts(db) == before
    assert not (db.parent / f"{db.name}.{scope_tag(scope)}.cycle.lock").exists()


def test_ibkr_dry_run_adapter_still_refuses_to_place(tmp_path: Path) -> None:
    """Defence in depth: the dry-run adapter refuses even if the CLI guard is skipped."""
    import asyncio

    from src.data.ibkr.client import IbkrClient, IbkrClientConfig
    from src.live.adapters.ibkr.adapter import build_ibkr_adapter
    from src.live.result import Err

    adapter = build_ibkr_adapter(
        AdapterBuildRequest(
            cfg=_dry_cfg(),
            scope="s",
            ledger=live_ledger(tmp_path / "l.sqlite"),
            dry_run=True,
            log=lambda _m: None,
        ),
        IbkrClient(IbkrClientConfig(base_url="https://localhost:5000/v1/api/")),
    )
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
        AdapterBuildRequest(
            cfg=_dry_cfg(),
            scope="sim_x_1",
            ledger=live_ledger(tempfile.mkdtemp() + "/l.sqlite"),
            dry_run=True,
            log=lambda _m: None,
        )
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


def _seed_open_lot(ledger: SqliteLedger, scope: str, pid: str = "L1") -> None:
    """One stored open fill, so the scope holds a lot in its fill fold."""
    intent = OrderIntent(
        symbol="AAPL",
        action=ActionType.long,
        qty=10.0,
        ref_price=100.0,
        reason="seed",
    )
    result = OrderResult(
        intent=intent,
        fill=FillEvent(
            signal=intent_to_signal(intent, TS),
            filled_qty=10.0,
            executed_price=100.0,
            commission=0.0,
            slippage=0.0,
            timestamp=TS,
        ),
        ok=True,
        position_id=pid,
    )
    ledger.record_results(scope, (result,), TS)


def test_cli_maps_an_unsafe_cycle_to_exit_three(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end: the CLI turns an unsafe cycle report into the process exit 3."""
    live_db = tmp_path / "live.db"
    monkeypatch.setattr("src.db.path.LIVE_DB_PATH", live_db)
    _settings(tmp_path, monkeypatch)
    ledger = live_ledger(live_db)
    path = write_config(tmp_path)
    scope = _flat_scope(path)
    _seed_open_lot(ledger, scope)  # our fold holds a lot the sim book lacks

    out = CliRunner().invoke(
        live_group,
        ["flatten", path, "--scope", scope, "--dry-run", "--max-age", "0"],
    )

    assert out.exit_code == 3, out.output


def _cycle_dry_run(
    env: _CliEnv,
    settings: str,
    *,
    tape_age_days: float,
) -> CliResult:
    """Run ``live run --dry-run --adapter sim`` over a temp ledger + candle db."""
    live_db = env.tmp_path / "live.db"
    env.monkeypatch.setattr("src.db.path.LIVE_DB_PATH", live_db)
    live_ledger(live_db)
    _settings(env.tmp_path, env.monkeypatch, settings)
    candle_db = env.tmp_path / "ibkr.db"
    make_candle_db(
        candle_db,
        "AAPL",
        cast(
            "pd.Timestamp",
            pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=tape_age_days),
        ),
    )
    env.monkeypatch.setattr("src.db.path.DEFAULT_DB_PATH", candle_db)
    path = write_config(env.tmp_path)
    return CliRunner().invoke(
        live_group, ["run", path, "--dry-run", "--adapter", "sim"]
    )


def test_live_dry_run_comes_from_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``[live] dry_run = true`` promotes an ordinary flatten to a dry run.

    Pinned because the failure mode is the dangerous direction: the cycle would
    WRITE (strategy row) and could place. A dry run must write no row.
    """
    live_db = tmp_path / "live.db"
    monkeypatch.setattr("src.db.path.LIVE_DB_PATH", live_db)
    ledger = live_ledger(live_db)
    ledger.ensure_strategy(
        StrategySeed(
            strategy_id="h",
            scope="sim_other_1a2b3c4d",
            name="n",
            initial_capital=50000.0,
        )
    )
    before = _row_counts(live_db)
    _settings(tmp_path, monkeypatch, "[live]\ndry_run = true\n")
    path = write_config(tmp_path)
    scope = _flat_scope(path)
    out = CliRunner().invoke(
        live_group, ["flatten", path, "--scope", scope, "--max-age", "0"]
    )
    assert out.exit_code == 0, out.output
    assert _row_counts(live_db) == before


@pytest.mark.db
def test_live_max_age_comes_from_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``[live] max_age`` sets the staleness gate (``[bot] max_age`` does not).

    A 5-day-old tape refuses with the FILE's ``old (> 3d)`` — derived would say
    ``> 2d`` and ``[bot] max_age = 40`` would let it through.
    """
    out = _cycle_dry_run(
        _CliEnv(tmp_path, monkeypatch),
        "[live]\nmax_age = 3\n[bot]\nmax_age = 40\n",
        tape_age_days=5.0,
    )
    assert out.exit_code == 1, out.output
    assert "old (> 3d)" in out.output


# --- manual close resolves the SAME freshness gate as a cycle ----------------


def _manual_close_gate(
    env: _CliEnv,
    settings: str,
    *extra: str,
    tape_age_days: float = 3.0,
) -> CliResult:
    """Run ``live flatten --dry-run`` against a tape *tape_age_days* old.

    Real CLI over a temp ledger + candle book: exit 0-vs-1 is decided by the
    command's own gate resolution, not by a fake.
    """
    live_db = env.tmp_path / "live.db"
    env.monkeypatch.setattr("src.db.path.LIVE_DB_PATH", live_db)
    live_ledger(live_db)
    _settings(env.tmp_path, env.monkeypatch, settings)
    candle_db = env.tmp_path / "ibkr.db"
    make_candle_db(
        candle_db,
        "AAPL",
        cast(
            "pd.Timestamp",
            pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=tape_age_days),
        ),
    )
    env.monkeypatch.setattr("src.db.path.DEFAULT_DB_PATH", candle_db)
    path = write_config(env.tmp_path)
    return CliRunner().invoke(
        live_group,
        ["flatten", path, "--scope", _flat_scope(path), "--dry-run", *extra],
    )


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
    out = _manual_close_gate(_CliEnv(tmp_path, monkeypatch), "[live]\nmax_age = 7\n")

    assert out.exit_code == 0, out.output


@pytest.mark.db
def test_live_flatten_refuses_a_tape_staler_than_its_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same path still REFUSES when the configured gate is tighter than the
    tape: honouring the file must not degrade into ignoring the gate."""
    out = _manual_close_gate(_CliEnv(tmp_path, monkeypatch), "[live]\nmax_age = 2\n")

    assert out.exit_code == 1, out.output
    assert "old (> 2d)" in out.output


@pytest.mark.db
def test_a_max_age_flag_beats_the_file_for_a_manual_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Precedence is one level, the same as ``live run``: flag > file > derived."""
    out = _manual_close_gate(
        _CliEnv(tmp_path, monkeypatch), "[live]\nmax_age = 2\n", "--max-age", "7"
    )

    assert out.exit_code == 0, out.output


@pytest.mark.db
def test_a_manual_close_and_a_cycle_resolve_the_same_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One resolution, two entry points: the SAME file yields the SAME days.

    The cycle side resolves through the production merge + ``effective_max_age``;
    the close side is the real CLI passing a 3-day tape the 2-day derived gate
    would refuse. This is the bug in one assertion — a second resolution is how
    they diverged.
    """
    settings = "[live]\nmax_age = 7\n"
    _settings(tmp_path, monkeypatch, settings)
    cfg = load_strat_config(write_config(tmp_path))
    cycle_options = merge_live_options(
        LiveOptionOverrides(), read_live_config(), LiveOptions()
    )
    assert effective_max_age(cfg, cycle_options) == 7

    out = _manual_close_gate(_CliEnv(tmp_path, monkeypatch), settings)
    assert out.exit_code == 0, out.output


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


@pytest.mark.parametrize("adapter", ["sim", "etoro"])
def test_live_cancel_refuses_non_ibkr_scopes_without_building_a_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, adapter: str
) -> None:
    """Regression (etoro) / characterisation (sim): a non-ibkr cancel exits 1.

    Neither refused scope reaches the broker: no HTTP request is attempted.
    """
    import respx
    from httpx import Response

    monkeypatch.setattr("src.db.path.LIVE_DB_PATH", tmp_path / "live.db")
    _settings(tmp_path, monkeypatch)
    cfg = write_config(tmp_path)
    scope = f"{adapter}_live_config"
    ref = f"{scope_tag(scope)}-00000000"
    with respx.mock(assert_all_called=False) as router:
        router.route(url__regex=".*").mock(return_value=Response(500))
        result = CliRunner().invoke(
            live_cancel, [cfg, "--scope", scope, "--order-ref", ref]
        )
        assert len(router.calls) == 0
    assert result.exit_code == 1
    if adapter == "etoro":
        assert "etoro" in result.stderr
    else:
        assert "broker-only" in result.stderr


def test_attestation_projects_an_etoro_lot_pid_and_never_a_fake_zero() -> None:
    """Reporting only: ``etoro:<pid>`` projects its pid; a non-numeric id is None."""
    etoro = Position(
        symbol="AAPL",
        qty=1.0,
        entry_price=100.0,
        entry_time=TS,
        stop_loss=90.0,
        take_profit=None,
        last_price=100.0,
        type=ActionType.long,
        position_id="etoro:910000001",
    )
    odd = replace(etoro, symbol="MSFT", position_id="sim:L1")
    book = PortfolioState(
        cash=0.0,
        positions={"AAPL": (etoro,), "MSFT": (odd,)},
        trades=(),
        equity_curve=(),
        initial_capital=0.0,
    )
    by_symbol = {target.symbol: target for target in _targets_of(book)}
    assert by_symbol["AAPL"].conid == 910000001
    assert by_symbol["AAPL"].position_id == "etoro:910000001"
    assert by_symbol["MSFT"].conid is None
    assert by_symbol["MSFT"].position_id == "sim:L1"


# --- eToro --sync runs like any other adapter (P2) --------------------------

_ETORO_PORTFOLIO = "https://public-api.etoro.com/api/v1/trading/info/demo/portfolio"


def _etoro_run_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    tape_age_days: float,
) -> str:
    """Temp live+candle DBs, eToro credentials and a temp config.toml; cfg path.

    The candle DB also holds the real ``broker_symbol`` DDL so the eToro broker
    read can map the captured portfolio fixture's instrument ids.
    """
    live_db = tmp_path / "live.db"
    monkeypatch.setattr("src.db.path.LIVE_DB_PATH", live_db)
    live_ledger(live_db)
    data_db = tmp_path / "data.sqlite"
    conn = sqlite3.connect(data_db)
    conn.execute(
        "CREATE TABLE candle (conid INTEGER NOT NULL, ticker TEXT NOT NULL,"
        " timestamp INTEGER NOT NULL, open REAL, high REAL, low REAL,"
        " close REAL, volume REAL)"
    )
    conn.execute(BROKER_SYMBOL_DDL)
    # The loaders drop the bucket still open at the request end, and the screen
    # anchors that end on the newest row — so a one-row tape leaves an empty
    # feed and the run dies indexing it. Seed a short COMPLETED daily history
    # below the newest row: ``tape_age_days`` still describes MAX(timestamp)
    # (all the staleness gate reads), the older days give the screen its bars.
    base_ms = int(time.time() * 1000 - tape_age_days * 86_400_000)
    conn.executemany(
        "INSERT INTO candle VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (1, "AAPL", base_ms - day * 86_400_000, 100.0, 100.0, 100.0, 100.0, 1.0)
            for day in range(4)
        ],
    )
    conn.executemany(
        "INSERT INTO broker_symbol (broker, ticker, broker_id, updated_at, source)"
        " VALUES ('etoro', ?, ?, 't', 'capture:2026-01-01')",
        (("AAPL", "3000"), ("TSLA", "3006")),
    )
    conn.commit()
    conn.close()
    monkeypatch.setattr("src.db.path.DEFAULT_DB_PATH", data_db)
    monkeypatch.setenv("ETORO_PUBLIC_KEY", "public")
    monkeypatch.setenv("ETORO_API_KEY", "user")
    settings = tmp_path / "config.toml"
    settings.write_text("[live]\nmax_age = 2\n")
    monkeypatch.setattr("src.config.CONFIG_PATH", settings)
    return write_config(tmp_path, symbols=["AAPL"])


class _SyncSpy:
    """The ``sync_cfg`` seam: records calls; a call here is the regression."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(
        self, cfg: LiveConfig, *, today: object, timeout_s: float = 0.0
    ) -> None:
        del cfg, today, timeout_s
        self.calls += 1


def test_etoro_sync_runs_and_a_stale_tape_still_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q-D: --sync runs for eToro, and the staleness gate still fails closed."""
    path = _etoro_run_env(tmp_path, monkeypatch, tape_age_days=5.0)
    spy = _SyncSpy()
    monkeypatch.setattr("src.live.cli.sync_cfg", spy)

    result = CliRunner().invoke(
        live_group, ["run", path, "--adapter", "etoro", "--sync"]
    )

    assert result.exit_code == 1, result.output
    assert "old (> 2d)" in result.output
    assert "NOT synced" not in result.stderr
    assert spy.calls == 1


def test_etoro_sync_runs_and_a_fresh_tape_proceeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q-D: a fresh tape proceeds past the gate after the download runs."""
    import respx
    from httpx import Response

    path = _etoro_run_env(tmp_path, monkeypatch, tape_age_days=0.0)
    spy = _SyncSpy()
    monkeypatch.setattr("src.live.cli.sync_cfg", spy)
    fixture = Path(__file__).resolve().parents[1] / "adapters" / "etoro" / "tests"
    doc = json.loads((fixture / "fixtures" / "portfolio_demo.json").read_text())

    with respx.mock(assert_all_called=False) as router:
        route = router.get(_ETORO_PORTFOLIO).mock(
            return_value=Response(int(doc["status"]), json=doc["body"])
        )
        result = CliRunner().invoke(
            live_group, ["run", path, "--adapter", "etoro", "--sync"]
        )

    assert route.call_count >= 1, result.output
    assert result.exit_code == 0, result.output
    assert "old (" not in result.output
    assert "NOT synced" not in result.stderr
    assert spy.calls == 1
