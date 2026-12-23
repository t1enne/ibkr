"""Critical-path tests for the live CLI: exit contract, scope/adapter, dry-run."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import httpx
import pandas as pd
import pytest
from click.testing import CliRunner
from click.testing import Result as CliResult

from src.bt.state import ActionType, PortfolioState, Position
from src.config import read_live_config
from src.data.ibkr.client import IbkrClient, IbkrClientConfig
from src.exec.refs import scope_tag
from src.live.cli import _config_scope, live_cancel, live_group, load_strat_config
from src.live.cycle import exit_code_of
from src.live.divergence import Divergence
from src.live.identity import OrderOutcome
from src.live.ledger import SqliteLedger
from src.live.options import (
    LiveOptionOverrides,
    LiveOptions,
    effective_max_age,
    merge_live_options,
)
from src.live.pipeline import _targets_of
from src.live.pure import OrderResult
from src.live.report import CycleReport, unsafe_outcomes
from src.live.result import Err
from src.live.tests.env import (
    DataSeed,
    LivePaths,
    LotSeed,
    live_config,
    seed_data_db,
    seed_open_lot,
    write_strategy_config,
)
from src.live.tests.ledgers import SeedSpec, seed_strategy
from src.live.types import FeedError, LiveConfig, LiveSignal, OrderIntent

TS = cast("pd.Timestamp", pd.Timestamp("2024-06-03 15:00"))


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


# --- the exit-code rule (cron must see an unsafe cycle) ----------------------


def test_clean_cycle_exits_zero() -> None:
    assert exit_code_of(_report(), False) == 0


@pytest.mark.parametrize(
    "field",
    ["placement_error", "resync_error"],
)
def test_a_cycle_error_exits_three(field: str) -> None:
    report = replace(_report(), **{field: FeedError(kind="transport", message="x")})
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
    """D3: an unresolved/wedged/timed-out order, a refused close or a structural
    cohort drop must not exit 0 — each one recurs every cycle until seen."""
    report = replace(_report(), results=(_unsafe_result(outcome),))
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
    """D2: forcing exit 0 must not silence the contract — the note names what it hid."""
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
    """A book disagreement is an exit-3 reason; forcing exit 0 must still name it."""
    assert exit_code_of(_divergent_report(), True) == 0
    assert "divergence:AAPL:L1:qty_mismatch" in capsys.readouterr().err


def test_advisory_warnings_are_never_unsafe() -> None:
    """Item 8 policy: a shared account can move a conid we do not own, so a
    warning must not fail a cycle."""
    assert (
        replace(_report(), warnings=("account/our-book mismatch",)).is_unsafe() is False
    )


# --- temp tape + config wiring -----------------------------------------------


@dataclass(frozen=True)
class _TapeSpec:
    """The temp candle tape + ``config.toml`` one CLI run is given."""

    settings: str = ""
    tape_age_days: float = 0.0


def _tape_env(paths: LivePaths, spec: _TapeSpec = _TapeSpec()) -> str:
    """A candle tape *spec.tape_age_days* old + the config.toml; the config path."""
    paths.write_config_toml(spec.settings)
    seed_data_db(
        paths.data_db,
        DataSeed(
            candle_tickers=("AAPL",),
            newest_ms=int(time.time() * 1000 - spec.tape_age_days * 86_400_000),
        ),
    )
    return write_strategy_config(paths.root)


def _run_cycle_cli(paths: LivePaths, spec: _TapeSpec) -> CliResult:
    """``live run --dry-run --adapter sim`` over the temp tape."""
    path = _tape_env(paths, spec)
    return CliRunner().invoke(
        live_group, ["run", path, "--dry-run", "--adapter", "sim"]
    )


def _flatten_cli(paths: LivePaths, spec: _TapeSpec, *extra: str) -> CliResult:
    """``live flatten --dry-run`` against the temp tape, with *extra* flags."""
    path = _tape_env(paths, spec)
    scope = _config_scope(path, "sim")
    return CliRunner().invoke(
        live_group, ["flatten", path, "--scope", scope, "--dry-run", *extra]
    )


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


# --- the CLI's own refusals --------------------------------------------------


def test_live_run_missing_file_exits_two(tmp_path: Path) -> None:
    """A nonexistent CONFIG_PATH is a usage error (click exits 2)."""
    out = CliRunner().invoke(live_group, ["run", str(tmp_path / "nope.json")])
    assert out.exit_code == 2


def test_live_run_bad_configured_adapter_exits_one(live_env: LivePaths) -> None:
    """A ``[live]`` adapter typo exits 1 with a message, never a traceback."""
    live_env.write_config_toml('[live]\nadapter = "smi"\n')
    config = write_strategy_config(live_env.root)
    out = CliRunner().invoke(live_group, ["run", str(config), "--dry-run"])
    assert out.exit_code == 1, out.output


# --- dry-run: writes nothing, takes no lease (durability INV-6) --------------


def test_dry_run_leaves_every_row_count_unchanged(live_env: LivePaths) -> None:
    """A read-only cycle writes NOTHING: not one row moves across the whole store."""
    ledger = SqliteLedger(live_env.live_db)
    seed_strategy(
        ledger, SeedSpec("sim_cli_test_1a2b3c4d", 50000.0, "h", "n")
    )  # pre-existing row
    before = _row_counts(live_env.live_db)
    path = write_strategy_config(live_env.root)
    scope = _config_scope(path, "sim")
    out = CliRunner().invoke(
        live_group, ["flatten", path, "--scope", scope, "--dry-run", "--max-age", "0"]
    )
    assert out.exit_code == 0, out.output

    assert _row_counts(live_env.live_db) == before
    assert not (
        live_env.live_db.parent / f"live.db.{scope_tag(scope)}.cycle.lock"
    ).exists()


@pytest.mark.parametrize("adapter", ["ibkr", "sim"])
def test_a_dry_run_adapter_still_refuses_to_place(
    live_env: LivePaths, adapter: str
) -> None:
    """Defence in depth: the dry-run adapter refuses even if the CLI guard is skipped."""
    from src.live.adapters.ibkr.adapter import build_ibkr_adapter
    from src.live.adapters.sim.adapter import build_sim_adapter
    from src.live.types import AdapterBuildRequest

    request = AdapterBuildRequest(
        cfg=_dry_cfg(),
        scope=f"{adapter}_x",
        ledger=SqliteLedger(live_env.live_db),
        dry_run=True,
        log=lambda _m: None,
    )
    built = (
        build_ibkr_adapter(
            request,
            IbkrClient(IbkrClientConfig(base_url="https://localhost:5000/v1/api/")),
        )
        if adapter == "ibkr"
        else build_sim_adapter(request)
    )
    flat = PortfolioState(
        cash=50000.0, positions={}, trades=(), equity_curve=(), initial_capital=50000.0
    )
    placed = asyncio.run(built.place(flat, _intent()))
    assert isinstance(placed, Err)
    assert cast("FeedError", placed.error).kind == "auth"


def _dry_cfg() -> LiveConfig:
    return live_config(
        strategy_type="vwatr_div_dsl", initial_capital=50000.0, warmup="300d", size=0.5
    )


def test_cli_maps_an_unsafe_cycle_to_exit_three(live_env: LivePaths) -> None:
    """End-to-end: the CLI turns an unsafe cycle report into the process exit 3."""
    ledger = SqliteLedger(live_env.live_db)
    path = _tape_env(live_env, _TapeSpec())
    scope = _config_scope(path, "sim")
    seed_open_lot(ledger, scope, LotSeed(pid="L1"))  # a lot the sim book lacks

    out = CliRunner().invoke(
        live_group, ["flatten", path, "--scope", scope, "--dry-run", "--max-age", "0"]
    )

    assert out.exit_code == 3, out.output


def test_live_dry_run_comes_from_the_file(live_env: LivePaths) -> None:
    """``[live] dry_run = true`` promotes an ordinary flatten to a dry run."""
    ledger = SqliteLedger(live_env.live_db)
    seed_strategy(ledger, SeedSpec("sim_other_1a2b3c4d", 50000.0, "h", "n"))
    before = _row_counts(live_env.live_db)
    live_env.write_config_toml("[live]\ndry_run = true\n")
    path = write_strategy_config(live_env.root)
    scope = _config_scope(path, "sim")
    out = CliRunner().invoke(
        live_group, ["flatten", path, "--scope", scope, "--max-age", "0"]
    )
    assert out.exit_code == 0, out.output
    assert _row_counts(live_env.live_db) == before


# --- the ONE staleness-gate resolution, both entry points --------------------


@pytest.mark.db
def test_live_max_age_comes_from_the_file(live_env: LivePaths) -> None:
    """``[live] max_age`` sets the staleness gate (``[bot] max_age`` does not)."""
    out = _run_cycle_cli(
        live_env,
        _TapeSpec("[live]\nmax_age = 3\n[bot]\nmax_age = 40\n", tape_age_days=5.0),
    )
    assert out.exit_code == 1, out.output


@pytest.mark.db
def test_live_flatten_reads_the_staleness_gate_from_the_file(
    live_env: LivePaths,
) -> None:
    """``[live] max_age`` reaches a CLOSE, exactly as it reaches a cycle."""
    out = _flatten_cli(live_env, _TapeSpec("[live]\nmax_age = 7\n", tape_age_days=3.0))
    assert out.exit_code == 0, out.output


@pytest.mark.db
def test_live_flatten_refuses_a_tape_staler_than_its_gate(live_env: LivePaths) -> None:
    """The same path still REFUSES when the configured gate is tighter than the
    tape: honouring the file must not degrade into ignoring the gate."""
    out = _flatten_cli(live_env, _TapeSpec("[live]\nmax_age = 2\n", tape_age_days=3.0))
    assert out.exit_code == 1, out.output


@pytest.mark.db
def test_a_max_age_flag_beats_the_file_for_a_manual_close(live_env: LivePaths) -> None:
    """Precedence is one level, the same as ``live run``: flag > file > derived."""
    out = _flatten_cli(
        live_env,
        _TapeSpec("[live]\nmax_age = 2\n", tape_age_days=3.0),
        "--max-age",
        "7",
    )
    assert out.exit_code == 0, out.output


@pytest.mark.db
def test_a_manual_close_and_a_cycle_resolve_the_same_gate(live_env: LivePaths) -> None:
    """One resolution, two entry points: the SAME file yields the SAME days."""
    live_env.write_config_toml("[live]\nmax_age = 7\n")
    cfg = load_strat_config(write_strategy_config(live_env.root))
    cycle_options = merge_live_options(
        LiveOptionOverrides(), read_live_config(), LiveOptions()
    )
    assert effective_max_age(cfg, cycle_options) == 7

    out = _flatten_cli(live_env, _TapeSpec("[live]\nmax_age = 7\n", tape_age_days=3.0))
    assert out.exit_code == 0, out.output


# --- venue wiring (P5) ------------------------------------------------------


@pytest.mark.parametrize("adapter", ["sim", "etoro"])
def test_live_cancel_refuses_non_ibkr_scopes_without_building_a_backend(
    live_env: LivePaths, adapter: str
) -> None:
    """Regression (etoro) / characterisation (sim): a non-ibkr cancel exits 1."""
    import respx

    cfg = write_strategy_config(live_env.root)
    scope = f"{adapter}_live_config"
    ref = f"{scope_tag(scope)}-00000000"
    with respx.mock(assert_all_called=False) as router:
        router.route(url__regex=".*").mock(return_value=httpx.Response(500))
        result = CliRunner().invoke(
            live_cancel, [cfg, "--scope", scope, "--order-ref", ref]
        )
        assert len(router.calls) == 0
    assert result.exit_code == 1


def test_live_config_venue_round_trips_and_empty_is_refused(tmp_path: Path) -> None:
    """A ``[live]`` venue reaches the config; absent is US; blank refuses."""
    bvme = write_strategy_config(tmp_path, symbols=["ENI.MI"], exchange="bvme")
    assert load_strat_config(bvme).exchange == "BVME"
    assert load_strat_config(write_strategy_config(tmp_path)).exchange is None
    with pytest.raises(ValueError, match="exchange must be a non-empty venue code"):
        load_strat_config(write_strategy_config(tmp_path, exchange="  "))


def test_targets_of_projects_etoro_pid_and_never_a_fake_zero() -> None:
    """``etoro:<pid>`` projects its pid; a non-numeric id is None."""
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
    book = PortfolioState(0.0, {"AAPL": (etoro,), "MSFT": (odd,)}, (), (), 0.0)
    targets = {t.symbol: t for t in _targets_of(book)}
    assert (targets["AAPL"].conid, targets["AAPL"].position_id) == (
        910000001,
        "etoro:910000001",
    )
    assert (targets["MSFT"].conid, targets["MSFT"].position_id) == (None, "sim:L1")
