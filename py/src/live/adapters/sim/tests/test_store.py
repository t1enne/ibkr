"""Critical-path tests for the JSON sim broker store."""

from __future__ import annotations

import json
from collections import namedtuple
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pandas as pd
import pytest

from src.live.adapters.ibkr.mapping import num, opt_str
from src.live.adapters.sim.adapter import (
    SimAdapter,
    build_sim_adapter,
    read_sim_account,
)
from src.live.adapters.sim.store import SimBook, SimBookStore
from src.live.cycle import exit_code_of
from src.live.pipeline import CycleInputs, run_cycle
from src.live.tests.env import live_config
from src.live.tests.fakes import signal_source
from src.live.tests.ledgers import live_ledger
from src.live.types import AdapterBuildRequest, SignalAction

TS = cast("pd.Timestamp", pd.Timestamp("2024-06-03 15:00"))
CFG = live_config()
_NO_LOG: Callable[[str], None] = lambda _m: None
_SCOPE = "sim_x_1"
LONG_10: tuple[tuple[SignalAction, float], ...] = (("long", 10.0),)
SHORT_10: tuple[tuple[SignalAction, float], ...] = (("short", 10.0),)
CLOSE: tuple[tuple[SignalAction, float], ...] = (("close", 0.0),)


_SimEnv = namedtuple("_SimEnv", "ledger store")


def _env(tmp_path: Path) -> _SimEnv:
    return _SimEnv(
        live_ledger(tmp_path / "l.sqlite"), SimBookStore(tmp_path / "sim.json")
    )


def _adapter(env: _SimEnv, *, dry_run: bool = False) -> SimAdapter:
    request = AdapterBuildRequest(
        cfg=CFG, scope=_SCOPE, ledger=env.ledger, dry_run=dry_run, log=_NO_LOG
    )
    return build_sim_adapter(request, store=env.store)


def _run(
    env: _SimEnv,
    acts: tuple[tuple[SignalAction, float], ...],
    *,
    dry_run: bool = False,
):
    return run_cycle(
        CycleInputs(
            config=CFG,
            adapter=_adapter(env, dry_run=dry_run),
            ledger=env.ledger,
            strategy_id="S1",
            scope=_SCOPE,
            config_path="x.json",
            max_age_days=0,
            dry_run=dry_run,
            db_path=None,
            now=TS,
            signal_source=signal_source(acts, TS),
        )
    )


def test_store_file_lifecycle(tmp_path: Path) -> None:
    """Absent reads empty + creates nothing; malformed reads empty; write no tmp."""
    path = tmp_path / "sim.json"
    book = SimBookStore(path).read("scope")
    assert book.account == "" and book.positions == ()
    assert not path.exists()
    path.write_text("{ not json")
    assert SimBookStore(path).read("s1").positions == ()
    out = tmp_path / "out.json"
    SimBookStore(out).write("s1", SimBook(account="SIM"))
    assert out.exists() and not out.with_suffix(".json.tmp").exists()


def test_write_then_read_round_trips(tmp_path: Path) -> None:
    store = SimBookStore(tmp_path / "sim.json")
    row = {
        "conid": 1,
        "position_id": "P1",
        "contractDesc": "AAPL",
        "position": 10.0,
        "mktPrice": 110.0,
    }
    store.write("s1", SimBook(account="SIM", positions=(row,)))
    book = store.read("s1")
    assert book.account == "SIM" and book.positions[0]["position_id"] == "P1"
    raw = json.loads((tmp_path / "sim.json").read_text())
    assert "s1" in raw["scopes"]


@pytest.mark.asyncio
async def test_a_cycle_writes_position_trade_and_cash(tmp_path: Path) -> None:
    env = _env(tmp_path)
    await _run(env, LONG_10)
    book = env.store.read(_SCOPE)
    (row,) = book.positions
    assert row["position_id"] != "" and row["contractDesc"] == "AAPL"
    assert num(row["position"]) > 0.0
    assert book.trades and opt_str(book.trades[0]["execution_id"]).endswith(":open")
    total_cash = cast("dict", book.summary["totalcashvalue"])["amount"]
    assert float(total_cash) < 100_000.0
    await _run(env, CLOSE)
    assert num(env.store.read(_SCOPE).positions[0]["position"]) == 0.0


@pytest.mark.asyncio
async def test_a_short_cycle_writes_a_short_row_and_does_not_diverge(
    tmp_path: Path,
) -> None:
    """A short open must read back short, or an unedited book diverges."""
    env = _env(tmp_path)
    await _run(env, SHORT_10)
    book = env.store.read(_SCOPE)
    (row,) = book.positions
    assert opt_str(row["side"]) == "short" and num(row["position"]) < 0.0
    again = await _run(env, SHORT_10)
    assert again.divergences == ()


def test_two_lots_of_one_symbol_stay_distinct(tmp_path: Path) -> None:
    """Sim lots are per-lot: a shared synthetic conid must not collapse them."""
    store = SimBookStore(tmp_path / "sim.json")
    row = {"conid": 1, "contractDesc": "AAPL", "avgCost": 100.0, "mktPrice": 100.0}
    store.write(
        "s1",
        SimBook(
            account="SIM",
            positions=(
                {**row, "position_id": "P1", "position": 10.0},
                {**row, "position_id": "P2", "position": 5.0},
            ),
        ),
    )
    broker = read_sim_account(store, "s1")
    assert {lot.key for lot in broker.lots} == {"P1", "P2"}


@pytest.mark.asyncio
async def test_a_hand_edit_diverges_and_is_unsafe(tmp_path: Path) -> None:
    env = _env(tmp_path)
    first = await _run(env, LONG_10)
    assert first.divergences == ()
    book = env.store.read(_SCOPE)
    positions = [dict(r) for r in book.positions]
    positions[0]["position"] = num(positions[0]["position"]) + 5.0
    env.store.write(_SCOPE, SimBook(account="SIM", positions=tuple(positions)))
    edited = await _run(env, LONG_10)
    assert edited.divergences != () and edited.is_unsafe()


@pytest.mark.asyncio
async def test_a_hand_added_lot_is_missing_ours_and_exits_three(
    tmp_path: Path,
) -> None:
    """A hand-added JSON lot has no fill behind it: ``missing_ours``, exit 3."""
    env = _env(tmp_path)
    env.store.write(
        _SCOPE,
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
    report = await _run(env, CLOSE)
    assert [(d.position_id, d.kind) for d in report.divergences] == [
        ("HAND_1", "missing_ours")
    ]
    assert exit_code_of(report, allow_unsafe=False) == 3


@pytest.mark.asyncio
async def test_dry_run_writes_no_json(tmp_path: Path) -> None:
    env = _env(tmp_path)
    await _run(env, LONG_10, dry_run=True)
    assert not env.store.path.exists()
