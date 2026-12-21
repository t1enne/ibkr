"""Sync P1 pins: scope/dispatch derivation, grep gates, eligible-cfg bars."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest

from src.live.adapter import resolve_adapter
from src.live.adapters.etoro.adapter import EtoroAdapter, EtoroClient
from src.live.adapters.etoro.tests.conftest import CFG
from src.live.scope import AdapterName, parse_scope
from src.live.tests.ledgers import live_ledger
from src.live.types import AdapterBuildRequest


def test_dispatch_scope_and_unknown_adapter_fail_closed(
    tmp_path: Path, data_db: Path
) -> None:
    """scope parses etoro; resolve_adapter builds etoro; unknown refuses."""
    parts = parse_scope("etoro_momo_breadth_div_us")
    assert parts is not None and parts.adapter == "etoro"
    parts_sim = parse_scope("sim_momo")
    assert parts_sim is not None and parts_sim.adapter == "sim"
    assert parse_scope("bogus_momo") is None
    ledger = live_ledger(tmp_path / "ledger.sqlite")
    built = resolve_adapter(
        "etoro",
        AdapterBuildRequest(
            cfg=CFG,
            scope="etoro_momo_breadth_div_us",
            ledger=ledger,
            dry_run=True,
            log=lambda _m: None,
        ),
        EtoroClient(public_key="P", user_key="U"),
    )
    assert isinstance(built, EtoroAdapter)
    with pytest.raises(ValueError, match="refusing to fall through"):
        resolve_adapter(
            cast("AdapterName", "bogus"),
            AdapterBuildRequest(
                cfg=CFG,
                scope="x",
                ledger=ledger,
                dry_run=True,
                log=lambda _m: None,
            ),
        )


def test_etoro_code_never_touches_ibkr_exposure_fold() -> None:
    """§D.8 pin: no etoro code path may call the conid exposure fold."""
    here = Path(__file__).parents[1]
    for path in (here / "adapter.py", here / "seed.py"):
        assert "booked_net" not in path.read_text()


def test_exactly_one_brokername_literal_in_src() -> None:
    """§D.4 grep gate: one live BrokerName literal; bt's vocab is distinct.

    The literal lives in ``src/shared/brokers.py`` — the leaf both the LIVE and the
    DATA layer may import (a qualified ``symbol.ticker`` validates the same
    vocabulary), with ``src.live.scope`` re-exporting it. Still exactly one hit:
    the guard's teeth are the count, not the file name.
    """
    needle = 'Literal["ibkr", ' + '"etoro"]'  # split so this test is not a hit
    src = Path(__file__).resolve().parents[4]
    hits = [
        str(path)
        for path in src.rglob("*.py")
        if needle in path.read_text(errors="ignore")
    ]
    assert hits == [str(src / "shared" / "brokers.py")]
    assert "BrokerName" in (src / "live" / "scope.py").read_text(), (
        "scope re-exports it"
    )
    bt = (src / "bt" / "types.py").read_text()
    assert needle not in bt, "bt's same-named vocabulary must stay a different literal"


def test_eligible_cfg_bars_gate() -> None:
    """The etoro-eligible cfg is hourly-native: bars[0]=='1h' (spec §E P1)."""
    cfg_path = (
        Path(__file__).resolve().parents[5] / "strats/pass/momo_breadth_div_us.json"
    )
    cfg = json.loads(cfg_path.read_text())
    assert cfg["bars"][0] == "1h"
    assert cfg["bars"] == ["1h", "1d"]
