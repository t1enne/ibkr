"""Critical-path pins for the capability table: totality and its real gates.

A missing or wrong row is a gate that silently picks the wrong adapter's
behaviour, so the table is pinned against the adapter vocabulary AND against
the gates it replaces.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import cast

import pytest
from click.testing import CliRunner

from src.live import cli as live_cli
from src.live import run_once
from src.live.adapter import LiveAdapter
from src.live.capabilities import capabilities_of
from src.live.options import adapter_names
from src.live.scope import AdapterName
from src.live.tests.ledgers import live_ledger
from src.live.types import AdapterBuildRequest, LiveConfig

_CFG = LiveConfig(
    strategy_type="momentum",
    symbols=("AAPL",),
    initial_capital=100_000.0,
    strategy_params={},
    bars=("1d",),
    warmup="1y",
)


def test_every_adapter_has_its_own_capability_row() -> None:
    """Totality: a name in the vocabulary without a row fails here (no default)."""
    for name in adapter_names():
        caps = capabilities_of(cast("AdapterName", name))
        assert caps.name == name


def test_gateway_is_built_exactly_for_gateway_requiring_adapters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``requires_gateway`` is the gate ``_build_backend`` actually branches on."""

    def _fake_resolve(*_args: object, **_kwargs: object) -> LiveAdapter:
        return cast("LiveAdapter", object())

    monkeypatch.setattr(run_once, "resolve_adapter", _fake_resolve)
    ledger = live_ledger(tmp_path / "live.db")
    for name in adapter_names():
        adapter_name = cast("AdapterName", name)
        _adapter, gateway = run_once._build_backend(
            adapter_name,
            AdapterBuildRequest(
                cfg=_CFG,
                scope=f"{name}_cfg",
                ledger=ledger,
                dry_run=True,
                log=lambda _m: None,
            ),
        )
        assert (gateway is not None) == capabilities_of(adapter_name).requires_gateway
        if gateway is not None:
            asyncio.run(gateway.aclose())


def test_adopt_refuses_every_non_adoptable_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI's adopt refusal is driven by the capability, message unchanged."""
    settings = tmp_path / "config.toml"
    settings.write_text("")
    monkeypatch.setattr("src.config.CONFIG_PATH", settings)
    monkeypatch.setattr("src.db.path.LIVE_DB_PATH", tmp_path / "live.db")
    config = tmp_path / "cfg.json"
    config.write_text(json.dumps({"symbols": ["AAPL"]}))

    result = CliRunner().invoke(live_cli.live_adopt, [str(config), "--adapter", "sim"])

    assert capabilities_of("sim").adoptable is False
    assert result.exit_code == 1
    assert "adapter 'sim' has no broker position book to adopt from" in result.stderr


def test_ibkr_and_etoro_honour_allow_oth_sim_does_not() -> None:
    assert capabilities_of("ibkr").honours_allow_oth is True
    assert capabilities_of("etoro").honours_allow_oth is True
    assert capabilities_of("sim").honours_allow_oth is False
