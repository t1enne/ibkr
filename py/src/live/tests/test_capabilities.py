"""Critical-path pins for the capability table: totality and its real gates."""

from __future__ import annotations

import asyncio
from typing import cast

from click.testing import CliRunner

from src.live import cli as live_cli
from src.live import run_once
from src.live.capabilities import capabilities_of
from src.live.options import adapter_names
from src.live.scope import AdapterName
from src.live.tests.env import LivePaths, live_config
from src.live.tests.ledgers import live_ledger
from src.live.types import AdapterBuildRequest


def test_adopt_refuses_every_non_adoptable_adapter(live_env: LivePaths) -> None:
    """The CLI's adopt refusal is driven by the capability, message unchanged."""
    config = live_env.root / "cfg.json"
    config.write_text('{"symbols": ["AAPL"]}')

    result = CliRunner().invoke(live_cli.live_adopt, [str(config), "--adapter", "sim"])

    assert capabilities_of("sim").adoptable is False
    assert result.exit_code == 1
    assert "adapter 'sim' has no broker position book to adopt from" in result.stderr


def test_every_adapter_has_its_own_capability_row() -> None:
    """Totality: a name in the vocabulary without a row fails here (no default)."""
    for name in adapter_names():
        assert capabilities_of(cast("AdapterName", name)).name == name


def test_ibkr_and_etoro_honour_allow_oth_sim_does_not() -> None:
    assert capabilities_of("ibkr").honours_allow_oth is True
    assert capabilities_of("etoro").honours_allow_oth is True
    assert capabilities_of("sim").honours_allow_oth is False


def test_gateway_is_built_exactly_for_gateway_requiring_adapters(
    etoro_env: LivePaths,
) -> None:
    """``requires_gateway`` is the gate ``_build_backend`` actually branches on."""
    request = AdapterBuildRequest(
        cfg=live_config(),
        scope="gw",
        ledger=live_ledger(etoro_env.live_db),
        dry_run=True,
        log=lambda _m: None,
    )
    for name in adapter_names():
        adapter_name = cast("AdapterName", name)
        adapter, gateway = run_once._build_backend(adapter_name, request)
        assert adapter is not None
        assert (gateway is not None) == capabilities_of(adapter_name).requires_gateway
        if gateway is not None:
            asyncio.run(gateway.aclose())
