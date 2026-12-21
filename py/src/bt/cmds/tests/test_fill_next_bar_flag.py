"""`--fill-next-bar` resolves and reaches the config the command runs with.

Goal: prove the CLI wires the flag through the ONE merge helper and stamps the
resolved value onto ``StrategyConfig`` — the only object the fan-out workers
(sweep/split/optimize) receive, so a value left off it is silently lost in
every worker process.
Methodology: ``CliRunner`` over the real command group with the run entry
points stubbed to capture the config they were handed; ``config.toml`` is a
temp file via the patched ``src.config.CONFIG_PATH``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner, Result

from src.bt.cli import bt_group
from src.bt.sweep import SweepRequest
from src.bt.types import StrategyConfig

_STRATEGY = {
    "name": "t",
    "strategy_type": "momentum_compression_breakout_dsl",
    "symbols": ["AAPL"],
    "initial_capital": 10000.0,
    "commission": 0.5,
    "warmup": "0d",
    "trading_start": "2025-01-01",
    "trading_end": "2025-12-31",
    "bars": ["1d"],
    "strategy_params": {},
}


@pytest.mark.parametrize("command", ["run", "split", "sweep", "optimize"])
def test_every_bt_command_offers_both_flag_directions(command: str) -> None:
    result = CliRunner().invoke(bt_group, [command, "--help"])
    assert result.exit_code == 0, result.output
    assert "--fill-next-bar" in result.output
    assert "--no-fill-next-bar" in result.output


@dataclass(frozen=True)
class _RunCase:
    """One ``--fill-next-bar`` precedence case: config file, strategy JSON, flags."""

    settings: str | None
    overrides: Mapping[str, object]
    extra: tuple[str, ...]
    expected: bool


_CASES = [
    _RunCase(None, {}, (), True),  # code default
    _RunCase("[bt]\nfill_next_bar = false\n", {}, (), False),  # config.toml
    _RunCase("[bt]\nfill_next_bar = false\n", {}, ("--fill-next-bar",), True),  # flag
    _RunCase(None, {"fill_next_bar": False}, (), False),  # strategy JSON
    _RunCase(None, {"fill_next_bar": True}, ("--no-fill-next-bar",), False),  # flag
]


def _strategy_file(tmp_path: Path, overrides: Mapping[str, object]) -> str:
    path = tmp_path / "strat.json"
    path.write_text(json.dumps({**_STRATEGY, **overrides}))
    return str(path)


def _invoke_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: _RunCase,
) -> tuple[Result, StrategyConfig | None]:
    """Invoke ``bt run`` and return (result, the config it ran with)."""
    toml = tmp_path / "config.toml"
    if case.settings is not None:
        toml.write_text(case.settings)
    monkeypatch.setattr("src.config.CONFIG_PATH", toml)
    seen: dict[str, StrategyConfig] = {}

    def _capture(conf: StrategyConfig, **_kwargs: object) -> SimpleNamespace:
        seen["cfg"] = conf
        return SimpleNamespace()

    monkeypatch.setattr("src.bt.run_backtest_results", _capture)
    monkeypatch.setattr(
        "src.bt.output.render_result_json", lambda results, include_trades: {}
    )
    path = _strategy_file(tmp_path, case.overrides)
    result = CliRunner().invoke(bt_group, ["run", path, "-F", "json", *case.extra])
    return result, seen.get("cfg")


@pytest.mark.parametrize("case", _CASES)
def test_run_stamps_the_resolved_value_onto_the_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: _RunCase,
) -> None:
    result, cfg = _invoke_run(tmp_path, monkeypatch, case)
    assert result.exit_code == 0, result.output
    assert cfg is not None
    assert cfg.fill_next_bar is case.expected


def test_bad_config_toml_value_is_a_usage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A typo in ``[bt]`` exits 2 with the reason, never a traceback."""
    broken = _RunCase('[bt]\nfill_next_bar = "yes"\n', {}, (), True)
    result, cfg = _invoke_run(tmp_path, monkeypatch, broken)
    assert result.exit_code == 2, result.output
    assert "bt.fill_next_bar must be true/false" in result.output
    assert cfg is None


def test_sweep_hands_the_resolved_value_to_the_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fan-out entry receives the stamped config, not a bare flag."""
    toml = tmp_path / "config.toml"
    toml.write_text("[bt]\nfill_next_bar = true\n")
    monkeypatch.setattr("src.config.CONFIG_PATH", toml)
    seen: dict[str, StrategyConfig] = {}

    def _capture(request: SweepRequest, *_args: object, **_kwargs: object) -> list:
        seen["cfg"] = request.cfg
        return []

    monkeypatch.setattr("src.bt.sweep.run_sweep", _capture)
    monkeypatch.setattr(
        "src.bt.sweep.render_sweep_report", lambda *_args, **_kwargs: ""
    )
    path = _strategy_file(tmp_path, {})
    result = CliRunner().invoke(bt_group, ["sweep", path, "{}", "--no-fill-next-bar"])
    assert result.exit_code == 0, result.output
    assert seen["cfg"].fill_next_bar is False
