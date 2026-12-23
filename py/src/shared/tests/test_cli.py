"""``TypedCommand`` + ``args_from_params``: the Click boundary for wide commands."""

from __future__ import annotations

from dataclasses import dataclass

import click
import pytest
from click.testing import CliRunner

from src.shared.cli import TypedCommand, args_from_params


@dataclass(frozen=True)
class RunCli:
    config_path: str
    dry_run: bool
    mode: str | None


@dataclass(frozen=True)
class PairCli:
    left: int
    right: int


@dataclass
class MutableCli:
    config_path: str


class NotADataclass:
    """Stand-in for a payload type that was never made a dataclass."""


@click.command("run", cls=TypedCommand)
@click.argument("config_path")
@click.option("--dry-run", is_flag=True, help="Print only.")
@click.option("--mode", type=click.Choice(["paper", "live"]), default=None)
def _run(args: RunCli) -> None:
    click.echo(f"{args.config_path} dry={args.dry_run} mode={args.mode}")


@click.command("fail", cls=TypedCommand)
@click.option("--left", type=int, default=1)
@click.option("--right", type=int, default=2)
def _fail(args: PairCli) -> None:
    raise click.ClickException(f"{args.left}/{args.right}")


@click.command("too-many", cls=TypedCommand)
@click.option("--left", type=int, default=1)
def _too_many(left: int, right: int) -> None:  # pragma: no cover - never called
    click.echo(str(left + right))


@click.command("unannotated", cls=TypedCommand)
@click.option("--left", type=int, default=1)
def _unannotated(left) -> None:  # pragma: no cover - never called
    click.echo(str(left))


def test_handler_receives_parsed_options_and_keeps_flag_defaults() -> None:
    live = CliRunner().invoke(_run, ["cfg.json", "--dry-run", "--mode", "live"])
    default = CliRunner().invoke(_run, ["cfg.json"])
    assert live.exit_code == default.exit_code == 0
    assert live.output == "cfg.json dry=True mode=live\n"
    assert default.output == "cfg.json dry=False mode=None\n"


def test_click_exceptions_still_map_to_exit_code_one() -> None:
    result = CliRunner().invoke(_fail, [])
    assert result.exit_code == 1
    assert "1/2" in result.output


def test_args_from_params_rejects_bad_wiring() -> None:
    with pytest.raises(TypeError, match="unexpected=\\['dry_run'\\]"):
        args_from_params(PairCli, {"left": 1, "right": 2, "dry_run": True})
    with pytest.raises(TypeError, match="missing=\\['right'\\]"):
        args_from_params(PairCli, {"left": 1})
    with pytest.raises(TypeError, match="must be a frozen dataclass"):
        args_from_params(MutableCli, {"config_path": "cfg.json"})
    with pytest.raises(TypeError, match="not a dataclass"):
        args_from_params(NotADataclass, {})


def test_handler_needs_exactly_one_annotated_payload_parameter() -> None:
    with pytest.raises(TypeError, match="exactly one parameter"):
        CliRunner().invoke(_too_many, [], catch_exceptions=False)
    with pytest.raises(TypeError, match="must annotate its payload"):
        CliRunner().invoke(_unannotated, [], catch_exceptions=False)
