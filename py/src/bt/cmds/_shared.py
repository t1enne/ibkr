"""Shared CLI helpers used across the bt command modules."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import click
import pandas as pd

if TYPE_CHECKING:
    from src.bt.types import StrategyConfig


def _json_default(o):
    """JSON fallback encoder for non-native objects at the output edge.

    Converts pandas Timestamps (equity/z-score) and Enum members to plain
    values. Used only when serializing CLI output — never inside engine logic.
    """
    if isinstance(o, pd.Timestamp):
        return str(o)
    value = getattr(o, "value", None)
    if value is not None:
        return value
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def parse_param_grid(raw: str) -> dict:
    """Parse a JSON-like param grid, tolerating unquoted bare keys.

    Accepts strict JSON and shorthand like ``{ma_slow: [9, 14, 21]}``.
    Column values (keys) with no quotes are wrapping in double quotes before
    parsing. Single-quoted text stays literal.
    """
    try:
        return json.loads(raw, parse_int=int, parse_float=float)
    except json.JSONDecodeError:
        pass

    # Tolerate unquoted bare keys anywhere in the JSON: wrap each bare key
    # (identifier not already preceded by a quote) in double quotes.
    quoted = re.sub(
        r"(?P<notsquote>^|[^\"'])([A-Za-z_][A-Za-z0-9_]*)\s*:",
        r'\g<notsquote>"\2" :',
        raw,
    )
    try:
        parsed = json.loads(quoted, parse_int=int, parse_float=float)
    except json.JSONDecodeError as exc:
        raise ValueError(f"param_grid is not valid JSON: {exc}")
    if not isinstance(parsed, dict):
        raise ValueError("param_grid must be a JSON object.")  # noqa: TRY004  # ValueError is the CLI param-validation contract
    return parsed


def parse_max_gap(raw: str | None) -> pd.Timedelta:
    """Parse a ``--max-gap`` value into the loader's gap threshold.

    Uses the codebase's existing calendar-duration convention (the same
    unit strings as a config ``warmup``, via ``parse_warmup_days``):
    ``"7d"``, ``"168h"``, ``"1w"`` — a unit is required, plain numbers
    are rejected rather than silently guessed as days. ``None`` (flag
    absent) returns the loader default (96h) unchanged. ``"off"`` /
    ``"none"`` map to the loader's documented ``Timedelta.max``
    skip-the-check sentinel — an explicit opt-out, never ``0`` (which
    would mean "fail on any gap", not "disable").
    """
    from src.bt.data_feed import DEFAULT_MAX_GAP
    from src.bt.warmup import WarmupParseError, parse_warmup_days

    if raw is None:
        return DEFAULT_MAX_GAP
    if raw.strip().lower() in {"off", "none"}:
        return pd.Timedelta.max
    try:
        days = parse_warmup_days(raw)
    except WarmupParseError as exc:
        raise click.UsageError(
            f"Invalid --max-gap {raw!r}; expected a duration such as "
            "'7d', '168h' or '1w', or 'off' to disable the gap check."
        ) from exc
    if days <= 0:
        raise click.UsageError(
            f"Invalid --max-gap {raw!r}; must be > 0 (or 'off' to disable)."
        )
    return cast(pd.Timedelta, pd.Timedelta(days=days))


#: The formats a bt report command accepts unless it names its own set.
FORMAT_CHOICES: tuple[str, ...] = ("text", "json")
#: Help line for a command whose only formats are text and json.
FORMAT_HELP: str = "Report format."


def format_option[
    F: Callable[..., object],
](
    choices: Sequence[str] = FORMAT_CHOICES,
    help_text: str = FORMAT_HELP,
) -> Callable[[F], F]:
    """``--format/-F`` option shared by every bt report command.

    One declaration keeps the flag's name, short flag, ``fmt`` parameter name and
    default identical everywhere; a command that supports more than text and
    json passes its own *choices* and wording.
    """
    return click.option(
        "--format",
        "-F",
        "fmt",
        type=click.Choice(list(choices)),
        default="text",
        help=help_text,
    )


#: ``--fill-next-bar/--no-fill-next-bar`` — shared by every bt command so the
#: flag's name, default and wording cannot drift between them.
FILL_NEXT_BAR_HELP = (
    "Fill a signal at the NEXT bar's open; --no-fill-next-bar fills it on the "
    "signal bar at the signal price. Default: config.toml [bt] fill_next_bar."
)


def resolved_bt_config(
    cfg: StrategyConfig, fill_next_bar: bool | None
) -> StrategyConfig:
    """``cfg`` with fill timing resolved and stamped onto the config field.

    Precedence: CLI flag > the strategy JSON's own field > ``config.toml [bt]``
    > code default. The stamped field is the transport: every fan-out worker
    (sweep/split/optimize) pickles only a ``StrategyConfig``, so the merged
    value has to ride in it rather than in a side channel. A bad ``[bt]`` value
    is a CLI usage error, never a traceback.
    """
    from src.bt.options import BtOptionOverrides, BtOptions, merge_bt_options
    from src.config import read_bt_config

    try:
        options = merge_bt_options(
            BtOptionOverrides(
                fill_next_bar=fill_next_bar, strategy_field=cfg.fill_next_bar
            ),
            read_bt_config(),
            BtOptions(),
        )
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    return replace(cfg, fill_next_bar=options.fill_next_bar)


def cli_ts(dt) -> pd.Timestamp:
    """Convert a click DateTime value into a non-NaT Timestamp."""
    ts = pd.Timestamp(dt)
    if pd.isna(ts):
        raise click.UsageError(f"Invalid datetime: {dt}")
    assert isinstance(ts, pd.Timestamp)
    return ts
