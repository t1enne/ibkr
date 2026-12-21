"""Live run options — the resolved knobs a live CLI invocation runs with.

Two layers, mirroring ``[bot]`` (``src.bot.cli._merge_bot_options``):
:class:`src.config.LiveConfig` is the raw, all-optional ``[live]`` table, and
:class:`LiveOptions` is what a command actually consumes — every field RESOLVED,
code defaults baked in. :func:`merge_live_options` is the ONE place those two
meet, so precedence is stated once instead of re-derived per call site:

    CLI flag  >  ``config.toml [live]``  >  code default

Names are validated here rather than in the leaf ``src.config``: that module
deliberately imports nothing from ``src.*``, so it cannot see the adapter or
format vocabularies, and a typo must raise rather than silently trade the wrong
side or emit a format nothing can parse.

``allow_unsafe`` is DELIBERATELY not a field. It forces exit 0 on a cycle the
operator cannot fully see, which is the one outcome a scheduler must never get
by default — so it stays a per-invocation flag and never a file setting.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Literal, cast, get_args

from src.config import LiveConfig
from src.live.scope import AdapterName
from src.live.types import LiveConfig as StrategyLiveConfig

#: Every adapter name a scope may name — DERIVED from the ONE typing definition
#: (``src.live.scope.AdapterName``, flattened at its definition), never a
#: second literal list that can drift.
_ADAPTER_NAMES: tuple[str, ...] = get_args(AdapterName)

#: Report formats a live command can emit.
FormatName = Literal["text", "json"]
_FORMAT_NAMES: tuple[str, ...] = get_args(FormatName)

#: Legacy flat default, kept only as ``pipeline.run_cycle``'s direct-call
#: fallback. Cycles through ``run_live_cycle`` never see it: unset resolves
#: bar-derived via :func:`effective_max_age`.
DEFAULT_MAX_AGE_DAYS = 5


def adapter_names() -> tuple[str, ...]:
    """The adapter vocabulary, for a CLI ``click.Choice`` (never a second list)."""
    return _ADAPTER_NAMES


def format_names() -> tuple[str, ...]:
    """The report-format vocabulary, for a CLI ``click.Choice``."""
    return _FORMAT_NAMES


@dataclass(frozen=True)
class LiveOptions:
    """The resolved knobs one live command runs with. No ``None``: defaults baked.

    ``adapter`` names the backend the cycle reads and trades through;
    ``allow_oth`` lets IBKR auto-confirm orders outside NYSE hours and lets eToro
    send an off-hours request (a queued order is accepted pending, no fill);
    ``max_age`` is the staleness gate in days (``None`` → bar-derived, see
    :func:`effective_max_age`); ``dry_run`` reconciles and reports without
    placing; ``format`` selects the report encoding.
    """

    adapter: AdapterName = "ibkr"
    allow_oth: bool = False
    # ``None`` = unset at every layer: :func:`effective_max_age` derives the
    # bar-based default. An int here is an explicit flag/file override and
    # always wins over the derivation. (Was a baked ``5``; that default made
    # "unset" indistinguishable from "explicit 5" and forced bot's
    # ``replace(max_age=...)`` hack.)
    max_age: int | None = None
    dry_run: bool = False
    format: FormatName = "text"


@dataclass(frozen=True)
class LiveOptionOverrides:
    """The RAW per-invocation CLI layer of the live options (``None`` = unset).

    One frozen frame per command invocation: ``merge_live_options`` resolves
    each field against ``config.toml [live]`` and the code default, so the
    precedence rule lives once. Field names match the Click parameters exactly
    (``adapter``/``allow_oth``/``max_age``/``dry_run``/``fmt``) so a CLI
    boundary dataclass maps across with no renaming table.
    """

    adapter: str | None = None
    allow_oth: bool | None = None
    max_age: int | None = None
    dry_run: bool | None = None
    fmt: str | None = None


def merge_live_options(
    overrides: LiveOptionOverrides,
    cfg: LiveConfig,
    default: LiveOptions,
) -> LiveOptions:
    """CLI flag > ``config.toml [live]`` > code default, one level each.

    Every ``overrides`` field is a RAW CLI value where ``None`` means "flag
    absent"; the boolean flags are therefore already ``False``-vs-``None`` at the
    call site, which is why they are ``None``-able here rather than a bare
    ``bool``. *default* carries the code defaults. A name outside its vocabulary
    raises at EITHER layer — a typo in a flag and a typo in the file are the same
    class of error.
    """
    return LiveOptions(
        adapter=_validate_adapter(
            _pick(overrides.adapter, cfg.adapter, default.adapter)
        ),
        allow_oth=_pick(overrides.allow_oth, cfg.allow_oth, default.allow_oth),
        max_age=_pick_opt(overrides.max_age, cfg.max_age, default.max_age),
        dry_run=_pick(overrides.dry_run, cfg.dry_run, default.dry_run),
        format=_validate_format(_pick(overrides.fmt, cfg.format, default.format)),
    )


def _pick_opt(
    flag: int | None, configured: int | None, default: int | None
) -> int | None:
    """First non-``None`` of flag/configured/default, preserving "unset"."""
    if flag is not None:
        return flag
    if configured is not None:
        return configured
    return default


## The ONE staleness rule (both entry points)

_BAR_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([a-z]+)\s*$")
_UNIT_DAYS = {"m": 60.0 / 86_400, "h": 3_600.0 / 86_400, "d": 1.0, "w": 7.0}


def effective_max_age(cfg: StrategyLiveConfig, options: LiveOptions) -> int:
    """The staleness gate in days for one cycle — the single rule both CLIs use.

    An explicit ``options.max_age`` (CLI flag or ``[live]`` file, already
    merged) always wins. Unset derives from the strategy's first bar:
    ``max(1, ceil(2 × bars[0] in days))`` — one day for any sub-daily bar, two
    for daily. This replaces live's old flat 5-day default AND bot's
    per-tick ``replace(max_age=...)`` injection, which together made the same
    JSON screen differently per entry point. A bar with no calendar unit is a
    config error, never a silent guess.
    """
    if options.max_age is not None:
        return options.max_age
    if not cfg.bars:
        raise ValueError("cannot derive max_age: config has no bars")
    return max(1, math.ceil(2 * _bar_days(cfg.bars[0])))


def _bar_days(bar: str) -> float:
    """One bar's span in days; unknown/upper-case units raise (fail loud)."""
    match = _BAR_RE.match(bar)
    if match is None or match.group(2) not in _UNIT_DAYS:
        raise ValueError(f"cannot derive max_age from bar {bar!r}")
    days = float(match.group(1)) * _UNIT_DAYS[match.group(2)]
    if days <= 0:
        raise ValueError(f"bar {bar!r} spans no time; a cadence must be positive")
    return days


def _pick[T](flag: T | None, configured: T | None, default: T) -> T:
    """First non-``None`` of flag, configured value, code default."""
    if flag is not None:
        return flag
    if configured is not None:
        return configured
    return default


def _validate_adapter(name: str) -> AdapterName:
    """``name`` as an ``AdapterName``, or raise naming the legal adapters."""
    if name not in _ADAPTER_NAMES:
        raise ValueError(
            f"adapter must be one of {sorted(_ADAPTER_NAMES)}, got {name!r}"
        )
    return cast("AdapterName", name)


def _validate_format(name: str) -> FormatName:
    """``name`` as a ``FormatName``, or raise naming the legal formats."""
    if name not in _FORMAT_NAMES:
        raise ValueError(f"format must be one of {sorted(_FORMAT_NAMES)}, got {name!r}")
    return cast("FormatName", name)


__all__ = [
    "DEFAULT_MAX_AGE_DAYS",
    "FormatName",
    "LiveOptionOverrides",
    "LiveOptions",
    "adapter_names",
    "effective_max_age",
    "format_names",
    "merge_live_options",
]
