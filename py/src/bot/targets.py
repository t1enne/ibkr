"""TARGET resolution: config path, name, scope or scope prefix (plan §2).

Resolution is **registry-row first**: the row written at spawn owns a bot's
identity, so a target addresses the scope the bot actually holds even after its
config was edited or removed. Only when no row matches does a target mint from
the config on disk — and never the other way round, because re-minting a live
bot's scope would address a book the bot does not reconcile.

An ambiguous prefix is an error listing the candidates, never a silent pick.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from src.bot.types import BotLiveness, BotRecord
from src.live.scope import AdapterName, parse_scope


class TargetError(ValueError):
    """A TARGET token matched nothing, or matched more than one bot."""


@dataclass(frozen=True)
class BotTarget:
    """A resolved target: identity from the registry row, else minted from config.

    ``from_registry`` is the provenance: True means a row owned the identity, so
    the scope is the bot's own and must never be re-derived from the config.
    """

    config_path: str
    scope: str
    from_registry: bool


def registry_rows(registry: BotLiveness) -> tuple[BotRecord, ...]:
    """Every row the registry holds, in the registry's own order.

    ``list_bots`` is part of the ``BotLiveness`` protocol, so ``--all`` reaches
    the whole registry through the same seam every per-scope probe uses.
    """
    return tuple(registry.list_bots())


@dataclass(frozen=True)
class TargetOptions:
    """How TARGET tokens resolve: the mint seam plus the adapter match rules."""

    mint: Callable[[str], str]
    adapter: AdapterName | None = None
    adapter_fallback: bool = False


def resolve_targets(
    registry: BotLiveness,
    tokens: Sequence[str],
    options: TargetOptions,
) -> tuple[BotTarget, ...]:
    """Resolve every TARGET token, in the order given, without duplicates.

    ``options.mint`` is the ONE function that derives a scope from a config on
    disk (``load_scope``); it is called only when no registry row matches a
    token, so a read-only command can never re-mint a scope a live bot does not
    hold.

    ``options.adapter`` restricts row matching to that adapter's scopes, so a
    row from another adapter never satisfies a target for a different one. With
    ``options.adapter_fallback`` (``inspect`` only) a name/scope with no row on
    that adapter still resolves to the existing row; a config path never does.
    """
    rows = registry_rows(registry)
    resolved: list[BotTarget] = []
    seen: set[str] = set()
    for token in tokens:
        target = _resolve_one(token, rows, options)
        if target.scope in seen:
            continue
        seen.add(target.scope)
        resolved.append(target)
    return tuple(resolved)


def name_of(config_path: str) -> str:
    """The bot's NAME: the config file's basename without ``.json``."""
    return Path(config_path).name.removesuffix(".json")


def _resolve_one(
    token: str,
    rows: Sequence[BotRecord],
    options: TargetOptions,
) -> BotTarget:
    """One token: a registry row when any matches, else minted from the config."""
    matched = _match(token, rows, options)
    if len(matched) == 1:
        row = matched[0]
        return BotTarget(row.config_path, row.scope, True)
    if len(matched) > 1:
        raise TargetError(_ambiguous(token, matched))
    if not Path(token).is_file():
        raise TargetError(f"no bot or config matches {token!r}")
    return BotTarget(token, options.mint(token), False)


def _match(
    token: str,
    rows: Sequence[BotRecord],
    options: TargetOptions,
) -> tuple[BotRecord, ...]:
    """Rows a token names, adapter-restricted when one is given.

    Strict mode (the default) treats a row whose scope names another adapter as
    no match: a config path with no row for the requested adapter mints that
    adapter's scope. ``adapter_fallback`` lets a scope/name still reach an
    existing row, never a config path (which must mint for the requested one).
    """
    adapter = options.adapter
    if adapter is None:
        return _match_rows(token, rows)
    scoped = tuple(row for row in rows if _scope_adapter(row.scope) == adapter)
    found = _match_rows(token, scoped)
    if found or not options.adapter_fallback:
        return found
    return _match_rows(token, rows, allow_config_path=False)


def _scope_adapter(scope: str) -> AdapterName | None:
    """The adapter a scope names, or ``None`` when it does not parse."""
    parsed = parse_scope(scope)
    return parsed.adapter if parsed is not None else None


def _match_rows(
    token: str, rows: Sequence[BotRecord], *, allow_config_path: bool = True
) -> tuple[BotRecord, ...]:
    """Rows a token names, most specific rule first.

    Exact scope, exact config path, exact NAME, then a scope PREFIX. The first
    non-empty rule wins: a name that is also another bot's scope prefix must
    resolve to itself, not to both.
    """
    absolute = _absolute(token)
    rules: list[Callable[[BotRecord], bool]] = [lambda row: row.scope == token]
    if allow_config_path:
        rules.append(lambda row: _absolute(row.config_path) == absolute)
    rules.append(lambda row: name_of(row.config_path) == token)
    rules.append(lambda row: row.scope.startswith(token))
    for rule in rules:
        found = tuple(row for row in rows if rule(row))
        if found:
            return found
    return ()


def _absolute(path: str) -> str:
    """*path* normalised for comparison (never created, never resolved to a link)."""
    return os.path.abspath(path)


def _ambiguous(token: str, rows: Sequence[BotRecord]) -> str:
    """The usage-error text for an ambiguous token: it names every candidate."""
    candidates = ", ".join(sorted(row.scope for row in rows))
    return f"{token!r} is ambiguous; it matches: {candidates}"


__all__ = [
    "BotTarget",
    "TargetError",
    "TargetOptions",
    "name_of",
    "registry_rows",
    "resolve_targets",
]
