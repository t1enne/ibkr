"""Live scope identity — the filename scope, its parser, and the intent hash.

A scope is ``<adapter>_<filename_stem>`` (:func:`filename_scope`): a pure
function of (adapter, config path), so config edits can never re-mint it and
no DB state is consulted to resolve it. The **strategy intent hash**
(``config_hash`` over :func:`strategy_intent_payload`) survives as an AUDIT
identity only: ``live_strategy.strategy_id`` records which revision wrote
the scope, and the cycle's exposed-intent guard diffs against it. Friction
and bookkeeping fields are excluded from the intent payload, so they never
count as an intent change. Books written before the guard used this hash
store a whole-document hash instead: they differ from every intent hash, so
the first post-change cycle on an exposed book trips the guard once until
``--accept-intent-change`` advances the stored hash (see ``run_once``).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast, get_args

from src.live.types import LiveConfig
from src.shared.brokers import BrokerName

# ``BrokerName`` is THE broker enum (spec §D.4) and is re-exported from
# :mod:`src.shared.brokers`, where the one literal lives: the DATA layer validates
# the same vocabulary for a qualified ``symbol.ticker`` and must not import
# ``src.live``. ``src/bt/types.BrokerName`` is a different (StrategyConfig)
# vocabulary and must never be confused for this one.

#: Adapters a scope may name, derived from ``BrokerName`` plus synthetic sim.
#: Anything else fails to parse. Flattened HERE (not re-derived in options.py)
#: so plain ``get_args(AdapterName)`` yields every name.
AdapterName = Literal[*get_args(BrokerName), "sim"]  # ty: ignore[invalid-type-form]

#: One or more characters outside the allowed slug set, replaced by a single ``-``.
_DISALLOWED = re.compile(r"[^A-Za-z0-9_-]+")

#: Every adapter token that can open a scope string, derived from the enum.
_ADAPTERS = (*get_args(BrokerName), "sim")


@dataclass(frozen=True)
class ScopeParts:
    """The three segments of a live scope key, parsed or built."""

    adapter: AdapterName
    config_name: str
    instance: str


def slug_segment(text: str) -> str:
    """Normalise ``text`` into a scope-safe segment.

    Keeps ``[A-Za-z0-9_-]``, collapses every other run to a single ``-``, trims
    leading/trailing ``-`` and lowercases. A result with nothing left is returned
    as ``""`` — the caller decides the fallback, so an empty segment never appears
    in a scope by accident.
    """
    return _DISALLOWED.sub("-", text).strip("-").lower()


def parse_scope(scope: str) -> ScopeParts | None:
    """Parse a scope string, or ``None`` if the shape fails.

    Two shapes exist: the filename scope ``<adapter>_<stem>`` (current;
    ``instance == ""``) and the legacy hash scope
    ``<adapter>_<config_name>_<8hex>`` (pre-refactor books, still parseable
    so ``live migrate-scope --from`` can name them). A legacy tail is
    recognised only when it is exactly 8 hex chars — the old mint token
    shape. The shapes are inherently ambiguous: a filename stem ending
    ``_<8hex>`` (e.g. ``strat_20240101``) also false-parses as a legacy
    scope. That is harmless (a stderr-only warning in ``live pf``;
    ``migrate-scope`` refuses the resulting self-move) but it is a real
    ambiguity, not a guarantee the stem never misparses. The adapter must
    be ``ibkr``/``sim`` and the name segment non-empty.
    """
    adapter_raw, sep, rest = scope.partition("_")
    if not sep or not rest or adapter_raw not in _ADAPTERS:
        return None
    adapter = cast("AdapterName", adapter_raw)
    name, sep2, tail = rest.rpartition("_")
    if sep2 and name and re.fullmatch(r"[0-9a-f]{8}", tail):
        return ScopeParts(adapter=adapter, config_name=name, instance=tail)
    return ScopeParts(adapter=adapter, config_name=rest, instance="")


def scope_of(parts: ScopeParts) -> str:
    """The scope key string for *parts* (2-segment when ``instance`` is empty)."""
    if not parts.instance:
        return f"{parts.adapter}_{parts.config_name}"
    return f"{parts.adapter}_{parts.config_name}_{parts.instance}"


def filename_scope(config_path: str, adapter: AdapterName) -> str:
    """THE scope: ``<adapter>_<filename_stem>``, a pure function of the path.

    The stem (basename without extension) is sanitized to the scope charset;
    an empty result falls back to ``config``. Config CONTENT never enters —
    edits cannot re-mint a scope, and no DB state is consulted. ASSUMPTION:
    two configs sharing a stem in different directories on the same adapter
    address the SAME scope (an operator error the rival-config audit warning
    already surfaces); there is deliberately no disambiguation machinery.
    """
    stem = Path(config_path).stem
    return scope_of(ScopeParts(adapter, slug_segment(stem) or "config", ""))


def config_name_of(cfg: LiveConfig) -> str:
    """The config's scope segment: its ``name`` slugged, or ``config`` when empty."""
    return slug_segment(cfg.config_name) or "config"


def strategy_intent_payload(cfg: LiveConfig) -> dict[str, object]:
    """The fields that define the strategy's intent — the hash's whole input.

    Only what the strategy *does*: type, universe, params, bars, warm-up and
    sizing. Friction and bookkeeping (fees, spread/slippage, broker, scope,
    capital, portfolio path, config name) are excluded by construction, so editing
    them leaves the identity unchanged.
    """
    return {
        "strategy_type": cfg.strategy_type,
        "symbols": list(cfg.symbols),
        "strategy_params": cfg.strategy_params,
        "bars": list(cfg.bars),
        "warmup": cfg.warmup,
        "size_mode": cfg.size_mode,
        "size": cfg.size,
        "max_symbol_allocation": cfg.max_symbol_allocation,
    }


def config_hash(cfg: LiveConfig) -> str:
    """A short, stable digest of ``strategy_intent_payload(cfg)``.

    Canonical JSON (sorted keys, no spaces) so field order never changes the hash,
    with ``default=str`` so an exotic param value degrades instead of raising.
    """
    payload = json.dumps(
        strategy_intent_payload(cfg), sort_keys=True, separators=(",", ":"), default=str
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]


@dataclass(frozen=True)
class FieldChange:
    """One intent field that differs between two audited revisions."""

    field: str
    old: object
    new: object


def intent_diff(
    old: Mapping[str, object], new: Mapping[str, object]
) -> tuple[FieldChange, ...]:
    """Per-field differences between two intent payloads, in sorted field order.

    Pure. A field present on only one side diffs against ``None`` on the other,
    so a payload-shape change is reported, never silently dropped. Payload
    values compare by equality: JSON-shaped intent data (str/num/list/dict)
    is the only input this ever sees.
    """
    return tuple(
        FieldChange(field, old.get(field), new.get(field))
        for field in sorted(set(old) | set(new))
        if old.get(field) != new.get(field)
    )
