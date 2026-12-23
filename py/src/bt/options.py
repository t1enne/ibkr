"""Backtest run options — the resolved knobs a bt command runs with.

Two layers, mirroring ``[bot]`` and ``[live]`` (:mod:`src.live.options`):
:class:`src.config.BtConfig` is the raw, all-optional ``[bt]`` table, and
:class:`BtOptions` is what the engine actually consumes — every field RESOLVED,
code defaults baked in. :func:`merge_bt_options` is the ONE place those layers
meet, so precedence is stated once instead of re-derived per call site:

    CLI flag  >  strategy JSON field  >  ``config.toml [bt]``  >  code default

The strategy JSON's own field sits between the flag and the file: a
per-strategy choice is more specific than the deployment-wide file, and a
per-invocation flag overrides both. Absent at every layer resolves to the code
default, so an old JSON with no such field behaves exactly as before.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.config import BtConfig


@dataclass(frozen=True)
class BtOptions:
    """The resolved knobs one bt run consumes. No ``None``: defaults baked.

    ``fill_next_bar`` is the entry/exit fill timing: ``True`` fills a signal at
    the next bar's open, ``False`` fills it on the signal bar at the signal's
    own price.
    """

    fill_next_bar: bool = False


@dataclass(frozen=True)
class BtOptionOverrides:
    """Raw option layers above ``config.toml``: CLI flag and strategy field.

    ``None`` means "absent at this layer", matching the raw ``[bt]`` config
    fields so every layer is merged the same way.
    """

    fill_next_bar: bool | None = None
    strategy_field: bool | None = None


def merge_bt_options(
    overrides: BtOptionOverrides,
    cfg: BtConfig,
    default: BtOptions,
) -> BtOptions:
    """CLI flag > strategy field > ``config.toml [bt]`` > code default.

    Every layer carries a RAW value where ``None`` means "absent at this
    layer"; *default* carries the code defaults.
    """
    return BtOptions(
        fill_next_bar=_first_set(
            overrides.fill_next_bar,
            overrides.strategy_field,
            cfg.fill_next_bar,
            fallback=default.fill_next_bar,
        )
    )


def _first_set(*values: bool | None, fallback: bool) -> bool:
    """The first non-``None`` value, or *fallback* when every layer is unset."""
    for value in values:
        if value is not None:
            return value
    return fallback


__all__ = [
    "BtOptionOverrides",
    "BtOptions",
    "merge_bt_options",
]
