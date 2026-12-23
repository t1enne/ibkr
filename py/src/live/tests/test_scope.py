"""Behaviour tests for the pure scope identity module (see ``src.live.scope``)."""

from __future__ import annotations

from src.live.scope import ScopeParts, parse_scope, scope_of


def test_scope_round_trips_through_parse() -> None:
    """``parse_scope`` inverts ``scope_of`` for every adapter."""
    for adapter in ("ibkr", "sim"):
        parts = ScopeParts(adapter=adapter, config_name="vwatr_hv", instance="a1b2c3d4")
        assert parse_scope(scope_of(parts)) == parts


def test_parse_scope_rejects_a_missing_instance() -> None:
    """A two-segment scope is not a scope."""
    assert parse_scope("vwatr_hv_gated") is None
