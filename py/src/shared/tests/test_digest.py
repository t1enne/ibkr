"""Digest primitive: canonical key-order independence, length cap, live parity."""

from __future__ import annotations

from src.live.scope import config_hash
from src.live.types import LiveConfig
from src.shared.digest import canonical_digest


def test_canonical_digest_ignores_key_order_and_honours_length() -> None:
    assert canonical_digest({"a": 1, "b": 2}) == canonical_digest({"b": 2, "a": 1})
    short = canonical_digest({"a": 1})
    long = canonical_digest({"a": 1}, length=16)
    assert len(short) == 8
    assert len(long) == 16
    assert long.startswith(short)
    assert canonical_digest({"a": [1, {"c": 2}]}) != canonical_digest(
        {"a": [1, {"c": 3}]}
    )


def test_canonical_digest_degrades_exotic_values_instead_of_raising() -> None:
    assert len(canonical_digest({"x": object()})) == 8


def test_live_config_hash_is_the_pinned_pre_refactor_digest() -> None:
    # Pinned sha256[:8] of the pre-refactor canonical JSON formula (09b109f)
    # over strategy_intent_payload for this config; canonicalization drift or
    # pre-refactor incompatibility must fail here, not silently re-key books.
    cfg = LiveConfig(
        strategy_type="probe",
        symbols=("AAPL",),
        initial_capital=10000.0,
        strategy_params={"lookback": 5},
        bars=("1d",),
        warmup="1y",
    )
    assert config_hash(cfg) == "0eb4f4da"
