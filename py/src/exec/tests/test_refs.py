"""Determinism tests for the shared order-ref scheme (plan rev 4.1 §4)."""

from __future__ import annotations

from src.exec.refs import assign_seqs, order_ref, slug

# Not ``src.utils``: that module imports ``src.data``, whose re-export sits
# below the import and trips the ``src.data`` -> ``src.bt`` -> ``src.utils`` cycle.
from src.timestamps import parse_timestamp

TS = parse_timestamp("2025-03-04 09:30:00")


def test_slug_is_broker_safe_and_lowercased() -> None:
    assert slug("Momentum Alpha!") == "momentum-alpha"
    assert slug("") == "scope"


def test_order_ref_is_whole_slug_anchored_and_second_granular() -> None:
    assert order_ref("momentum_x", TS, 7) == "momentum-x-20250304T093000-007"
    # Two scopes sharing a prefix must not collide: ownership is the whole slug.
    a = order_ref("momentum_alpha", TS, 0)
    b = order_ref("momentum_beta", TS, 0)
    assert a.startswith("momentum-alpha-") and b.startswith("momentum-beta-")
    assert a != b
    later = parse_timestamp("2025-03-04 09:30:59")
    assert order_ref("strat", TS, 1) != order_ref("strat", later, 1)
    assert len({order_ref("strat", TS, seq) for seq in range(100)}) == 100


def test_assign_seqs_is_identity_bound_and_shift_stable() -> None:
    ids = ["AAPL|long|", "AAPL|close|55", "MSFT|long|"]
    assert len(set(assign_seqs(ids))) == len(ids)
    # A close filling drops it from the next cycle's batch. The open must keep
    # the SAME seq (and so the same cOID), not inherit the close's.
    both = ["AAPL|close|1", "AAPL|long|"]
    assert assign_seqs(["AAPL|long|"])[0] == assign_seqs(both)[1]


def test_assign_seqs_collision_is_input_order_independent() -> None:
    # ``X184|long|`` and ``X444|long|`` collide on base seq 17612 (crc32). The
    # bumped seq must follow SORTED identity order, so the assignment is a
    # function of the identity SET, not the input order (finding L2).
    a, b = "X184|long|", "X444|long|"
    assert assign_seqs([a])[0] == assign_seqs([b])[0]  # same base seq: collides
    forward = dict(zip([a, b], assign_seqs([a, b]), strict=True))
    reverse = dict(zip([b, a], assign_seqs([b, a]), strict=True))
    assert forward == reverse
    assert forward[a] < forward[b]  # the identity sorting later is bumped
    assert len(set(assign_seqs([f"S{i}|long|" for i in range(500)]))) == 500
