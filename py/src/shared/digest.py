"""Canonical JSON digest — the shared identity primitive.

Identities across layers (live intent hash, bt report cache key) hash a
JSON-shaped payload and keep a short hex prefix. One function here is the ONE
canonicalisation (sorted keys, compact separators, ``default=str`` so an exotic
value degrades instead of raising), so two callers can never drift on key order
or separators.
"""

from __future__ import annotations

import hashlib
import json


def canonical_digest(payload: object, *, length: int = 8) -> str:
    """Short stable hex digest of *payload*: the first *length* chars of sha256.

    Canonical JSON (sorted keys, no spaces) makes the digest independent of
    field order. ``default=str`` keeps an exotic JSON value from raising.
    """
    assert length >= 1
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


__all__ = ["canonical_digest"]
