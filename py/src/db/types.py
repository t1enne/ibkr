"""Value types shared across the db leaf modules."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["MappingClaim"]


@dataclass(frozen=True)
class MappingClaim:
    """One broker-instrument-id claim plus the evidence source that backs it."""

    broker_id: str | int
    source: str
