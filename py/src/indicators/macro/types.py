"""Configuration types for macro asset loaders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

_USA = "USA"


@dataclass(frozen=True)
class MacroSourceConfig:
    """Where macro asset CSVs are read from and which country's CPI to use."""

    source_dir: str | Path | None = None
    country: str = _USA
