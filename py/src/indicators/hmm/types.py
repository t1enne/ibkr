from dataclasses import dataclass, field
from typing import Dict


@dataclass
class RegimeStats:
    n_regimes: int
    mean_return: Dict[int, float] = field(default_factory=dict)
    volatility: Dict[int, float] = field(default_factory=dict)
    frequency: Dict[int, float] = field(default_factory=dict)
