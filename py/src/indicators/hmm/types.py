from dataclasses import dataclass, field


@dataclass
class RegimeStats:
    n_regimes: int
    mean_return: dict[int, float] = field(default_factory=dict)
    volatility: dict[int, float] = field(default_factory=dict)
    frequency: dict[int, float] = field(default_factory=dict)
