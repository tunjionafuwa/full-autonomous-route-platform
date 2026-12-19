from __future__ import annotations

from dataclasses import dataclass


SEARCH_ITERATION_LIMIT = 256


@dataclass(frozen=True)
class RoutingConfig:
    time_tolerance_ratio: float = 0.05
    reuse_penalty: float = 1.5
    max_poi_candidates: int | None = None
    max_reuse_count: int = 2
    allow_reuse: bool = True
    turn_penalty_seconds: float = 4.0
    sharp_turn_penalty_seconds: float = 8.0
    uturn_penalty_seconds: float = 45.0
    safety_weight: float = 1.0
    comfort_weight: float = 1.0
    random_seed: int | None = None
