from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PointOfInterest:
    name: str
    node: Any
    priority: float = 1.0
    category: str = "Custom"
    coordinates: tuple[float, float] | None = None


@dataclass
class TourResult:
    nodes: list[Any]
    edge_keys: list[Any]
    selected_pois: list[PointOfInterest]
    distance_m: float
    driving_duration_seconds: float
    duration_seconds: float
    priority_score: float
    reused_edge_count: int
    turn_penalty_seconds: float
    safety_cost_seconds: float
    comfort_cost_seconds: float
    feasible: bool
    reached_destination: bool
    pattern_score: float = 0.0
    objective_cost: float = 0.0
    time_budget_seconds: float = 0.0
    skipped_pois: list[PointOfInterest] = field(default_factory=list)
    explanation: list[str] = field(default_factory=list)

    @property
    def time_slack_seconds(self) -> float:
        return max(0.0, self.time_budget_seconds - self.duration_seconds)
