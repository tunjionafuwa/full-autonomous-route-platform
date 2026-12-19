import random
from types import SimpleNamespace

import networkx as nx
import pytest

from city_route.routing import tour_optimizer as optimizer_module
from city_route.config import RoutingConfig
from city_route.models.tour import PointOfInterest
from city_route.routing.tour_optimizer import TourOptimizer


def _add_edge(graph, source, target, travel_time=5, **attributes):
    edge_key = attributes.pop("key", None)
    graph.add_edge(
        source,
        target,
        key=edge_key,
        length=travel_time * 2,
        travel_time=travel_time,
        **attributes,
    )


def test_optional_poi_selection_prefers_higher_priority_when_only_one_fits():
    graph = nx.MultiDiGraph()
    _add_edge(graph, "S", "A")
    _add_edge(graph, "A", "T")
    _add_edge(graph, "S", "B")
    _add_edge(graph, "B", "T")
    pois = [
        PointOfInterest("Low", "A", priority=2),
        PointOfInterest("High", "B", priority=8),
    ]

    result = TourOptimizer(RoutingConfig()).plan(
        graph, "S", "T", pois, time_budget_seconds=10
    )

    assert result.feasible and result.reached_destination
    assert [poi.name for poi in result.selected_pois] == ["High"]
    assert result.priority_score == 8
    assert result.duration_seconds == pytest.approx(10)
    assert result.duration_seconds <= 10


def test_optimizer_prefers_longer_feasible_route_to_fill_time_budget():
    graph = nx.MultiDiGraph()
    _add_edge(graph, "S", "A", travel_time=5)
    _add_edge(graph, "A", "T", travel_time=5)
    _add_edge(graph, "S", "B", travel_time=5)
    _add_edge(graph, "B", "C", travel_time=5)
    _add_edge(graph, "C", "D", travel_time=5)
    _add_edge(graph, "D", "T", travel_time=5)

    result = TourOptimizer().plan(graph, "S", "T", [], time_budget_seconds=20)

    assert result.nodes == ["S", "B", "C", "D", "T"]
    assert result.duration_seconds == pytest.approx(20)
    assert result.time_budget_seconds == pytest.approx(20)
    assert result.time_slack_seconds == pytest.approx(0)


def test_optimizer_accepts_route_at_minimum_target_duration():
    graph = nx.MultiDiGraph()
    _add_edge(graph, "S", "A", travel_time=108 * 60)
    _add_edge(graph, "A", "T", travel_time=120 * 60)

    result = TourOptimizer().plan(
        graph, "S", "T", [], time_budget_seconds=240 * 60
    )

    assert result.feasible and result.reached_destination
    assert result.duration_seconds == pytest.approx(228 * 60)


def test_optimizer_finds_long_route_across_many_unique_edges():
    graph = nx.MultiDiGraph()
    previous = "S"
    for index in range(229):
        target = "T" if index == 228 else f"N{index}"
        _add_edge(graph, previous, target, travel_time=60)
        previous = target

    result = TourOptimizer().plan(graph, "S", "T", [], 240 * 60)

    assert result.feasible and result.reached_destination
    assert result.duration_seconds == pytest.approx(229 * 60)
    assert 228 * 60 <= result.duration_seconds <= 240 * 60


def test_large_grid_uses_duration_filler_instead_of_cp_sat(monkeypatch):
    graph = nx.MultiDiGraph()
    rows = cols = 40
    for row in range(rows):
        for col in range(cols):
            graph.add_node((row, col), x=float(col), y=float(row))

    randomizer = random.Random(42)
    edge_id = 0
    for row in range(rows):
        for col in range(cols):
            for neighbor in ((row + 1, col), (row, col + 1)):
                if neighbor[0] >= rows or neighbor[1] >= cols:
                    continue
                travel_time = randomizer.randint(45, 75)
                for source, target in (((row, col), neighbor), (neighbor, (row, col))):
                    graph.add_edge(
                        source,
                        target,
                        key=edge_id,
                        osmid=edge_id,
                        travel_time=travel_time,
                        length=travel_time * 2,
                    )
                edge_id += 1

    def fail_if_cp_sat_starts():
        pytest.fail("The large graph should bypass CP-SAT.")

    monkeypatch.setattr(
        optimizer_module.cp_model,
        "CpSolver",
        fail_if_cp_sat_starts,
    )
    pois = [
        PointOfInterest(f"POI {index}", node, priority=index + 1)
        for index, node in enumerate(
            ((8, 8), (12, 20), (20, 12), (25, 28), (32, 32))
        )
    ]
    optimizer = TourOptimizer(RoutingConfig(random_seed=7))
    result = optimizer.plan(graph, (0, 0), (39, 39), pois, 120 * 60)
    loop = optimizer.plan(graph, (0, 0), (0, 0), [], 120 * 60)

    assert result.feasible and result.reached_destination
    assert 114 * 60 <= result.duration_seconds <= 120 * 60
    assert result.reused_edge_count == 0
    assert len(result.selected_pois) == len(pois)
    assert loop.feasible and loop.reached_destination
    assert loop.nodes[0] == loop.nodes[-1] == (0, 0)
    assert 114 * 60 <= loop.duration_seconds <= 120 * 60


def test_optimizer_uses_bounded_reuse_to_fill_duration_when_unique_route_is_short():
    graph = nx.MultiDiGraph()
    _add_edge(graph, "S", "A", travel_time=300, osmid=10, key="start")
    _add_edge(graph, "A", "T", travel_time=300, osmid=30, key="finish")
    _add_edge(graph, "A", "B", travel_time=3300, osmid=20, key="out")
    _add_edge(graph, "B", "A", travel_time=3300, osmid=20, key="return")

    result = TourOptimizer().plan(graph, "S", "T", [], time_budget_seconds=7200)

    assert result.feasible and result.reached_destination
    assert result.nodes == ["S", "A", "B", "A", "T"]
    assert result.duration_seconds == pytest.approx(7200)
    assert result.reused_edge_count == 1


def test_optimizer_uses_heuristic_if_cp_sat_cannot_find_a_route(monkeypatch):
    graph = nx.MultiDiGraph()
    _add_edge(graph, "S", "A", travel_time=300, osmid=10, key="start")
    _add_edge(graph, "A", "T", travel_time=300, osmid=30, key="finish")
    _add_edge(graph, "A", "B", travel_time=3300, osmid=20, key="out")
    _add_edge(graph, "B", "A", travel_time=3300, osmid=20, key="return")
    optimizer = TourOptimizer()
    monkeypatch.setattr(
        optimizer,
        "_plan_with_cp_sat",
        lambda *_args: None,
    )

    result = optimizer.plan(graph, "S", "T", [], time_budget_seconds=7200)

    assert result.duration_seconds == pytest.approx(7200)
    assert result.nodes == ["S", "A", "B", "A", "T"]


def test_optimizer_continues_duration_search_after_feasible_objective(monkeypatch):
    graph = nx.MultiDiGraph()
    _add_edge(graph, "S", "A", travel_time=300)
    _add_edge(graph, "A", "T", travel_time=300)
    _add_edge(graph, "S", "B", travel_time=1800)
    _add_edge(graph, "B", "C", travel_time=1800)
    _add_edge(graph, "C", "D", travel_time=1800)
    _add_edge(graph, "D", "T", travel_time=1800)
    real_solver_type = optimizer_module.cp_model.CpSolver
    state = {"first_solve": True, "solve_count": 0}

    class FeasibleFirstSolver:
        def __init__(self):
            self.solver = real_solver_type()

        @property
        def parameters(self):
            return self.solver.parameters

        def Solve(self, model):
            status = self.solver.Solve(model)
            state["solve_count"] += 1
            if state["first_solve"] and status == optimizer_module.cp_model.OPTIMAL:
                state["first_solve"] = False
                return optimizer_module.cp_model.FEASIBLE
            return status

        def Value(self, expression):
            return self.solver.Value(expression)

        def BooleanValue(self, variable):
            return self.solver.BooleanValue(variable)

    monkeypatch.setattr(optimizer_module.cp_model, "CpSolver", FeasibleFirstSolver)

    result = TourOptimizer().plan(graph, "S", "T", [], time_budget_seconds=7200)

    assert result.feasible and result.reached_destination
    assert result.duration_seconds == pytest.approx(7200)
    assert state["solve_count"] >= 3


def test_optimizer_explores_equal_quality_road_alternatives_reproducibly():
    graph = nx.MultiDiGraph()
    for index in range(8):
        middle = f"M{index}"
        _add_edge(graph, "S", middle, key=f"out-{index}")
        _add_edge(graph, middle, "T", key=f"back-{index}")

    def route_for_seed(seed):
        result = TourOptimizer(RoutingConfig(random_seed=seed)).plan(
            graph, "S", "T", [], time_budget_seconds=10
        )
        return result.nodes[1]

    explored_routes = {route_for_seed(seed) for seed in range(12)}

    assert len(explored_routes) > 1
    assert route_for_seed(4) == route_for_seed(4)


def test_plan_compares_feasible_strategies_to_maximize_poi_count(monkeypatch):
    optimizer = TourOptimizer()
    pois = [PointOfInterest(f"POI {index}", index) for index in range(3)]

    def candidate(count):
        return SimpleNamespace(
            selected_pois=[object() for _ in range(count)],
            duration_seconds=10,
            reused_edge_count=0,
            priority_score=count,
            objective_cost=0,
        )

    cp_result = candidate(1)
    fill_result = candidate(2)
    heuristic_result = candidate(3)
    monkeypatch.setattr(optimizer, "_meets_duration_target", lambda *_args: True)
    monkeypatch.setattr(optimizer, "_plan_with_cp_sat", lambda *_args: cp_result)
    monkeypatch.setattr(optimizer, "_plan_with_time_fill", lambda *_args: fill_result)
    monkeypatch.setattr(
        optimizer,
        "_plan_with_heuristic",
        lambda *_args: heuristic_result,
    )

    result = optimizer.plan(nx.DiGraph(), "S", "T", pois, 10)

    assert result is heuristic_result


def test_optimizer_prioritizes_target_window_before_poi_count():
    graph = nx.MultiDiGraph()
    _add_edge(graph, "S", "X", travel_time=49)
    _add_edge(graph, "X", "T", travel_time=49)
    _add_edge(graph, "S", "A", travel_time=30)
    _add_edge(graph, "A", "B", travel_time=30)
    _add_edge(graph, "B", "T", travel_time=30)
    pois = [
        PointOfInterest("Stop A", "A"),
        PointOfInterest("Stop B", "B"),
    ]

    result = TourOptimizer().plan(graph, "S", "T", pois, time_budget_seconds=100)

    assert result.feasible and result.reached_destination
    assert result.nodes == ["S", "X", "T"]
    assert result.selected_pois == []
    assert result.duration_seconds == pytest.approx(98)
    assert result.duration_seconds <= 100


def test_longest_route_wins_when_no_route_reaches_target_window():
    graph = nx.MultiDiGraph()
    _add_edge(graph, "S", "A", travel_time=40)
    _add_edge(graph, "A", "T", travel_time=40)
    _add_edge(graph, "S", "B", travel_time=45)
    _add_edge(graph, "B", "T", travel_time=45)
    poi = PointOfInterest("Stop A", "A")

    result = TourOptimizer().plan(graph, "S", "T", [poi], time_budget_seconds=100)

    assert not result.feasible
    assert not result.reached_destination
    assert "Routes below the required minimum duration are not returned." in result.explanation


def test_optimizer_rejects_route_when_every_path_exceeds_budget():
    graph = nx.MultiDiGraph()
    _add_edge(graph, "S", "A", travel_time=7)
    _add_edge(graph, "A", "T", travel_time=7)
    _add_edge(graph, "S", "B", travel_time=6)
    _add_edge(graph, "B", "C", travel_time=6)
    _add_edge(graph, "C", "T", travel_time=6)

    result = TourOptimizer().plan(graph, "S", "T", [], time_budget_seconds=10)

    assert not result.feasible
    assert not result.reached_destination


def test_turn_aware_routing_prefers_straighter_equal_time_path():
    graph = nx.MultiDiGraph()
    graph.add_node("S", x=0, y=0)
    graph.add_node("A", x=0, y=1)
    graph.add_node("B", x=1, y=0)
    graph.add_node("T", x=2, y=0)
    _add_edge(graph, "S", "A")
    _add_edge(graph, "A", "T")
    _add_edge(graph, "S", "B")
    _add_edge(graph, "B", "T")

    result = TourOptimizer().plan(graph, "S", "T", [], time_budget_seconds=10)

    assert result.nodes == ["S", "B", "T"]
    assert result.turn_penalty_seconds == 0


def test_turn_restrictions_are_respected():
    graph = nx.MultiDiGraph()
    graph.add_node("S", x=0, y=0)
    graph.add_node("A", x=1, y=0)
    graph.add_node("B", x=1, y=1)
    graph.add_node("T", x=2, y=0)
    _add_edge(graph, "S", "A")
    _add_edge(graph, "A", "T")
    _add_edge(graph, "S", "B")
    _add_edge(graph, "B", "T")
    graph.graph["prohibited_turns"] = {("S", "A", "T")}

    result = TourOptimizer().plan(graph, "S", "T", [], time_budget_seconds=10)

    assert result.nodes == ["S", "B", "T"]


def test_safety_costs_are_used_for_equal_time_routes():
    graph = nx.MultiDiGraph()
    _add_edge(graph, "S", "A")
    _add_edge(graph, "A", "T", safety_cost_seconds=20)
    _add_edge(graph, "S", "B")
    _add_edge(graph, "B", "T")

    result = TourOptimizer().plan(graph, "S", "T", [], time_budget_seconds=10)

    assert result.nodes == ["S", "B", "T"]
    assert result.safety_cost_seconds == 0


def test_observed_speed_changes_add_a_comfort_penalty():
    graph = nx.MultiDiGraph()
    _add_edge(graph, "S", "A", speed_kph=30)
    _add_edge(graph, "A", "T", speed_kph=10)
    _add_edge(graph, "S", "B", speed_kph=20)
    _add_edge(graph, "B", "T", speed_kph=20)

    result = TourOptimizer().plan(graph, "S", "T", [], time_budget_seconds=10)

    assert result.nodes == ["S", "B", "T"]
    assert result.comfort_cost_seconds == 0


def test_optimizer_allows_reverse_physical_edge_reuse_when_needed_for_poi():
    graph = nx.MultiDiGraph()
    _add_edge(graph, "S", "A", osmid=10, key="start")
    _add_edge(graph, "A", "B", osmid=20, key="out")
    _add_edge(graph, "B", "A", osmid=20, key="return")
    _add_edge(graph, "A", "T", osmid=30, key="finish")
    poi = PointOfInterest("B", "B", priority=1)

    result = TourOptimizer().plan(graph, "S", "T", [poi], time_budget_seconds=20)

    assert result.nodes == ["S", "A", "B", "A", "T"]
    assert result.reused_edge_count == 1
    assert result.edge_keys == ["start", "out", "return", "finish"]
    assert [poi.name for poi in result.selected_pois] == ["B"]


def test_optimizer_prefers_unique_route_when_reuse_is_an_alternative():
    graph = nx.MultiDiGraph()
    _add_edge(graph, "S", "A", osmid=10)
    _add_edge(graph, "A", "B", osmid=20, key="out")
    _add_edge(graph, "B", "A", osmid=20, key="return")
    _add_edge(graph, "B", "C", osmid=30)
    _add_edge(graph, "C", "A", osmid=40)
    _add_edge(graph, "A", "T", osmid=50)
    poi = PointOfInterest("B", "B", priority=1)

    result = TourOptimizer().plan(graph, "S", "T", [poi], time_budget_seconds=25)

    assert result.nodes == ["S", "A", "B", "C", "A", "T"]
    assert result.reused_edge_count == 0
    assert [poi.name for poi in result.selected_pois] == ["B"]


def test_optimizer_can_disable_physical_edge_reuse():
    graph = nx.MultiDiGraph()
    _add_edge(graph, "S", "A", osmid=10, key="start")
    _add_edge(graph, "A", "B", osmid=20, key="out")
    _add_edge(graph, "B", "A", osmid=20, key="return")
    _add_edge(graph, "A", "T", osmid=30, key="finish")
    poi = PointOfInterest("B", "B", priority=1)

    result = TourOptimizer(
        RoutingConfig(allow_reuse=False)
    ).plan(graph, "S", "T", [poi], time_budget_seconds=20)

    assert not result.feasible
    assert result.reused_edge_count == 0


def test_heuristic_fallback_preserves_a_route_with_bounded_reuse(monkeypatch):
    graph = nx.MultiDiGraph()
    _add_edge(graph, "S", "A", osmid=10, key="start")
    _add_edge(graph, "A", "B", osmid=20, key="out")
    _add_edge(graph, "B", "A", osmid=20, key="return")
    _add_edge(graph, "A", "T", osmid=30, key="finish")
    poi = PointOfInterest("B", "B", priority=1)
    optimizer = TourOptimizer()
    monkeypatch.setattr(optimizer, "_plan_with_cp_sat", lambda *_args: None)

    result = optimizer.plan(graph, "S", "T", [poi], 20)

    assert result.feasible
    assert result.reused_edge_count == 1
    assert [selected.name for selected in result.selected_pois] == ["B"]


def test_optimizer_uses_shortest_path_when_both_searches_fail(monkeypatch):
    graph = nx.MultiDiGraph()
    _add_edge(graph, "S", "A", key="start")
    _add_edge(graph, "A", "T", key="finish")
    optimizer = TourOptimizer()
    monkeypatch.setattr(optimizer, "_plan_with_cp_sat", lambda *_args: None)
    monkeypatch.setattr(
        optimizer,
        "_plan_with_heuristic",
        lambda *_args: optimizer._empty_result("S", 20),
    )

    result = optimizer.plan(graph, "S", "T", [], 20)

    assert not result.feasible
    assert not result.reached_destination


def test_shortest_path_fallback_can_close_a_cycle(monkeypatch):
    graph = nx.MultiDiGraph()
    _add_edge(graph, "S", "A", osmid=10, key="out")
    _add_edge(graph, "A", "S", osmid=10, key="return")
    optimizer = TourOptimizer()
    monkeypatch.setattr(optimizer, "_plan_with_cp_sat", lambda *_args: None)
    monkeypatch.setattr(
        optimizer,
        "_plan_with_heuristic",
        lambda *_args: optimizer._empty_result("S", 20),
    )

    result = optimizer.plan(graph, "S", "S", [], 20)

    assert not result.feasible
    assert not result.reached_destination
