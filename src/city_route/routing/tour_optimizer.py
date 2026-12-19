from __future__ import annotations

import heapq
import math
import random
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Hashable, Sequence

import networkx as nx
from ortools.sat.python import cp_model

from city_route.config import SEARCH_ITERATION_LIMIT, RoutingConfig
from city_route.geometry.patterns import RoutePatternScorer
from city_route.models.tour import PointOfInterest, TourResult
from city_route.time_fill import TimeFillMixin

_TourEvaluator = Callable[[tuple[PointOfInterest, ...]], TourResult | None]
_CP_SAT_MAX_ARCS = 60_000


@dataclass(frozen=True)
class _Road:
    road_id: int
    source: Hashable
    target: Hashable
    key: Any
    travel_time: float
    distance: float
    safety_cost: float
    comfort_cost: float
    physical_id: tuple[str, str, str]
    data: dict[str, Any]


@dataclass(frozen=True)
class _Label:
    label_id: int
    state: tuple[Hashable, int | None, int]
    duration: float
    cost: float
    previous_label: int | None
    road_id: int | None


class TourOptimizer(TimeFillMixin):
    """Optimize POI tours with CP-SAT and duration-filling fallbacks."""

    def __init__(self, config: RoutingConfig | None = None) -> None:
        self.config = config or RoutingConfig()
        for name in (
            "turn_penalty_seconds",
            "sharp_turn_penalty_seconds",
            "uturn_penalty_seconds",
            "safety_weight",
            "comfort_weight",
            "reuse_penalty",
        ):
            value = getattr(self.config, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Routing setting '{name}' must be non-negative and finite.")
        if self.config.max_reuse_count < 0:
            raise ValueError("The maximum physical-edge reuse count cannot be negative.")
        if (
            not math.isfinite(self.config.time_tolerance_ratio)
            or not 0 <= self.config.time_tolerance_ratio < 1
        ):
            raise ValueError("The target-time tolerance ratio must be in [0, 1).")
        self.pattern_scorer = RoutePatternScorer()
        self._random = random.Random(self.config.random_seed)

    def plan(
        self,
        graph: nx.Graph[Hashable, dict[str, Any], dict[str, Any]],
        start: Hashable,
        end: Hashable,
        pois: Sequence[PointOfInterest],
        time_budget_seconds: float,
    ) -> TourResult:
        result = self._plan_with_cp_sat(
            graph, start, end, pois, time_budget_seconds
        )
        best: TourResult | None = None
        if result is not None and self._meets_duration_target(
            result, time_budget_seconds
        ):
            best = result
            if len(best.selected_pois) == len(pois):
                return best

        filled = self._plan_with_time_fill(
            graph, start, end, pois, time_budget_seconds
        )
        if filled is not None and self._meets_duration_target(
            filled, time_budget_seconds
        ) and (best is None or self._is_better(filled, best)):
            best = filled
            if len(best.selected_pois) == len(pois):
                return best

        fallback = self._plan_with_heuristic(
            graph, start, end, pois, time_budget_seconds
        )
        if (
            self._meets_duration_target(fallback, time_budget_seconds)
            and (best is None or self._is_better(fallback, best))
        ):
            best = fallback

        if best is not None:
            return best

        if result is None:
            shortest_route = self._plan_with_shortest_path_fallback(
                graph, start, end, pois, time_budget_seconds
            )
            if shortest_route is not None and self._meets_duration_target(
                shortest_route, time_budget_seconds
            ):
                return shortest_route

        failed_result = self._empty_result(start, time_budget_seconds)
        minimum_duration = self._minimum_target_duration_seconds(
            time_budget_seconds
        )
        failed_result.explanation = [
            "No route was found within the required driving-duration range "
            f"of {minimum_duration:g} to {time_budget_seconds:g} seconds.",
            "Routes below the required minimum duration are not returned.",
        ]
        return failed_result

    def _minimum_target_duration_seconds(self, time_budget_seconds: float) -> float:
        return time_budget_seconds * (1.0 - self.config.time_tolerance_ratio)

    def _meets_duration_target(
        self, result: TourResult, time_budget_seconds: float
    ) -> bool:
        return (
            result.feasible
            and result.reached_destination
            and self._minimum_target_duration_seconds(time_budget_seconds)
            <= result.duration_seconds
            <= time_budget_seconds
        )

    def _plan_with_shortest_path_fallback(
        self,
        graph: nx.Graph[Hashable, dict[str, Any], dict[str, Any]],
        start: Hashable,
        end: Hashable,
        pois: Sequence[PointOfInterest],
        time_budget_seconds: float,
    ) -> TourResult | None:
        if start not in graph or end not in graph:
            return None
        roads, adjacency, travel_graph = self._build_road_index(graph)
        candidate_pois, _ = self._shortlist_pois(
            travel_graph,
            start,
            end,
            pois,
            time_budget_seconds,
        )

        def find_path(
            source: Hashable,
            target: Hashable,
            incoming: _Road | None = None,
            max_duration: float = time_budget_seconds,
        ) -> list[_Road] | None:
            initial_state = (
                source,
                incoming.road_id if incoming is not None else None,
            )
            distances: dict[tuple[Hashable, int | None], float] = {
                initial_state: 0.0
            }
            previous: dict[
                tuple[Hashable, int | None],
                tuple[tuple[Hashable, int | None], _Road],
            ] = {}
            queue: list[
                tuple[float, int, tuple[Hashable, int | None]]
            ] = [(0.0, 0, initial_state)]
            sequence = 1
            goal_state: tuple[Hashable, int | None] | None = None

            while queue:
                duration, _, state = heapq.heappop(queue)
                if duration != distances.get(state):
                    continue
                node, incoming_id = state
                if node == target:
                    goal_state = state
                    break
                previous_road = (
                    roads[incoming_id] if incoming_id is not None else None
                )
                for road in adjacency.get(node, ()):
                    if self._turn_penalty(graph, previous_road, road) is None:
                        continue
                    next_duration = duration + road.travel_time
                    if next_duration > max_duration:
                        continue
                    next_state = (road.target, road.road_id)
                    if next_duration >= distances.get(next_state, math.inf):
                        continue
                    distances[next_state] = next_duration
                    previous[next_state] = (state, road)
                    heapq.heappush(
                        queue, (next_duration, sequence, next_state)
                    )
                    sequence += 1

            if goal_state is None:
                return None
            path: list[_Road] = []
            while goal_state != initial_state:
                previous_state, road = previous[goal_state]
                path.append(road)
                goal_state = previous_state
            path.reverse()
            return path

        route_roads: list[_Road] | None
        if start != end:
            route_roads = find_path(start, end)
        else:
            cycle_candidates: list[tuple[int, float, list[_Road]]] = []
            for first_road in adjacency.get(start, ()):
                remaining = time_budget_seconds - first_road.travel_time
                if remaining < 0:
                    continue
                suffix: list[_Road] | None
                if first_road.target == start:
                    suffix = []
                else:
                    suffix = find_path(
                        first_road.target,
                        start,
                        incoming=first_road,
                        max_duration=remaining,
                    )
                if suffix is None:
                    continue
                candidate = [first_road, *suffix]
                if not candidate or self._turn_penalty(
                    graph, candidate[-1], first_road
                ) is None:
                    continue
                physical_edges = [road.physical_id for road in candidate]
                reuse_count = len(physical_edges) - len(set(physical_edges))
                if not self.config.allow_reuse and reuse_count:
                    continue
                cycle_candidates.append(
                    (reuse_count, sum(road.travel_time for road in candidate), candidate)
                )
            route_roads = (
                min(cycle_candidates, key=lambda item: (item[0], item[1]))[2]
                if cycle_candidates
                else None
            )

        if not route_roads:
            return None
        driving_time = sum(road.travel_time for road in route_roads)
        physical_edges = [road.physical_id for road in route_roads]
        reused_count = len(physical_edges) - len(set(physical_edges))
        if (
            driving_time < self._minimum_target_duration_seconds(
                time_budget_seconds
            )
            or driving_time > time_budget_seconds
            or (
                not self.config.allow_reuse and reused_count
            )
        ):
            return None

        nodes: list[Hashable] = [start, *(road.target for road in route_roads)]
        selected_nodes: set[Hashable] = set(nodes)
        selected_pois = [
            poi for poi in candidate_pois if poi.node in selected_nodes
        ]
        selected_poi_names = {poi.name for poi in selected_pois}
        turn_penalty_seconds = sum(
            self._turn_penalty(graph, previous, road) or 0.0
            for previous, road in zip(route_roads, route_roads[1:])
        )
        comfort_cost = sum(road.comfort_cost for road in route_roads)
        comfort_cost += sum(
            self._speed_change_penalty(previous, road)
            for previous, road in zip(route_roads, route_roads[1:])
        )
        if start == end:
            turn_penalty_seconds += (
                self._turn_penalty(graph, route_roads[-1], route_roads[0]) or 0.0
            )
            comfort_cost += self._speed_change_penalty(
                route_roads[-1], route_roads[0]
            )
        safety_cost = sum(road.safety_cost for road in route_roads)
        return TourResult(
            nodes=nodes,
            edge_keys=[road.key for road in route_roads],
            selected_pois=selected_pois,
            distance_m=sum(road.distance for road in route_roads),
            driving_duration_seconds=driving_time,
            duration_seconds=driving_time,
            priority_score=sum(poi.priority for poi in selected_pois),
            reused_edge_count=reused_count,
            turn_penalty_seconds=turn_penalty_seconds,
            safety_cost_seconds=safety_cost,
            comfort_cost_seconds=comfort_cost,
            feasible=True,
            reached_destination=nodes[-1] == end,
            pattern_score=self.pattern_scorer.score(nodes, graph),
            objective_cost=(
                driving_time
                + turn_penalty_seconds
                + safety_cost * self.config.safety_weight
                + comfort_cost * self.config.comfort_weight
                + self.config.reuse_penalty * reused_count
            ),
            time_budget_seconds=time_budget_seconds,
            skipped_pois=[
                poi for poi in pois if poi.name not in selected_poi_names
            ],
            explanation=[
                "The optimizer search did not return a route; a shortest turn-aware route was used as a fallback.",
                "Driving time stays within the requested time budget.",
            ],
        )

    def _plan_with_cp_sat(
        self,
        graph: nx.Graph[Hashable, dict[str, Any], dict[str, Any]],
        start: Hashable,
        end: Hashable,
        pois: Sequence[PointOfInterest],
        time_budget_seconds: float,
    ) -> TourResult | None:
        if not math.isfinite(time_budget_seconds) or time_budget_seconds <= 0:
            raise ValueError("The tour time budget must be a positive finite number.")
        if start not in graph or end not in graph:
            raise ValueError("The start and finish must both be present in the road graph.")
        self._validate_pois(graph, pois)

        roads, _, travel_graph = self._build_road_index(graph)
        from_start = nx.single_source_dijkstra_path_length(
            travel_graph, start, weight="weight"
        )
        to_end = nx.single_source_dijkstra_path_length(
            travel_graph.reverse(copy=False), end, weight="weight"
        )
        candidate_road_templates = [
            road
            for road in roads
            if from_start.get(road.source, math.inf)
            + road.travel_time
            + to_end.get(road.target, math.inf)
            <= time_budget_seconds
        ]
        if not candidate_road_templates:
            return None

        candidate_pois, omitted_pois = self._shortlist_pois(
            travel_graph, start, end, pois, time_budget_seconds
        )
        max_reuse_count = (
            self.config.max_reuse_count if self.config.allow_reuse else 0
        )
        max_physical_edge_uses = max_reuse_count + 1
        out_count: dict[Hashable, int] = {}
        for road in candidate_road_templates:
            out_count[road.source] = out_count.get(road.source, 0) + 1
        estimated_arc_count = (
            sum(out_count.get(road.target, 0) for road in candidate_road_templates)
            * max_physical_edge_uses**2
        )
        if estimated_arc_count > _CP_SAT_MAX_ARCS:
            return None

        candidate_roads = []
        for road in candidate_road_templates:
            for _ in range(max_physical_edge_uses):
                candidate_roads.append(
                    replace(road, road_id=len(candidate_roads))
                )
        if time_budget_seconds > (1 << 62) / 1000:
            raise ValueError("The tour time budget exceeds the supported solver range.")
        time_budget_ms = math.floor(time_budget_seconds * 1000)
        if time_budget_ms <= 0:
            return None

        model: Any = cp_model.CpModel()
        route_cost_coefficient_bound = 0
        start_node = 0
        end_node = 1
        road_node = {
            road.road_id: index + 2
            for index, road in enumerate(candidate_roads)
        }
        road_by_node = {
            road_node[road.road_id]: road for road in candidate_roads
        }
        route_arcs: list[tuple[int, int, Any]] = []
        arc_variables: dict[tuple[int, int], Any] = {}
        selected_road = {
            road.road_id: model.NewBoolVar(f"use_road_{road.road_id}")
            for road in candidate_roads
        }
        road_time_ms: dict[int, int] = {}
        road_cost_ms: dict[int, int] = {}
        pattern_terms: list[Any] = []
        route_cost_terms: list[Any] = []

        def scaled_non_negative_cost(value: float, description: str) -> int:
            nonlocal route_cost_coefficient_bound
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{description} must be non-negative and finite.")
            if value > (1 << 62) / 1000:
                raise ValueError(f"{description} exceeds the supported solver range.")
            scaled = int(round(value * 1000))
            route_cost_coefficient_bound += scaled
            if route_cost_coefficient_bound > (1 << 62):
                raise ValueError(f"{description} exceeds the supported solver range.")
            return scaled

        def add_arc(source: int, target: int) -> Any:
            variable = model.NewBoolVar(f"arc_{source}_{target}")
            route_arcs.append((source, target, variable))
            arc_variables[(source, target)] = variable
            return variable

        for road in candidate_roads:
            node = road_node[road.road_id]
            skip = model.NewBoolVar(f"skip_road_{road.road_id}")
            model.Add(selected_road[road.road_id] + skip == 1)
            route_arcs.append((node, node, skip))

            travel_ms = math.ceil(road.travel_time * 1000)
            road_time_ms[road.road_id] = travel_ms
            edge_cost = (
                road.safety_cost * self.config.safety_weight
                + road.comfort_cost * self.config.comfort_weight
            )
            road_cost_ms[road.road_id] = scaled_non_negative_cost(
                edge_cost, "Road comfort and safety cost"
            )
            if road_cost_ms[road.road_id]:
                route_cost_terms.append(
                    road_cost_ms[road.road_id] * selected_road[road.road_id]
                )

        physical_edge_groups: dict[tuple[str, str, str], list[Any]] = {}
        for road in candidate_roads:
            physical_edge_groups.setdefault(road.physical_id, []).append(
                selected_road[road.road_id]
            )
        reuse_terms = []
        for group_index, physical_edge_variables in enumerate(
            physical_edge_groups.values()
        ):
            if len(physical_edge_variables) == 1:
                continue
            used_physical_edge = model.NewBoolVar(
                f"use_physical_edge_{group_index}"
            )
            for selected in physical_edge_variables:
                model.Add(used_physical_edge >= selected)
            model.Add(used_physical_edge <= sum(physical_edge_variables))
            model.Add(
                sum(physical_edge_variables) <= max_physical_edge_uses
            )
            reuse_terms.append(
                sum(physical_edge_variables) - used_physical_edge
            )
        reuse_count = sum(reuse_terms)

        candidate_road_ids = set(road_node)
        outgoing_by_node: dict[Hashable, list[_Road]] = {}
        for road in candidate_roads:
            outgoing_by_node.setdefault(road.source, []).append(road)

        source_arc_variables: dict[int, cp_model.IntVar] = {}
        terminal_arc_variables: dict[int, cp_model.IntVar] = {}
        for road in candidate_roads:
            node = road_node[road.road_id]
            if road.source == start:
                source_arc_variables[road.road_id] = add_arc(start_node, node)
            if road.target == end:
                terminal_arc_variables[road.road_id] = add_arc(node, end_node)

            for outgoing in outgoing_by_node.get(road.target, ()):
                if outgoing.road_id not in candidate_road_ids:
                    continue
                if outgoing.road_id == road.road_id:
                    continue
                turn_penalty = self._turn_penalty(graph, road, outgoing)
                if turn_penalty is None:
                    continue
                next_node = road_node[outgoing.road_id]
                arc = add_arc(node, next_node)
                angle = self._turn_angle(graph, road, outgoing)
                if start == end and angle is not None:
                    if 80 <= angle <= 100:
                        pattern_terms.append(2 * arc)
                    elif 60 <= angle <= 120:
                        pattern_terms.append(arc)
                    elif angle >= 150:
                        pattern_terms.append(-arc)

                transition_cost = (
                    turn_penalty
                    + self._speed_change_penalty(road, outgoing)
                    * self.config.comfort_weight
                )
                transition_cost_ms = scaled_non_negative_cost(
                    transition_cost, "Turn and speed-change cost"
                )
                if transition_cost_ms:
                    route_cost_terms.append(transition_cost_ms * arc)

        return_arc = model.NewBoolVar("finish_to_start")
        model.Add(return_arc == 1)
        route_arcs.append((end_node, start_node, return_arc))
        model.AddCircuit(route_arcs)

        duration_expression = sum(
            road_time_ms[road.road_id] * selected_road[road.road_id]
            for road in candidate_roads
        )
        model.Add(duration_expression <= time_budget_ms)
        target_duration_ms = math.ceil(
            self._minimum_target_duration_seconds(time_budget_seconds) * 1000
        )
        model.Add(duration_expression >= target_duration_ms)

        poi_visit_variables: dict[str, cp_model.IntVar] = {}
        normalized_priorities: dict[str, int] = {}
        maximum_priority = max(
            (poi.priority for poi in candidate_pois), default=1.0
        )
        for poi in candidate_pois:
            visit = model.NewBoolVar(f"visit_poi_{len(poi_visit_variables)}")
            poi_visit_variables[poi.name] = visit
            if poi.node == start:
                model.Add(visit == 1)
            else:
                entering_roads = [
                    selected_road[road.road_id]
                    for road in candidate_roads
                    if road.target == poi.node
                ]
                if entering_roads:
                    for selected in entering_roads:
                        model.Add(visit >= selected)
                    model.Add(visit <= sum(entering_roads))
                else:
                    model.Add(visit == 0)
            normalized_priorities[poi.name] = max(
                1,
                min(1000, int(round(poi.priority / maximum_priority * 1000))),
            )

        poi_count = sum(
            poi_visit_variables[poi.name] for poi in candidate_pois
        )
        poi_priority_score = sum(
            normalized_priorities[poi.name] * poi_visit_variables[poi.name]
            for poi in candidate_pois
        )

        if start == end:
            first_roads = [
                road for road in candidate_roads
                if road.road_id in source_arc_variables
            ]
            last_roads = [
                road for road in candidate_roads
                if road.road_id in terminal_arc_variables
            ]
            for last_road in last_roads:
                for first_road in first_roads:
                    closure_penalty = self._turn_penalty(
                        graph, last_road, first_road
                    )
                    first_arc = source_arc_variables[first_road.road_id]
                    last_arc = terminal_arc_variables[last_road.road_id]
                    if closure_penalty is None:
                        model.Add(first_arc + last_arc <= 1)
                        continue

                    closure = model.NewBoolVar(
                        f"cycle_closure_{last_road.road_id}_{first_road.road_id}"
                    )
                    model.Add(closure <= first_arc)
                    model.Add(closure <= last_arc)
                    model.Add(closure >= first_arc + last_arc - 1)
                    angle = self._turn_angle(graph, last_road, first_road)
                    if angle is not None:
                        if 80 <= angle <= 100:
                            pattern_terms.append(2 * closure)
                        elif 60 <= angle <= 120:
                            pattern_terms.append(closure)
                        elif angle >= 150:
                            pattern_terms.append(-closure)
                    closure_cost = scaled_non_negative_cost(
                        closure_penalty
                        + self._speed_change_penalty(last_road, first_road)
                        * self.config.comfort_weight,
                        "Cycle-closure turn cost",
                    )
                    if closure_cost:
                        route_cost_terms.append(closure_cost * closure)

        pattern_score = sum(pattern_terms)
        route_cost = sum(route_cost_terms)

        def solve_current_objective(
            expression: Any,
            maximize: bool,
            previous_solver: Any,
        ) -> tuple[Any, bool]:
            if isinstance(expression, int):
                return previous_solver, True
            if maximize:
                model.Maximize(expression)
            else:
                model.Minimize(expression)
            solver: Any = cp_model.CpSolver()
            solver.parameters.max_time_in_seconds = (
                3.0 if previous_solver is None else 1.0
            )
            solver.parameters.num_search_workers = 1
            if self.config.random_seed is not None:
                solver.parameters.random_seed = self.config.random_seed
            status = solver.Solve(model)
            if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                return previous_solver, False
            value = solver.Value(expression)
            if status == cp_model.OPTIMAL:
                model.Add(expression == value)
            elif maximize:
                model.Add(expression >= value)
            else:
                model.Add(expression <= value)
            return solver, True

        solution_solver: Any = cp_model.CpSolver()
        solution_solver.parameters.num_search_workers = 1
        solution_solver.parameters.max_time_in_seconds = 5.0
        if self.config.random_seed is not None:
            solution_solver.parameters.random_seed = self.config.random_seed
        feasibility_status = solution_solver.Solve(model)
        if feasibility_status not in (
            cp_model.OPTIMAL,
            cp_model.FEASIBLE,
        ):
            return None

        objectives = []
        objective_solved = True
        if candidate_pois:
            objectives.append((poi_count, True))
        objectives.append((duration_expression, True))
        objectives.append((reuse_count, False))
        if candidate_pois:
            objectives.append((poi_priority_score, True))
        objectives.extend(((pattern_score, True), (route_cost, False)))

        for expression, maximize in objectives:
            if not objective_solved:
                break
            if isinstance(expression, int):
                continue
            solution_solver, objective_solved = solve_current_objective(
                expression, maximize, solution_solver
            )
            if solution_solver is None:
                return None

        randomizer = random.Random(self.config.random_seed)
        random_tie_break = sum(
            randomizer.randint(0, 1000) * selected_road[road.road_id]
            for road in candidate_roads
        )
        if objective_solved:
            solution_solver, _ = solve_current_objective(
                random_tie_break, True, solution_solver
            )
        if solution_solver is None:
            return None

        successor_by_node = {
            source: target
            for (source, target), variable in arc_variables.items()
            if solution_solver.BooleanValue(variable)
        }
        route_roads: list[_Road] = []
        cursor = successor_by_node.get(start_node)
        while cursor is not None and cursor != end_node:
            road = road_by_node.get(cursor)
            if road is None:
                return None
            route_roads.append(road)
            cursor = successor_by_node.get(cursor)
        if cursor != end_node or not route_roads:
            return None

        nodes = [start]
        nodes.extend(road.target for road in route_roads)
        driving_time = sum(road.travel_time for road in route_roads)
        if (
            driving_time
            < self._minimum_target_duration_seconds(time_budget_seconds)
            or driving_time > time_budget_seconds
        ):
            return None
        turn_penalty_seconds = sum(
            self._turn_penalty(graph, previous, outgoing) or 0.0
            for previous, outgoing in zip(route_roads, route_roads[1:])
        )
        if start == end and route_roads:
            turn_penalty_seconds += (
                self._turn_penalty(graph, route_roads[-1], route_roads[0]) or 0.0
            )
        safety_cost = sum(road.safety_cost for road in route_roads)
        comfort_cost = sum(road.comfort_cost for road in route_roads)
        comfort_cost += sum(
            self._speed_change_penalty(previous, outgoing)
            for previous, outgoing in zip(route_roads, route_roads[1:])
        )
        if start == end and route_roads:
            comfort_cost += self._speed_change_penalty(
                route_roads[-1], route_roads[0]
            )
        physical_edges = [road.physical_id for road in route_roads]
        reused_count = len(physical_edges) - len(set(physical_edges))
        use_limit = (
            1 + self.config.max_reuse_count
            if self.config.allow_reuse
            else 1
        )
        physical_edge_uses: dict[tuple[str, str, str], int] = {}
        for road in route_roads:
            physical_edge_uses[road.physical_id] = (
                physical_edge_uses.get(road.physical_id, 0) + 1
            )
        if any(count > use_limit for count in physical_edge_uses.values()):
            return None
        reuse_cost = self.config.reuse_penalty * sum(
            road.travel_time
            for index, road in enumerate(route_roads)
            if road.physical_id in physical_edges[:index]
        )
        objective_cost = (
            driving_time
            + turn_penalty_seconds
            + safety_cost * self.config.safety_weight
            + comfort_cost * self.config.comfort_weight
            + reuse_cost
        )

        pois_by_node: dict[Hashable, list[PointOfInterest]] = {}
        for poi in candidate_pois:
            if solution_solver.BooleanValue(poi_visit_variables[poi.name]):
                pois_by_node.setdefault(poi.node, []).append(poi)
        selected_pois: list[PointOfInterest] = []
        for node in nodes:
            selected_pois.extend(pois_by_node.pop(node, ()))
        selected_names = {poi.name for poi in selected_pois}
        skipped_pois = [
            *omitted_pois,
            *(poi for poi in candidate_pois if poi.name not in selected_names),
        ]
        explanation = [
            "OR-Tools CP-SAT found a route within the required driving-duration range.",
            "Closed tours return to the selected start node.",
        ]
        explanation.append(
            f"The route is within {self.config.time_tolerance_ratio:.0%} "
            "of the requested driving duration."
        )
        return TourResult(
            nodes=nodes,
            edge_keys=[road.key for road in route_roads],
            selected_pois=selected_pois,
            distance_m=sum(road.distance for road in route_roads),
            driving_duration_seconds=driving_time,
            duration_seconds=driving_time,
            priority_score=sum(poi.priority for poi in selected_pois),
            reused_edge_count=reused_count,
            turn_penalty_seconds=turn_penalty_seconds,
            safety_cost_seconds=safety_cost,
            comfort_cost_seconds=comfort_cost,
            feasible=True,
            reached_destination=nodes[-1] == end,
            pattern_score=self.pattern_scorer.score(nodes, graph),
            objective_cost=objective_cost,
            time_budget_seconds=time_budget_seconds,
            skipped_pois=skipped_pois,
            explanation=[
                *explanation,
                "Physical-edge reuse is minimized and allowed only within the configured reuse limit.",
            ],
        )

    def _plan_with_heuristic(
        self,
        graph: nx.Graph[Hashable, dict[str, Any], dict[str, Any]],
        start: Hashable,
        end: Hashable,
        pois: Sequence[PointOfInterest],
        time_budget_seconds: float,
    ) -> TourResult:
        if not math.isfinite(time_budget_seconds) or time_budget_seconds <= 0:
            raise ValueError("The tour time budget must be a positive finite number.")
        if start not in graph or end not in graph:
            raise ValueError("The start and finish must both be present in the road graph.")
        self._validate_pois(graph, pois)

        roads, adjacency, travel_graph = self._build_road_index(graph)
        if not nx.has_path(travel_graph, start, end):
            return self._empty_result(start, time_budget_seconds)

        candidate_pois, omitted_pois = self._shortlist_pois(
            travel_graph,
            start,
            end,
            pois,
            time_budget_seconds,
        )
        reverse_distances = {
            target: nx.single_source_dijkstra_path_length(
                travel_graph.reverse(copy=False), target, weight="weight"
            )
            for target in {poi.node for poi in candidate_pois} | {end}
        }

        def minimum_order_duration(order: tuple[PointOfInterest, ...]) -> float:
            total = 0.0
            previous = start
            for target in [poi.node for poi in order] + [end]:
                total += reverse_distances[target].get(previous, math.inf)
                previous = target
            return total

        route_cache: dict[tuple[str, ...], TourResult | None] = {}
        evaluation_count = 0
        evaluation_limit = max(
            SEARCH_ITERATION_LIMIT,
            min(4096, len(candidate_pois) * 32),
        )
        active_evaluation_limit = evaluation_limit

        def evaluate(order: tuple[PointOfInterest, ...]) -> TourResult | None:
            nonlocal evaluation_count
            signature = tuple(poi.name for poi in order)
            if signature not in route_cache:
                if evaluation_count >= active_evaluation_limit:
                    return None
                evaluation_count += 1
                route_cache[signature] = self._route_order(
                    graph,
                    start,
                    end,
                    order,
                    roads,
                    adjacency,
                    reverse_distances,
                    time_budget_seconds,
                )
            return route_cache[signature]

        def evaluation_budget_remains() -> bool:
            return evaluation_count < active_evaluation_limit

        best = evaluate(())
        if best is None:
            return self._empty_result(start, time_budget_seconds)

        best_order: tuple[PointOfInterest, ...] = ()
        current_order = best_order
        current = best

        active_evaluation_limit = min(
            evaluation_limit,
            max(64, evaluation_limit // 3),
        )
        current_order, current = self._repair_order(
            current_order,
            current,
            candidate_pois,
            evaluate,
            evaluation_budget_remains,
            minimum_order_duration,
        )
        if self._is_better(current, best):
            best_order, best = current_order, current
        active_evaluation_limit = evaluation_limit

        iterations = SEARCH_ITERATION_LIMIT
        destroy_weights = [1.0, 1.0]
        for iteration in range(iterations):
            if not evaluation_budget_remains():
                break
            if not current_order:
                destroy_count = 0
            else:
                destroy_count = self._random.randint(1, min(3, len(current_order)))

            destroy_operator = self._random.choices(
                (0, 1), weights=destroy_weights, k=1
            )[0]
            removed: set[PointOfInterest] = set()
            if destroy_count:
                if destroy_operator == 0:
                    removed = set(
                        self._random.sample(list(current_order), destroy_count)
                    )
                else:
                    lowest_value = sorted(
                        current_order,
                        key=lambda poi: poi.priority,
                    )
                    removed = set(lowest_value[:destroy_count])
            partial_order = tuple(poi for poi in current_order if poi not in removed)
            partial_result = evaluate(partial_order)
            if partial_result is None:
                continue

            unselected = [poi for poi in candidate_pois if poi not in partial_order]
            candidate_order, candidate_result = self._repair_order(
                partial_order,
                partial_result,
                unselected,
                evaluate,
                evaluation_budget_remains,
                minimum_order_duration,
            )
            candidate_order, candidate_result = self._improve_order(
                candidate_order,
                candidate_result,
                evaluate,
                evaluation_budget_remains,
            )

            new_best = self._is_better(candidate_result, best)
            new_current = self._is_better(candidate_result, current)
            if new_best:
                best_order, best = candidate_order, candidate_result

            if new_current:
                current_order, current = candidate_order, candidate_result
                reward = 3.0 if new_best else 2.0
            elif iteration % 5 == 0:
                current_order, current = candidate_order, candidate_result
                reward = 1.0
            else:
                reward = 0.1
            destroy_weights[destroy_operator] = (
                0.8 * destroy_weights[destroy_operator] + 0.2 * reward
            )

        best.selected_pois = list(best_order)
        best.priority_score = sum(poi.priority for poi in best_order)
        selected_names = {poi.name for poi in best_order}
        best.skipped_pois = [
            *omitted_pois,
            *(
                poi
                for poi in candidate_pois
                if poi.name not in selected_names
            ),
        ]
        target_duration = self._minimum_target_duration_seconds(
            time_budget_seconds
        )
        if best.duration_seconds >= target_duration:
            best.explanation.append(
                f"The route is within {self.config.time_tolerance_ratio:.0%} "
                "of the requested driving duration."
            )
        else:
            best.explanation.append(
                "The search did not find a route within "
                f"{self.config.time_tolerance_ratio:.0%} of the requested duration; "
                "this is the best feasible route found under the time limit."
            )
        return best

    @staticmethod
    def _validate_pois(
        graph: nx.Graph, pois: Sequence[PointOfInterest]
    ) -> None:
        names: set[str] = set()
        for poi in pois:
            if not poi.name.strip():
                raise ValueError("Each POI must have a non-empty name.")
            if poi.name in names:
                raise ValueError(f"POI names must be unique: '{poi.name}'.")
            names.add(poi.name)
            if poi.node not in graph:
                raise ValueError(f"POI '{poi.name}' is not present in the road graph.")
            if not math.isfinite(poi.priority) or poi.priority <= 0:
                raise ValueError(f"POI '{poi.name}' priority must be positive and finite.")

    def _shortlist_pois(
        self,
        graph: nx.DiGraph,
        start: Hashable,
        end: Hashable,
        pois: Sequence[PointOfInterest],
        time_budget_seconds: float,
    ) -> tuple[list[PointOfInterest], list[PointOfInterest]]:
        if not pois:
            return [], []
        from_start = nx.single_source_dijkstra_path_length(
            graph, start, weight="weight"
        )
        to_end = nx.single_source_dijkstra_path_length(
            graph.reverse(copy=False), end, weight="weight"
        )
        shortest_trip = to_end.get(start, math.inf)
        grouped: dict[str, list[tuple[float, PointOfInterest]]] = {}
        omitted: list[PointOfInterest] = []
        for poi in pois:
            outbound = from_start.get(poi.node, math.inf)
            inbound = to_end.get(poi.node, math.inf)
            required_time = outbound + inbound
            if (
                not math.isfinite(required_time)
                or required_time > time_budget_seconds
            ):
                omitted.append(poi)
                continue
            added_time = max(0.0, required_time - shortest_trip)
            grouped.setdefault(poi.category, []).append((added_time, poi))

        for candidates in grouped.values():
            candidates.sort(
                key=lambda item: (
                    item[0] / item[1].priority,
                    item[0],
                    item[1].name.casefold(),
                )
            )

        candidate_limit = (
            len(pois)
            if self.config.max_poi_candidates is None
            else max(1, self.config.max_poi_candidates)
        )
        selected: list[PointOfInterest] = []
        category_order = sorted(grouped)
        candidate_indexes = {category: 0 for category in category_order}
        while len(selected) < candidate_limit:
            added_candidate = False
            for category in category_order:
                index = candidate_indexes[category]
                candidates = grouped[category]
                if index >= len(candidates):
                    continue
                selected.append(candidates[index][1])
                candidate_indexes[category] += 1
                added_candidate = True
                if len(selected) >= candidate_limit:
                    break
            if not added_candidate:
                break

        selected_ids = {poi.name for poi in selected}
        omitted.extend(poi for poi in pois if poi.name not in selected_ids and poi not in omitted)
        return selected, omitted

    @staticmethod
    def _edge_cost_value(data: dict[str, Any], key: str) -> float:
        value = float(data.get(key, 0.0))
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Road attribute '{key}' must be non-negative and finite.")
        return value

    def _build_road_index(
        self,
        graph: nx.Graph[Hashable, dict[str, Any], dict[str, Any]],
    ) -> tuple[
        list[_Road],
        dict[Hashable, list[_Road]],
        nx.DiGraph[Hashable, dict[str, Any], dict[str, Any]],
    ]:
        roads: list[_Road] = []
        adjacency: dict[Hashable, list[_Road]] = {}
        travel_graph = nx.DiGraph()
        travel_graph.add_nodes_from(graph.nodes)

        if isinstance(graph, (nx.MultiGraph, nx.MultiDiGraph)):
            edge_rows = graph.edges(keys=True, data=True)
        else:
            edge_rows = (
                (source, target, None, data)
                for source, target, data in graph.edges(data=True)
            )

        for source, target, key, data in edge_rows:
            edge_pairs = [(source, target)]
            if not graph.is_directed():
                edge_pairs.append((target, source))
            for edge_source, edge_target in edge_pairs:
                travel_time = float(
                    data.get("travel_time", data.get("length", 1.0))
                )
                if not math.isfinite(travel_time) or travel_time <= 0:
                    raise ValueError("Road travel times must be positive and finite.")
                osmid = data.get("osmid", "")
                if isinstance(osmid, (list, tuple, set)):
                    physical_key = ",".join(sorted(str(item) for item in osmid))
                else:
                    physical_key = str(osmid) if osmid else ""
                physical_key = physical_key or str(key)
                physical_id = (
                    min(str(edge_source), str(edge_target)),
                    max(str(edge_source), str(edge_target)),
                    physical_key,
                )
                road = _Road(
                    road_id=len(roads),
                    source=edge_source,
                    target=edge_target,
                    key=key,
                    travel_time=travel_time,
                    distance=float(data.get("length", 0.0)),
                    safety_cost=self._edge_cost_value(data, "safety_cost_seconds"),
                    comfort_cost=self._edge_cost_value(data, "comfort_cost_seconds"),
                    physical_id=physical_id,
                    data=dict(data),
                )
                roads.append(road)
                adjacency.setdefault(edge_source, []).append(road)
                previous = travel_graph.get_edge_data(edge_source, edge_target)
                if previous is None or travel_time < previous["weight"]:
                    travel_graph.add_edge(
                        edge_source, edge_target, weight=travel_time
                    )

        return roads, adjacency, travel_graph

    def _route_order(
        self,
        graph: nx.Graph,
        start: Hashable,
        end: Hashable,
        order: tuple[PointOfInterest, ...],
        roads: list[_Road],
        adjacency: dict[Hashable, list[_Road]],
        reverse_distances: dict[Hashable, dict[Hashable, float]],
        time_budget_seconds: float,
    ) -> TourResult | None:
        targets = [poi.node for poi in order] + [end]
        drive_budget = time_budget_seconds

        target_suffix_time = [0.0] * len(targets)
        for index in range(len(targets) - 2, -1, -1):
            leg_time = reverse_distances[targets[index + 1]].get(
                targets[index], math.inf
            )
            target_suffix_time[index] = target_suffix_time[index + 1] + leg_time

        target_index = 0
        if start != end:
            while target_index < len(targets) and targets[target_index] == start:
                target_index += 1
        start_state = (start, None, target_index)
        time_bucket_seconds = max(1.0, min(30.0, drive_budget / 100.0))
        start_bucket = 0
        labels: dict[tuple[tuple[Hashable, int | None, int], int], _Label] = {}
        label_by_id: dict[int, _Label] = {}
        queue: list[tuple[float, float, float, float, int]] = []
        next_label_id = 0

        start_label = _Label(next_label_id, start_state, 0.0, 0.0, None, None)
        next_label_id += 1
        labels[(start_state, start_bucket)] = start_label
        label_by_id[start_label.label_id] = start_label

        def heuristic(node: Hashable, next_index: int) -> float:
            if next_index >= len(targets):
                return 0.0
            remaining = reverse_distances[targets[next_index]].get(node, math.inf)
            if next_index + 1 < len(targets):
                remaining += target_suffix_time[next_index]
            return remaining

        def time_priority(duration: float, node: Hashable, next_index: int) -> float:
            shortest_completion = duration + heuristic(node, next_index)
            return drive_budget - min(drive_budget, shortest_completion)

        heapq.heappush(
            queue,
            (
                time_priority(0.0, start, target_index),
                0.0,
                0.0,
                self._random.random(),
                start_label.label_id,
            ),
        )
        goal_label: _Label | None = None
        route_search_limit = 15_000 if not order else 4_000
        expanded_labels = 0

        while queue and expanded_labels < route_search_limit:
            _, _, _, _, label_id = heapq.heappop(queue)
            label = label_by_id[label_id]
            label_bucket = math.floor(label.duration / time_bucket_seconds)
            if labels.get((label.state, label_bucket)) is not label:
                continue
            node, incoming_id, next_index = label.state
            if next_index == len(targets):
                if goal_label is None or (
                    label.duration > goal_label.duration
                    or (
                        math.isclose(label.duration, goal_label.duration)
                        and label.cost < goal_label.cost
                    )
                ):
                    goal_label = label
                continue
            expanded_labels += 1

            for road in adjacency.get(node, ()):
                turn_penalty = self._turn_penalty(
                    graph,
                    roads[incoming_id] if incoming_id is not None else None,
                    road,
                )
                if turn_penalty is None:
                    continue
                duration = label.duration + road.travel_time
                if duration > drive_budget:
                    continue
                next_target_index = self._advance_target_index(
                    targets, next_index, road.target
                )
                if (
                    duration + heuristic(road.target, next_target_index)
                    > drive_budget
                ):
                    continue
                cost = (
                    label.cost
                    + road.travel_time
                    + turn_penalty
                    + self._speed_change_penalty(
                        roads[incoming_id] if incoming_id is not None else None,
                        road,
                    )
                    * self.config.comfort_weight
                    + road.safety_cost * self.config.safety_weight
                    + road.comfort_cost * self.config.comfort_weight
                )
                next_state = (road.target, road.road_id, next_target_index)
                candidate = _Label(
                    next_label_id,
                    next_state,
                    duration,
                    cost,
                    label.label_id,
                    road.road_id,
                )
                next_label_id += 1

                bucket = math.floor(duration / time_bucket_seconds)
                bucket_key = (next_state, bucket)
                existing = labels.get(bucket_key)
                if existing is not None and (
                    existing.duration > duration
                    or (
                        math.isclose(existing.duration, duration)
                        and existing.cost <= cost
                    )
                ):
                    continue
                labels[bucket_key] = candidate
                label_by_id[candidate.label_id] = candidate
                heapq.heappush(
                    queue,
                    (
                        time_priority(duration, road.target, next_target_index),
                        -duration,
                        cost,
                        self._random.random(),
                        candidate.label_id,
                    ),
                )

        if goal_label is None:
            return None

        route_roads: list[_Road] = []
        cursor = goal_label
        while cursor.previous_label is not None:
            if cursor.road_id is not None:
                route_roads.append(roads[cursor.road_id])
            cursor = label_by_id[cursor.previous_label]
        route_roads.reverse()

        nodes = [start]
        nodes.extend(road.target for road in route_roads)
        driving_time = sum(road.travel_time for road in route_roads)
        turn_penalty_seconds = sum(
            self._turn_penalty(graph, previous, road) or 0.0
            for previous, road in zip(route_roads, route_roads[1:])
        )
        safety_cost = sum(road.safety_cost for road in route_roads)
        comfort_cost = sum(road.comfort_cost for road in route_roads)
        comfort_cost += sum(
            self._speed_change_penalty(previous, road)
            for previous, road in zip(route_roads, route_roads[1:])
        )
        physical_edges = [road.physical_id for road in route_roads]
        reused_count = len(physical_edges) - len(set(physical_edges))
        use_limit = (
            1 + self.config.max_reuse_count
            if self.config.allow_reuse
            else 1
        )
        physical_edge_uses: dict[tuple[str, str, str], int] = {}
        for road in route_roads:
            physical_edge_uses[road.physical_id] = (
                physical_edge_uses.get(road.physical_id, 0) + 1
            )
        if any(count > use_limit for count in physical_edge_uses.values()):
            return None
        reuse_cost = self.config.reuse_penalty * sum(
            road.travel_time
            for index, road in enumerate(route_roads)
            if road.physical_id in physical_edges[:index]
        )
        objective_cost = goal_label.cost + reuse_cost
        return TourResult(
            nodes=nodes,
            edge_keys=[road.key for road in route_roads],
            selected_pois=list(order),
            distance_m=sum(road.distance for road in route_roads),
            driving_duration_seconds=driving_time,
            duration_seconds=driving_time,
            priority_score=sum(poi.priority for poi in order),
            reused_edge_count=reused_count,
            turn_penalty_seconds=turn_penalty_seconds,
            safety_cost_seconds=safety_cost,
            comfort_cost_seconds=comfort_cost,
            feasible=True,
            reached_destination=nodes[-1] == end,
            pattern_score=self.pattern_scorer.score(nodes, graph),
            objective_cost=objective_cost,
            time_budget_seconds=time_budget_seconds,
            explanation=[
                "Driving time never exceeds the requested time budget.",
                "POI count and target-duration fit are prioritized before reducing edge reuse.",
            ],
        )

    def _turn_penalty(
        self, graph: nx.Graph, incoming: _Road | None, outgoing: _Road
    ) -> float | None:
        if incoming is None:
            return 0.0
        restricted_turns = graph.graph.get("prohibited_turns", ())
        if (incoming.source, incoming.target, outgoing.target) in restricted_turns:
            return None
        angle = self._turn_angle(graph, incoming, outgoing)
        if angle is None:
            return 0.0
        if angle >= 150:
            return self.config.uturn_penalty_seconds
        if angle >= 100:
            return self.config.sharp_turn_penalty_seconds
        if angle >= 35:
            return self.config.turn_penalty_seconds
        return 0.0

    @staticmethod
    def _speed_change_penalty(previous: _Road | None, outgoing: _Road) -> float:
        if previous is None:
            return 0.0
        if previous.data.get("speed_is_estimated") or outgoing.data.get(
            "speed_is_estimated"
        ):
            return 0.0
        previous_speed = previous.data.get("speed_kph")
        outgoing_speed = outgoing.data.get("speed_kph")
        if previous_speed is None or outgoing_speed is None:
            return 0.0
        previous_speed = float(previous_speed)
        outgoing_speed = float(outgoing_speed)
        if (
            not math.isfinite(previous_speed)
            or not math.isfinite(outgoing_speed)
            or previous_speed <= 0
            or outgoing_speed <= 0
        ):
            return 0.0
        return min(10.0, abs(previous_speed - outgoing_speed) * 0.1)

    @staticmethod
    def _turn_angle(
        graph: nx.Graph, incoming: _Road, outgoing: _Road
    ) -> float | None:
        try:
            previous = graph.nodes[incoming.source]
            current = graph.nodes[incoming.target]
            following = graph.nodes[outgoing.target]
            first = (float(current["x"]) - float(previous["x"]),
                     float(current["y"]) - float(previous["y"]))
            second = (float(following["x"]) - float(current["x"]),
                      float(following["y"]) - float(current["y"]))
        except (KeyError, TypeError, ValueError):
            return None
        first_length = math.hypot(*first)
        second_length = math.hypot(*second)
        if first_length == 0 or second_length == 0:
            return None
        cosine = (
            first[0] * second[0] + first[1] * second[1]
        ) / (first_length * second_length)
        return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))

    @staticmethod
    def _advance_target_index(
        targets: list[Hashable], target_index: int, node: Hashable
    ) -> int:
        while target_index < len(targets) and targets[target_index] == node:
            target_index += 1
        return target_index

    def _repair_order(
        self,
        order: tuple[PointOfInterest, ...],
        result: TourResult,
        available: Sequence[PointOfInterest],
        evaluate: _TourEvaluator,
        evaluation_budget_remains: Callable[[], bool],
        minimum_order_duration: Callable[[tuple[PointOfInterest, ...]], float],
    ) -> tuple[tuple[PointOfInterest, ...], TourResult]:
        current_order, current = order, result
        remaining = list(available)
        while remaining:
            best_insertion: tuple[PointOfInterest, ...] | None = None
            best_result: TourResult | None = None
            best_poi: PointOfInterest | None = None
            budget_exhausted = False
            for poi in remaining:
                for position in range(len(current_order) + 1):
                    if not evaluation_budget_remains():
                        budget_exhausted = True
                        break
                    candidate_order = (
                        current_order[:position] + (poi,) + current_order[position:]
                    )
                    candidate = evaluate(candidate_order)
                    if (
                        candidate is not None
                        and len(candidate.selected_pois) > len(current_order)
                    ):
                        candidate_key = (
                            minimum_order_duration(candidate_order),
                            -candidate.priority_score,
                            candidate.objective_cost,
                        )
                        best_key = (
                            minimum_order_duration(best_insertion)
                            if best_insertion is not None
                            else math.inf,
                            -best_result.priority_score
                            if best_result is not None
                            else math.inf,
                            best_result.objective_cost
                            if best_result is not None
                            else math.inf,
                        )
                        if best_result is None or candidate_key < best_key:
                            best_insertion = candidate_order
                            best_result = candidate
                            best_poi = poi
                if budget_exhausted:
                    break
            if best_insertion is None or best_result is None or best_poi is None:
                break
            current_order, current = best_insertion, best_result
            remaining.remove(best_poi)
            if budget_exhausted:
                break
        return current_order, current

    def _improve_order(
        self,
        order: tuple[PointOfInterest, ...],
        result: TourResult,
        evaluate: _TourEvaluator,
        evaluation_budget_remains: Callable[[], bool],
    ) -> tuple[tuple[PointOfInterest, ...], TourResult]:
        best_order, best_result = order, result
        for left in range(len(order)):
            for right in range(left + 1, len(order)):
                if not evaluation_budget_remains():
                    return best_order, best_result
                candidate_order = order[:left] + tuple(reversed(order[left:right + 1])) + order[right + 1:]
                candidate = evaluate(candidate_order)
                if candidate is not None and self._is_better(candidate, best_result):
                    best_order, best_result = candidate_order, candidate
        return best_order, best_result

    def _is_better(self, candidate: TourResult, incumbent: TourResult) -> bool:
        if len(candidate.selected_pois) != len(incumbent.selected_pois):
            return len(candidate.selected_pois) > len(incumbent.selected_pois)
        if not math.isclose(candidate.duration_seconds, incumbent.duration_seconds):
            return candidate.duration_seconds > incumbent.duration_seconds
        if candidate.reused_edge_count != incumbent.reused_edge_count:
            return candidate.reused_edge_count < incumbent.reused_edge_count
        if not math.isclose(candidate.priority_score, incumbent.priority_score):
            return candidate.priority_score > incumbent.priority_score
        return candidate.objective_cost < incumbent.objective_cost

    @staticmethod
    def _empty_result(start: Hashable, time_budget_seconds: float) -> TourResult:
        return TourResult(
            nodes=[start],
            edge_keys=[],
            selected_pois=[],
            distance_m=0.0,
            driving_duration_seconds=0.0,
            duration_seconds=0.0,
            priority_score=0.0,
            reused_edge_count=0,
            turn_penalty_seconds=0.0,
            safety_cost_seconds=0.0,
            comfort_cost_seconds=0.0,
            feasible=False,
            reached_destination=False,
            time_budget_seconds=time_budget_seconds,
            explanation=[f"No complete route fits within {time_budget_seconds:g} seconds."],
        )
