from __future__ import annotations

import heapq
import math
from collections.abc import Iterator
from typing import Any, Hashable, Sequence

import networkx as nx

from city_route.models.tour import PointOfInterest, TourResult

TIME_FILL_MAX_POIS = 12
TIME_FILL_MAX_ROUNDS = 4
TIME_FILL_CANDIDATES_PER_ROUND = 12
TIME_FILL_POOL_PER_SEGMENT = 60
TIME_FILL_SEGMENTS_PER_ROUND = 4
REUSE_SEARCH_MULTIPLIER = 4.0
LEG_EXPANSION_LIMIT = 150_000


class TimeFillMixin:
    """Find a time-fitting route using waypoints and bounded A* leg searches."""

    def _use_limit(self) -> int:
        return 1 + self.config.max_reuse_count if self.config.allow_reuse else 1

    @staticmethod
    def _reused_count(route: Sequence[Any]) -> int:
        physical_ids = [road.physical_id for road in route]
        return len(physical_ids) - len(set(physical_ids))

    def _find_leg(
        self,
        graph: nx.Graph,
        roads: list[Any],
        adjacency: dict[Hashable, list[Any]],
        reverse_graph: nx.DiGraph,
        source: Hashable,
        target: Hashable,
        incoming: Any | None,
        uses: dict[Any, int],
        max_duration: float,
    ) -> list[Any] | None:
        if max_duration <= 0:
            return None
        lower = nx.single_source_dijkstra_path_length(
            reverse_graph, target, cutoff=max_duration, weight="weight"
        )
        if source not in lower:
            return None

        use_limit = self._use_limit()
        first_state = (source, incoming.road_id if incoming is not None else None)
        cost: dict[Any, float] = {first_state: 0.0}
        elapsed: dict[Any, float] = {first_state: 0.0}
        previous: dict[Any, tuple[Any, Any]] = {}
        closed: set[Any] = set()
        heap: list[tuple[float, int, Any]] = [(lower[source], 0, first_state)]
        sequence = 1
        expansions = 0
        goal: Any | None = None

        while heap:
            _, _, state = heapq.heappop(heap)
            if state in closed:
                continue
            closed.add(state)
            node, incoming_id = state
            if node == target and state != first_state:
                goal = state
                break
            expansions += 1
            if expansions > LEG_EXPANSION_LIMIT:
                return None

            previous_road = roads[incoming_id] if incoming_id is not None else None
            for road in adjacency.get(node, ()):
                remaining = lower.get(road.target)
                if remaining is None:
                    continue
                used = uses.get(road.physical_id, 0)
                if used >= use_limit:
                    continue
                turn_penalty = self._turn_penalty(graph, previous_road, road)
                if turn_penalty is None:
                    continue
                arrival = elapsed[state] + road.travel_time
                if arrival + remaining > max_duration:
                    continue
                step_cost = (
                    road.travel_time * (1.0 + REUSE_SEARCH_MULTIPLIER * used)
                    + turn_penalty
                    + self._speed_change_penalty(previous_road, road)
                    * self.config.comfort_weight
                    + road.safety_cost * self.config.safety_weight
                    + road.comfort_cost * self.config.comfort_weight
                )
                next_state = (road.target, road.road_id)
                new_cost = cost[state] + step_cost
                if new_cost >= cost.get(next_state, math.inf):
                    continue
                cost[next_state] = new_cost
                elapsed[next_state] = arrival
                previous[next_state] = (state, road)
                heapq.heappush(
                    heap,
                    (new_cost + remaining, sequence, next_state),
                )
                sequence += 1

        if goal is None:
            return None
        path: list[Any] = []
        state = goal
        while state != first_state:
            state, road = previous[state]
            path.append(road)
        path.reverse()
        return path

    def _route_through(
        self,
        graph: nx.Graph,
        roads: list[Any],
        adjacency: dict[Hashable, list[Any]],
        reverse_graph: nx.DiGraph,
        nodes: Sequence[Hashable],
        max_duration: float,
    ) -> tuple[list[Any], list[float]] | None:
        route: list[Any] = []
        legs: list[float] = []
        uses: dict[Any, int] = {}
        elapsed = 0.0
        use_limit = self._use_limit()

        for source, target in zip(nodes, nodes[1:]):
            if source == target:
                legs.append(0.0)
                continue
            leg = self._find_leg(
                graph,
                roads,
                adjacency,
                reverse_graph,
                source,
                target,
                route[-1] if route else None,
                uses,
                max_duration - elapsed,
            )
            if leg is None:
                return None
            for road in leg:
                uses[road.physical_id] = uses.get(road.physical_id, 0) + 1
                if uses[road.physical_id] > use_limit:
                    return None
            duration = sum(road.travel_time for road in leg)
            elapsed += duration
            legs.append(duration)
            route.extend(leg)

        if nodes[0] == nodes[-1] and route:
            if self._turn_penalty(graph, route[-1], route[0]) is None:
                return None
        return route, legs

    @staticmethod
    def _order_pois_by_insertion(
        travel_graph: nx.DiGraph,
        start: Hashable,
        end: Hashable,
        candidates: Sequence[PointOfInterest],
        limit: float,
        cutoff: float,
    ) -> list[PointOfInterest]:
        if not candidates:
            return []
        sources = {start} | {poi.node for poi in candidates}
        forward = {
            node: nx.single_source_dijkstra_path_length(
                travel_graph, node, cutoff=cutoff, weight="weight"
            )
            for node in sources
        }

        def distance(source: Hashable, target: Hashable) -> float:
            if source == target:
                return 0.0
            return forward[source].get(target, math.inf)

        def total(order: list[PointOfInterest]) -> float:
            nodes = [start, *(poi.node for poi in order), end]
            return sum(
                distance(source, target)
                for source, target in zip(nodes, nodes[1:])
            )

        order: list[PointOfInterest] = []
        remaining = list(candidates)
        current = total(order)
        while remaining:
            best: tuple[
                tuple[float, float],
                list[PointOfInterest],
                PointOfInterest,
                float,
            ] | None = None
            for poi in remaining:
                for position in range(len(order) + 1):
                    trial = order[:position] + [poi] + order[position:]
                    trial_length = total(trial)
                    if not math.isfinite(trial_length) or trial_length > limit:
                        continue
                    key = ((trial_length - current) / poi.priority, trial_length)
                    if best is None or key < best[0]:
                        best = (key, trial, poi, trial_length)
            if best is None:
                break
            _, order, chosen, current = best
            remaining.remove(chosen)
        return order

    def _filler_pool(
        self,
        travel_graph: nx.DiGraph,
        reverse_graph: nx.DiGraph,
        nodes: list[Hashable],
        legs: list[float],
        duration: float,
        budget: float,
        goal: float,
    ) -> list[tuple[int, Hashable]]:
        segments = list(range(len(nodes) - 1))
        if len(segments) > TIME_FILL_SEGMENTS_PER_ROUND:
            segments = self._random.sample(segments, TIME_FILL_SEGMENTS_PER_ROUND)
        pool: list[tuple[int, Hashable]] = []
        for index in segments:
            source, target = nodes[index], nodes[index + 1]
            forward = nx.single_source_dijkstra_path_length(
                travel_graph, source, cutoff=budget, weight="weight"
            )
            backward = nx.single_source_dijkstra_path_length(
                reverse_graph, target, cutoff=budget, weight="weight"
            )
            base_duration = duration - legs[index]

            def estimates() -> Iterator[tuple[float, Hashable]]:
                for node, to_node in forward.items():
                    from_node = backward.get(node)
                    if from_node is None or node in {source, target}:
                        continue
                    estimate = base_duration + to_node + from_node
                    if estimate <= budget:
                        yield abs(estimate - goal), node

            nearest = heapq.nsmallest(
                TIME_FILL_POOL_PER_SEGMENT,
                estimates(),
                key=lambda item: item[0],
            )
            pool.extend((index, node) for _, node in nearest)
        if len(pool) > TIME_FILL_CANDIDATES_PER_ROUND:
            pool = self._random.sample(pool, TIME_FILL_CANDIDATES_PER_ROUND)
        return pool

    def _plan_with_time_fill(
        self,
        graph: nx.Graph,
        start: Hashable,
        end: Hashable,
        pois: Sequence[PointOfInterest],
        time_budget_seconds: float,
    ) -> TourResult | None:
        budget = time_budget_seconds
        if not math.isfinite(budget) or budget <= 0:
            raise ValueError("The tour time budget must be a positive finite number.")
        if start not in graph or end not in graph:
            raise ValueError("The start and finish must both be present in the road graph.")
        self._validate_pois(graph, pois)

        roads, adjacency, travel_graph = self._build_road_index(graph)
        reverse_graph = travel_graph.reverse(copy=False)
        minimum = self._minimum_target_duration_seconds(budget)
        goal = (minimum + budget) / 2.0
        candidates, omitted_pois = self._shortlist_pois(
            travel_graph,
            start,
            end,
            pois,
            budget,
        )
        order = self._order_pois_by_insertion(
            travel_graph,
            start,
            end,
            candidates[:TIME_FILL_MAX_POIS],
            minimum * 0.97,
            budget,
        )
        stops: list[tuple[Hashable, PointOfInterest | None]] = [
            (poi.node, poi) for poi in order
        ]

        def nodes_for(
            items: list[tuple[Hashable, PointOfInterest | None]],
        ) -> list[Hashable]:
            return [start, *(node for node, _ in items), end]

        routed = self._route_through(
            graph,
            roads,
            adjacency,
            reverse_graph,
            nodes_for(stops),
            budget,
        )
        while routed is None:
            droppable = [item for item in stops if item[1] is not None]
            if not droppable:
                return None
            stops.remove(min(droppable, key=lambda item: item[1].priority))
            routed = self._route_through(
                graph,
                roads,
                adjacency,
                reverse_graph,
                nodes_for(stops),
                budget,
            )
        route, legs = routed
        duration = sum(road.travel_time for road in route)

        for _ in range(TIME_FILL_MAX_ROUNDS):
            if minimum <= duration <= budget:
                break
            pool = self._filler_pool(
                travel_graph,
                reverse_graph,
                nodes_for(stops),
                legs,
                duration,
                budget,
                goal,
            )
            best: tuple[
                tuple[bool, int, float],
                list[tuple[Hashable, PointOfInterest | None]],
                tuple[list[Any], list[float]],
                float,
            ] | None = None
            for index, node in pool:
                trial_stops = stops[:index] + [(node, None)] + stops[index:]
                trial_routed = self._route_through(
                    graph,
                    roads,
                    adjacency,
                    reverse_graph,
                    nodes_for(trial_stops),
                    budget,
                )
                if trial_routed is None:
                    continue
                trial_route, _ = trial_routed
                trial_duration = sum(road.travel_time for road in trial_route)
                in_window = minimum <= trial_duration <= budget
                reuse_count = self._reused_count(trial_route)
                key = (
                    not in_window,
                    reuse_count if in_window else 0,
                    abs(trial_duration - goal),
                )
                if best is None or key < best[0]:
                    best = (key, trial_stops, trial_routed, trial_duration)
                if in_window and reuse_count == 0:
                    break
            if best is None or best[3] <= duration:
                break
            _, stops, (route, legs), duration = best

        if not (minimum <= duration <= budget) or not route:
            return None
        result = self._build_fill_result(
            graph,
            route,
            start,
            end,
            candidates,
            budget,
        )
        result.skipped_pois.extend(omitted_pois)
        return result

    def _build_fill_result(
        self,
        graph: nx.Graph,
        route: list[Any],
        start: Hashable,
        end: Hashable,
        pois: Sequence[PointOfInterest],
        budget: float,
    ) -> TourResult:
        nodes = [start, *(road.target for road in route)]
        visited_nodes = set(nodes)
        selected = [poi for poi in pois if poi.node in visited_nodes]
        selected_names = {poi.name for poi in selected}
        driving = sum(road.travel_time for road in route)
        turns = list(zip(route, route[1:]))
        if start == end:
            turns.append((route[-1], route[0]))
        turn_penalty = sum(
            self._turn_penalty(graph, incoming, outgoing) or 0.0
            for incoming, outgoing in turns
        )
        comfort = sum(road.comfort_cost for road in route) + sum(
            self._speed_change_penalty(incoming, outgoing)
            for incoming, outgoing in turns
        )
        safety = sum(road.safety_cost for road in route)
        seen: set[Any] = set()
        reused_count = 0
        reused_time = 0.0
        for road in route:
            if road.physical_id in seen:
                reused_count += 1
                reused_time += road.travel_time
            seen.add(road.physical_id)
        objective_cost = (
            driving
            + turn_penalty
            + safety * self.config.safety_weight
            + comfort * self.config.comfort_weight
            + self.config.reuse_penalty * reused_time
        )
        return TourResult(
            nodes=nodes,
            edge_keys=[road.key for road in route],
            selected_pois=selected,
            distance_m=sum(road.distance for road in route),
            driving_duration_seconds=driving,
            duration_seconds=driving,
            priority_score=sum(poi.priority for poi in selected),
            reused_edge_count=reused_count,
            turn_penalty_seconds=turn_penalty,
            safety_cost_seconds=safety,
            comfort_cost_seconds=comfort,
            feasible=True,
            reached_destination=nodes[-1] == end,
            pattern_score=self.pattern_scorer.score(nodes, graph),
            objective_cost=objective_cost,
            time_budget_seconds=budget,
            skipped_pois=[poi for poi in pois if poi.name not in selected_names],
            explanation=[
                "Route built from POI waypoints plus duration-fitting filler waypoints.",
                f"Driving time is within {self.config.time_tolerance_ratio:.0%} "
                "below the requested duration and never above it.",
            ],
        )
