import geopandas as gpd
import networkx as nx
import pytest
from shapely.geometry import LineString, Point

from city_route.graph import loader
from city_route.models.tour import PointOfInterest
from city_route.routing.tour_optimizer import TourOptimizer
from city_route.config import RoutingConfig


class FakeOSM:
    def __init__(self, _path):
        self.poi_filter = None
        self.cycleway_filter = None

    def get_pois(self, *, custom_filter):
        self.poi_filter = custom_filter
        return gpd.GeoDataFrame(
            [
                {"amenity": "school", "name": "North School", "geometry": Point(-73.0, 40.0)},
                {"amenity": "library", "name": "Town Library", "geometry": Point(-73.01, 40.0)},
                {"leisure": "park", "name": "Green Park", "geometry": Point(-73.02, 40.0)},
            ],
            geometry="geometry",
            crs="EPSG:4326",
        )

    def get_data_by_custom_criteria(self, **kwargs):
        self.cycleway_filter = kwargs
        return gpd.GeoDataFrame(
            [
                {
                    "name": "River Path",
                    "geometry": LineString([(-73.1, 40.0), (-73.0, 40.0)]),
                }
            ],
            geometry="geometry",
            crs="EPSG:4326",
        )


def test_load_city_pois_returns_only_selected_osm_categories(monkeypatch):
    osm = FakeOSM("fake.pbf")
    monkeypatch.setattr(loader, "get_data_by_geocoding", lambda *_args, **_kwargs: "fake.pbf")
    monkeypatch.setattr(loader, "_validate_pbf_path", lambda _path: _path)
    monkeypatch.setattr(loader, "OSM", lambda path: osm)

    pois = loader.load_city_pois("Example City", ["Schools", "Cycleways"])

    assert osm.poi_filter == {"amenity": ["school"]}
    assert osm.cycleway_filter["custom_filter"] == {"highway": ["cycleway"]}
    assert {poi.category for poi in pois} == {"Schools", "Cycleways"}
    school = next(poi for poi in pois if poi.category == "Schools")
    cycleway = next(poi for poi in pois if poi.category == "Cycleways")
    assert school.name == "Schools: North School"
    assert school.coordinates == (40.0, -73.0)
    assert cycleway.name == "Cycleways: River Path"
    assert cycleway.coordinates == (40.0, -73.05)
    assert all(poi.coordinates is not None for poi in pois)


def test_load_city_pois_skips_network_for_empty_category_selection(monkeypatch):
    def fail(*_args, **_kwargs):
        raise AssertionError("No POI categories selected should not load OSM.")

    monkeypatch.setattr(loader, "get_data_by_geocoding", fail)

    assert loader.load_city_pois("Example City", []) == []


def test_load_city_pois_rejects_unknown_category():
    with pytest.raises(ValueError, match="Unknown POI categories"):
        loader.load_city_pois("Example City", ["Airports"])


def test_optimizer_shortlists_nearby_pois_across_selected_categories():
    graph = nx.MultiDiGraph()
    graph.add_edge("S", "A", travel_time=5)
    graph.add_edge("A", "T", travel_time=5)
    pois = [
        PointOfInterest(f"School {index}", "A", category="Schools")
        for index in range(3)
    ]
    pois.extend(
        PointOfInterest(f"Park {index}", "A", category="Parks & gardens")
        for index in range(3)
    )
    optimizer = TourOptimizer(RoutingConfig(max_poi_candidates=2))

    result = optimizer.plan(graph, "S", "T", pois, time_budget_seconds=10)

    assert len(result.selected_pois) == 2
    assert {poi.category for poi in result.selected_pois} == {
        "Schools",
        "Parks & gardens",
    }
    assert len(result.skipped_pois) == 4


def test_optimizer_considers_all_feasible_pois_by_default():
    graph = nx.DiGraph()
    graph.add_edge("S", "A", weight=5)
    graph.add_edge("A", "T", weight=5)
    pois = [
        PointOfInterest(f"Stop {index}", "A")
        for index in range(250)
    ]

    candidates, omitted = TourOptimizer()._shortlist_pois(
        graph, "S", "T", pois, time_budget_seconds=20
    )

    assert {poi.name for poi in candidates} == {poi.name for poi in pois}
    assert len(candidates) == len(pois)
    assert omitted == []


def test_optimizer_maximizes_stop_count_before_priority():
    graph = nx.MultiDiGraph()
    graph.add_edge("S", "H", travel_time=5)
    graph.add_edge("H", "T", travel_time=5)
    graph.add_edge("S", "B", travel_time=3)
    graph.add_edge("B", "T", travel_time=3)
    graph.add_edge("B", "C", travel_time=6)
    graph.add_edge("C", "T", travel_time=6)
    pois = [
        PointOfInterest("High priority", "H", priority=100),
        PointOfInterest("Stop B", "B", priority=1),
        PointOfInterest("Stop C", "C", priority=1),
    ]

    result = TourOptimizer(RoutingConfig(random_seed=0)).plan(
        graph, "S", "T", pois, time_budget_seconds=15
    )

    assert {poi.name for poi in result.selected_pois} == {"Stop B", "Stop C"}
    assert result.duration_seconds <= 15


def test_optimizer_uses_longer_feasible_route_for_200_minute_target():
    graph = nx.MultiDiGraph()
    graph.add_edge("S", "A", travel_time=38.5 * 60)
    graph.add_edge("A", "T", travel_time=38.5 * 60)
    graph.add_edge("S", "B", travel_time=50 * 60)
    graph.add_edge("B", "C", travel_time=100 * 60)
    graph.add_edge("C", "T", travel_time=50 * 60)

    result = TourOptimizer().plan(graph, "S", "T", [], time_budget_seconds=200 * 60)

    assert result.feasible and result.reached_destination
    assert result.nodes == ["S", "B", "C", "T"]
    assert result.duration_seconds == pytest.approx(200 * 60)
    assert result.duration_seconds <= 200 * 60


def test_optimizer_finds_time_filling_loop_when_start_equals_finish(monkeypatch):
    graph = nx.MultiDiGraph()
    graph.add_edge("S", "A", travel_time=100 * 60)
    graph.add_edge("A", "B", travel_time=50 * 60)
    graph.add_edge("B", "S", travel_time=50 * 60)

    optimizer = TourOptimizer()
    monkeypatch.setattr(
        optimizer,
        "_plan_with_heuristic",
        lambda *_args: pytest.fail("The CP-SAT solver should find this loop."),
    )
    result = optimizer.plan(graph, "S", "S", [], time_budget_seconds=200 * 60)

    assert result.feasible and result.reached_destination
    assert result.nodes[0] == result.nodes[-1] == "S"
    assert result.duration_seconds == pytest.approx(200 * 60)
    assert result.duration_seconds <= 200 * 60
