import networkx as nx
import pytest

from city_route.graph.loader import (
    CITY_PREFERRED_HIGHWAY_VALUES,
    ROAD_MODE_HIGHWAY_VALUES,
    add_travel_attributes,
    filter_graph_by_road_mode,
)
from city_route.graph.preprocessing import prepare_graph


def build_graph():
    graph = nx.MultiDiGraph()
    graph.graph["crs"] = "EPSG:4326"
    for node in range(10):
        graph.add_node(node, x=float(node), y=0.0)

    graph.add_edge(0, 1, key="city", highway="residential")
    graph.add_edge(0, 1, key="highway", highway="motorway")
    graph.add_edge(1, 2, key="rural", highway="unclassified")
    graph.add_edge(2, 3, key="rural-link", highway="primary_link")
    graph.add_edge(3, 4, key="highway-link", highway="trunk_link")
    graph.add_edge(4, 5, key="multi-value", highway=["service", "tertiary"])
    graph.add_edge(5, 6, key="secondary-link", highway="secondary_link")
    graph.add_edge(6, 7, key="city-link", highway="living_street")
    graph.add_edge(7, 8, key="unclassified-road", highway="unclassified")
    graph.add_edge(8, 9, key="city-arterial", highway="primary")
    graph.add_edge(9, 10, key="city-arterial-link", highway="secondary_link")
    return graph


@pytest.mark.parametrize(
    ("mode", "expected_keys"),
    [
        (
            "City",
            {
                "city",
                "multi-value",
                "city-link",
                "rural",
                "rural-link",
                "unclassified-road",
                "city-arterial",
                "city-arterial-link",
                "secondary-link",
            },
        ),
        (
            "Rural",
            {
                "rural",
                "rural-link",
                "multi-value",
                "secondary-link",
                "unclassified-road",
                "city-arterial",
                "city-arterial-link",
            },
        ),
        ("Highway", {"highway", "highway-link"}),
    ],
)
def test_filter_graph_by_road_mode_includes_only_matching_classes(mode, expected_keys):
    filtered = filter_graph_by_road_mode(build_graph(), mode)

    assert {key for _, _, key in filtered.edges(keys=True)} == expected_keys
    assert all(
        any(highway in ROAD_MODE_HIGHWAY_VALUES[mode] for highway in highway_values)
        for _, _, data in filtered.edges(data=True)
        for highway_values in (
            data["highway"] if isinstance(data["highway"], list) else [data["highway"]],
        )
    )
    assert 11 not in filtered


def test_filter_preserves_multigraph_metadata_and_does_not_mutate_source():
    graph = build_graph()
    filtered = filter_graph_by_road_mode(graph, "City")

    assert filtered.graph["crs"] == graph.graph["crs"]
    assert filtered.nodes[0] == graph.nodes[0]
    assert filtered[0][1]["city"]["highway"] == "residential"
    assert "highway" not in filtered[0][1]
    assert set(graph[0][1]) == {"city", "highway"}
    assert 9 in graph and 9 in filtered


def test_city_preferred_filter_keeps_white_minor_road_classes_and_excludes_arterials():
    filtered = filter_graph_by_road_mode(
        build_graph(),
        "City",
        preferred_city_roads_only=True,
    )

    assert {key for _, _, key in filtered.edges(keys=True)} == {
        "city",
        "multi-value",
        "city-link",
        "rural",
        "unclassified-road",
    }
    assert all(
        any(
            highway in CITY_PREFERRED_HIGHWAY_VALUES
            for highway in (
                data["highway"]
                if isinstance(data["highway"], list)
                else [data["highway"]]
            )
        )
        for _, _, data in filtered.edges(data=True)
    )


def test_preferred_city_roads_filter_rejects_non_city_modes():
    with pytest.raises(ValueError, match="available only in City mode"):
        filter_graph_by_road_mode(
            build_graph(),
            "Rural",
            preferred_city_roads_only=True,
        )


def test_filter_rejects_unknown_mode():
    with pytest.raises(ValueError, match="Choose City, Rural, or Highway"):
        filter_graph_by_road_mode(build_graph(), "Suburban")


def test_travel_attributes_include_relative_surface_and_smoothness_costs():
    graph = nx.MultiDiGraph()
    graph.add_edge(
        "A",
        "B",
        length=1000,
        maxspeed="30 km/h",
        surface="gravel",
        smoothness="bad",
    )
    graph.add_edge(
        "B",
        "C",
        length=1000,
        maxspeed="30 km/h",
        surface="asphalt",
        comfort_cost_seconds=7,
    )

    add_travel_attributes(graph)

    assert graph["A"]["B"][0]["comfort_cost_seconds"] == pytest.approx(12)
    assert graph["B"]["C"][0]["comfort_cost_seconds"] == 7
    assert graph["A"]["B"][0]["speed_is_estimated"] is False


def test_default_speed_stays_marked_estimated_when_attributes_are_reapplied():
    graph = nx.MultiDiGraph()
    graph.add_edge("A", "B", length=1000)

    add_travel_attributes(graph)
    add_travel_attributes(graph)

    assert graph["A"]["B"][0]["speed_is_estimated"] is True


@pytest.mark.parametrize("maxspeed", ["signals", "0 km/h", ""])
def test_invalid_maxspeed_uses_estimated_default(maxspeed):
    graph = nx.MultiDiGraph()
    graph.add_edge("A", "B", length=1000, maxspeed=maxspeed)

    add_travel_attributes(graph)

    edge = graph["A"]["B"][0]
    assert edge["speed_kph"] == 30.0
    assert edge["speed_is_estimated"] is True


def test_prepare_graph_preserves_one_way_edges_and_graph_metadata():
    graph = nx.DiGraph()
    graph.graph["crs"] = "EPSG:4326"
    graph.add_node("A", x=1.0, y=2.0)
    graph.add_node("B", x=3.0, y=4.0)
    graph.add_edge("A", "B", highway="residential")

    prepared = prepare_graph(graph)

    assert prepared.graph["crs"] == "EPSG:4326"
    assert prepared.nodes["A"] == {"x": 1.0, "y": 2.0}
    assert prepared.has_edge("A", "B")
    assert not prepared.has_edge("B", "A")


def test_prepare_graph_preserves_undirected_parallel_edge_keys():
    graph = nx.MultiGraph()
    graph.graph["name"] = "test"
    graph.add_node("A", x=1.0)
    graph.add_node("B", x=2.0)
    graph.add_edge("A", "B", key="main", length=10.0)
    graph.add_edge("A", "B", key="alternate", length=5.0)

    prepared = prepare_graph(graph)

    assert prepared.graph["name"] == "test"
    assert prepared.nodes["A"]["x"] == 1.0
    assert set(prepared["A"]["B"]) == {"main", "alternate"}
    assert set(prepared["B"]["A"]) == {"main", "alternate"}
    assert prepared["B"]["A"]["alternate"]["length"] == 5.0