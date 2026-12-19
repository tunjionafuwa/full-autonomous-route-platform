from __future__ import annotations

from xml.etree import ElementTree

import networkx as nx
from shapely.geometry import LineString, MultiLineString

from app import (
    _geometry_to_folium_coords,
    build_route_geometry,
    build_route_gpx,
    calculate_route_edge_metrics,
    render_route_map,
)
from city_route.models.tour import PointOfInterest


def test_route_geometry_uses_osm_street_geometry_for_multidigraph_edges():
    graph = nx.MultiDiGraph()
    graph.graph["crs"] = "EPSG:4326"
    graph.add_node("A", x=-73.99, y=40.70)
    graph.add_node("B", x=-73.98, y=40.71)
    graph.add_node("C", x=-73.97, y=40.72)

    graph.add_edge(
        "A",
        "B",
        key="short",
        length=120.0,
        geometry=LineString([(-73.99, 40.70), (-73.985, 40.705), (-73.98, 40.71)]),
    )
    graph.add_edge(
        "A",
        "B",
        key="long",
        length=300.0,
        geometry=LineString([(-73.99, 40.70), (-73.97, 40.72)]),
    )
    graph.add_edge(
        "B",
        "C",
        key="curve",
        length=90.0,
        geometry=LineString([(-73.98, 40.71), (-73.975, 40.715), (-73.97, 40.72)]),
    )

    line = build_route_geometry(graph, ["A", "B", "C"])

    assert line.geom_type == "LineString"
    assert line.coords[0] == (-73.99, 40.70)
    assert list(line.coords)[-1] == (-73.97, 40.72)
    assert len(line.coords) == 5
    assert line.length > 0


def test_route_geometry_uses_the_selected_parallel_edge_key():
    graph = nx.MultiDiGraph()
    graph.graph["crs"] = "EPSG:4326"
    graph.add_node("A", x=-73.99, y=40.70)
    graph.add_node("B", x=-73.98, y=40.71)
    graph.add_edge(
        "A",
        "B",
        key="selected",
        geometry=LineString([(-73.99, 40.70), (-73.98, 40.71)]),
    )
    graph.add_edge(
        "A",
        "B",
        key="otherwise-fastest",
        travel_time=1,
        geometry=LineString([
            (-73.99, 40.70),
            (-73.985, 40.72),
            (-73.98, 40.71),
        ]),
    )

    line = build_route_geometry(graph, ["A", "B"], ["selected"])

    assert len(line.coords) == 2


def test_route_map_fits_view_to_entire_selected_route():
    graph = nx.MultiDiGraph()
    graph.graph["crs"] = "EPSG:4326"
    graph.add_node("A", x=-74.0, y=40.0)
    graph.add_node("B", x=-72.0, y=41.0)
    graph.add_edge(
        "A",
        "B",
        key="long-road",
        geometry=LineString([(-74.0, 40.0), (-73.0, 40.5), (-72.0, 41.0)]),
    )
    route = type(
        "Route",
        (),
        {"nodes": ["A", "B"], "edge_keys": ["long-road"], "selected_pois": []},
    )()

    rendered_map = render_route_map(graph, route).get_root().render()

    assert "fitBounds" in rendered_map
    assert "40.0" in rendered_map
    assert "41.0" in rendered_map
    assert "-74.0" in rendered_map
    assert "-72.0" in rendered_map


def test_route_map_shows_and_fits_visited_and_unvisited_pois():
    graph = nx.MultiDiGraph()
    graph.graph["crs"] = "EPSG:4326"
    graph.add_node("A", x=-74.0, y=40.0)
    graph.add_node("B", x=-73.9, y=40.1)
    graph.add_edge("A", "B", key="street")
    route = type(
        "Route",
        (),
        {
            "nodes": ["A", "B"],
            "edge_keys": ["street"],
            "selected_pois": [
                PointOfInterest(
                    "Visited Library", "B", coordinates=(40.2, -73.8)
                )
            ],
            "skipped_pois": [
                PointOfInterest(
                    "Unvisited Park", None, coordinates=(40.3, -73.7)
                )
            ],
        },
    )()

    rendered_map = render_route_map(graph, route).get_root().render()

    assert "Visited: Visited Library" in rendered_map
    assert "Not visited: Unvisited Park" in rendered_map
    assert "40.3" in rendered_map
    assert "-73.7" in rendered_map


def test_route_geometry_orients_selected_edge_and_totals_its_duration():
    graph = nx.MultiDiGraph()
    graph.graph["crs"] = "EPSG:4326"
    graph.add_node("A", x=-73.99, y=40.70)
    graph.add_node("B", x=-73.98, y=40.71)
    graph.add_edge(
        "B",
        "A",
        key="selected-return",
        travel_time=125.0,
        geometry=LineString([(-73.99, 40.70), (-73.985, 40.705), (-73.98, 40.71)]),
    )

    line, distance_m, duration_seconds = calculate_route_edge_metrics(
        graph, ["B", "A"], ["selected-return"]
    )

    assert line.coords[0] == (-73.98, 40.71)
    assert line.coords[-1] == (-73.99, 40.70)
    assert len(line.coords) == 3
    assert distance_m > 1000
    assert duration_seconds == 125.0


def test_map_geometry_keeps_multiline_components_disconnected():
    graph = nx.MultiDiGraph()
    graph.graph["crs"] = "EPSG:4326"
    geometry = MultiLineString(
        [
            [(-73.99, 40.70), (-73.98, 40.71)],
            [(-73.97, 40.72), (-73.96, 40.73)],
        ]
    )

    coordinates = _geometry_to_folium_coords(graph, geometry)

    assert coordinates == [
        [(40.70, -73.99), (40.71, -73.98)],
        [(40.72, -73.97), (40.73, -73.96)],
    ]


def test_gpx_export_includes_matching_route_and_track_points():
    graph = nx.MultiDiGraph()
    graph.graph["crs"] = "EPSG:4326"
    graph.add_node("A", x=-73.99, y=40.70)
    graph.add_node("B", x=-73.98, y=40.71)
    graph.add_edge(
        "A",
        "B",
        key="street",
        travel_time=125,
        geometry=LineString([
            (-73.99, 40.70),
            (-73.985, 40.705),
            (-73.98, 40.71),
        ]),
    )
    route = type("Route", (), {"nodes": ["A", "B"], "edge_keys": ["street"]})()

    gpx = ElementTree.fromstring(build_route_gpx(graph, route, "Test route"))
    namespace = {"gpx": "http://www.topografix.com/GPX/1/1"}
    route_points = gpx.findall("./gpx:rte/gpx:rtept", namespace)
    track_points = gpx.findall("./gpx:trk/gpx:trkseg/gpx:trkpt", namespace)

    assert gpx.attrib["version"] == "1.1"
    assert gpx.findtext("./gpx:rte/gpx:name", namespaces=namespace) == "Test route"
    assert [(point.attrib["lon"], point.attrib["lat"]) for point in route_points] == [
        (point.attrib["lon"], point.attrib["lat"]) for point in track_points
    ]
    assert len(route_points) == 3


def test_gpx_export_allows_single_node_route_without_crashing():
    graph = nx.MultiDiGraph()
    graph.graph["crs"] = "EPSG:4326"
    graph.add_node("A", x=-73.99, y=40.70)
    route = type("Route", (), {"nodes": ["A"], "edge_keys": []})()

    gpx = ElementTree.fromstring(build_route_gpx(graph, route, "Point route"))
    namespace = {"gpx": "http://www.topografix.com/GPX/1/1"}
    route_points = gpx.findall("./gpx:rte/gpx:rtept", namespace)
    track_points = gpx.findall("./gpx:trk/gpx:trkseg/gpx:trkpt", namespace)

    assert len(route_points) == len(track_points) == 1
    assert route_points[0].attrib == track_points[0].attrib
    assert route_points[0].attrib["lat"] == "40.70000000"
    assert route_points[0].attrib["lon"] == "-73.99000000"
