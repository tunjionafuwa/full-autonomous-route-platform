import networkx as nx
import pytest
from shapely.geometry import Polygon

from app import resolve_graph_node
from city_route.graph import loader as graph_loader
from city_route.graph.loader import (
    GraphDownloadError,
    build_recovery_graph,
    load_city_graph,
    load_route_corridor_graph,
)


def build_graph(edges):
    graph = nx.MultiDiGraph()
    graph.graph["crs"] = "EPSG:4326"
    nodes = {node for start, end, _, _ in edges for node in (start, end)}
    for node in nodes:
        graph.add_node(node, x=float(node), y=0.0)
    for start, end, key, highway in edges:
        graph.add_edge(
            start,
            end,
            key=key,
            highway=highway,
            length=100.0,
            maxspeed="30 km/h",
        )
    return graph


def install_fake_osm(monkeypatch, graph, observed):
    class FakeOSM:
        def __init__(self, filepath, *, bounding_box):
            observed["filepath"] = filepath
            observed["area"] = bounding_box

        def get_graph(self, **kwargs):
            observed["options"] = kwargs
            return graph

    monkeypatch.setattr(graph_loader, "OSM", FakeOSM)


@pytest.mark.parametrize(
    ("mode", "selected_highway", "connector_highway"),
    [
        ("City", "residential", "trunk"),
        ("Rural", "primary", "service"),
        ("Highway", "motorway", "primary"),
    ],
)
def test_recovery_graph_never_adds_roads_outside_the_selected_mode(
    mode, selected_highway, connector_highway
):
    base_graph = build_graph([(0, 1, "base", selected_highway)])
    patch_graph = build_graph([
        (1, 2, "connector", connector_highway),
        (2, 3, "patch-selected", selected_highway),
    ])

    recovery_graph = build_recovery_graph(base_graph, patch_graph, mode, 0, 3)

    assert not nx.has_path(recovery_graph, 0, 3)
    assert all(
        data["highway"] == selected_highway
        for _, _, data in recovery_graph.edges(data=True)
    )
    assert base_graph.number_of_edges() == 1
    assert patch_graph.number_of_edges() == 2


def test_recovery_graph_prefers_connected_selected_mode_path():
    base_graph = build_graph([
        (0, 1, "selected-a", "residential"),
        (1, 2, "selected-b", "tertiary"),
    ])
    patch_graph = build_graph([(0, 2, "off-mode-shortcut", "motorway")])

    recovery_graph = build_recovery_graph(base_graph, patch_graph, "City", 0, 2)

    assert {data["highway"] for _, _, data in recovery_graph.edges(data=True)} == {
        "residential",
        "tertiary",
    }
    assert patch_graph.number_of_edges() == 1


def test_recovery_graph_prunes_roads_outside_endpoint_routes():
    base_graph = build_graph([
        (0, 1, "start", "residential"),
        (1, 2, "finish", "tertiary"),
        (1, 3, "dead-end-a", "residential"),
        (3, 4, "dead-end-b", "residential"),
    ])

    recovery_graph = build_recovery_graph(
        base_graph, nx.MultiDiGraph(), "City", 0, 2
    )

    assert set(recovery_graph.edges(keys=True)) == {
        (0, 1, "start"),
        (1, 2, "finish"),
    }


def test_route_corridor_downloads_pbf_and_parses_bounded_polygon(tmp_path, monkeypatch):
    patch_graph = build_graph([(0, 1, "road", "residential")])
    pbf_path = tmp_path / "region.osm.pbf"
    pbf_path.touch()
    observed = {}
    install_fake_osm(monkeypatch, patch_graph, observed)

    def fake_get_data_by_bbox(area, **kwargs):
        observed["download_area"] = area
        observed["download_options"] = kwargs
        return pbf_path

    monkeypatch.setattr(graph_loader, "get_data_by_bbox", fake_get_data_by_bbox)

    result = load_route_corridor_graph((40.70, -74.02), (40.72, -73.98))

    corridor = observed["area"]
    assert corridor.is_valid
    assert isinstance(corridor, Polygon)
    assert corridor.contains(corridor.representative_point())
    assert observed["download_area"].equals(corridor)
    assert observed["download_options"]["progress"] is False
    assert observed["filepath"] == str(pbf_path)
    assert observed["options"]["network_type"] == "driving"
    assert observed["options"]["retain_all"] is True
    assert observed["options"]["direction"] == "oneway"
    assert result[0][1]["road"]["travel_time"] > 0


def test_route_corridor_rejects_long_distance_before_parsing(monkeypatch):
    monkeypatch.setattr(
        graph_loader,
        "_read_graph",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("The over-limit corridor must not be parsed")
        ),
    )

    with pytest.raises(ValueError, match="limited to routes within 75 km"):
        load_route_corridor_graph((0.0, 0.0), (0.0, 1.0))


def test_resolve_graph_node_rejects_remote_mode_only_snap():
    graph = build_graph([(1, 2, "road", "residential")])
    graph.nodes[1].update(x=-74.0, y=40.0)
    graph.nodes[2].update(x=-73.999, y=40.0)

    assert resolve_graph_node(graph, "nearby", (40.0, -74.0)) == 1
    with pytest.raises(ValueError, match="more than 2 km"):
        resolve_graph_node(graph, "remote", (40.03, -74.0))


def test_city_graph_downloads_extract_and_parses_it(tmp_path, monkeypatch):
    graph = build_graph([(1, 2, "road", "residential")])
    pbf_path = tmp_path / "city.osm.pbf"
    pbf_path.touch()
    observed = {}
    install_fake_osm(monkeypatch, graph, observed)

    def fake_get_data_by_geocoding(place, **kwargs):
        observed["place"] = place
        observed["download_options"] = kwargs
        return pbf_path

    monkeypatch.setattr(graph_loader, "get_data_by_geocoding", fake_get_data_by_geocoding)

    result = load_city_graph("Test City")

    assert result is graph
    assert observed["place"] == "Test City"
    assert observed["download_options"]["user_agent"] == graph_loader.GEOCODER_USER_AGENT
    assert observed["download_options"]["progress"] is False
    assert observed["filepath"] == str(pbf_path)
    assert observed["area"] is None
    assert observed["options"]["network_type"] == "driving"
    assert observed["options"]["osmnx_compatible"] is True


def test_city_graph_surfaces_pyrosm_download_failure(monkeypatch):
    monkeypatch.setattr(
        graph_loader,
        "get_data_by_geocoding",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("extract unavailable")),
    )
    with pytest.raises(GraphDownloadError, match="Pyrosm could not download OSM data"):
        load_city_graph("Test City")
