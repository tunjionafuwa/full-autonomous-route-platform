from __future__ import annotations

import html
import math
from dataclasses import replace
from xml.etree import ElementTree

import networkx as nx
import folium
from folium.plugins import MarkerCluster
import streamlit as st
from pyproj import Geod, Transformer
from pyrosm import geocode
from pathlib import Path
from shapely.geometry import LineString
from shapely.ops import linemerge, transform
from streamlit_folium import st_folium

from city_route.config import RoutingConfig
from city_route.graph.edge_identity import PhysicalEdgeId, edge_usage_key
from city_route.graph.loader import (
    GEOCODER_USER_AGENT,
    POI_CATEGORY_FILTERS,
    POI_SNAP_TOLERANCE_M,
    ROAD_MODE_HIGHWAY_VALUES,
    ROUTE_CORRIDOR_BUFFER_M,
    add_travel_attributes,
    build_recovery_graph,
    filter_graph_by_road_mode,
    load_city_graph,
    load_city_pois,
    load_route_corridor_graph,
    nearest_graph_node,
    nearest_graph_nodes,
)
from city_route.graph.preprocessing import prepare_graph
from city_route.models.tour import PointOfInterest
from city_route.routing.tour_optimizer import TourOptimizer


DEFAULT_MAP_CENTER = (40.7580, -73.9855)
GPX_NAMESPACE = "http://www.topografix.com/GPX/1/1"
RECENT_ROUTE_HISTORY_LIMIT = 3
ElementTree.register_namespace("", GPX_NAMESPACE)
_endpoint_focus = st.components.v1.declare_component(
    "endpoint_focus",
    path=str(Path(__file__).parent / "components" / "endpoint_focus"),
)


def resolve_place_map_location(
    query: str,
) -> tuple[
    tuple[float, float],
    tuple[float, float, float, float] | None,
    dict[str, object] | None,
]:
    query = query.strip()
    if not query:
        raise ValueError("Enter a place to search.")

    try:
        geometry = geocode(query, polygon=True, user_agent=GEOCODER_USER_AGENT)
        if geometry is None or geometry.is_empty:
            raise ValueError("The place result has no geometry.")

        center = geometry.representative_point()
        center_coordinates = (float(center.y), float(center.x))
        west, south, east, north = (float(value) for value in geometry.bounds)
        boundary = (
            geometry.__geo_interface__
            if geometry.geom_type in {"Polygon", "MultiPolygon"}
            else None
        )
        return center_coordinates, (west, south, east, north), boundary
    except Exception as exc:  # pragma: no cover - network/provider errors
        raise ValueError(f"Could not find '{query}'. Check the place name and try again.") from exc


def update_city_map_state(session_state, query: str) -> None:
    session_state["map_search_error"] = None
    if not query.strip():
        return

    try:
        map_center, map_bounds, map_boundary = resolve_place_map_location(query)
    except ValueError as exc:
        session_state["map_search_error"] = str(exc)
        return

    session_state["map_center"] = map_center
    session_state["map_bounds"] = map_bounds
    session_state["map_boundary"] = map_boundary
    session_state["map_view"] = "city"
    session_state["map_fit_pending"] = True
    session_state["map_revision"] = int(session_state.get("map_revision", 0)) + 1


def _on_city_input_change() -> None:
    update_city_map_state(st.session_state, st.session_state.get("city-input", ""))


def _on_start_input_change() -> None:
    st.session_state["start-input"] = st.session_state["start-input-widget"]


def _on_end_input_change() -> None:
    st.session_state["end-input"] = st.session_state["end-input-widget"]


def update_map_point_target(session_state, focused_endpoint: str | None) -> None:
    if focused_endpoint in {"Start", "Finish"}:
        session_state["map-point-target"] = focused_endpoint
    else:
        session_state.pop("map-point-target", None)


def apply_pending_map_point_selection(session_state) -> bool:
    pending = session_state.pop("pending-map-point-selection", None)
    if not isinstance(pending, dict):
        return False

    endpoint_key = pending.get("endpoint_key")
    value = pending.get("value")
    if endpoint_key not in {"start-input", "end-input"} or not isinstance(value, str):
        return False

    session_state[endpoint_key] = value
    return True


def apply_map_point_selection(session_state, clicked, map_key: str) -> bool:
    if not isinstance(clicked, dict):
        return False

    try:
        latitude = float(clicked["lat"])
        longitude = float(clicked["lng"])
    except (KeyError, TypeError, ValueError):
        return False

    click_identity = (map_key, latitude, longitude)
    if session_state.get("last-map-click") == click_identity:
        return False

    session_state["last-map-click"] = click_identity
    endpoint_key = {"Start": "start-input", "Finish": "end-input"}.get(
        session_state.get("map-point-target")
    )
    if endpoint_key is None:
        return False

    value = f"{latitude:.7f},{longitude:.7f}"
    session_state["pending-map-point-selection"] = {
        "endpoint_key": endpoint_key,
        "value": value,
    }
    endpoint = "start" if endpoint_key == "start-input" else "finish"
    session_state[f"{endpoint}-point"] = (latitude, longitude)
    session_state["focus-endpoint-after-map-click"] = "Start" if endpoint == "start" else "Finish"
    session_state["focus-value-after-map-click"] = value
    return True


def add_endpoint_markers(map_object: folium.Map, session_state) -> None:
    for endpoint, color in (("start", "#16845b"), ("finish", "#d64045")):
        coordinates = session_state.get(f"{endpoint}-point")
        if not coordinates:
            continue
        folium.CircleMarker(
            location=coordinates,
            radius=6,
            color=color,
            weight=2,
            fill=True,
            fill_color=color,
            fill_opacity=1,
            tooltip="Start" if endpoint == "start" else "Finish",
        ).add_to(map_object)


def add_city_boundary(map_object: folium.Map, session_state) -> bool:
    boundary = session_state.get("map_boundary")
    if not isinstance(boundary, dict):
        return False

    folium.GeoJson(
        boundary,
        name="City boundary",
        style_function=lambda _feature: {
            "color": "#16845b",
            "weight": 2,
            "fill": False,
            "fillOpacity": 0,
        },
    ).add_to(map_object)
    return True


def resolve_location_coordinates(graph: nx.MultiDiGraph, query: str) -> tuple[float, float]:
    query = query.strip()
    if not query:
        raise ValueError("Location query cannot be empty.")

    if query in graph.nodes:
        return float(graph.nodes[query]["y"]), float(graph.nodes[query]["x"])

    try:
        if "," in query:
            parts = [part.strip() for part in query.split(",")]
            if len(parts) >= 2:
                return float(parts[0]), float(parts[1])
    except ValueError:
        pass

    try:
        geometry = geocode(query, polygon=False, user_agent=GEOCODER_USER_AGENT)
        point = geometry.representative_point()
        return float(point.y), float(point.x)
    except Exception as exc:  # pragma: no cover - user input validation
        raise ValueError(f"Could not resolve '{query}' to a graph node. Use a place name or coordinates like '40.7128,-74.0060'.") from exc


def resolve_graph_node(
    graph: nx.MultiDiGraph,
    query: str,
    coordinates: tuple[float, float] | None = None,
):
    query = query.strip()
    if query in graph.nodes:
        return query
    latitude, longitude = coordinates or resolve_location_coordinates(graph, query)
    node, distance_m = nearest_graph_node(graph, latitude, longitude)
    if float(distance_m) > ROUTE_CORRIDOR_BUFFER_M:
        raise ValueError(
            f"The nearest road is more than {ROUTE_CORRIDOR_BUFFER_M / 1000:g} km from '{query}'."
        )
    return node


def _graph_crs(graph) -> str:
    crs = graph.graph.get("crs", "EPSG:4326")
    return str(crs).upper() if crs else "EPSG:4326"


def _transform_node_to_folium(graph, node: str) -> tuple[float, float]:
    if node not in graph.nodes:
        raise KeyError(node)
    x = float(graph.nodes[node]["x"])
    y = float(graph.nodes[node]["y"])
    crs = _graph_crs(graph)
    if crs not in {"EPSG:4326", "4326"}:
        transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        x, y = transformer.transform(x, y)
    return (y, x)


def _geometry_to_folium_coords(
    graph, geometry
) -> list[list[tuple[float, float]]]:
    if geometry is None or geometry.is_empty:
        return []
    if geometry.geom_type == "LineString":
        geometries = [geometry]
    elif geometry.geom_type == "MultiLineString":
        geometries = list(geometry.geoms)
    else:
        return []

    crs = _graph_crs(graph)
    if crs not in {"EPSG:4326", "4326"}:
        transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        geometries = [
            transform(transformer.transform, line) for line in geometries
        ]
    return [
        [(float(lat), float(lon)) for lon, lat in line.coords]
        for line in geometries
        if not line.is_empty and len(line.coords) >= 2
    ]


def _select_edge_data(graph, u: str, v: str, edge_key=None):
    if u not in graph.nodes or v not in graph.nodes:
        return None
    edge_data = graph.get_edge_data(u, v, default={})
    if not edge_data:
        return None

    if graph.is_multigraph():
        if edge_key in edge_data:
            return edge_data[edge_key]
        if edge_key is not None:
            raise ValueError(f"Selected route edge {u!r}->{v!r} ({edge_key!r}) is missing.")
        candidates = []
        for key, attrs in edge_data.items():
            if not isinstance(attrs, dict):
                continue
            weight = float(attrs.get("travel_time", attrs.get("length", float("inf"))))
            candidates.append((weight, key, attrs))
        if not candidates:
            return None
        return min(candidates, key=lambda item: item[0])[2]

    return edge_data


def _route_history_key(
    city: str,
    road_mode: str,
    start: str,
    end: str,
) -> tuple[str, str, str, str]:
    return (
        city.strip().casefold(),
        road_mode.strip().casefold(),
        start.strip().casefold(),
        end.strip().casefold(),
    )


def _edge_usage_identity(u, v, edge_key, attrs) -> PhysicalEdgeId:
    return edge_usage_key(
        str(u),
        str(v),
        str(edge_key) if edge_key is not None else "None",
        attrs.get("osmid") or None,
    )


def _route_edge_usage_keys(graph, route) -> set[PhysicalEdgeId]:
    if len(route.edge_keys) != len(route.nodes) - 1:
        raise ValueError("The route edge keys do not match the route node sequence.")

    identities = set()
    for (source, target), edge_key in zip(
        zip(route.nodes, route.nodes[1:]),
        route.edge_keys,
    ):
        attrs = _select_edge_data(graph, source, target, edge_key)
        if attrs is None:
            raise ValueError(f"The route references missing road edge {source!r}->{target!r}.")
        identities.add(_edge_usage_identity(source, target, edge_key, attrs))
    return identities


def _without_recent_route_edges(graph, recent_edges: set[PhysicalEdgeId]):
    if not recent_edges:
        return graph

    alternative_graph = graph.copy()
    if alternative_graph.is_multigraph():
        for source, target, edge_key, attrs in list(
            alternative_graph.edges(keys=True, data=True)
        ):
            if _edge_usage_identity(source, target, edge_key, attrs) in recent_edges:
                alternative_graph.remove_edge(source, target, edge_key)
    else:
        for source, target, attrs in list(alternative_graph.edges(data=True)):
            if _edge_usage_identity(source, target, None, attrs) in recent_edges:
                alternative_graph.remove_edge(source, target)
    if alternative_graph.number_of_edges() == graph.number_of_edges():
        return graph
    return alternative_graph


def calculate_route_edge_metrics(graph, route_nodes, edge_keys=None):
    """Build the selected-edge polyline and total its geometric distance and travel time."""
    if not route_nodes:
        return LineString(), 0.0, 0.0
    if any(node not in graph.nodes for node in route_nodes):
        raise ValueError("The route contains nodes missing from its road graph.")
    if edge_keys is not None and len(edge_keys) != len(route_nodes) - 1:
        raise ValueError("The route edge keys do not match the route node sequence.")

    crs = _graph_crs(graph)
    transformer = (
        None
        if crs in {"EPSG:4326", "4326"}
        else Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    )
    geod = Geod(ellps="WGS84")
    coordinates = []
    distance_m = 0.0
    duration_seconds = 0.0
    for index, (u, v) in enumerate(zip(route_nodes, route_nodes[1:])):
        edge_key = edge_keys[index] if edge_keys and index < len(edge_keys) else None
        attrs = _select_edge_data(graph, u, v, edge_key)
        if attrs is None:
            raise ValueError(f"The route references missing road edge {u!r}->{v!r}.")
        geometry = attrs.get("geometry")
        if geometry is None or geometry.is_empty:
            geometry = LineString([
                (float(graph.nodes[u]["x"]), float(graph.nodes[u]["y"])),
                (float(graph.nodes[v]["x"]), float(graph.nodes[v]["y"])),
            ])
        if geometry.geom_type == "MultiLineString":
            geometry = linemerge(geometry)
        if geometry.geom_type != "LineString":
            raise ValueError(f"Route edge {u!r}->{v!r} has unsupported geometry.")

        edge_coordinates = list(geometry.coords)
        source = (float(graph.nodes[u]["x"]), float(graph.nodes[u]["y"]))
        target = (float(graph.nodes[v]["x"]), float(graph.nodes[v]["y"]))
        forward_error = (
            (edge_coordinates[0][0] - source[0]) ** 2
            + (edge_coordinates[0][1] - source[1]) ** 2
            + (edge_coordinates[-1][0] - target[0]) ** 2
            + (edge_coordinates[-1][1] - target[1]) ** 2
        )
        reverse_error = (
            (edge_coordinates[-1][0] - source[0]) ** 2
            + (edge_coordinates[-1][1] - source[1]) ** 2
            + (edge_coordinates[0][0] - target[0]) ** 2
            + (edge_coordinates[0][1] - target[1]) ** 2
        )
        if reverse_error < forward_error:
            edge_coordinates.reverse()
        edge_coordinates[0] = source
        edge_coordinates[-1] = target

        edge_line = LineString(edge_coordinates)
        if transformer is not None:
            edge_line = transform(transformer.transform, edge_line)
        distance_m += geod.geometry_length(edge_line)
        edge_duration = float(attrs.get("travel_time", attrs.get("length", 0.0)))
        if not math.isfinite(edge_duration) or edge_duration < 0:
            raise ValueError(f"Route edge {u!r}->{v!r} has invalid travel time.")
        duration_seconds += edge_duration

        segment = list(edge_line.coords)
        if coordinates:
            coordinates.extend(segment[1:])
        else:
            coordinates.extend(segment)

    return LineString(coordinates), distance_m, duration_seconds


def build_route_geometry(graph, route_nodes, edge_keys=None):
    """Build a continuous polyline from the selected road edges in route order."""
    geometry, _, _ = calculate_route_edge_metrics(graph, route_nodes, edge_keys)
    return geometry


def build_route_gpx(graph, route, route_name="Wayfinder route") -> bytes:
    """Export the route's exact road-edge polyline as GPX route and track points."""
    if not route.nodes:
        raise ValueError("The route does not contain any points to export as GPX.")
    geometry, _, _ = calculate_route_edge_metrics(
        graph,
        route.nodes,
        getattr(route, "edge_keys", None),
    )
    if len(geometry.coords) >= 2:
        coordinates = list(geometry.coords)
    elif len(route.nodes) == 1:
        latitude, longitude = _transform_node_to_folium(graph, route.nodes[0])
        coordinates = [(longitude, latitude)]
    else:
        raise ValueError("The route geometry could not be built for GPX export.")

    def element(parent, name, **attributes):
        return ElementTree.SubElement(
            parent,
            f"{{{GPX_NAMESPACE}}}{name}",
            {key: str(value) for key, value in attributes.items()},
        )

    root = ElementTree.Element(
        f"{{{GPX_NAMESPACE}}}gpx",
        {"version": "1.1", "creator": "Wayfinder City Route Studio"},
    )
    route_element = element(root, "rte")
    element(route_element, "name").text = route_name
    track_element = element(root, "trk")
    element(track_element, "name").text = route_name
    track_segment = element(track_element, "trkseg")

    for longitude, latitude, *_ in coordinates:
        point_attributes = {"lat": f"{latitude:.8f}", "lon": f"{longitude:.8f}"}
        element(route_element, "rtept", **point_attributes)
        element(track_segment, "trkpt", **point_attributes)

    return ElementTree.tostring(root, encoding="utf-8", xml_declaration=True)


def _poi_map_location(
    graph, poi: PointOfInterest
) -> tuple[float, float] | None:
    coordinates = poi.coordinates
    if coordinates is not None:
        latitude, longitude = (float(value) for value in coordinates)
        if (
            math.isfinite(latitude)
            and math.isfinite(longitude)
            and -90 <= latitude <= 90
            and -180 <= longitude <= 180
        ):
            return latitude, longitude
    node = poi.node
    if node in graph.nodes:
        return _transform_node_to_folium(graph, node)
    return None


def render_route_map(graph, route) -> folium.Map:
    if not route.nodes:
        return folium.Map(location=[0.0, 0.0], zoom_start=2)

    all_nodes = list(route.nodes)
    if not all_nodes:
        return folium.Map(location=[0.0, 0.0], zoom_start=2)

    route_coords = [_transform_node_to_folium(graph, node) for node in all_nodes]
    lats = [point[0] for point in route_coords]
    lons = [point[1] for point in route_coords]
    center = [sum(lats) / len(lats), sum(lons) / len(lons)]

    route_map = folium.Map(
        location=center,
        zoom_start=14,
        tiles="OpenStreetMap",
        control_scale=True,
        returned_objects=[],
    )

    for u, v, attrs in graph.edges(data=True):
        if "geometry" in attrs:
            edge_lines = _geometry_to_folium_coords(graph, attrs["geometry"])
        else:
            edge_lines = [[
                    _transform_node_to_folium(graph, u),
                    _transform_node_to_folium(graph, v),
                ]]
        for coords in edge_lines:
            if coords:
                folium.PolyLine(coords, color="#5dade2", weight=2, opacity=0.35).add_to(route_map)

    route_line_coords = []
    route_geometry = build_route_geometry(
        graph, all_nodes, getattr(route, "edge_keys", None)
    )
    if route_geometry and len(route_geometry.coords) >= 2:
        route_line_coords = [(float(lat), float(lon)) for lon, lat in route_geometry.coords]
        folium.PolyLine(route_line_coords, color="#ff6b6b", weight=6, opacity=0.95).add_to(route_map)
        folium.PolyLine(route_line_coords, color="#ffd166", weight=3, opacity=0.75).add_to(route_map)

    folium.Marker(
        location=_transform_node_to_folium(graph, all_nodes[0]),
        popup="Start",
        icon=folium.Icon(color="green", icon="play", prefix="fa"),
    ).add_to(route_map)
    folium.Marker(
        location=_transform_node_to_folium(graph, all_nodes[-1]),
        popup="End",
        icon=folium.Icon(color="red", icon="flag", prefix="fa"),
    ).add_to(route_map)
    poi_cluster = MarkerCluster(name="POIs").add_to(route_map)
    poi_locations = []
    route_pois = [
        (poi, True) for poi in getattr(route, "selected_pois", ())
    ] + [
        (poi, False) for poi in getattr(route, "skipped_pois", ())
    ]
    for poi, visited in route_pois:
        location = _poi_map_location(graph, poi)
        if location is None:
            continue
        poi_locations.append(location)
        status = "Visited" if visited else "Not visited"
        folium.Marker(
            location=location,
            popup=folium.Popup(
                html.escape(f"{status}: {poi.name} (priority {poi.priority:g})")
            ),
            tooltip=f"{status}: {poi.name}",
            icon=folium.Icon(
                color="blue" if visited else "gray",
                icon="star" if visited else "question-circle",
                prefix="fa",
            ),
        ).add_to(poi_cluster)
    map_bounds = list(route_line_coords or route_coords) + poi_locations
    if len(map_bounds) > 1:
        route_map.fit_bounds(map_bounds)
    return route_map


@st.cache_resource(show_spinner=False)
def load_prepared_city_graph(place: str):
    graph = load_city_graph(place)
    return prepare_graph(add_travel_attributes(graph))


@st.cache_data(show_spinner=False)
def load_city_poi_catalog(
    place: str,
    categories: tuple[str, ...],
):
    return load_city_pois(place, categories)


def _render_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
        :root {
            --ink: #1d2927;
            --muted: #6f7b76;
            --paper: #fffefa;
            --line: #e7e9e3;
            --green: #16785e;
            --lime: #d7ee8a;
        }
        html, body, [data-testid="stAppViewContainer"], .stApp { height: 100%; }
        .stApp { background: #e9ece7; color: var(--ink); font-family: 'DM Sans', sans-serif; }
        [data-testid="stHeader"], [data-testid="stToolbar"], footer, #MainMenu { display: none !important; }
        [data-testid="stAppViewBlockContainer"] { padding: 0 !important; max-width: none !important; }
        [data-testid="stMainBlockContainer"] { padding: 0 !important; max-width: none !important; }
        [data-testid="stSidebar"] { display: none !important; }
        .st-key-map-stage { position: fixed; inset: 0; z-index: 0; padding: 0; margin: 0; }
        .st-key-map-stage [data-testid="stCustomComponentV1"],
        .st-key-map-stage iframe { width: 100vw !important; height: 100vh !important; border: 0 !important; }
        [data-stale="true"],
        [data-testid="stale-element"],
        .st-key-map-stage,
        .st-key-map-stage *,
        .st-key-config-panel,
        .st-key-route-summary {
            opacity: 1 !important;
            transition: none !important;
            filter: none !important;
        }
        .st-key-map-stage iframe { opacity: 1 !important; }
        [data-testid="stStatusWidget"] { display: none !important; }
        .st-key-config-panel, .st-key-route-summary {
            position: fixed; z-index: 20; background: var(--paper); border: 1px solid rgba(29,41,39,.08);
            box-shadow: 0 10px 36px rgba(29,41,39,.13); border-radius: 10px;
        }
        .st-key-topbar { position: fixed; z-index: 20; left: 64px; top: 16px; width: max-content; padding: 0; background: transparent; border: 0; box-shadow: none; }
        .st-key-topbar [data-testid="stMarkdownContainer"] p { margin: 0; }
        .brand { display: flex; align-items: center; gap: 11px; min-height: 36px; }
        .brand-mark { display: grid; place-items: center; width: 34px; height: 34px; border-radius: 8px; color: #fff; background: var(--green); font-size: 18px; }
        .brand-name { font: 700 16px 'Space Grotesk', sans-serif; letter-spacing: 0; color: var(--ink); }
        .brand-sub { color: var(--muted); font-size: 11px; margin-top: 1px; }
        .st-key-config-panel {
            left: 20px; top: 82px; width: 340px; padding: 18px; max-height: calc(100vh - 105px); overflow-y: auto;
            background: rgba(255,254,250,.68); backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
        }
        .st-key-config-panel [data-testid="stElementContainer"].st-key-city-input {
            width: 264px; margin-left: 16px;
        }
        .st-key-config-panel [data-testid="stElementContainer"].st-key-city-input [data-testid="stTextInput"] {
            width: 100%; max-width: 100%; box-sizing: border-box;
        }
        .st-key-config-panel [data-testid="stElementContainer"].st-key-road-mode,
        .st-key-config-panel [data-testid="stElementContainer"].st-key-start-input-widget,
        .st-key-config-panel [data-testid="stElementContainer"].st-key-end-input-widget {
            width: 264px; max-width: calc(100vw - 58px); margin-left: 16px;
        }
        .st-key-config-panel [data-testid="stElementContainer"].st-key-road-mode [data-testid="stSelectbox"],
        .st-key-config-panel [data-testid="stElementContainer"].st-key-start-input-widget [data-testid="stTextInput"],
        .st-key-config-panel [data-testid="stElementContainer"].st-key-end-input-widget [data-testid="stTextInput"] {
            width: 100%; max-width: 100%; box-sizing: border-box;
        }
        .st-key-config-panel h3, .st-key-route-summary h3 { font: 600 18px 'Space Grotesk', sans-serif; letter-spacing: 0; color: var(--ink) !important; margin: 0 0 4px; }
        .panel-caption { color: var(--muted); font-size: 12px; margin-bottom: 16px; }
        .st-key-config-panel label { font-size: 12px !important; font-weight: 600 !important; color: #48534f !important; }
        .st-key-config-panel input { border-radius: 6px !important; border-color: var(--line) !important; background: rgba(255,255,255,.94) !important; color: var(--ink) !important; }
        .st-key-config-panel [data-testid="stSlider"] { padding-top: 2px; }
        .st-key-config-panel [data-testid="stSlider"] [role="slider"] { background: var(--green); }
        .st-key-config-panel [data-testid="stButton"] button,
        .st-key-openconfig [data-testid="stButton"] button {
            min-height: 40px; border-radius: 6px; border: 1px solid var(--green); background: var(--green); color: white;
            font-weight: 700; transition: background .16s ease, transform .16s ease;
        }
        .st-key-config-panel [data-testid="stButton"] button:hover,
        .st-key-openconfig [data-testid="stButton"] button:hover { background: #105f4a; color: white; transform: translateY(-1px); }
        .st-key-config-panel [data-testid="stHorizontalBlock"] { align-items: flex-start; gap: 8px; }
        .st-key-config-panel [data-testid="stButton"] button { min-height: 34px; padding: 0 10px; }
        .st-key-openconfig { position: fixed; z-index: 20; left: 20px; top: 82px; width: max-content; }
        .st-key-route-summary { right: 20px; bottom: 20px; width: 310px; padding: 16px; }
        .summary-kicker { color: var(--green); font-size: 10px; font-weight: 700; text-transform: uppercase; margin-bottom: 5px; }
        .summary-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 14px; }
        .summary-value { font: 600 20px 'Space Grotesk', sans-serif; }
        .summary-label { color: var(--muted); font-size: 11px; margin-top: 2px; }
        .st-key-config-panel [data-testid="stAlert"] { padding: 10px 12px; }
        @media (max-width: 640px) {
            .st-key-topbar { left: 50px; top: 10px; }
            .st-key-config-panel { left: 10px; top: 120px; width: min(340px, calc(100vw - 20px)); max-height: calc(100vh - 130px); }
            .st-key-config-panel [data-testid="stElementContainer"].st-key-city-input {
                width: min(264px, calc(100vw - 58px));
            }
            .st-key-route-summary { right: 10px; left: 10px; bottom: 10px; width: auto; }
            .st-key-openconfig { left: 10px; top: 120px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="Wayfinder | City Route Studio", layout="wide", initial_sidebar_state="collapsed")
    _render_styles()

    if "config_open" not in st.session_state:
        st.session_state.config_open = True
    if "map_revision" not in st.session_state:
        st.session_state.map_revision = 0
    if "start-input" not in st.session_state:
        st.session_state["start-input"] = "Times Square"
    if "end-input" not in st.session_state:
        st.session_state["end-input"] = "Brooklyn Bridge"
    apply_pending_map_point_selection(st.session_state)
    st.session_state["start-input-widget"] = st.session_state["start-input"]
    st.session_state["end-input-widget"] = st.session_state["end-input"]

    focus_endpoint = st.session_state.pop("focus-endpoint-after-map-click", None)
    focus_value = st.session_state.pop("focus-value-after-map-click", None)
    focused_endpoint = _endpoint_focus(
        key="endpoint-focus",
        default="none",
        focus_endpoint=focus_endpoint,
        focus_value=focus_value,
    )
    update_map_point_target(st.session_state, focused_endpoint)

    city = st.session_state.get("city", "Manhattan, New York City, NY, USA")
    route = st.session_state.get("route")
    diversity_fallback_used = False
    city_connector_fallback_used = False

    with st.container(key="topbar"):
        st.markdown(
            '<div class="brand"><div class="brand-mark">W</div><div><div class="brand-name">WAYFINDER</div><div class="brand-sub">CITY ROUTE STUDIO</div></div></div>',
            unsafe_allow_html=True,
        )

    if st.session_state.config_open:
        with st.container(key="config-panel"):
            title_col, close_col = st.columns([5, 1])
            with title_col:
                st.markdown('<div class="summary-kicker">ROUTE BUILDER</div><h3>Shape your next route</h3><div class="panel-caption">Choose your area, endpoints and time budget.</div>', unsafe_allow_html=True)
            with close_col:
                if st.button("X", key="hide-config", use_container_width=True, help="Hide route configuration"):
                    st.session_state.config_open = False
                    st.rerun()
            with st.container(key="city-input-wrap"):
                city = st.text_input(
                    "City / place",
                    value=city,
                    key="city-input",
                    on_change=_on_city_input_change,
                    help="The background map updates when you finish editing this field.",
                )
            if st.session_state.get("map_search_error"):
                st.error(st.session_state.map_search_error)
            road_mode = st.selectbox(
                "Road network",
                list(ROAD_MODE_HIGHWAY_VALUES),
                key="road-mode",
                help=(
                    "City mode first prefers living streets, residential, service, and unclassified "
                    "roads, then allows broader road classes if needed to meet route constraints."
                ),
            )
            start = st.text_input("Start", key="start-input-widget", on_change=_on_start_input_change)
            end = st.text_input("Finish", key="end-input-widget", on_change=_on_end_input_change)
            with st.form("route-form"):
                target_time_minutes = st.slider("Target duration", 5, 500, 45, format="%d min", key="target-time")
                poi_categories = st.multiselect(
                    "Optional POIs",
                    options=list(POI_CATEGORY_FILTERS),
                    help=(
                        "Choose one or more OpenStreetMap feature types. All available "
                        "matching locations are considered, and the planner maximizes "
                        "visited POIs within the trip-time limit."
                    ),
                    key="poi-categories",
                )
                generate_route = st.form_submit_button("Generate route", use_container_width=True)

            if generate_route:
                st.session_state.route = None
                st.session_state.route_graph = None
                st.session_state.map_view = "city"
                st.session_state.route_generation_error = None
                route = None
                history_key = _route_history_key(city, road_mode, start, end)
                route_history = st.session_state.setdefault("route-history", {})
                recent_route_edges: set[PhysicalEdgeId] = set()
                for previous_route_edges in route_history.get(history_key, [])[
                    -RECENT_ROUTE_HISTORY_LIMIT:
                ]:
                    recent_route_edges.update(previous_route_edges)
                try:
                    with st.spinner("Loading streets and finding a route..."):
                        base_graph = load_prepared_city_graph(city)
                        start_coordinates = resolve_location_coordinates(base_graph, start)
                        end_coordinates = resolve_location_coordinates(base_graph, end)
                        category_pois = load_city_poi_catalog(
                            city,
                            tuple(poi_categories),
                        )
                        requested_pois = category_pois
                        poi_coordinates = []
                        for poi in requested_pois:
                            if poi.coordinates is None:
                                raise ValueError(
                                    f"OSM POI '{poi.name}' is missing coordinates."
                                )
                            poi_coordinates.append(poi.coordinates)
                        full_mode_graph = filter_graph_by_road_mode(
                            base_graph,
                            road_mode,
                        )
                        city_preferred_first = road_mode == "City"
                        graph = (
                            filter_graph_by_road_mode(
                                base_graph,
                                "City",
                                preferred_city_roads_only=True,
                            )
                            if city_preferred_first
                            else full_mode_graph
                        )
                        alternative_graph = _without_recent_route_edges(
                            graph,
                            recent_route_edges,
                        )
                        config = RoutingConfig()

                        def plan_on_graph(current_graph, endpoint_graph=None):
                            if endpoint_graph is None:
                                endpoint_graph = current_graph
                            current_start = resolve_graph_node(
                                endpoint_graph,
                                start,
                                start_coordinates,
                            )
                            current_end = resolve_graph_node(
                                endpoint_graph,
                                end,
                                end_coordinates,
                            )
                            if (
                                current_start not in current_graph
                                or current_end not in current_graph
                            ):
                                raise ValueError(
                                    "The selected road classes do not connect to both endpoints."
                                )
                            resolved_pois = []
                            unavailable_pois = []
                            snapped = nearest_graph_nodes(current_graph, poi_coordinates)
                            for poi, (node, distance_m) in zip(requested_pois, snapped):
                                if distance_m > POI_SNAP_TOLERANCE_M:
                                    unavailable_pois.append(poi)
                                    continue
                                resolved_pois.append(replace(poi, node=node))

                            result = TourOptimizer(config).plan(
                                current_graph,
                                current_start,
                                current_end,
                                resolved_pois,
                                target_time_minutes * 60,
                            )
                            _, edge_distance_m, edge_duration_seconds = (
                                calculate_route_edge_metrics(
                                    current_graph,
                                    result.nodes,
                                    result.edge_keys,
                                )
                            )
                            result.distance_m = edge_distance_m
                            result.driving_duration_seconds = edge_duration_seconds
                            result.duration_seconds = edge_duration_seconds
                            minimum_duration_seconds = (
                                target_time_minutes
                                * 60
                                * (1.0 - config.time_tolerance_ratio)
                            )
                            result.feasible = (
                                result.feasible
                                and edge_duration_seconds
                                >= minimum_duration_seconds
                                and edge_duration_seconds <= target_time_minutes * 60
                            )
                            result.skipped_pois.extend(unavailable_pois)
                            return result, current_start, current_end

                        route = None
                        start_node = None
                        end_node = None
                        if alternative_graph.number_of_edges() > 0:
                            try:
                                route, start_node, end_node = plan_on_graph(
                                    alternative_graph,
                                    full_mode_graph,
                                )
                            except (ValueError, nx.NetworkXException):
                                route = None

                        if route is None or not route.feasible or not route.reached_destination:
                            if alternative_graph is not graph:
                                try:
                                    route, start_node, end_node = plan_on_graph(
                                        graph,
                                        full_mode_graph,
                                    )
                                except (ValueError, nx.NetworkXException):
                                    route = None
                                if (
                                    route is not None
                                    and route.feasible
                                    and route.reached_destination
                                ):
                                    diversity_fallback_used = True

                        if (
                            (route is None or not route.feasible or not route.reached_destination)
                            and city_preferred_first
                        ):
                            graph = full_mode_graph
                            alternative_graph = _without_recent_route_edges(
                                graph,
                                recent_route_edges,
                            )
                            route = None
                            start_node = None
                            end_node = None
                            if alternative_graph.number_of_edges() > 0:
                                try:
                                    route, start_node, end_node = plan_on_graph(
                                        alternative_graph,
                                        full_mode_graph,
                                    )
                                except (ValueError, nx.NetworkXException):
                                    route = None

                            if (
                                route is None
                                or not route.feasible
                                or not route.reached_destination
                            ) and alternative_graph is not graph:
                                try:
                                    route, start_node, end_node = plan_on_graph(
                                        graph,
                                        full_mode_graph,
                                    )
                                except (ValueError, nx.NetworkXException):
                                    route = None
                                if (
                                    route is not None
                                    and route.feasible
                                    and route.reached_destination
                                ):
                                    diversity_fallback_used = True

                            city_connector_fallback_used = (
                                route is not None
                                and route.feasible
                                and route.reached_destination
                            )

                        if route is None or not route.feasible or not route.reached_destination:
                            patch_graph = load_route_corridor_graph(
                                start_coordinates, end_coordinates
                            )
                            merged_mode_graph = filter_graph_by_road_mode(
                                nx.compose(base_graph, patch_graph),
                                road_mode,
                            )
                            try:
                                mode_start_node = resolve_graph_node(
                                    merged_mode_graph,
                                    start,
                                    start_coordinates,
                                )
                                mode_end_node = resolve_graph_node(
                                    merged_mode_graph,
                                    end,
                                    end_coordinates,
                                )
                            except (ValueError, nx.NetworkXException):
                                mode_start_node = None
                                mode_end_node = None

                            graph = build_recovery_graph(
                                base_graph,
                                patch_graph,
                                road_mode,
                                mode_start_node,
                                mode_end_node,
                            )
                            recovery_alternative_graph = _without_recent_route_edges(
                                graph,
                                recent_route_edges,
                            )
                            route = None
                            if recovery_alternative_graph.number_of_edges() > 0:
                                try:
                                    route, start_node, end_node = plan_on_graph(
                                        recovery_alternative_graph
                                    )
                                except (ValueError, nx.NetworkXException):
                                    route = None
                            if (
                                (
                                    route is None
                                    or not route.feasible
                                    or not route.reached_destination
                                )
                                and (
                                    recovery_alternative_graph is not graph
                                    or route is None
                                )
                            ):
                                try:
                                    route, start_node, end_node = plan_on_graph(graph)
                                except (ValueError, nx.NetworkXException):
                                    route = None
                                if (
                                    route is not None
                                    and route.feasible
                                    and route.reached_destination
                                ):
                                    diversity_fallback_used = True
                            if city_preferred_first:
                                city_connector_fallback_used = True

                        if (
                            route is None
                            or not route.feasible
                            or not route.reached_destination
                        ):
                            if (
                                route is not None
                                and start_node in graph
                                and end_node in graph
                                and nx.has_path(graph, start_node, end_node)
                            ):
                                shortest_duration = nx.shortest_path_length(
                                    graph,
                                    start_node,
                                    end_node,
                                    weight="travel_time",
                                )
                                if shortest_duration > target_time_minutes * 60:
                                    raise ValueError(
                                        f"The shortest {road_mode.lower()}-road route is "
                                        f"approximately {shortest_duration / 60:.1f} minutes, "
                                        f"longer than the {target_time_minutes:g}-minute limit. "
                                        "Choose a longer duration or closer endpoints."
                                    )
                                minimum_duration = target_time_minutes * (
                                    1.0 - config.time_tolerance_ratio
                                )
                                raise ValueError(
                                    "No route was found within the required "
                                    f"{minimum_duration:.1f} to {target_time_minutes:g}-minute "
                                    "driving-duration range. Shorter routes are not returned; "
                                    "try changing the endpoints, duration, or road mode."
                                )
                            mode_hint = (
                                " City mode includes local streets and non-highway urban "
                                "connectors; motorways and trunk roads are excluded."
                                if road_mode == "City"
                                else ""
                            )
                            raise ValueError(
                                f"No connected route was found using the selected {road_mode.lower()} "
                                f"road classes, even after downloading road corridors.{mode_hint}"
                            )
                        previous_routes = route_history.get(history_key, [])
                        route_history[history_key] = [
                            *previous_routes,
                            _route_edge_usage_keys(graph, route),
                        ][-RECENT_ROUTE_HISTORY_LIMIT:]
                        st.session_state["route-history"] = route_history
                        st.session_state.city = city
                        st.session_state.route_mode = road_mode
                        st.session_state.route_graph = graph
                        st.session_state.route = route
                        st.session_state.map_view = "route"
                        st.session_state.map_revision += 1
                except Exception as exc:  # pragma: no cover - streamlit only
                        st.session_state.route_generation_error = str(exc)
                        st.rerun()
    else:
        with st.container(key="openconfig"):
            if st.button("Plan a route", key="open-config"):
                st.session_state.config_open = True
                st.rerun()

    route_graph = st.session_state.get("route_graph")
    route = st.session_state.get("route")
    map_view = st.session_state.get(
        "map_view",
        "route" if route_graph is not None and route is not None else "city",
    )
    map_key = f"map-{map_view}-{st.session_state.map_revision}"
    if map_view == "route" and route_graph is not None and route is not None:
        route_map = render_route_map(route_graph, route)
    else:
        map_fit_pending = map_view == "city" and st.session_state.get("map_fit_pending", False)
        route_map = folium.Map(
            location=st.session_state.get("map_center", DEFAULT_MAP_CENTER),
            zoom_start=12,
            tiles="OpenStreetMap",
            control_scale=True,
        )
        map_bounds = st.session_state.get("map_bounds")
        if map_fit_pending and map_bounds is not None:
            west, south, east, north = map_bounds
            route_map.fit_bounds([[south, west], [north, east]])
        add_city_boundary(route_map, st.session_state)

    endpoint_marker_group = folium.FeatureGroup()
    add_endpoint_markers(endpoint_marker_group, st.session_state)
    picking = st.session_state.get("map-point-target") in {"Start", "Finish"}
    if picking:
        route_map.get_root().header.add_child(
            folium.Element("<style>.leaflet-container, .leaflet-container * { cursor: pointer !important; }</style>")
        )

    with st.container(key="map-stage"):
        map_result = st_folium(
            route_map,
            height=1000,
            use_container_width=True,
            returned_objects=["last_clicked"] if picking else [],
            key=map_key,
            feature_group_to_add=endpoint_marker_group,
        )
        if map_view == "city" and st.session_state.get("map_fit_pending", False):
            st.session_state["map_fit_pending"] = False
        point_selected = apply_map_point_selection(
            st.session_state,
            map_result.get("last_clicked") if map_result else None,
            map_key,
        )
        if point_selected:
            st.rerun()

    if route_generation_error := st.session_state.get("route_generation_error"):
        st.error(f"Unable to generate route: {route_generation_error}")

    if route is not None and st.session_state.get("map_view") == "route":
        estimated_minutes = route.duration_seconds / 60
        route_mode = st.session_state.get("route_mode", "City")
        with st.container(key="route-summary"):
            st.markdown(
                f'<div class="summary-kicker">{route_mode.upper()} ROUTE READY</div><h3>{estimated_minutes:.0f} min journey</h3>'
                f'<div class="summary-grid"><div><div class="summary-value">{route.distance_m / 1000:.1f} km</div><div class="summary-label">Distance</div></div>'
                f'<div><div class="summary-value">{route.pattern_score:.0f}<span style="font-size:12px">/100</span></div><div class="summary-label">Pattern score</div></div></div>',
                unsafe_allow_html=True,
            )
            if diversity_fallback_used:
                st.caption(
                    "No route avoiding recently used roads met the constraints; "
                    "showing the best feasible route."
                )
            if city_connector_fallback_used:
                st.caption(
                    "Local streets alone could not meet the constraints; "
                    "larger City-mode roads were allowed as connectors."
                )
            st.download_button(
                "Download GPX",
                data=build_route_gpx(
                    st.session_state.route_graph,
                    route,
                    f"{route_mode} route",
                ),
                file_name="wayfinder-route.gpx",
                mime="application/gpx+xml",
                use_container_width=True,
                key="download-route-gpx",
            )
            if hasattr(route, "selected_pois"):
                selected_stops = route.selected_pois
                st.caption(
                    f"Visited {len(selected_stops)} optional POI(s); "
                    f"priority: {route.priority_score:g}."
                )
                st.caption(
                    f"Trip time: {route.duration_seconds / 60:.1f} of "
                    f"{route.time_budget_seconds / 60:.1f} min; "
                    f"{route.time_slack_seconds / 60:.1f} min unused."
                )
                st.caption(
                    "Distance and driving time are recalculated from the exact selected "
                    "road-edge polyline and its edge travel-time attributes."
                )
                skipped_stops = getattr(route, "skipped_pois", ())
                if skipped_stops:
                    displayed_stops = skipped_stops[:10]
                    stop_names = ", ".join(poi.name for poi in displayed_stops)
                    remaining_count = len(skipped_stops) - len(displayed_stops)
                    if remaining_count:
                        stop_names += f", and {remaining_count} more"
                    st.caption(
                        "Not visited (budget, road connectivity, or search limit): "
                        + stop_names
                    )
                st.caption(
                    "Road comfort uses OSM surface/smoothness tags when available. "
                    "Live traffic, crash-risk data, and complete turn restrictions are "
                    "not available here; this is not a safety guarantee."
                )


if __name__ == "__main__":
    main()
