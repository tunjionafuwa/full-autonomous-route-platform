from __future__ import annotations

import re
from math import asin, cos, isfinite, radians, sin, sqrt
from pathlib import Path
from typing import Any

import networkx as nx
from pyproj import CRS, Transformer
from pyrosm import OSM, geocode, get_data_by_bbox, get_data_by_geocoding
from scipy.spatial import cKDTree
from shapely.geometry import LineString, box
from shapely.ops import transform

from city_route.graph.preprocessing import prepare_graph
from city_route.models.tour import PointOfInterest


ROAD_MODE_HIGHWAY_VALUES = {
    "City": frozenset({
        "living_street",
        "residential",
        "service",
        "unclassified",
        "tertiary",
        "tertiary_link",
        "secondary",
        "secondary_link",
        "primary",
        "primary_link",
    }),
    "Rural": frozenset({
        "unclassified",
        "tertiary",
        "tertiary_link",
        "secondary",
        "secondary_link",
        "primary",
        "primary_link",
    }),
    "Highway": frozenset({"motorway", "motorway_link", "trunk", "trunk_link"}),
}
CITY_PREFERRED_HIGHWAY_VALUES = frozenset(
    {"living_street", "residential", "service", "unclassified"}
)
ROUTE_CORRIDOR_BUFFER_M = 2000.0
POI_SNAP_TOLERANCE_M = 500.0
GEOCODER_USER_AGENT = "Wayfinder City Route Studio"
POI_CATEGORY_FILTERS = {
    "Schools": {"amenity": ("school",)},
    "Colleges & universities": {"amenity": ("college", "university")},
    "Parks & gardens": {"leisure": ("park", "garden", "nature_reserve")},
    "Museums & attractions": {
        "tourism": ("museum", "attraction", "viewpoint", "zoo", "aquarium")
    },
    "Libraries": {"amenity": ("library",)},
    "Cycleways": {"highway": ("cycleway",)},
}


class GraphDownloadError(RuntimeError):
    """Raised when Pyrosm cannot download or provide an OSM PBF extract."""


def _validate_pbf_path(pbf_path: str | Path) -> Path:
    pbf_path = Path(pbf_path).expanduser()
    if not pbf_path.is_file():
        raise GraphDownloadError(f"Pyrosm did not provide a readable OSM PBF file: {pbf_path}")
    return pbf_path


def _network_type_for_pyrosm(network_type: str) -> str:
    network_types = {
        "drive": "driving",
        "driving": "driving",
        "walk": "walking",
        "walking": "walking",
        "bike": "cycling",
        "cycling": "cycling",
    }
    try:
        return network_types[network_type]
    except KeyError as exc:
        raise ValueError(f"Unsupported network type: {network_type}") from exc


def _read_graph(area, network_type: str, pbf_path: str | Path) -> nx.MultiDiGraph:
    pbf_path = _validate_pbf_path(pbf_path)
    osm = OSM(str(pbf_path), bounding_box=area)
    graph = osm.get_graph(
        network_type=_network_type_for_pyrosm(network_type),
        graph_type="networkx",
        direction="oneway",
        force_bidirectional=False,
        retain_all=True,
        osmnx_compatible=True,
    )
    if graph is None:
        raise ValueError("No roads were found in the selected area of the downloaded OSM PBF.")
    graph.graph.setdefault("crs", "EPSG:4326")
    return graph


def nearest_graph_node(
    graph: nx.MultiDiGraph,
    latitude: float,
    longitude: float,
) -> tuple[Any, float]:
    if not isfinite(latitude) or not isfinite(longitude) or not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise ValueError("Coordinates must be valid latitude/longitude values.")
    if not graph.nodes:
        raise ValueError("The selected road network contains no nodes.")

    source_crs = CRS.from_user_input(graph.graph.get("crs") or "EPSG:4326")
    node_crs = source_crs
    if source_crs.is_geographic:
        node_crs = CRS.from_proj4(
            f"+proj=aeqd +lat_0={latitude} +lon_0={longitude} "
            "+datum=WGS84 +units=m +no_defs"
        )
    node_transformer = Transformer.from_crs(source_crs, node_crs, always_xy=True)
    query_transformer = Transformer.from_crs("EPSG:4326", node_crs, always_xy=True)
    node_ids = list(graph.nodes)
    node_xs = [float(graph.nodes[node]["x"]) for node in node_ids]
    node_ys = [float(graph.nodes[node]["y"]) for node in node_ids]
    projected_xs, projected_ys = node_transformer.transform(node_xs, node_ys)
    tree = cKDTree(list(zip(projected_xs, projected_ys)))
    query_x, query_y = query_transformer.transform(longitude, latitude)
    distance_m, index = tree.query((query_x, query_y))
    return node_ids[int(index)], float(distance_m)


def nearest_graph_nodes(
    graph: nx.MultiDiGraph,
    coordinates: list[tuple[float, float]],
) -> list[tuple[Any, float]]:
    """Snap many latitude/longitude coordinates using one projected node index."""
    if not coordinates:
        return []
    for latitude, longitude in coordinates:
        if (
            not isfinite(latitude)
            or not isfinite(longitude)
            or not -90 <= latitude <= 90
            or not -180 <= longitude <= 180
        ):
            raise ValueError("Coordinates must be valid latitude/longitude values.")
    if not graph.nodes:
        raise ValueError("The selected road network contains no nodes.")

    source_crs = CRS.from_user_input(graph.graph.get("crs") or "EPSG:4326")
    node_crs = source_crs
    if source_crs.is_geographic:
        node_crs = CRS.from_proj4(
            "+proj=aeqd "
            f"+lat_0={sum(latitude for latitude, _ in coordinates) / len(coordinates)} "
            f"+lon_0={sum(longitude for _, longitude in coordinates) / len(coordinates)} "
            "+datum=WGS84 +units=m +no_defs"
        )
    node_transformer = Transformer.from_crs(source_crs, node_crs, always_xy=True)
    query_transformer = Transformer.from_crs("EPSG:4326", node_crs, always_xy=True)
    node_ids = list(graph.nodes)
    projected_xs, projected_ys = node_transformer.transform(
        [float(graph.nodes[node]["x"]) for node in node_ids],
        [float(graph.nodes[node]["y"]) for node in node_ids],
    )
    tree = cKDTree(list(zip(projected_xs, projected_ys)))
    query_xs, query_ys = query_transformer.transform(
        [longitude for _, longitude in coordinates],
        [latitude for latitude, _ in coordinates],
    )
    distances, indices = tree.query(list(zip(query_xs, query_ys)))
    return [
        (node_ids[int(index)], float(distance))
        for index, distance in zip(indices, distances)
    ]


def filter_graph_by_road_mode(
    graph: nx.MultiDiGraph,
    mode: str,
    *,
    preferred_city_roads_only: bool = False,
) -> nx.MultiDiGraph:
    """Return selected road classes, optionally restricting City to preferred minor roads."""
    if mode not in ROAD_MODE_HIGHWAY_VALUES:
        raise ValueError(f"Unknown road mode '{mode}'. Choose City, Rural, or Highway.")
    if preferred_city_roads_only and mode != "City":
        raise ValueError("Preferred City road filtering is available only in City mode.")

    allowed_highway_values = (
        CITY_PREFERRED_HIGHWAY_VALUES
        if preferred_city_roads_only
        else ROAD_MODE_HIGHWAY_VALUES[mode]
    )
    filtered = nx.MultiDiGraph()
    filtered.graph.update(graph.graph)

    for start, end, key, data in graph.edges(keys=True, data=True):
        highway = data.get("highway")
        highway_values = highway if isinstance(highway, (list, tuple, set)) else (highway,)
        if not any(str(value).lower() in allowed_highway_values for value in highway_values if value is not None):
            continue

        if start not in filtered:
            filtered.add_node(start, **dict(graph.nodes[start]))
        if end not in filtered:
            filtered.add_node(end, **dict(graph.nodes[end]))
        filtered.add_edge(start, end, key=key)
        filtered[start][end][key].update(data)

    return filtered


def _parse_speed_to_kph(value: Any) -> float | None:
    """Convert OSM speed values like '25 mph' or '50 km/h' to km/h."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        speed = float(value)
        return speed if isfinite(speed) and speed > 0 else None
    if isinstance(value, (list, tuple, set)):
        for item in value:
            parsed = _parse_speed_to_kph(item)
            if parsed is not None:
                return parsed
        return None

    text = str(value).strip().lower()
    if not text:
        return None

    match = re.search(r"([0-9]+(?:\.[0-9]+)?)", text)
    if not match:
        return None

    numeric_value = float(match.group(1))
    if "mph" in text:
        speed = numeric_value * 1.60934
    elif "km/h" in text or "kmh" in text or "kph" in text:
        speed = numeric_value
    elif "m/s" in text:
        speed = numeric_value * 3.6
    elif "knots" in text or "knot" in text:
        speed = numeric_value * 1.852
    else:
        speed = numeric_value

    return speed if isfinite(speed) and speed > 0 else None


def load_city_graph(place: str, network_type: str = "drive") -> nx.MultiDiGraph:
    """Download a place extract with Pyrosm and parse its street network."""
    if not place.strip():
        raise ValueError("Enter a place to load a street network.")
    try:
        pbf_path = get_data_by_geocoding(
            place,
            user_agent=GEOCODER_USER_AGENT,
            progress=False,
        )
    except Exception as exc:
        raise GraphDownloadError(
            f"Pyrosm could not download OSM data for '{place}'. Check the place name and your connection."
        ) from exc
    return _read_graph(None, network_type, pbf_path)


def load_city_pois(
    place: str,
    categories: list[str] | tuple[str, ...],
) -> list[PointOfInterest]:
    """Load selected named OSM features as candidate stops for a city tour."""
    if not place.strip():
        raise ValueError("Enter a place to load points of interest.")
    unknown_categories = set(categories) - POI_CATEGORY_FILTERS.keys()
    if unknown_categories:
        raise ValueError(f"Unknown POI categories: {', '.join(sorted(unknown_categories))}.")
    if not categories:
        return []

    try:
        pbf_path = get_data_by_geocoding(
            place,
            user_agent=GEOCODER_USER_AGENT,
            progress=False,
        )
    except Exception as exc:
        raise GraphDownloadError(
            f"Pyrosm could not load OSM features for '{place}'. Check the place name and your connection."
        ) from exc

    osm = OSM(str(_validate_pbf_path(pbf_path)))
    poi_categories = [category for category in categories if category != "Cycleways"]
    filters: dict[str, list[str]] = {}
    for category in poi_categories:
        for key, values in POI_CATEGORY_FILTERS[category].items():
            filters.setdefault(key, []).extend(values)

    features: list[tuple[str, Any, Any]] = []
    if filters:
        points = osm.get_pois(custom_filter=filters)
        if points is not None and not points.empty:
            for _, feature in points.iterrows():
                for category in poi_categories:
                    if any(
                        _osm_tag_matches(feature.get(key), values)
                        for key, values in POI_CATEGORY_FILTERS[category].items()
                    ):
                        features.append((category, feature, points.crs))
                        break

    if "Cycleways" in categories:
        cycleways = osm.get_data_by_custom_criteria(
            custom_filter={"highway": ["cycleway"]},
            osm_keys_to_keep=["highway"],
            filter_type="keep",
            tags_as_columns=["name"],
            keep_nodes=False,
            keep_ways=True,
            keep_relations=False,
        )
        if cycleways is not None and not cycleways.empty:
            features.extend(
                ("Cycleways", feature, cycleways.crs)
                for _, feature in cycleways.iterrows()
            )

    result: list[PointOfInterest] = []
    used_names: dict[str, int] = {}
    for category, feature, source_crs in features:
        geometry = feature.get("geometry")
        if geometry is None or geometry.is_empty:
            continue
        location = (
            geometry.interpolate(0.5, normalized=True)
            if geometry.geom_type in {"LineString", "MultiLineString"}
            else geometry.representative_point()
        )
        if source_crs is not None and CRS.from_user_input(source_crs).to_epsg() != 4326:
            transformer = Transformer.from_crs(source_crs, "EPSG:4326", always_xy=True)
            longitude, latitude = transformer.transform(location.x, location.y)
        else:
            longitude, latitude = location.x, location.y
        raw_name = feature.get("name")
        name = str(raw_name).strip() if raw_name is not None else ""
        if not name or name.lower() in {"nan", "<na>"}:
            name = f"{category} feature"
        base_name = f"{category}: {name}"
        used_names[base_name] = used_names.get(base_name, 0) + 1
        unique_name = (
            base_name
            if used_names[base_name] == 1
            else f"{base_name} ({used_names[base_name]})"
        )
        result.append(
            PointOfInterest(
                name=unique_name,
                node=None,
                category=category,
                coordinates=(float(latitude), float(longitude)),
            )
        )
    return result


def _osm_tag_matches(value: Any, expected_values: tuple[str, ...]) -> bool:
    if value is None:
        return False
    values = value if isinstance(value, (list, tuple, set)) else (value,)
    return any(str(item).strip().lower() in expected_values for item in values)


def load_graph_from_bbox(north: float, south: float, east: float, west: float, network_type: str = "drive") -> nx.MultiDiGraph:
    if not (-90 <= south < north <= 90 and -180 <= west < east <= 180):
        raise ValueError("The bounding box must contain valid south/north and west/east coordinates.")
    bounds = box(west, south, east, north)
    try:
        pbf_path = get_data_by_bbox(bounds, progress=False)
    except Exception as exc:
        raise GraphDownloadError("Pyrosm could not download OSM data for the requested bounding box.") from exc
    return _read_graph(bounds, network_type, pbf_path)


def load_route_corridor_graph(
    start_coordinates: tuple[float, float],
    end_coordinates: tuple[float, float],
    *,
    buffer_m: float = ROUTE_CORRIDOR_BUFFER_M,
    max_distance_km: float = 75.0,
) -> nx.MultiDiGraph:
    """Download OSM data for a bounded corridor and prepare its drivable roads."""
    for latitude, longitude in (start_coordinates, end_coordinates):
        if not isfinite(latitude) or not isfinite(longitude) or not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
            raise ValueError("Route coordinates must be valid latitude/longitude values.")

    start_latitude, start_longitude = start_coordinates
    end_latitude, end_longitude = end_coordinates
    latitude_delta = radians(end_latitude - start_latitude)
    longitude_delta = radians(end_longitude - start_longitude)
    haversine = (
        sin(latitude_delta / 2) ** 2
        + cos(radians(start_latitude))
        * cos(radians(end_latitude))
        * sin(longitude_delta / 2) ** 2
    )
    distance_km = 6371.0088 * 2 * asin(sqrt(haversine))
    if distance_km > max_distance_km:
        raise ValueError(
            f"Ad-hoc corridor parsing is limited to routes within {max_distance_km:g} km. "
            "Choose a closer pair of endpoints or a smaller area."
        )
    if buffer_m <= 0:
        raise ValueError("The route corridor buffer must be greater than zero.")

    endpoint_line = LineString([(start_longitude, start_latitude), (end_longitude, end_latitude)])
    center_latitude = (start_latitude + end_latitude) / 2
    center_longitude = (start_longitude + end_longitude) / 2
    local_crs = CRS.from_proj4(
        f"+proj=aeqd +lat_0={center_latitude} +lon_0={center_longitude} "
        "+datum=WGS84 +units=m +no_defs"
    )
    forward = Transformer.from_crs("EPSG:4326", local_crs, always_xy=True)
    reverse = Transformer.from_crs(local_crs, "EPSG:4326", always_xy=True)
    projected_corridor = transform(forward.transform, endpoint_line).buffer(buffer_m)
    corridor = transform(reverse.transform, projected_corridor)
    try:
        pbf_path = get_data_by_bbox(corridor, progress=False)
    except Exception as exc:
        raise GraphDownloadError(
            "Pyrosm could not download OSM data along the requested route corridor."
        ) from exc
    graph = _read_graph(corridor, "drive", pbf_path)
    return prepare_graph(add_travel_attributes(graph))


def build_recovery_graph(
    base_graph: nx.MultiDiGraph,
    patch_graph: nx.MultiDiGraph,
    mode: str,
    start_node: Any | None,
    end_node: Any | None,
) -> nx.MultiDiGraph:
    """Return only selected-mode roads from the base and fetched corridor graphs."""
    merged_graph = nx.compose(base_graph, patch_graph)
    recovery_graph = filter_graph_by_road_mode(merged_graph, mode)
    if (
        start_node is None
        or end_node is None
        or start_node not in recovery_graph
        or end_node not in recovery_graph
        or not nx.has_path(recovery_graph, start_node, end_node)
    ):
        return recovery_graph

    nodes_reachable_from_start = nx.descendants(recovery_graph, start_node)
    nodes_reaching_end = nx.ancestors(recovery_graph, end_node)
    relevant_nodes = (
        nodes_reachable_from_start | {start_node}
    ) & (nodes_reaching_end | {end_node})
    return recovery_graph.subgraph(relevant_nodes).copy()


def add_travel_attributes(graph: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """Populate length, speed, and travel time attributes for each directed edge."""
    for _, _, key, data in graph.edges(keys=True, data=True):
        length_m = float(data.get("length", 0.0))
        if length_m <= 0:
            length_m = float(data.get("geometry", None).length) if data.get("geometry") is not None else 0.0

        raw_speed = data.get("maxspeed", data.get("speed_kph"))
        parsed_speed = _parse_speed_to_kph(raw_speed)
        speed_is_estimated = bool(data.get("speed_is_estimated", False)) or (
            parsed_speed is None
        )
        speed_kph = parsed_speed or 30.0

        data["length"] = length_m
        data["speed_kph"] = speed_kph
        data["speed_is_estimated"] = speed_is_estimated
        data["travel_time"] = (length_m / 1000.0) * 3600.0 / speed_kph if speed_kph > 0 else 0.0
        if "comfort_cost_seconds" not in data:
            data["comfort_cost_seconds"] = (
                data["travel_time"] * _road_comfort_factor(data)
            )
    return graph


def _road_comfort_factor(data: dict[str, Any]) -> float:
    """Estimate a relative comfort penalty from explicitly mapped OSM road tags."""
    smoothness_costs = {
        "excellent": 0.0,
        "good": 0.0,
        "intermediate": 0.03,
        "bad": 0.08,
        "very_bad": 0.15,
        "horrible": 0.25,
        "very_horrible": 0.35,
        "impassable": 0.5,
    }
    surface_costs = {
        "asphalt": 0.0,
        "paved": 0.0,
        "concrete": 0.01,
        "paving_stones": 0.04,
        "cobblestone": 0.08,
        "gravel": 0.1,
        "dirt": 0.15,
        "ground": 0.15,
        "sand": 0.25,
        "mud": 0.3,
    }

    def tagged_cost(value: Any, costs: dict[str, float]) -> float:
        values = value if isinstance(value, (list, tuple, set)) else (value,)
        return max(
            (costs.get(str(item).strip().lower(), 0.0) for item in values if item is not None),
            default=0.0,
        )

    return max(
        tagged_cost(data.get("smoothness"), smoothness_costs),
        tagged_cost(data.get("surface"), surface_costs),
    )
