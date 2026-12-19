# City Route Pattern Generator

This repository provides a prototype city routing application built around a time-constrained, pattern-aware route search. It is designed as a layered architecture: the routing engine is independent from the Streamlit UI and can be used from Python tests or scripts.

## Architecture

- `app.py`: Streamlit entry point
- `src/city_route/config.py`: central routing configuration
- `src/city_route/graph/`: Pyrosm PBF parsing and graph preprocessing
- `src/city_route/geometry/`: geometry and pattern scoring utilities
- `src/city_route/routing/`: OR-Tools tour optimization and bounded fallbacks
- `src/city_route/models/`: tour and POI data models
- `tests/`: small synthetic graph tests

## Routing strategy

The planner treats the selected duration as a hard upper limit. For smaller
candidate networks it uses an OR-Tools CP-SAT circuit model over directed road
edges. Larger models are skipped before construction, and the planner instead
builds routes from POI and filler waypoints connected by turn-aware, reuse-aware
A* legs. Use the same place for both endpoints to request a closed loop. Edge
times are rounded conservatively for CP-SAT and the exact route duration is
checked before it is returned.

The solver requires the driving duration to be between 95% and 100% of the
selected duration; shorter routes are rejected rather than returned as successful.
Within that range, it maximizes visited POIs, then minimizes physical road-edge
reuse (including reverse-direction travel), which is allowed up to the configured
per-edge limit when needed. POI priority and route quality break subsequent ties.
CP-SAT feasibility is limited to five seconds. If it is skipped or does not find a
route, the duration-filling waypoint planner tries to reach the target range; a
bounded turn-aware search and shortest-path fallback follow. Every fallback must
meet the required duration range or planning fails instead of returning a shorter
itinerary. Waypoint POI selection is greedy rather than globally optimal. The
displayed route polyline is rebuilt from the selected keyed road edges, oriented
along the route, and its displayed distance and driving time are recalculated
from that same edge sequence.

When optional POI categories are selected, the planner loads matching OSM features
(schools, colleges/universities, parks/gardens, museums/attractions, libraries, and
cycleways) as candidate stops. Multiple categories can be selected.
The optimizer selects reachable POIs along the route while respecting the same
time-budget constraint. Turn restrictions are excluded from the circuit; turn,
safety, and comfort costs guide route-quality tie-breaks. For closed loops, the turn
at the return to the start is included in pattern scoring.
POIs farther than 500 m from a road in the selected mode are marked unavailable
rather than counted as visited from a distant snap.
For route planning, the app samples up to 200 POIs uniformly from the combined
set of selected categories. Only those sampled POIs are shown on the map, marked
as visited or not visited. CP-SAT and waypoint search are bounded, so their
results are not proofs of global optimality. Infeasible or unreachable stops are
also reported as not visited.

Select one or more feature types in the Streamlit planner's **Optional POIs** multi-select
and generate the route. The route duration covers driving time; no additional stop time
is assigned to POIs.

Cycleways are represented by a point halfway along each mapped cycleway and snapped
to the nearest suitable driving road; selecting Cycleways does not make the vehicle
route travel along the cycleway itself. The route map clusters POIs and distinguishes
visited stops from stops that did not fit or could not be reached.

Higher priority values only break ties after target-window status, POI count, and
duration. The itinerary summary reports elapsed and unused time so it is clear how
closely the tour fills its budget. The road loader derives a relative comfort penalty
from known OSM `surface` and `smoothness` tags. No crash history, live traffic, or
complete turn-restriction dataset is currently loaded, so these route costs must not
be interpreted as a safety guarantee.

Graphs can also supply non-negative `safety_cost_seconds` and
`comfort_cost_seconds` edge attributes. Turn restrictions can be supplied as
`graph.graph["prohibited_turns"]`, containing `(from_node, via_node, to_node)` tuples;
the road loader does not currently import restriction relations from OSM.

## Road network modes

Select City, Rural, or Highway when generating a route. Pyrosm downloads and caches
the place's OSM PBF extract, then the first attempt uses only the selected `highway`
classes. If an endpoint cannot be snapped or the selected network is disconnected,
Pyrosm downloads/crops the bounded route corridor and retries using only those same
selected classes. If those roads still cannot connect the route, planning fails
instead of silently adding roads from another mode.

- City: `living_street`, `residential`, `service`, `unclassified`, `tertiary`,
  `tertiary_link`, `secondary`, `secondary_link`, `primary`, and `primary_link`
- Rural: `unclassified`, `tertiary`, `tertiary_link`, `secondary`, `secondary_link`, `primary`, and `primary_link`
- Highway: `motorway`, `motorway_link`, `trunk`, and `trunk_link`

These are road-class presets, not geographic urban/rural detection. Some classes, such as `tertiary`, can occur in more than one setting and are shared by the City and Rural presets. Ad-hoc corridors are buffered by 2 km and limited to endpoint pairs within 75 km.

## Quick start

```bash
uv sync
uv run streamlit run app.py
```

Pyrosm locates regional extracts from Geofabrik, BBBike, or Movisda, downloads the relevant `.osm.pbf` files, and reuses cached downloads on later requests. Place-name lookup uses Pyrosm's Nominatim geocoder. An internet connection is required the first time a region is requested.

## Testing

```bash
uv run pytest
```

## Notes

- Pyrosm caches downloaded PBF extracts and cropped areas in its default data directory; Streamlit caches parsed city graphs during the app session.
- Edge identity operates direction-independently for physical street segments.
- Pattern scoring is intentionally heuristic and configurable.
