# Routing implementation report

## Application flow

The Streamlit planner loads an OpenStreetMap road graph, filters it to the
selected road mode, snaps endpoints and optional points of interest (POIs), and
calls `TourOptimizer`, which is also used by `debug_route.py`.

## Route objectives and guarantees

- The requested duration is a hard upper bound, and routes below the configured
  target-duration minimum are rejected.
- CP-SAT selects one continuous route between the endpoints for smaller models;
  larger models use duration-filling waypoints joined by turn-aware A* legs.
  Matching endpoints produce a closed loop.
- A route is feasible only when its driving duration is between 95% and 100% of
  the requested duration; shorter routes are rejected. Within that range, the
  optimizer maximizes POIs, then reduces physical-edge reuse and applies
  route-quality tie-breaks.
- Reverse travel over the same physical OSM edge counts as reuse. Reuse is
  permitted up to the configured per-edge limit when enabled.
- The waypoint planner, bounded heuristic, and shortest-path fallback are
  accepted only when they meet the target-duration range. Waypoint POI selection
  is greedy and may not be globally optimal.
- Route distance and driving time in the app are recalculated from the selected
  keyed road edges. The map labels selected POIs as visited and other loaded
  POIs as not visited. Up to 200 POIs are randomly sampled across all selected
  categories for route planning; unsampled POIs remain visible as not visited.

## Network and data handling

Graph preprocessing preserves OSM edge keys and one-way direction. Recovery
graphs remain restricted to the selected road classes and are pruned to the
endpoint-relevant directed network when a path exists. POIs more than 500 m
from the selected road network are not considered visitable. Missing or
unparseable speed limits use the estimated default speed and are marked as
estimated.

Travel times are estimates derived from road lengths and speed tags; they do
not include live traffic or time spent stopped at POIs. OSM comfort and safety
costs are heuristic and are not safety guarantees. CP-SAT and waypoint searches
are bounded, so a feasible result is not necessarily globally optimal.

## Validation

Run the automated suite with:

```bash
uv run --locked pytest
```

Latest verification: **90 tests passed**. Python compilation, `uv lock --check`,
and `git diff --check` also passed.

The `validate_travel_time.py` script checks sample edge calculations and
aggregates each route edge once; it requires access to the configured OSM data
provider and is not part of the offline test suite.
