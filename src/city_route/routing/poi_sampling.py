from __future__ import annotations

import random
from collections.abc import Sequence

from city_route.models.tour import PointOfInterest

MAX_ROUTE_POI_CANDIDATES = 200


def sample_route_pois(
    pois: Sequence[PointOfInterest],
    rng: random.Random | None = None,
) -> tuple[list[PointOfInterest], list[PointOfInterest]]:
    if len(pois) <= MAX_ROUTE_POI_CANDIDATES:
        return list(pois), []

    sampler = rng or random.Random()
    selected_indexes = set(
        sampler.sample(range(len(pois)), MAX_ROUTE_POI_CANDIDATES)
    )
    selected = [poi for index, poi in enumerate(pois) if index in selected_indexes]
    omitted = [poi for index, poi in enumerate(pois) if index not in selected_indexes]
    return selected, omitted
