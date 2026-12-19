import random

from city_route.models.tour import PointOfInterest
from city_route.routing.poi_sampling import (
    MAX_ROUTE_POI_CANDIDATES,
    sample_route_pois,
)


def test_route_poi_sampling_limits_combined_categories_and_preserves_omitted():
    pois = [
        PointOfInterest(
            f"POI {index}",
            index,
            category="Schools" if index % 2 == 0 else "Parks",
        )
        for index in range(MAX_ROUTE_POI_CANDIDATES + 50)
    ]

    selected, omitted = sample_route_pois(pois, rng=random.Random(23))
    selected_names = {poi.name for poi in selected}
    omitted_names = {poi.name for poi in omitted}

    assert len(selected) == MAX_ROUTE_POI_CANDIDATES
    assert len(omitted) == 50
    assert selected_names.isdisjoint(omitted_names)
    assert selected_names | omitted_names == {poi.name for poi in pois}
    assert selected_names != {poi.name for poi in pois[:MAX_ROUTE_POI_CANDIDATES]}


def test_route_poi_sampling_keeps_all_pois_when_under_the_limit():
    pois = [PointOfInterest(f"POI {index}", index) for index in range(10)]

    selected, omitted = sample_route_pois(pois, rng=random.Random(23))

    assert selected == pois
    assert omitted == []
