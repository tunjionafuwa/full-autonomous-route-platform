import networkx as nx
import pytest

from city_route.geometry.angles import turn_angle_degrees
from city_route.geometry.patterns import RoutePatternScorer


def test_rectangular_route_scores_higher_than_zigzag():
    graph = nx.Graph()
    graph.add_weighted_edges_from([
        ("A", "B", 1),
        ("B", "C", 1),
        ("C", "D", 1),
        ("D", "A", 1),
        ("B", "E", 1),
        ("E", "F", 1),
        ("F", "C", 1),
        ("A", "G", 1),
        ("G", "H", 1),
        ("H", "D", 1),
    ])
    coords = {
        "A": (0.0, 0.0),
        "B": (0.0, 1.0),
        "C": (1.0, 1.0),
        "D": (1.0, 0.0),
        "E": (0.0, 2.0),
        "F": (1.0, 2.0),
        "G": (-1.0, 0.0),
        "H": (-1.0, 1.0),
    }
    for node, (x, y) in coords.items():
        graph.nodes[node]["x"] = x
        graph.nodes[node]["y"] = y

    square_nodes = ["A", "B", "C", "D", "A"]
    zigzag_nodes = ["A", "B", "E", "F", "C", "D", "A"]
    scorer = RoutePatternScorer()
    square_score = scorer.score(square_nodes, graph)
    zigzag_score = scorer.score(zigzag_nodes, graph)
    assert square_score > zigzag_score


@pytest.mark.parametrize(
    ("incoming", "outgoing", "expected"),
    [
        ((1.0, 0.0), (1.0, 0.0), 0.0),
        ((1.0, 0.0), (0.0, 1.0), 90.0),
        ((1.0, 0.0), (-1.0, 0.0), 180.0),
    ],
)
def test_turn_angle_preserves_heading_change(incoming, outgoing, expected):
    assert turn_angle_degrees(incoming, outgoing) == pytest.approx(expected)


def test_pattern_scorer_uses_forward_heading_for_straight_segments():
    graph = nx.Graph()
    graph.add_nodes_from(
        [
            ("A", {"x": 0.0, "y": 0.0}),
            ("B", {"x": 1.0, "y": 0.0}),
            ("C", {"x": 2.0, "y": 0.0}),
        ]
    )
    scorer = RoutePatternScorer()

    assert scorer._angle(1.0, 0.0, 1.0, 0.0) == pytest.approx(0.0)
    assert scorer.score(["A", "B", "C"], graph) == 0.0
