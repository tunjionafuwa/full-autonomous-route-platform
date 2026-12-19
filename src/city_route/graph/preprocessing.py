from __future__ import annotations

import networkx as nx


def prepare_graph(
    graph: nx.Graph | nx.DiGraph | nx.MultiGraph | nx.MultiDiGraph,
) -> nx.MultiDiGraph:
    """Normalize a graph for routing with direction-aware edge metadata."""
    if isinstance(graph, nx.MultiDiGraph):
        return graph

    converted = nx.MultiDiGraph()
    converted.graph.update(graph.graph)
    converted.add_nodes_from(
        (node, dict(data)) for node, data in graph.nodes(data=True)
    )

    if graph.is_multigraph():
        for u, v, key, data in graph.edges(keys=True, data=True):
            converted.add_edge(u, v, key=key, **dict(data))
            if not graph.is_directed() and u != v:
                converted.add_edge(v, u, key=key, **dict(data))
    else:
        for u, v, data in graph.edges(data=True):
            converted.add_edge(u, v, **dict(data))
            if not graph.is_directed() and u != v:
                converted.add_edge(v, u, **dict(data))

    return converted
