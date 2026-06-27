from __future__ import annotations

import networkx as nx
from shapely.geometry import LineString

from spawn_route_optimiser.engine.geometry import graph_route_coordinates


def test_graph_route_uses_osm_edge_geometry() -> None:
    graph = nx.MultiGraph()
    graph.add_node(1, x=-2.17, y=53.395)
    graph.add_node(2, x=-2.168, y=53.395)
    curve = LineString([(-2.17, 53.395), (-2.169, 53.396), (-2.168, 53.395)])
    graph.add_edge(1, 2, length=250, geometry=curve)

    coordinates = graph_route_coordinates(graph, [1, 2])

    assert coordinates == list(curve.coords)
