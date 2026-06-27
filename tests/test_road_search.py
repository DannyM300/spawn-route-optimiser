from __future__ import annotations

import networkx as nx
from shapely.geometry import LineString

from spawn_route_optimiser.engine.road_search import (
    EdgeCoverageIndex,
    ranked_coverage_seeds,
    top_seed_segments,
)


def test_tiny_osm_fragments_are_not_seed_candidates() -> None:
    graph = nx.MultiGraph()
    graph.add_node(1, x=-2.1700, y=53.3950)
    graph.add_node(2, x=-2.1699, y=53.3950)
    graph.add_node(3, x=-2.1680, y=53.3950)
    graph.add_edge(
        1,
        2,
        length=1.0,
        geometry=LineString([(-2.1700, 53.3950), (-2.1699, 53.3950)]),
    )
    graph.add_edge(
        2,
        3,
        length=20.0,
        name="Useful road",
        geometry=LineString([(-2.1699, 53.3950), (-2.1680, 53.3950)]),
    )
    coverage = EdgeCoverageIndex(
        edge_points={
            frozenset((1, 2)): frozenset(range(100)),
            frozenset((2, 3)): frozenset(range(10)),
        },
        edge_lengths={
            frozenset((1, 2)): 1.0,
            frozenset((2, 3)): 20.0,
        },
        node_points={},
    )

    seeds = top_seed_segments(graph, coverage)

    assert len(seeds) == 1
    assert seeds[0]["road_name"] == "Useful road"


def test_unnamed_ways_are_labelled_by_highway_type() -> None:
    graph = nx.MultiGraph()
    graph.add_node(1, x=-2.1700, y=53.3950)
    graph.add_node(2, x=-2.1680, y=53.3950)
    graph.add_edge(
        1,
        2,
        length=40.0,
        highway="footway",
        geometry=LineString([(-2.1700, 53.3950), (-2.1680, 53.3950)]),
    )
    coverage = EdgeCoverageIndex(
        edge_points={frozenset((1, 2)): frozenset(range(5))},
        edge_lengths={frozenset((1, 2)): 40.0},
        node_points={},
    )

    seeds = top_seed_segments(graph, coverage)

    assert seeds[0]["road_name"] == "Unnamed footway"


def test_seeds_rank_by_neighbourhood_density_not_edge_length() -> None:
    graph = nx.MultiGraph()
    coords = {
        1: (-2.1700, 53.3950),  # dense intersection
        2: (-2.1699, 53.3950),  # short alley off node 1
        3: (-2.1500, 53.3950),  # far, low-density node
    }
    for node, (lon, lat) in coords.items():
        graph.add_node(node, x=lon, y=lat)
    graph.add_edge(1, 2, length=1.0)
    graph.add_edge(1, 3, length=300.0)
    coverage = EdgeCoverageIndex(
        edge_points={},
        edge_lengths={frozenset((1, 2)): 1.0, frozenset((1, 3)): 300.0},
        node_points={
            1: frozenset(range(50)),
            2: frozenset(range(50)),
            3: frozenset(range(3)),
        },
    )

    seeds = ranked_coverage_seeds(graph, coverage, limit=3, separation_m=50.0)

    # The dense node ranks first; the sparse far node ranks last.
    assert seeds[0] == 1
    assert seeds[-1] == 3
