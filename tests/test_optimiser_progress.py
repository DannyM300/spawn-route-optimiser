from __future__ import annotations

import networkx as nx
from shapely.geometry import LineString

from spawn_route_optimiser.engine.models import PointOfInterest, RouteData
from spawn_route_optimiser.engine.mutations import (
    arc_swap_toward_uncovered,
    micro_loop_cleanup_candidates,
    reroute_backtracks,
)
from spawn_route_optimiser.engine.models import PointDistance
from spawn_route_optimiser.engine.optimiser import generate_route, improve_route


def test_improve_route_reports_real_progress_events() -> None:
    graph = nx.MultiGraph()
    coordinates = {
        1: (-2.1700, 53.3950),
        2: (-2.1685, 53.3950),
        3: (-2.1680, 53.3960),
        4: (-2.1695, 53.3965),
    }
    for node, (lon, lat) in coordinates.items():
        graph.add_node(node, x=lon, y=lat)
    for u, v in [(1, 2), (2, 3), (3, 4), (4, 1), (2, 4)]:
        geometry = LineString([coordinates[u], coordinates[v]])
        graph.add_edge(u, v, length=150.0, geometry=geometry)

    events: list[dict] = []
    result = improve_route(
        RouteData([coordinates[1], coordinates[2], coordinates[3]]),
        [PointOfInterest("v0", 53.3955, -2.1690)],
        graph=graph,
        max_runtime_s=5,
        max_iterations=1,
        progress_callback=events.append,
    )

    phases = [event["phase"] for event in events]
    assert "baseline" in phases
    assert "iteration" in phases
    assert phases[-1] == "complete"
    assert result.starting_score.total_points == 1
    assert result.accepted_mutations >= 0


def test_generated_route_obeys_hard_distance_and_overlap_limits() -> None:
    graph = nx.MultiGraph()
    coordinates = {
        1: (-2.1700, 53.3950),
        2: (-2.1685, 53.3950),
        3: (-2.1678, 53.3958),
        4: (-2.1688, 53.3967),
        5: (-2.1702, 53.3962),
    }
    for node, (lon, lat) in coordinates.items():
        graph.add_node(node, x=lon, y=lat)
    for u, v in [(1, 2), (2, 3), (3, 4), (4, 5), (5, 1)]:
        graph.add_edge(
            u,
            v,
            length=100.0,
            geometry=LineString([coordinates[u], coordinates[v]]),
        )

    result = generate_route(
        [PointOfInterest("v0", 53.3958, -2.1690)],
        target_distance_km=0.57,
        graph=graph,
        max_runtime_s=5,
        max_iterations=2,
        benchmark_route=RouteData(
            [coordinates[1], coordinates[2], coordinates[3], coordinates[4]]
        ),
    )

    assert result.score.distance_km <= 0.57 * 1.20
    assert result.score.overlap_ratio <= 0.20
    assert result.route.coordinates[0] == result.route.coordinates[-1]
    assert result.benchmark_score is not None
    assert result.debug_data is not None
    assert "top_seed_segments" in result.debug_data
    assert "benchmark_comparison" in result.debug_data


def test_micro_loop_cleanup_removes_closed_excursion_on_graph() -> None:
    graph = nx.MultiGraph()
    for node in range(1, 5):
        graph.add_node(node, x=float(node), y=0.0)
    graph.add_edge(1, 2, length=100)
    graph.add_edge(2, 3, length=75)
    graph.add_edge(2, 4, length=100)

    candidates = micro_loop_cleanup_candidates(graph, [1, 2, 3, 2, 4])

    assert [1, 2, 4] in candidates


def test_reroute_backtracks_replaces_doubled_return_with_parallel_road() -> None:
    import random

    graph = nx.MultiGraph()
    for node in "CAxByD":
        graph.add_node(node, x=0.0, y=0.0)
    for u, v in [("C", "A"), ("A", "x"), ("x", "B"), ("A", "y"), ("y", "B"), ("A", "D")]:
        graph.add_edge(u, v, length=100.0)

    # Route walks out C->A->x->B then retraces B->x->A before continuing to D.
    candidates = reroute_backtracks(
        graph, ["C", "A", "x", "B", "x", "A", "D"], random.Random(0)
    )

    # The doubled-back 'x' return leg is replaced by the parallel 'y' road.
    assert ["C", "A", "x", "B", "y", "A", "D"] in candidates


def test_reroute_backtracks_handles_a_loop_at_the_tip() -> None:
    import random

    graph = nx.MultiGraph()
    for node in "CAxBpqzD":
        graph.add_node(node, x=0.0, y=0.0)
    # Out C->A->x->B, a loop B->p->q->B at the tip, then retrace B->x->A.
    # 'z' is a parallel road back from B to A.
    for u, v in [
        ("C", "A"), ("A", "x"), ("x", "B"), ("B", "p"), ("p", "q"),
        ("q", "B"), ("B", "z"), ("z", "A"), ("A", "D"),
    ]:
        graph.add_edge(u, v, length=100.0)

    candidates = reroute_backtracks(
        graph, ["C", "A", "x", "B", "p", "q", "B", "x", "A", "D"], random.Random(0)
    )

    # The tip loop (p, q) is preserved; only the retraced return leg is rerouted.
    assert ["C", "A", "x", "B", "p", "q", "B", "z", "A", "D"] in candidates


def test_two_opt_reconnect_yields_walkable_closed_loops() -> None:
    import math
    import random

    from spawn_route_optimiser.engine.mutations import two_opt_reconnect

    graph = nx.MultiGraph()
    coords = {}
    for r in range(5):
        for c in range(5):
            coords[(r, c)] = (-2.17 + c * 0.0015, 53.40 + r * 0.0015)
            graph.add_node((r, c), x=coords[(r, c)][0], y=coords[(r, c)][1])
    for r in range(5):
        for c in range(5):
            for dr, dc in ((0, 1), (1, 0)):
                rr, cc = r + dr, c + dc
                if rr < 5 and cc < 5:
                    (x1, y1), (x2, y2) = coords[(r, c)], coords[(rr, cc)]
                    graph.add_edge(
                        (r, c), (rr, cc),
                        length=math.hypot((x2 - x1) * 66000, (y2 - y1) * 111320),
                    )
    route = [
        (0, 0), (0, 1), (1, 1), (1, 2), (0, 2), (0, 3), (1, 3), (1, 4), (2, 4),
        (2, 3), (3, 3), (3, 4), (4, 4), (4, 3), (4, 2), (3, 2), (3, 1), (4, 1),
        (4, 0), (3, 0), (2, 0), (1, 0), (0, 0),
    ]

    candidates = two_opt_reconnect(graph, route, random.Random(1), max_candidates=5)

    assert candidates
    for candidate in candidates:
        assert candidate[0] == candidate[-1]  # closed
        # every consecutive pair is a real walkable edge
        assert all(
            graph.has_edge(candidate[k], candidate[k + 1])
            for k in range(len(candidate) - 1)
        )


def test_arc_swap_reaches_a_far_uncovered_cluster() -> None:
    import random

    graph = nx.MultiGraph()
    # Octagon loop 1..8, plus a corridor 3->9->10 to a far cluster at node 10.
    coords = {
        1: (-2.1700, 53.3950),
        2: (-2.1690, 53.3950),
        3: (-2.1685, 53.3958),
        4: (-2.1690, 53.3966),
        5: (-2.1700, 53.3970),
        6: (-2.1710, 53.3966),
        7: (-2.1715, 53.3958),
        8: (-2.1710, 53.3950),
        9: (-2.1670, 53.3958),
        10: (-2.1655, 53.3958),
    }
    for node, (lon, lat) in coords.items():
        graph.add_node(node, x=lon, y=lat)
    loop = [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 1)]
    for u, v in loop + [(3, 9), (9, 10)]:
        graph.add_edge(u, v, length=150.0)

    route = [1, 2, 3, 4, 5, 6, 7, 8, 1]
    # A dense block of uncovered spawns out at the far cluster (node 10).
    missed = [
        PointDistance(f"m{i}", 53.3958, -2.1655, 10.0, "red", False) for i in range(30)
    ]

    candidates = arc_swap_toward_uncovered(
        graph, route, missed, random.Random(0), spans=(2, 3)
    )

    assert candidates, "arc swap should produce at least one candidate"
    assert any(10 in candidate for candidate in candidates)


def test_merge_clusters_builds_a_route_spanning_both_loops() -> None:
    from spawn_route_optimiser.engine.optimiser import _merge_clusters
    from spawn_route_optimiser.engine.osm_graph import path_length_m
    from spawn_route_optimiser.engine.road_search import EdgeCoverageIndex

    coords = {
        "a1": (-2.1700, 53.3950), "a2": (-2.1690, 53.3950),
        "a3": (-2.1690, 53.3960), "a4": (-2.1700, 53.3960),
        "b1": (-2.1660, 53.3950), "b2": (-2.1650, 53.3950),
        "b3": (-2.1650, 53.3960), "b4": (-2.1660, 53.3960),
    }
    graph = nx.MultiGraph()
    for node, (lon, lat) in coords.items():
        graph.add_node(node, x=lon, y=lat)
    a_edges = [("a1", "a2"), ("a2", "a3"), ("a3", "a4"), ("a4", "a1")]
    b_edges = [("b1", "b2"), ("b2", "b3"), ("b3", "b4"), ("b4", "b1")]
    for u, v in a_edges + b_edges:
        graph.add_edge(u, v, length=100.0)
    graph.add_edge("a2", "b1", length=200.0)  # the only bridge between clusters
    edge_points = {frozenset(e): frozenset({i}) for i, e in enumerate(a_edges + b_edges)}
    edge_lengths = {frozenset(e): 100.0 for e in a_edges + b_edges}
    edge_lengths[frozenset(("a2", "b1"))] = 200.0
    edge_points[frozenset(("a2", "b1"))] = frozenset()
    coverage = EdgeCoverageIndex(edge_points, edge_lengths, {})

    merged = _merge_clusters(
        graph, coverage, ["a1", "a2", "a3", "a4", "a1"],
        ["b1", "b2", "b3", "b4", "b1"], 10000.0,
    )

    assert merged is not None
    assert merged[0] == merged[-1]  # closed loop
    assert set(merged) & {"a1", "a2", "a3", "a4"}  # covers cluster A
    assert set(merged) & {"b1", "b2", "b3", "b4"}  # and cluster B
    assert path_length_m(graph, merged) <= 10000.0


def test_improve_allows_incremental_shortening_while_baseline_is_over_target() -> None:
    graph = nx.MultiGraph()
    coordinates = {
        1: (-2.1700, 53.3950),
        2: (-2.1685, 53.3950),
        3: (-2.1685, 53.3960),
        4: (-2.1670, 53.3950),
    }
    for node, (lon, lat) in coordinates.items():
        graph.add_node(node, x=lon, y=lat)
    for u, v in [(1, 2), (2, 3), (2, 4)]:
        graph.add_edge(
            u,
            v,
            length=100,
            geometry=LineString([coordinates[u], coordinates[v]]),
        )

    result = improve_route(
        RouteData(
            [
                coordinates[1],
                coordinates[2],
                coordinates[3],
                coordinates[2],
                coordinates[4],
            ]
        ),
        [PointOfInterest("v0", 53.3950, -2.1690)],
        target_distance_km=0.1,
        graph=graph,
        max_runtime_s=5,
        max_iterations=1,
    )

    assert result.starting_score.distance_km > 0.11
    assert result.score.distance_km < result.starting_score.distance_km
    assert result.accepted_mutations == 1
    assert result.candidates_tested >= 1
