from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import networkx as nx
from shapely.geometry import LineString, Point
from shapely.strtree import STRtree

from .geometry import graph_route_coordinates
from .models import PointOfInterest
from .osm_graph import path_length_m


EdgeId = frozenset[Any]


@dataclass
class EdgeCoverageIndex:
    edge_points: dict[EdgeId, frozenset[int]]
    edge_lengths: dict[EdgeId, float]
    node_points: dict[Any, frozenset[int]]

    def path_points(self, nodes: list[Any]) -> set[int]:
        covered: set[int] = set()
        for u, v in zip(nodes, nodes[1:]):
            covered.update(self.edge_points.get(frozenset((u, v)), ()))
        return covered

    def path_overlap_ratio(self, nodes: list[Any]) -> float:
        total = 0.0
        unique = 0.0
        seen: set[EdgeId] = set()
        for u, v in zip(nodes, nodes[1:]):
            edge = frozenset((u, v))
            length = self.edge_lengths.get(edge, 0.0)
            total += length
            if edge not in seen:
                unique += length
                seen.add(edge)
        return 0.0 if total == 0 else max(0.0, 1.0 - unique / total)


def ranked_coverage_seeds(
    graph: nx.MultiGraph,
    coverage: EdgeCoverageIndex,
    *,
    limit: int = 200,
    separation_m: float = 120.0,
) -> list[Any]:
    """Return high-density OSM nodes suitable for random loop starts.

    Nodes are ranked by the number of unique spawn points reachable from their
    incident edges (a length-independent measure of local density) rather than
    by coverage-per-metre, which rewards trivially short connector fragments.
    Results are spatially spread so the seeds describe genuine density peaks
    instead of clustering on a handful of adjacent intersections.
    """

    ranked = sorted(
        graph.nodes,
        key=lambda node: len(coverage.node_points.get(node, ())),
        reverse=True,
    )
    spread = _spread_starts(graph, ranked, limit, separation_m=separation_m)
    return spread or ranked[:limit]


def top_seed_segments(
    graph: nx.MultiGraph,
    coverage: EdgeCoverageIndex,
    *,
    limit: int = 20,
    minimum_seed_length_m: float = 15.0,
) -> list[dict[str, Any]]:
    """Describe OSM edges ranked only by actual buffered point coverage/metre."""

    segments: list[dict[str, Any]] = []
    for edge_id, point_ids in coverage.edge_points.items():
        nodes = list(edge_id)
        if len(nodes) != 2:
            continue
        u, v = nodes
        length = coverage.edge_lengths.get(edge_id, 0.0)
        # Tiny OSM connector fragments have a full 80 m endpoint buffer but
        # near-zero length, producing meaningless points/metre values.
        # They remain routable; they are only excluded as starting seeds.
        if length < minimum_seed_length_m:
            continue
        edge_map = graph.get_edge_data(u, v) or {}
        edge = min(
            edge_map.values(),
            key=lambda data: float(data.get("length", math.inf)),
            default={},
        )
        name = edge.get("name")
        if isinstance(name, list):
            name = " / ".join(str(value) for value in name)
        if not name:
            # Many walkable ways (footpaths, alleys, service roads) genuinely
            # have no OSM name; label them by type so the list is informative
            # instead of a wall of identical "Unnamed road" entries.
            highway = edge.get("highway")
            if isinstance(highway, list):
                highway = highway[0] if highway else None
            name = (
                f"Unnamed {str(highway).replace('_', ' ')}"
                if highway
                else "Unnamed road"
            )
        coordinates = graph_route_coordinates(graph, [u, v])
        midpoint = coordinates[len(coordinates) // 2]
        segments.append(
            {
                "u": u,
                "v": v,
                "covered_points": len(point_ids),
                "edge_length_m": round(length, 2),
                "covered_per_m": round(len(point_ids) / length, 6),
                "lat": round(float(midpoint[1]), 7),
                "lon": round(float(midpoint[0]), 7),
                "road_name": str(name),
                "coordinates": [
                    [round(float(lon), 7), round(float(lat), 7)]
                    for lon, lat in coordinates
                ],
            }
        )
    segments.sort(
        key=lambda item: (item["covered_per_m"], item["covered_points"]),
        reverse=True,
    )
    return segments[:limit]


def random_road_loop(
    graph: nx.MultiGraph,
    coverage: EdgeCoverageIndex,
    start: Any,
    distance_budget_m: float,
    rng: random.Random,
    *,
    minimum_ratio: float = 0.75,
    max_overlap: float = 0.20,
    max_steps: int = 500,
) -> list[Any] | None:
    """Sample a density-biased walk and close it using an OSM shortest path."""

    try:
        return_distances = nx.single_source_dijkstra_path_length(
            graph, start, cutoff=distance_budget_m, weight="length"
        )
    except nx.NetworkXNoPath:
        return None
    route = [start]
    used_edges: set[EdgeId] = set()
    collected: set[int] = set(coverage.edge_points.get(frozenset((start, start)), ()))
    open_length = 0.0
    current = start
    for _ in range(max_steps):
        closed_length = open_length + float(return_distances.get(current, math.inf))
        if (
            closed_length >= distance_budget_m * minimum_ratio
            and rng.random() < 0.22
        ):
            break
        choices: list[tuple[Any, float, float]] = []
        for neighbor in graph.neighbors(current):
            edge_id = frozenset((current, neighbor))
            edge_length = coverage.edge_lengths.get(edge_id, math.inf)
            return_length = float(return_distances.get(neighbor, math.inf))
            projected_length = open_length + edge_length + return_length
            if projected_length > distance_budget_m:
                continue
            # Weight by *marginal* unseen spawns, not the raw per-edge count, so
            # a spawn shared by several short edges around one junction does not
            # get counted once per edge and lure the walk into dense connector
            # meshes. This keeps the bias aligned with unique coverage.
            new_points = len(coverage.edge_points.get(edge_id, frozenset()) - collected)
            novelty = 0.08 if edge_id in used_edges else 1.0
            # Density bias with enough random weight to create diverse loops.
            weight = novelty * (1.0 + new_points) ** 1.35
            choices.append((neighbor, edge_length, weight))
        if not choices:
            break
        neighbor, edge_length, _ = rng.choices(
            choices, weights=[choice[2] for choice in choices], k=1
        )[0]
        chosen_edge = frozenset((current, neighbor))
        used_edges.add(chosen_edge)
        collected.update(coverage.edge_points.get(chosen_edge, ()))
        route.append(neighbor)
        open_length += edge_length
        current = neighbor
        if current == start and open_length >= distance_budget_m * minimum_ratio:
            break
    if current != start:
        try:
            home = nx.shortest_path(graph, current, start, weight="length")
        except nx.NetworkXNoPath:
            return None
        route.extend(home[1:])
    if (
        len(route) < 4
        or route[0] != route[-1]
        or path_length_m(graph, route) > distance_budget_m
        or path_length_m(graph, route) < distance_budget_m * minimum_ratio
        or coverage.path_overlap_ratio(route) > max_overlap
    ):
        return None
    return route


def greedy_coverage_loop(
    graph: nx.MultiGraph,
    coverage: EdgeCoverageIndex,
    start: Any,
    distance_budget_m: float,
    *,
    minimum_ratio: float = 0.75,
    max_overlap: float = 0.20,
    max_steps: int = 600,
) -> list[Any] | None:
    """Build a loop by always stepping onto the road with the most new coverage.

    This is the deterministic, greedy cousin of :func:`random_road_loop`: at each
    step it takes the neighbour adding the most *unseen* spawns per metre (while
    still able to close within budget), giving a strong near-maximal-coverage
    seed for the search to refine rather than a random one.
    """

    try:
        return_distances = nx.single_source_dijkstra_path_length(
            graph, start, cutoff=distance_budget_m, weight="length"
        )
    except nx.NetworkXNoPath:
        return None
    route = [start]
    used_edges: set[EdgeId] = set()
    collected: set[int] = set(coverage.node_points.get(start, ()))
    open_length = 0.0
    current = start
    for _ in range(max_steps):
        closed_length = open_length + float(return_distances.get(current, math.inf))
        best: tuple[Any, float, EdgeId, int] | None = None
        best_key: tuple[bool, float, float] | None = None
        for neighbor in graph.neighbors(current):
            edge_id = frozenset((current, neighbor))
            edge_length = coverage.edge_lengths.get(edge_id, math.inf)
            return_length = float(return_distances.get(neighbor, math.inf))
            if open_length + edge_length + return_length > distance_budget_m:
                continue
            new_points = len(coverage.edge_points.get(edge_id, frozenset()) - collected)
            density = new_points / max(edge_length, 1.0)
            # Prefer un-walked roads, then most new coverage per metre.
            key = (edge_id not in used_edges, density, -edge_length)
            if best_key is None or key > best_key:
                best_key, best = key, (neighbor, edge_length, edge_id, new_points)
        if best is None:
            break
        neighbor, edge_length, edge_id, new_points = best
        # Once past the minimum length, stop as soon as the best step adds nothing.
        if new_points == 0 and closed_length >= distance_budget_m * minimum_ratio:
            break
        used_edges.add(edge_id)
        collected.update(coverage.edge_points.get(edge_id, ()))
        route.append(neighbor)
        open_length += edge_length
        current = neighbor
        if current == start and open_length >= distance_budget_m * minimum_ratio:
            break
    if current != start:
        try:
            home = nx.shortest_path(graph, current, start, weight="length")
        except nx.NetworkXNoPath:
            return None
        route.extend(home[1:])
    if (
        len(route) < 4
        or route[0] != route[-1]
        or path_length_m(graph, route) > distance_budget_m
        or path_length_m(graph, route) < distance_budget_m * minimum_ratio
        or coverage.path_overlap_ratio(route) > max_overlap
    ):
        return None
    return route


def coverage_edge_tour(
    graph: nx.MultiGraph,
    coverage: EdgeCoverageIndex,
    distance_budget_m: float,
    *,
    candidate_pool: int = 140,
    reuse_penalty: float = 4.0,
    max_overlap: float = 0.20,
    rng: random.Random | None = None,
    top_k: int = 5,
) -> list[Any] | None:
    """Build a route by stringing together the highest-value roads.

    This is the "pick the best roads, then connect them by different roads"
    construction (a prize-collecting rural-postman heuristic). Roads are chosen
    from a pool of the highest *absolute* coverage edges, then added one at a
    time by **marginal new spawns per metre walked to reach them** — so trivially
    short fragments (whose 80 m buffer inflates raw spawns/metre) do not win, and
    big arterials do. Connectors prefer un-walked roads (``reuse_penalty``), so
    the loop closes by a different street and overlap stays low. Because the best
    roads are selected globally, the route naturally spans every dense area.
    """

    ranked = sorted(
        (
            (len(pts), edge_id)
            for edge_id, pts in coverage.edge_points.items()
            if len(edge_id) == 2 and pts and coverage.edge_lengths.get(edge_id, 0.0) > 0
        ),
        key=lambda item: item[0],
        reverse=True,
    )
    if not ranked:
        return None
    remaining = [edge_id for _, edge_id in ranked[:candidate_pool]]
    simple = nx.Graph()
    for u, v, data in graph.edges(data=True):
        length = float(data.get("length", 1.0))
        if not simple.has_edge(u, v) or length < simple[u][v]["length"]:
            simple.add_edge(u, v, length=length)
    mean_lat = sum(float(graph.nodes[n]["y"]) for n in simple.nodes) / max(
        1, simple.number_of_nodes()
    )
    lon_scale = 111_320 * math.cos(math.radians(mean_lat))

    def euclid(a: Any, b: Any) -> float:
        da, db = graph.nodes[a], graph.nodes[b]
        return math.hypot(
            (float(da["x"]) - float(db["x"])) * lon_scale,
            (float(da["y"]) - float(db["y"])) * 111_320,
        )

    used_edges: set[EdgeId] = set()

    def connector_weight(a: Any, b: Any, _data: dict) -> float:
        base = simple[a][b]["length"]
        return base * (reuse_penalty if frozenset((a, b)) in used_edges else 1.0)

    # Deterministic run starts from the single best road; randomised runs start
    # from one of the top roads, giving genuinely different loop shapes.
    first_index = 0 if rng is None else rng.randrange(min(top_k, len(remaining)))
    first = remaining.pop(first_index)
    start_node, current = tuple(first)
    route = [start_node, current]
    collected: set[int] = set(coverage.edge_points.get(first, ()))
    used_edges.add(first)
    length = coverage.edge_lengths.get(first, 0.0)
    while remaining:
        scored: list[tuple[float, EdgeId, Any, Any]] = []
        for edge_id in remaining:
            a, b = tuple(edge_id)
            new_points = len(coverage.edge_points.get(edge_id, frozenset()) - collected)
            if new_points <= 0:
                continue
            reach_a, reach_b = euclid(current, a), euclid(current, b)
            entry, exit_node = (a, b) if reach_a <= reach_b else (b, a)
            reach = min(reach_a, reach_b) + coverage.edge_lengths.get(edge_id, 0.0)
            scored.append((new_points / max(reach, 1.0), edge_id, entry, exit_node))
        if not scored:
            break
        if rng is None:
            _, best_edge, entry, exit_node = max(scored, key=lambda item: item[0])
        else:
            # Weighted pick among the top few by catches-per-metre, for variety.
            scored.sort(key=lambda item: item[0], reverse=True)
            pool = scored[:top_k]
            _, best_edge, entry, exit_node = rng.choices(
                pool, weights=[item[0] for item in pool], k=1
            )[0]
        remaining.remove(best_edge)
        try:
            connector = nx.shortest_path(simple, current, entry, weight=connector_weight)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            continue
        added = _simple_path_length(simple, connector) + coverage.edge_lengths.get(
            best_edge, 0.0
        )
        if length + added + euclid(exit_node, start_node) > distance_budget_m:
            continue
        for u, v in zip(connector, connector[1:]):
            collected.update(coverage.edge_points.get(frozenset((u, v)), ()))
            used_edges.add(frozenset((u, v)))
        route.extend(connector[1:])
        if route[-1] != entry:
            route.append(entry)
        route.append(exit_node)
        collected.update(coverage.edge_points.get(best_edge, ()))
        used_edges.add(best_edge)
        length += added
        current = exit_node
    if current != start_node:
        try:
            home = nx.shortest_path(simple, current, start_node, weight=connector_weight)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None
        route.extend(home[1:])
    if (
        len(route) < 4
        or route[0] != route[-1]
        or path_length_m(graph, route) > distance_budget_m
        or coverage.path_overlap_ratio(route) > max_overlap
    ):
        return None
    return route


def _simple_path_length(simple: nx.Graph, nodes: list[Any]) -> float:
    return sum(
        simple[u][v]["length"]
        for u, v in zip(nodes, nodes[1:])
        if simple.has_edge(u, v)
    )


def coverage_cycle_seeds(
    graph: nx.MultiGraph,
    coverage: EdgeCoverageIndex,
    distance_budget_m: float,
    *,
    center_count: int = 20,
    result_count: int = 30,
    max_overlap: float = 0.20,
) -> list[list[Any]]:
    """Return strong deterministic OSM cycles ranked by unique edge coverage."""

    ranked_nodes = sorted(
        graph.nodes,
        key=lambda node: len(coverage.node_points.get(node, ())),
        reverse=True,
    )
    centers = _spread_starts(graph, ranked_nodes, center_count, separation_m=220)
    simple_graph = nx.Graph(graph)
    seen: set[frozenset[Any]] = set()
    candidates: list[tuple[tuple[int, float, float], list[Any]]] = []
    for center in centers:
        ego = nx.ego_graph(
            simple_graph,
            center,
            radius=max(500.0, distance_budget_m / 2),
            distance="length",
        )
        for cycle in nx.cycle_basis(ego, root=center):
            if len(cycle) < 3:
                continue
            signature = frozenset(cycle)
            if signature in seen:
                continue
            seen.add(signature)
            closed = cycle + [cycle[0]]
            length = path_length_m(graph, closed)
            if length > distance_budget_m:
                continue
            overlap = coverage.path_overlap_ratio(closed)
            if overlap > max_overlap:
                continue
            candidates.append(
                (
                    (
                        len(coverage.path_points(closed)),
                        -overlap,
                        length / distance_budget_m,
                    ),
                    closed,
                )
            )
    candidates.sort(key=lambda item: item[0], reverse=True)
    return [route for _, route in candidates[:result_count]]


def build_edge_coverage_index(
    graph: nx.MultiGraph,
    points: list[PointOfInterest],
    radius_m: float,
) -> EdgeCoverageIndex:
    """Precompute the unique spawn points reachable from every OSM edge."""

    mean_lat = sum(point.lat for point in points) / len(points)
    x_scale = 111_320 * math.cos(math.radians(mean_lat))
    y_scale = 111_320
    point_geometries = [
        Point(point.lon * x_scale, point.lat * y_scale) for point in points
    ]
    tree = STRtree(point_geometries)
    edge_points: dict[EdgeId, frozenset[int]] = {}
    edge_lengths: dict[EdgeId, float] = {}
    node_sets: dict[Any, set[int]] = {node: set() for node in graph.nodes}
    for u, v in graph.edges():
        edge_id = frozenset((u, v))
        if edge_id in edge_points:
            continue
        coordinates = graph_route_coordinates(graph, [u, v])
        line = LineString(
            [(lon * x_scale, lat * y_scale) for lon, lat in coordinates]
        )
        candidate_indices = tree.query(line.buffer(radius_m))
        covered = frozenset(
            int(index)
            for index in candidate_indices
            if point_geometries[int(index)].distance(line) <= radius_m
        )
        edge_points[edge_id] = covered
        edge_lengths[edge_id] = path_length_m(graph, [u, v])
        node_sets[u].update(covered)
        node_sets[v].update(covered)
    return EdgeCoverageIndex(
        edge_points=edge_points,
        edge_lengths=edge_lengths,
        node_points={node: frozenset(values) for node, values in node_sets.items()},
    )


def _spread_starts(
    graph: nx.MultiGraph, ranked_nodes: list[Any], count: int, separation_m: float = 250
) -> list[Any]:
    starts: list[Any] = []
    for node in ranked_nodes:
        if all(
            _approx_node_distance_m(graph, node, selected) >= separation_m
            for selected in starts
        ):
            starts.append(node)
            if len(starts) >= count:
                break
    return starts


def _approx_node_distance_m(graph: nx.MultiGraph, a: Any, b: Any) -> float:
    lat_a = float(graph.nodes[a]["y"])
    lat_b = float(graph.nodes[b]["y"])
    lon_scale = 111_320 * math.cos(math.radians((lat_a + lat_b) / 2))
    dx = (float(graph.nodes[a]["x"]) - float(graph.nodes[b]["x"])) * lon_scale
    dy = (lat_a - lat_b) * 111_320
    return math.hypot(dx, dy)
