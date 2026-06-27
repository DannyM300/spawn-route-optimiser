from __future__ import annotations

import math
import random
from collections import defaultdict
from itertools import islice
from collections.abc import Iterable
from typing import Any

import networkx as nx

from .models import PointDistance
from .osm_graph import nearest_node, path_length_m, shortest_path


def insert_point_detour(
    graph: nx.MultiGraph,
    route_nodes: list[Any],
    point: PointDistance,
) -> list[Any] | None:
    """Insert an OSM-road detour toward a missed point."""

    target = nearest_node(graph, point.lon, point.lat)
    if target in route_nodes:
        return None
    nearest_index = min(
        range(len(route_nodes)),
        key=lambda i: _node_distance_sq(graph, route_nodes[i], point.lon, point.lat),
    )
    next_index = min(nearest_index + 1, len(route_nodes) - 1)
    try:
        outward = shortest_path(graph, route_nodes[nearest_index], target)
        onward = shortest_path(graph, target, route_nodes[next_index])
    except nx.NetworkXNoPath:
        return None
    return (
        route_nodes[:nearest_index]
        + outward
        + onward[1:]
        + route_nodes[next_index + 1 :]
    )


def insert_node_detour(
    graph: nx.MultiGraph,
    route_nodes: list[Any],
    target: Any,
) -> list[Any] | None:
    """Insert a road-following detour through a high-density OSM node."""

    if target in route_nodes:
        return None
    target_data = graph.nodes[target]
    nearest_index = min(
        range(len(route_nodes)),
        key=lambda i: _node_distance_sq(
            graph,
            route_nodes[i],
            float(target_data["x"]),
            float(target_data["y"]),
        ),
    )
    next_index = min(nearest_index + 1, len(route_nodes) - 1)
    try:
        outward = shortest_path(graph, route_nodes[nearest_index], target)
        onward = shortest_path(graph, target, route_nodes[next_index])
    except nx.NetworkXNoPath:
        return None
    return (
        route_nodes[:nearest_index]
        + outward
        + onward[1:]
        + route_nodes[next_index + 1 :]
    )


def bridge_high_value_clusters(
    graph: nx.MultiGraph,
    route_nodes: list[Any],
    target_a: Any,
    target_b: Any,
) -> list[Any] | None:
    """Replace a route section with a road path through two valuable areas."""

    if target_a == target_b:
        return None
    data_a = graph.nodes[target_a]
    data_b = graph.nodes[target_b]
    index_a = min(
        range(len(route_nodes)),
        key=lambda i: _node_distance_sq(
            graph, route_nodes[i], float(data_a["x"]), float(data_a["y"])
        ),
    )
    index_b = min(
        range(len(route_nodes)),
        key=lambda i: _node_distance_sq(
            graph, route_nodes[i], float(data_b["x"]), float(data_b["y"])
        ),
    )
    if index_a > index_b:
        index_a, index_b = index_b, index_a
        target_a, target_b = target_b, target_a
    if index_b - index_a < 2:
        return None
    try:
        first = shortest_path(graph, route_nodes[index_a], target_a)
        bridge = shortest_path(graph, target_a, target_b)
        last = shortest_path(graph, target_b, route_nodes[index_b])
    except nx.NetworkXNoPath:
        return None
    replacement = first + bridge[1:] + last[1:]
    return route_nodes[:index_a] + replacement + route_nodes[index_b + 1 :]


def shortcut_section(
    graph: nx.MultiGraph, route_nodes: list[Any], rng: random.Random
) -> list[Any] | None:
    if len(route_nodes) < 8:
        return None
    start = rng.randrange(0, len(route_nodes) - 5)
    end = rng.randrange(start + 4, min(len(route_nodes), start + 16))
    try:
        replacement = shortest_path(graph, route_nodes[start], route_nodes[end])
    except nx.NetworkXNoPath:
        return None
    candidate = route_nodes[:start] + replacement + route_nodes[end + 1 :]
    return candidate if candidate != route_nodes else None


def insert_nearby_cycle(
    graph: nx.MultiGraph, route_nodes: list[Any], rng: random.Random
) -> list[Any] | None:
    """Add a genuine side-road loop based at a node already on the route."""

    base_index = rng.randrange(len(route_nodes))
    base = route_nodes[base_index]
    ego = nx.ego_graph(nx.Graph(graph), base, radius=450, distance="length")
    # Only use cycles attached to the route node. Using an arbitrary nearby
    # cycle requires walking a connector out and back, creating heavy overlap.
    cycles = [
        cycle
        for cycle in nx.cycle_basis(ego, root=base)
        if base in cycle and 3 <= len(cycle) <= 24
    ]
    if not cycles:
        return None
    cycle = rng.choice(cycles)
    ordered = _rotate_cycle(cycle, base)
    excursion = ordered + [base]
    return route_nodes[:base_index] + excursion + route_nodes[base_index + 1 :]


def replace_with_parallel_path(
    graph: nx.MultiGraph, route_nodes: list[Any], rng: random.Random
) -> list[Any] | None:
    """Replace a short section with a different nearby simple road path."""

    if len(route_nodes) < 7:
        return None
    start = rng.randrange(0, len(route_nodes) - 5)
    end = rng.randrange(start + 3, min(len(route_nodes), start + 12))
    simple = _simple_graph(graph)
    try:
        alternatives = list(
            islice(
                nx.shortest_simple_paths(
                    simple, route_nodes[start], route_nodes[end], weight="length"
                ),
                4,
            )
        )
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None
    current = route_nodes[start : end + 1]
    replacement = next((path for path in alternatives if path != current), None)
    if replacement is None:
        return None
    return route_nodes[:start] + replacement + route_nodes[end + 1 :]


def reroute_backtracks(
    graph: nx.MultiGraph,
    route_nodes: list[Any],
    rng: random.Random,
    *,
    max_candidates: int = 4,
    length_tolerance: float = 1.4,
) -> list[list[Any]]:
    """Turn out-and-back spurs into small loops via a parallel road.

    Where the route walks out to a tip and immediately retraces the same roads,
    replace the return leg with a *different* road path of similar length. The
    doubled-back overlap disappears and, because the return now covers fresh
    streets for roughly the same distance, it tends to pick up extra spawns for
    free. The optimiser scores the result and keeps it only if coverage (or
    efficiency) actually improves, so a parallel road with nothing new is simply
    not retained.
    """

    sticks = _find_backtrack_sticks(route_nodes)
    if not sticks:
        return []
    simple = _simple_graph(graph)
    rng.shuffle(sticks)
    candidates: list[list[Any]] = []
    for far_index, return_end in sticks:
        if len(candidates) >= max_candidates:
            break
        far = route_nodes[far_index]
        anchor = route_nodes[return_end]
        if far not in simple or anchor not in simple:
            continue
        # The route reached `far` along the outward roads (kept up to far_index);
        # only the retraced return leg far->anchor is replaced by a parallel road.
        original_return = route_nodes[far_index : return_end + 1]
        out_length = _path_length(simple, original_return)
        try:
            alternatives = islice(
                nx.shortest_simple_paths(simple, far, anchor, weight="length"), 6
            )
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            continue
        for alternative in alternatives:
            if alternative == original_return:
                continue
            # Paths are yielded shortest-first, so once one exceeds the
            # tolerance every later one does too.
            if _path_length(simple, alternative) > out_length * length_tolerance:
                break
            candidate = (
                route_nodes[:far_index]
                + alternative
                + route_nodes[return_end + 1 :]
            )
            if len(candidate) >= 3 and candidate != route_nodes:
                candidates.append(candidate)
            break
    return candidates


def arc_swap_toward_uncovered(
    graph: nx.MultiGraph,
    route_nodes: list[Any],
    missed_points: Iterable[PointDistance],
    rng: random.Random,
    *,
    target_count: int = 2,
    spans: tuple[int, ...] = (5, 10, 16),
) -> list[list[Any]]:
    """Swing a low-value arc of the loop out through a dense uncovered cluster.

    Detouring to a *far* cluster fails as a simple insert: out and back share
    the same corridor, so it reads as a high-overlap spur and is rejected. Here
    we instead replace a whole window of the loop ``route[a..b]`` with a path
    ``route[a] -> cluster -> route[b]``. Removing that arc pays (in distance) for
    the reach, and because ``a`` and ``b`` are different nodes the outward and
    return legs use different roads, keeping overlap low. The optimiser keeps the
    result only if it covers more, so swaps that lose ground are discarded.
    """

    if len(route_nodes) < 8:
        return []
    targets = _dense_uncovered_targets(graph, missed_points, target_count)
    route_set = set(route_nodes)
    last = len(route_nodes) - 1
    candidates: list[list[Any]] = []
    for target in targets:
        if target in route_set:
            continue
        target_data = graph.nodes[target]
        target_lon, target_lat = float(target_data["x"]), float(target_data["y"])
        anchor = min(
            range(1, last),
            key=lambda i: _node_distance_sq(graph, route_nodes[i], target_lon, target_lat),
        )
        try:
            outward = shortest_path(graph, route_nodes[anchor], target)
        except nx.NetworkXNoPath:
            continue
        for span in spans:
            end = anchor + span
            if end >= last:
                continue
            try:
                onward = shortest_path(graph, target, route_nodes[end])
            except nx.NetworkXNoPath:
                continue
            candidate = (
                route_nodes[:anchor]
                + outward
                + onward[1:]
                + route_nodes[end + 1 :]
            )
            if len(candidate) >= 3 and candidate != route_nodes:
                candidates.append(candidate)
    return candidates


def two_opt_reconnect(
    graph: nx.MultiGraph,
    route_nodes: list[Any],
    rng: random.Random,
    *,
    max_candidates: int = 3,
    max_span: int = 16,
) -> list[list[Any]]:
    """Reverse a sub-segment and reconnect its ends via shortest roads.

    The classic 2-opt move: where the loop crosses or doubles awkwardly, reversing
    a section and re-joining ``A->E`` and ``S->D`` by road can shorten the route
    while keeping every covered street (the segment is the same edges reversed).
    The optimiser keeps it only if it improves, so it can only tighten the loop —
    the one reordering move the other mutations don't provide.
    """

    n = len(route_nodes)
    if n < 8:
        return []
    simple = _simple_graph(graph)
    candidates: list[list[Any]] = []
    positions = list(range(1, n - 3))
    rng.shuffle(positions)
    for i in positions:
        if len(candidates) >= max_candidates:
            break
        j = min(i + rng.randint(2, max_span), n - 3)
        if j <= i:
            continue
        anchor, seg_start = route_nodes[i - 1], route_nodes[i]
        seg_end, after = route_nodes[j], route_nodes[j + 1]
        if len({anchor, seg_start, seg_end, after}) < 4:
            continue
        try:
            head = nx.shortest_path(simple, anchor, seg_end)
            tail = nx.shortest_path(simple, seg_start, after)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            continue
        reversed_segment = route_nodes[i : j + 1][::-1]  # seg_end .. seg_start
        candidate = (
            route_nodes[:i]
            + head[1:]
            + reversed_segment[1:]
            + tail[1:]
            + route_nodes[j + 2 :]
        )
        if len(candidate) >= 3 and candidate != route_nodes:
            candidates.append(candidate)
    return candidates


def tighten_detours(
    graph: nx.MultiGraph,
    route_nodes: list[Any],
    rng: random.Random,
    *,
    max_candidates: int = 3,
    min_saving_m: float = 40.0,
) -> list[list[Any]]:
    """Shorten wiggly sub-paths by replacing them with a direct road path.

    Finds a section whose along-route length is well above the shortest path
    between its endpoints and proposes the shortcut. The optimiser keeps it only
    if coverage holds (it then reads as better points/km), so the distance saved
    becomes budget the search can re-spend reaching more spawns elsewhere — the
    lever that turns a bloated loop into a tighter, higher-coverage one.
    """

    n = len(route_nodes)
    if n < 8:
        return []
    simple = _simple_graph(graph)
    candidates: list[list[Any]] = []
    starts = list(range(0, n - 4))
    rng.shuffle(starts)
    for start in starts:
        if len(candidates) >= max_candidates:
            break
        end = min(start + rng.randint(4, 12), n - 1)
        source, sink = route_nodes[start], route_nodes[end]
        if source == sink or source not in simple or sink not in simple:
            continue
        current_length = _path_length(simple, route_nodes[start : end + 1])
        try:
            shortcut = nx.shortest_path(simple, source, sink, weight="length")
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            continue
        if current_length - _path_length(simple, shortcut) < min_saving_m:
            continue
        if shortcut == route_nodes[start : end + 1]:
            continue
        candidate = route_nodes[:start] + shortcut + route_nodes[end + 1 :]
        if len(candidate) >= 3 and candidate != route_nodes:
            candidates.append(candidate)
    return candidates


def _dense_uncovered_targets(
    graph: nx.MultiGraph,
    missed_points: Iterable[PointDistance],
    count: int,
    *,
    cell_m: float = 150.0,
) -> list[Any]:
    """Return graph nodes at the centres of the densest uncovered clusters."""

    points = list(missed_points)
    if not points:
        return []
    mean_lat = sum(point.lat for point in points) / len(points)
    x_scale = 111_320 * math.cos(math.radians(mean_lat))
    y_scale = 111_320
    bins: dict[tuple[int, int], list[PointDistance]] = defaultdict(list)
    for point in points:
        key = (
            int(point.lon * x_scale / cell_m),
            int(point.lat * y_scale / cell_m),
        )
        bins[key].append(point)
    densest = sorted(bins.values(), key=len, reverse=True)[:count]
    targets: list[Any] = []
    for group in densest:
        centre_lon = sum(point.lon for point in group) / len(group)
        centre_lat = sum(point.lat for point in group) / len(group)
        node = nearest_node(graph, centre_lon, centre_lat)
        if node not in targets:
            targets.append(node)
    return targets


def _find_backtrack_sticks(
    route_nodes: list[Any], *, max_tip: int = 12, max_results: int = 8
) -> list[tuple[int, int]]:
    """Locate retraced corridors, returning (far_index, return_end_index).

    A backtrack is any excursion that leaves an anchor ``A = route[i]``, walks
    out along a stick of edges, optionally loops around at the far end, then
    returns along the *same* edges to ``A = route[j]``. Unlike a strict
    palindrome detector this tolerates a small loop at the tip (``max_tip``
    nodes), so it catches the messy lap-backs as well as clean out-and-backs.

    ``far_index`` is where the outward stick ends (the start of the retraced
    return leg); ``return_end_index`` is ``j``. The caller keeps the route up to
    ``far_index`` and replaces ``route[far_index..return_end]`` with a parallel
    road.
    """

    positions: dict[Any, list[int]] = defaultdict(list)
    for index, node in enumerate(route_nodes):
        positions[node].append(index)
    last = len(route_nodes) - 1
    sticks: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int]] = set()
    for visits in positions.values():
        for a_pos in range(len(visits)):
            for b_pos in range(a_pos + 1, len(visits)):
                i, j = visits[a_pos], visits[b_pos]
                if i == 0 and j == last:
                    continue  # the intentional outer loop, not a backtrack
                stick = 0
                while (
                    i + stick < j - stick
                    and frozenset((route_nodes[i + stick], route_nodes[i + stick + 1]))
                    == frozenset((route_nodes[j - stick - 1], route_nodes[j - stick]))
                ):
                    stick += 1
                if stick < 1:
                    continue
                tip = (j - stick) - (i + stick)
                if tip < 0 or tip > max_tip:
                    continue
                key = (i + stick, j - stick)
                if key in seen:
                    continue
                seen.add(key)
                # Keep the outward roads and any tip loop (route up to j-stick),
                # then replace only the retraced return leg (j-stick .. j).
                sticks.append((j - stick, j, stick))
    sticks.sort(key=lambda item: item[2], reverse=True)
    return [(far_index, return_end) for far_index, return_end, _ in sticks[:max_results]]


def _simple_graph(graph: nx.MultiGraph) -> nx.Graph:
    simple = nx.Graph()
    simple.add_nodes_from(graph.nodes(data=True))
    for u, v, data in graph.edges(data=True):
        length = float(data.get("length", 1.0))
        if not simple.has_edge(u, v) or length < simple[u][v]["length"]:
            simple.add_edge(u, v, length=length)
    return simple


def _path_length(simple: nx.Graph, nodes: list[Any]) -> float:
    return sum(
        simple[u][v]["length"]
        for u, v in zip(nodes, nodes[1:])
        if simple.has_edge(u, v)
    )


def candidate_mutations(
    graph: nx.MultiGraph,
    route_nodes: list[Any],
    missed_points: Iterable[PointDistance],
    rng: random.Random,
) -> list[list[Any]]:
    missed_points = list(missed_points)
    candidates: list[list[Any]] = []
    priority = [
        point for point in missed_points if point.colour_band in {"yellow", "orange", "red"}
    ]
    for point in sorted(priority, key=lambda item: item.distance_to_route_m)[:5]:
        candidate = insert_point_detour(graph, route_nodes, point)
        if candidate:
            candidates.append(candidate)
    shortcut = shortcut_section(graph, route_nodes, rng)
    if shortcut:
        candidates.append(shortcut)
    parallel = replace_with_parallel_path(graph, route_nodes, rng)
    if parallel:
        candidates.append(parallel)
    candidates.extend(reroute_backtracks(graph, route_nodes, rng))
    candidates.extend(
        arc_swap_toward_uncovered(graph, route_nodes, missed_points, rng)
    )
    candidates.extend(tighten_detours(graph, route_nodes, rng))
    candidates.extend(two_opt_reconnect(graph, route_nodes, rng))
    cycle = insert_nearby_cycle(graph, route_nodes, rng)
    if cycle:
        candidates.append(cycle)
    return candidates


def named_candidate_mutations(
    graph: nx.MultiGraph,
    route_nodes: list[Any],
    missed_points: Iterable[PointDistance],
    rng: random.Random,
) -> list[tuple[str, list[Any]]]:
    """Generate labelled mutations for diagnostics and beam search."""

    missed_points = list(missed_points)
    candidates: list[tuple[str, list[Any]]] = []
    priority = [
        point
        for point in missed_points
        if point.colour_band in {"yellow", "orange", "red"}
    ]
    for point in sorted(priority, key=lambda item: item.distance_to_route_m)[:5]:
        candidate = insert_point_detour(graph, route_nodes, point)
        if candidate:
            candidates.append(("detour_yellow_orange_cluster", candidate))
    shortcut = shortcut_section(graph, route_nodes, rng)
    if shortcut:
        candidates.append(("remove_low_value_section", shortcut))
    parallel = replace_with_parallel_path(graph, route_nodes, rng)
    if parallel:
        candidates.append(("replace_connector_or_parallel_road", parallel))
    for candidate in reroute_backtracks(graph, route_nodes, rng):
        candidates.append(("reroute_backtrack_for_coverage", candidate))
    for candidate in arc_swap_toward_uncovered(
        graph, route_nodes, missed_points, rng
    ):
        candidates.append(("arc_swap_into_uncovered_cluster", candidate))
    for candidate in tighten_detours(graph, route_nodes, rng):
        candidates.append(("tighten_detour_to_free_budget", candidate))
    for candidate in two_opt_reconnect(graph, route_nodes, rng):
        candidates.append(("two_opt_reorder", candidate))
    cycle = insert_nearby_cycle(graph, route_nodes, rng)
    if cycle:
        candidates.append(("add_side_road_loop", cycle))
    return candidates


def micro_loop_cleanup_candidates(
    graph: nx.MultiGraph,
    route_nodes: list[Any],
    *,
    max_loop_m: float = 400,
    max_candidates: int = 6,
) -> list[list[Any]]:
    """Remove short closed excursions that return to the same OSM node.

    Generated side-road cycles and snapping artefacts are represented by a
    repeated base node. Removing the nodes between those occurrences preserves
    graph continuity and never introduces a straight-line shortcut.
    """

    occurrences: dict[Any, list[int]] = {}
    candidates: list[tuple[float, list[Any]]] = []
    last_index = len(route_nodes) - 1
    for end, node in enumerate(route_nodes):
        for start in occurrences.get(node, []):
            # Do not remove the entire intentional outer loop.
            if start == 0 and end == last_index:
                continue
            if end - start < 2:
                continue
            loop_nodes = route_nodes[start : end + 1]
            loop_length = path_length_m(graph, loop_nodes)
            if 5 <= loop_length <= max_loop_m:
                candidate = route_nodes[: start + 1] + route_nodes[end + 1 :]
                if len(candidate) >= 2:
                    candidates.append((loop_length, candidate))
        occurrences.setdefault(node, []).append(end)
    candidates.sort(key=lambda item: item[0])
    return [candidate for _, candidate in candidates[:max_candidates]]


def _rotate_cycle(cycle: list[Any], anchor: Any) -> list[Any]:
    index = cycle.index(anchor)
    return cycle[index:] + cycle[:index]


def _node_distance_sq(graph: nx.MultiGraph, node: Any, lon: float, lat: float) -> float:
    data = graph.nodes[node]
    return (float(data["x"]) - lon) ** 2 + (float(data["y"]) - lat) ** 2
