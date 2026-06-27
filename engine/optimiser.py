from __future__ import annotations

import math
import random
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable

import networkx as nx

from .geometry import graph_route_coordinates
from .models import PointOfInterest, RouteData, RouteScore
from .mutations import (
    bridge_high_value_clusters,
    candidate_mutations,
    insert_nearby_cycle,
    insert_node_detour,
    micro_loop_cleanup_candidates,
    named_candidate_mutations,
)
from .osm_graph import (
    load_walkable_graph,
    path_length_m,
    shortest_path,
    snap_route_to_graph,
)
from .road_search import (
    build_edge_coverage_index,
    coverage_cycle_seeds,
    coverage_edge_tour,
    greedy_coverage_loop,
    random_road_loop,
    ranked_coverage_seeds,
    top_seed_segments,
)
from .scoring import score_route

ProgressCallback = Callable[[dict[str, Any]], None]
MAX_TARGET_RATIO = 1.10
MAX_GENERATED_OVERLAP = 0.20
# Mutations that drop a fresh loop into a region the beam has not colonised.
# They are forced into the beam so the new region can mature before competing.
_EXPLORE_MUTATIONS = {"explore_new_region"}
# Iterations a newly discovered region is shielded from coverage-based culling,
# giving it time to be refined enough to compete with established regions.
_REGION_PROTECT_ITERS = 15


@dataclass
class OptimisationResult:
    route: RouteData
    score: RouteScore
    iterations: int
    starting_score: RouteScore
    accepted_mutations: int = 0
    original_score: RouteScore | None = None
    candidates_tested: int = 0
    constraint_rejections: int = 0
    benchmark_score: RouteScore | None = None
    benchmark_route: RouteData | None = None
    debug_data: dict[str, Any] | None = None


def improve_route(
    route: RouteData,
    points: list[PointOfInterest],
    radius_m: float = 80,
    target_distance_km: float | None = None,
    *,
    walking_speed_kmh: float = 5,
    max_runtime_s: float = 60,
    max_iterations: int = 80,
    graph: nx.MultiGraph | None = None,
    seed: int = 42,
    progress_callback: ProgressCallback | None = None,
) -> OptimisationResult:
    """Snap to walking roads, then retain only score-improving mutations."""

    _notify(progress_callback, phase="scoring_original", message="Scoring uploaded route")
    original_score = score_route(
        route, points, radius_m, target_distance_km, walking_speed_kmh=walking_speed_kmh
    )
    if graph is None:
        _notify(progress_callback, phase="loading_graph", message="Downloading OSM walking network")
        graph = load_walkable_graph(points, route)
    _notify(
        progress_callback,
        phase="graph_ready",
        message=f"Walking network ready: {len(graph.nodes):,} nodes, {len(graph.edges):,} edges",
    )
    _notify(progress_callback, phase="snapping", message="Snapping route to walkable roads")
    nodes = snap_route_to_graph(graph, route)
    best_route = _route_from_nodes(graph, nodes)
    best_score = score_route(
        best_route, points, radius_m, target_distance_km, walking_speed_kmh=walking_speed_kmh
    )
    starting_score = best_score
    _notify(
        progress_callback,
        phase="baseline",
        message="Road-following baseline scored",
        score=best_score.final_score,
        covered=best_score.covered_count,
        distance_km=best_score.distance_km,
    )
    rng = random.Random(seed)
    deadline = time.monotonic() + max_runtime_s
    stagnant = 0
    iterations = 0
    accepted = 0
    candidates_tested = 0
    constraint_rejections = 0
    while iterations < max_iterations and time.monotonic() < deadline and stagnant < 25:
        iterations += 1
        cleanup_candidates = micro_loop_cleanup_candidates(graph, nodes)
        candidates = cleanup_candidates + candidate_mutations(
            graph,
            nodes,
            [item for item in best_score.point_distances if not item.covered],
            rng,
        )
        improved = False
        _notify(
            progress_callback,
            phase="iteration",
            message=f"Iteration {iterations}: {len(candidates)} candidate mutations",
            iteration=iterations,
            max_iterations=max_iterations,
            score=best_score.final_score,
            covered=best_score.covered_count,
            accepted=accepted,
        )
        for candidate_index, candidate_nodes in enumerate(candidates, start=1):
            candidates_tested += 1
            _notify(
                progress_callback,
                phase="testing",
                message=f"Testing candidate {candidate_index}/{len(candidates)}",
                iteration=iterations,
                max_iterations=max_iterations,
                candidate=candidate_index,
                candidate_count=len(candidates),
                score=best_score.final_score,
                accepted=accepted,
            )
            candidate_distance_km = path_length_m(graph, candidate_nodes) / 1000
            maximum_km = (
                target_distance_km * MAX_TARGET_RATIO
                if target_distance_km is not None
                else None
            )
            incrementally_correcting = (
                maximum_km is not None
                and best_score.distance_km > maximum_km
                and candidate_distance_km < best_score.distance_km - 0.01
            )
            if maximum_km is not None and candidate_distance_km > maximum_km and not incrementally_correcting:
                constraint_rejections += 1
                _notify(
                    progress_callback,
                    phase="constraint_rejected",
                    message=(
                        f"Rejected candidate at {candidate_distance_km:.2f} km: "
                        f"hard limit is {maximum_km:.2f} km"
                    ),
                    iteration=iterations,
                    max_iterations=max_iterations,
                    score=best_score.final_score,
                    accepted=accepted,
                )
                continue
            candidate_route = _route_from_nodes(graph, candidate_nodes)
            candidate_score = score_route(
                candidate_route,
                points,
                radius_m,
                target_distance_km,
                walking_speed_kmh=walking_speed_kmh,
            )
            if (
                target_distance_km is not None
                and candidate_score.distance_km > target_distance_km * MAX_TARGET_RATIO
                and not incrementally_correcting
            ):
                constraint_rejections += 1
                continue
            if candidate_score.final_score > best_score.final_score:
                previous_score = best_score.final_score
                nodes, best_route, best_score = candidate_nodes, candidate_route, candidate_score
                accepted += 1
                improved = True
                _notify(
                    progress_callback,
                    phase="accepted",
                    message=(
                        f"Accepted mutation: score {previous_score:.3f} -> "
                        f"{best_score.final_score:.3f}"
                    ),
                    iteration=iterations,
                    max_iterations=max_iterations,
                    score=best_score.final_score,
                    previous_score=previous_score,
                    covered=best_score.covered_count,
                    distance_km=best_score.distance_km,
                    accepted=accepted,
                )
                break
            _notify(
                progress_callback,
                phase="rejected",
                message=(
                    f"Rejected candidate: {candidate_score.final_score:.3f} "
                    f"<= {best_score.final_score:.3f}"
                ),
                iteration=iterations,
                max_iterations=max_iterations,
                score=best_score.final_score,
                candidate_score=candidate_score.final_score,
                accepted=accepted,
            )
        stagnant = 0 if improved else stagnant + 1
    _notify(
        progress_callback,
        phase="complete",
        message=f"Complete: {accepted} mutation(s) accepted",
        iteration=iterations,
        max_iterations=max_iterations,
        score=best_score.final_score,
        covered=best_score.covered_count,
        distance_km=best_score.distance_km,
        accepted=accepted,
        candidates_tested=candidates_tested,
        constraint_rejections=constraint_rejections,
    )
    return OptimisationResult(
        best_route,
        best_score,
        iterations,
        starting_score=starting_score,
        accepted_mutations=accepted,
        original_score=original_score,
        candidates_tested=candidates_tested,
        constraint_rejections=constraint_rejections,
    )


def generate_route(
    points: list[PointOfInterest],
    radius_m: float = 80,
    target_distance_km: float = 5,
    *,
    walking_speed_kmh: float = 5,
    max_runtime_s: float | None = 90,
    max_iterations: int = 1000,
    graph: nx.MultiGraph | None = None,
    seed: int = 42,
    progress_callback: ProgressCallback | None = None,
    benchmark_route: RouteData | None = None,
    stop_event: Any | None = None,
    elite_size: int = 30,
    population_size: int = 50,
    annealing_start_temp: float = 6.0,
    annealing_end_temp: float = 0.25,
) -> OptimisationResult:
    """Build and improve a closed route made exclusively from OSM graph edges."""

    if graph is None:
        _notify(progress_callback, phase="loading_graph", message="Downloading OSM walking network")
        graph = load_walkable_graph(points)
    _notify(
        progress_callback,
        phase="graph_ready",
        message=f"Walking network ready: {len(graph.nodes):,} nodes, {len(graph.edges):,} edges",
    )
    benchmark_score = None
    if benchmark_route is not None:
        benchmark_score = score_route(
            benchmark_route,
            points,
            radius_m,
            target_distance_km,
            walking_speed_kmh=walking_speed_kmh,
        )
        _notify(
            progress_callback,
            phase="benchmark",
            message=(
                f"Benchmark: {benchmark_score.covered_count} covered, "
                f"{benchmark_score.distance_km:.2f} km, "
                f"{benchmark_score.points_per_km:.2f} points/km"
            ),
            covered=benchmark_score.covered_count,
            distance_km=benchmark_score.distance_km,
            score=benchmark_score.final_score,
        )
    rng = random.Random(seed)
    _notify(
        progress_callback,
        phase="indexing",
        message="Indexing the unique spawn points covered by every OSM road edge",
    )
    edge_coverage = build_edge_coverage_index(graph, points, radius_m)

    # Region niching: routes are bucketed by the grid cell of their centroid so
    # that spatially distinct loops (e.g. a dense eastern cluster vs. a western
    # one) each keep their own elite slots and refinement budget. Without this a
    # raw loop in a better region is culled before it can be optimised, and the
    # search stalls in whichever region it happened to refine first.
    mean_lat = sum(point.lat for point in points) / len(points)
    region_x_scale = 111_320 * math.cos(math.radians(mean_lat))
    region_grid_m = max(300.0, target_distance_km * 1000.0 * 0.25)
    region_per = max(4, elite_size // 8)
    region_max = 8
    beam_cap = max(population_size, region_per * region_max)

    def region_of(route_nodes: list[Any]) -> tuple[int, int]:
        return _region_key(graph, route_nodes, region_x_scale, region_grid_m)

    def gen_key(score: RouteScore) -> tuple[int, float, float]:
        return _generation_key(score, target_distance_km)

    # Regions holding the most spawns are protected by *potential*, not by the
    # quality of their current loop. Otherwise, once one region is refined into a
    # strong incumbent, a freshly seeded loop in an equally dense region is culled
    # before it can climb to match it — so the search never commits to the second
    # cluster no matter how many spawns are waiting there.
    hot_regions = _dense_point_regions(
        points, region_x_scale, region_grid_m, count=region_max
    )

    # Seed the search from the benchmark route (if any): snap it to walkable
    # roads and add it as a protected niche so the optimiser actually starts
    # near the area you drew and refines it, instead of only scoring it for
    # comparison. It is kept only as long as it stays competitive on coverage.
    benchmark_seed: tuple[list[Any], RouteData, RouteScore] | None = None
    seed_protected: set[tuple[int, int]] = set()
    if benchmark_route is not None:
        # Self-correcting snap: try fine anchoring first (best coverage), but if
        # it balloons the length — oversampling a noisy directions polyline makes
        # shortest paths zig-zag onto mismatched roads — back off to coarser
        # anchoring until the snapped loop is close to the real route length.
        raw_km = _coords_length_km(benchmark_route.coordinates)
        vertex_count = len(benchmark_route.coordinates)
        benchmark_nodes = None
        for anchors in (min(300, vertex_count), 150, 80, 40):
            if anchors < 4:
                continue
            try:
                snapped = _ensure_closed(
                    graph, snap_route_to_graph(graph, benchmark_route, max_anchors=anchors)
                )
            except (nx.NetworkXNoPath, ValueError):
                continue
            if len(snapped) < 3:
                continue
            snapped_km = path_length_m(graph, snapped) / 1000
            if snapped_km <= raw_km * 1.4 + 0.2 or anchors == 40:
                benchmark_nodes = snapped
                break
        if benchmark_nodes is not None and len(benchmark_nodes) >= 3:
            benchmark_seed_route = _route_from_nodes(graph, benchmark_nodes)
            benchmark_seed_score = score_route(
                benchmark_seed_route,
                points,
                radius_m,
                target_distance_km,
                walking_speed_kmh=walking_speed_kmh,
            )
            # Only seed from the benchmark if, as a closed loop, it fits the
            # distance budget. An OPEN route (e.g. one-way directions) doubles in
            # length when closed and would otherwise be force-injected over the
            # ceiling and dominate the result — the cause of the 12 km artifact.
            if benchmark_seed_score.distance_km <= target_distance_km * 1.20:
                benchmark_seed = (
                    benchmark_nodes,
                    benchmark_seed_route,
                    benchmark_seed_score,
                )
                seed_protected = {region_of(benchmark_nodes)}
                _notify(
                    progress_callback,
                    phase="benchmark_seeded",
                    message=(
                        "Seeded search from your benchmark route: "
                        f"{benchmark_seed_score.covered_count} covered, "
                        f"{benchmark_seed_score.distance_km:.2f} km — it will be "
                        "refined and kept only while it stays competitive"
                    ),
                    covered=benchmark_seed_score.covered_count,
                    distance_km=benchmark_seed_score.distance_km,
                    score=benchmark_seed_score.final_score,
                )
            else:
                _notify(
                    progress_callback,
                    phase="benchmark_seed_skipped",
                    message=(
                        "Benchmark not used as a seed: as a closed loop it is "
                        f"{benchmark_seed_score.distance_km:.2f} km, over the "
                        f"{target_distance_km * 1.20:.2f} km budget (an open/"
                        "one-way route doubles when closed). It is still scored "
                        "for comparison."
                    ),
                    distance_km=benchmark_seed_score.distance_km,
                )

    seed_diagnostics = top_seed_segments(graph, edge_coverage, limit=20)
    for rank, segment in enumerate(seed_diagnostics, start=1):
        _notify(
            progress_callback,
            phase="seed_diagnostic",
            message=(
                f"Seed {rank}: {segment['road_name']} — "
                f"{segment['covered_points']} covered / "
                f"{segment['edge_length_m']:.0f} m "
                f"({segment['covered_per_m']:.3f}/m)"
            ),
            rank=rank,
            **segment,
        )
    search_started = time.monotonic()
    deadline = (
        math.inf if max_runtime_s is None else search_started + max_runtime_s
    )
    seed_window = 45.0 if max_runtime_s is None else min(max_runtime_s * 0.40, 45.0)
    seed_deadline = search_started + seed_window
    _notify(
        progress_callback,
        phase="seeding",
        message="Sampling random loops from 200 high-density OSM seed nodes",
    )
    seeds = ranked_coverage_seeds(graph, edge_coverage, limit=200)
    beam: list[tuple[list[Any], RouteData, RouteScore]] = []
    seen_routes: set[frozenset[frozenset[Any]]] = set()
    candidates_tested = 0
    constraint_rejections = 0
    rejected_summary: Counter[str] = Counter()
    accepted_log: list[dict[str, Any]] = []
    score_history: list[dict[str, Any]] = []
    deterministic_seeds = coverage_cycle_seeds(
        graph,
        edge_coverage,
        target_distance_km * 1000 * 1.20,
        result_count=population_size,
        max_overlap=MAX_GENERATED_OVERLAP,
    )
    for seed_nodes in deterministic_seeds:
        if _stop_requested(stop_event) and beam:
            break
        signature = _route_signature(seed_nodes)
        if signature in seen_routes:
            continue
        seen_routes.add(signature)
        seed_route = _route_from_nodes(graph, seed_nodes)
        seed_score = score_route(
            seed_route,
            points,
            radius_m,
            target_distance_km,
            walking_speed_kmh=walking_speed_kmh,
        )
        candidates_tested += 1
        if (
            seed_score.distance_km <= target_distance_km * 1.20
            and seed_score.overlap_ratio <= MAX_GENERATED_OVERLAP
        ):
            beam.append((seed_nodes, seed_route, seed_score))
    # Greedy seeds: one near-maximal-coverage loop per top density peak. These
    # give the search a strong starting point (covering as much as possible per
    # metre) instead of relying on random walks to stumble onto a good loop.
    for start in seeds[:12]:
        if _stop_requested(stop_event) and beam:
            break
        greedy_nodes = greedy_coverage_loop(
            graph,
            edge_coverage,
            start,
            target_distance_km * 1000 * 1.20,
            minimum_ratio=2 / 3,
            max_overlap=MAX_GENERATED_OVERLAP,
        )
        if greedy_nodes is None:
            continue
        signature = _route_signature(greedy_nodes)
        if signature in seen_routes:
            continue
        seen_routes.add(signature)
        greedy_route = _route_from_nodes(graph, greedy_nodes)
        greedy_score = score_route(
            greedy_route,
            points,
            radius_m,
            target_distance_km,
            walking_speed_kmh=walking_speed_kmh,
        )
        candidates_tested += 1
        if (
            greedy_score.distance_km <= target_distance_km * 1.20
            and greedy_score.overlap_ratio <= MAX_GENERATED_OVERLAP
        ):
            beam.append((greedy_nodes, greedy_route, greedy_score))
    # Road-tour seeds: pick the highest-value roads across the whole map and
    # string them together by different roads. The first is the deterministic
    # best; the rest are randomised multi-starts (different starting roads and
    # weighted greedy choices) that explore genuinely different loop shapes, so
    # the search isn't tied to one greedy guess. The beam keeps the best.
    best_tour_covered = 0
    for tour_index in range(8):
        tour_nodes = coverage_edge_tour(
            graph,
            edge_coverage,
            target_distance_km * 1000 * 1.20,
            max_overlap=MAX_GENERATED_OVERLAP,
            rng=None if tour_index == 0 else rng,
        )
        if tour_nodes is None:
            continue
        signature = _route_signature(tour_nodes)
        if signature in seen_routes:
            continue
        seen_routes.add(signature)
        tour_route = _route_from_nodes(graph, tour_nodes)
        tour_score = score_route(
            tour_route,
            points,
            radius_m,
            target_distance_km,
            walking_speed_kmh=walking_speed_kmh,
        )
        candidates_tested += 1
        if (
            tour_score.distance_km <= target_distance_km * 1.20
            and tour_score.overlap_ratio <= MAX_GENERATED_OVERLAP
        ):
            beam.append((tour_nodes, tour_route, tour_score))
            if tour_score.covered_count > best_tour_covered:
                best_tour_covered = tour_score.covered_count
                _notify(
                    progress_callback,
                    phase="tour_seed",
                    message=(
                        f"Best-roads tour seed: {tour_score.covered_count} covered, "
                        f"{tour_score.distance_km:.2f} km"
                    ),
                    covered=tour_score.covered_count,
                    distance_km=tour_score.distance_km,
                    score=tour_score.final_score,
                )
    if benchmark_seed is not None:
        beam.append(benchmark_seed)
        seen_routes.add(_route_signature(benchmark_seed[0]))
    beam, region_groups = _niche_beam(
        beam, region_of, gen_key,
        per_region=region_per, max_regions=region_max, hard_cap=beam_cap,
        protected=seed_protected | hot_regions,
    )
    attempts = 0
    seed_index = 0
    while (
        time.monotonic() < seed_deadline
        and not _stop_requested(stop_event)
        and attempts < max(200, len(seeds) * 3)
        and len(beam) < population_size
    ):
        attempts += 1
        start = seeds[seed_index % len(seeds)]
        seed_index += 1
        seed_nodes = random_road_loop(
            graph,
            edge_coverage,
            start,
            target_distance_km * 1000 * 1.20,
            rng,
            minimum_ratio=2 / 3,
            max_overlap=MAX_GENERATED_OVERLAP,
        )
        if seed_nodes is None:
            continue
        signature = _route_signature(seed_nodes)
        if signature in seen_routes:
            continue
        seen_routes.add(signature)
        _notify(
            progress_callback,
            phase="testing",
            message=f"Scoring sampled loop {len(beam) + 1}",
            iteration=0,
            max_iterations=max_iterations,
        )
        candidates_tested += 1
        seed_route = _route_from_nodes(graph, seed_nodes)
        seed_score = score_route(
            seed_route,
            points,
            radius_m,
            target_distance_km,
            walking_speed_kmh=walking_speed_kmh,
        )
        if (
            seed_score.distance_km <= target_distance_km * 1.20
            and seed_score.overlap_ratio <= MAX_GENERATED_OVERLAP
        ):
            beam.append((seed_nodes, seed_route, seed_score))
            beam, region_groups = _niche_beam(
                beam, region_of, gen_key,
                per_region=region_per, max_regions=region_max, hard_cap=beam_cap,
                protected=seed_protected | hot_regions,
            )
        else:
            constraint_rejections += 1
    if not beam:
        raise ValueError(
            "Random sampling could not construct a closed walkable loop within "
            "the distance and overlap limits. Increase maximum runtime."
        )
    nodes, route, best_score = beam[0]
    starting_score = best_score
    score_history.append(
        _history_entry(0, best_score, benchmark_score, "initial_best")
    )
    _notify(
        progress_callback,
        phase="baseline",
        message=(
            f"Initial elite route: {best_score.covered_count} covered, "
            f"{best_score.distance_km:.2f} km"
        ),
        score=best_score.final_score,
        covered=best_score.covered_count,
        distance_km=best_score.distance_km,
        points_per_km=best_score.points_per_km,
        benchmark_difference=(
            None
            if benchmark_score is None
            else best_score.covered_count - benchmark_score.covered_count
        ),
        route=route,
        route_score=best_score,
    )
    current = beam[0]
    iterations = 0
    accepted = 0
    region_birth: dict[tuple[int, int], int] = {
        key: 0 for key in _group_regions(beam, region_of, gen_key)
    }
    while (
        time.monotonic() < deadline
        and not _stop_requested(stop_event)
        and (max_runtime_s is None or iterations < max_iterations)
    ):
        iterations += 1
        region_groups = _group_regions(beam, region_of, gen_key)
        for key in region_groups:
            region_birth.setdefault(key, iterations)
        protected_regions = hot_regions | {
            key
            for key, birth in region_birth.items()
            if iterations - birth < _REGION_PROTECT_ITERS
        }
        if rng.random() < 0.30:
            parent = current
        else:
            # Pick a region uniformly first, then a strong member of it, so the
            # eastern (or any) niche gets an equal share of refinement effort
            # rather than every parent coming from the dominant region.
            members = rng.choice(list(region_groups.values()))
            parent = rng.choice(members[: min(6, len(members))])
        parent_nodes, _, parent_score = parent
        candidates: list[tuple[str, list[Any]]] = [
            ("remove_micro_loop", candidate)
            for candidate in micro_loop_cleanup_candidates(graph, parent_nodes)
        ]
        candidates.extend(
            named_candidate_mutations(
                graph,
                parent_nodes,
                [item for item in parent_score.point_distances if not item.covered],
                rng,
            )
        )
        parent_node_set = set(parent_nodes)
        density_targets = [
            target for target in seeds[:120] if target not in parent_node_set
        ]
        rng.shuffle(density_targets)
        for target in density_targets[:3]:
            density_detour = insert_node_detour(graph, parent_nodes, target)
            if density_detour:
                candidates.append(
                    ("add_high_value_road_segment", density_detour)
                )
        if len(density_targets) >= 2:
            bridge = bridge_high_value_clusters(
                graph, parent_nodes, density_targets[0], density_targets[1]
            )
            if bridge:
                candidates.append(("bridge_high_value_clusters", bridge))
        if parent_score.distance_km < target_distance_km * 0.95:
            cycle = insert_nearby_cycle(graph, parent_nodes, rng)
            if cycle:
                candidates.append(("add_high_value_side_loop", cycle))
        if iterations % 3 == 0 and len(region_groups) >= 2:
            # Merge the parent loop with a strong loop from a *different* dense
            # region into one spanning route. This builds the two-cluster shape
            # by construction instead of waiting for local moves to creep across
            # the gap — the move that turns "stuck in one cluster" into a jump.
            parent_region = region_of(parent_nodes)
            other_keys = [key for key in region_groups if key != parent_region]
            hot_others = [key for key in other_keys if key in hot_regions] or other_keys
            if hot_others:
                other_loop = region_groups[rng.choice(hot_others)][0][0]
                merged = _merge_clusters(
                    graph,
                    edge_coverage,
                    parent_nodes,
                    other_loop,
                    target_distance_km * 1000 * 1.20,
                )
                if merged and len(merged) >= 3:
                    candidates.append(("merge_two_clusters", merged))
        if iterations % 5 == 0:
            # Bias restarts toward dense seed regions the beam has not yet
            # colonised, so the search actively jumps to unexplored clusters
            # (e.g. the eastern mass) instead of resampling the current area.
            occupied = set(region_groups.keys())
            unexplored = [
                seed
                for seed in seeds
                if _region_key(graph, [seed], region_x_scale, region_grid_m)
                not in occupied
            ]
            restart_pool = unexplored or seeds
            restart_nodes = random_road_loop(
                graph,
                edge_coverage,
                rng.choice(restart_pool),
                target_distance_km * 1000 * 1.20,
                rng,
                minimum_ratio=2 / 3,
                max_overlap=MAX_GENERATED_OVERLAP,
            )
            if restart_nodes:
                candidates.append(("explore_new_region", restart_nodes))
        rng.shuffle(candidates)
        _notify(
            progress_callback,
            phase="iteration",
            message=f"Iteration {iterations}: {len(candidates)} candidate mutations",
            iteration=iterations,
            max_iterations=max_iterations,
            score=best_score.final_score,
            covered=best_score.covered_count,
            distance_km=best_score.distance_km,
            points_per_km=best_score.points_per_km,
            benchmark_difference=(
                None
                if benchmark_score is None
                else best_score.covered_count - benchmark_score.covered_count
            ),
            accepted=accepted,
        )
        for candidate_index, (mutation_type, candidate) in enumerate(
            candidates, start=1
        ):
            if _stop_requested(stop_event):
                break
            candidates_tested += 1
            _notify(
                progress_callback,
                phase="testing",
                message=(
                    f"Testing {mutation_type} "
                    f"({candidate_index}/{len(candidates)})"
                ),
                iteration=iterations,
                max_iterations=max_iterations,
                score=best_score.final_score,
                covered=best_score.covered_count,
                accepted=accepted,
                mutation_type=mutation_type,
            )
            candidate = _ensure_closed(graph, candidate)
            if len(candidate) < 3:
                # A mutation collapsed the loop to a degenerate path; skip it
                # rather than letting it raise while building coordinates.
                rejected_summary["degenerate_candidate"] += 1
                continue
            signature = _route_signature(candidate)
            if signature in seen_routes:
                rejected_summary["duplicate_route"] += 1
                continue
            seen_routes.add(signature)
            if len(seen_routes) > 50_000:
                seen_routes = {
                    _route_signature(state[0]) for state in beam
                }
            candidate_route = _route_from_nodes(graph, candidate)
            candidate_score = score_route(
                candidate_route,
                points,
                radius_m,
                target_distance_km,
                walking_speed_kmh=walking_speed_kmh,
            )
            if candidate_score.overlap_ratio > MAX_GENERATED_OVERLAP:
                constraint_rejections += 1
                rejected_summary["overlap_above_20_percent"] += 1
                continue
            # Distance is a hard ceiling only (no lower bound): reject anything
            # over the budget, but never penalise a shorter, higher-coverage route.
            if candidate_score.distance_km > target_distance_km * 1.20:
                constraint_rejections += 1
                rejected_summary["distance_above_ceiling"] += 1
                continue
            added_to_beam = False
            if gen_key(candidate_score) > gen_key(best_score):
                previous = best_score
                nodes, route, best_score = candidate, candidate_route, candidate_score
                accepted += 1
                beam.append((candidate, candidate_route, candidate_score))
                added_to_beam = True
                reason = _acceptance_reason(previous, candidate_score)
                accepted_log.append(
                    _mutation_log(
                        iterations, mutation_type, previous, candidate_score, reason
                    )
                )
                if len(accepted_log) > 5_000:
                    accepted_log = accepted_log[-5_000:]
                score_history.append(
                    _history_entry(
                        iterations,
                        candidate_score,
                        benchmark_score,
                        mutation_type,
                    )
                )
                if len(score_history) > 5_000:
                    score_history = score_history[-5_000:]
                _notify(
                    progress_callback,
                    phase="accepted",
                    message=(
                        f"Accepted {mutation_type}: covered "
                        f"{previous.covered_count} -> "
                        f"{candidate_score.covered_count}"
                    ),
                    iteration=iterations,
                    max_iterations=max_iterations,
                    score=candidate_score.final_score,
                    covered=candidate_score.covered_count,
                    distance_km=candidate_score.distance_km,
                    points_per_km=candidate_score.points_per_km,
                    accepted=accepted,
                    mutation_type=mutation_type,
                    reason=reason,
                    benchmark_difference=(
                        None
                        if benchmark_score is None
                        else candidate_score.covered_count
                        - benchmark_score.covered_count
                    ),
                    route=candidate_route,
                    route_score=candidate_score,
                )
            else:
                elapsed_ratio = (
                    0.0
                    if max_runtime_s is None
                    else min(
                        1.0,
                        (time.monotonic() - search_started)
                        / max(max_runtime_s, 0.001),
                    )
                )
                temperature = max(
                    annealing_end_temp,
                    annealing_start_temp * (1.0 - elapsed_ratio),
                )
                coverage_delta = (
                    candidate_score.covered_count - parent_score.covered_count
                )
                anneal_accept = (
                    gen_key(candidate_score) > gen_key(parent_score)
                    or rng.random()
                    < math.exp(min(0.0, coverage_delta / temperature))
                )
                if anneal_accept:
                    current = (candidate, candidate_route, candidate_score)
                    beam.append(current)
                    added_to_beam = True
                    accepted_log.append(
                        _mutation_log(
                            iterations,
                            mutation_type,
                            parent_score,
                            candidate_score,
                            "simulated_annealing_exploration",
                        )
                    )
                    if len(accepted_log) > 5_000:
                        accepted_log = accepted_log[-5_000:]
                else:
                    rejected_summary["not_better_and_annealing_rejected"] += 1
            if not added_to_beam and mutation_type in _EXPLORE_MUTATIONS:
                # Force the fresh loop into the beam so its region gets an elite
                # slot. Niching keeps it separate from the dominant region, and
                # region-uniform parent selection then refines it until it can
                # overtake the incumbent on coverage.
                current = (candidate, candidate_route, candidate_score)
                beam.append(current)
            # Record when this candidate's region first appears so a freshly
            # discovered area is protected from culling while it matures.
            region_birth.setdefault(region_of(candidate), iterations)
            protected_regions = hot_regions | {
                key
                for key, birth in region_birth.items()
                if iterations - birth < _REGION_PROTECT_ITERS
            }
            beam, region_groups = _niche_beam(
                beam, region_of, gen_key,
                per_region=region_per, max_regions=region_max, hard_cap=beam_cap,
                protected=protected_regions,
            )
            nodes, route, best_score = beam[0]
    nodes, route, best_score = beam[0]
    benchmark_comparison = _compare_to_benchmark(
        best_score, benchmark_score, target_distance_km
    )
    debug_data = {
        "approximate_optimisation": True,
        "stopped_by_user": _stop_requested(stop_event),
        "benchmark_stats": (
            None
            if benchmark_score is None
            else benchmark_score.to_dict(include_points=False)
        ),
        "best_generated_stats": best_score.to_dict(include_points=False),
        "benchmark_comparison": benchmark_comparison,
        "top_seed_segments": seed_diagnostics,
        "score_history": score_history,
        "accepted_mutations": accepted_log,
        "rejected_mutation_summary": dict(rejected_summary),
        "final_score_breakdown": best_score.score_breakdown,
        "search": {
            "iterations": iterations,
            "candidates_tested": candidates_tested,
            "accepted_best_mutations": accepted,
            "constraint_rejections": constraint_rejections,
            "elite_size": elite_size,
            "population_size": population_size,
            "seed": seed,
        },
    }
    completion_message = (
        f"Stopped with best-so-far route: {best_score.covered_count} covered"
        if _stop_requested(stop_event)
        else f"Complete: best route covers {best_score.covered_count} points"
    )
    if benchmark_score is not None:
        completion_message += (
            " — benchmark beaten"
            if benchmark_comparison["beats_benchmark"]
            else " — benchmark not beaten"
        )
    _notify(
        progress_callback,
        phase="complete",
        message=completion_message,
        iteration=iterations,
        max_iterations=max_iterations,
        score=best_score.final_score,
        covered=best_score.covered_count,
        distance_km=best_score.distance_km,
        accepted=accepted,
        candidates_tested=candidates_tested,
        constraint_rejections=constraint_rejections,
        benchmark_difference=benchmark_comparison.get(
            "covered_points_difference"
        ),
        beats_benchmark=benchmark_comparison.get("beats_benchmark"),
    )
    return OptimisationResult(
        route,
        best_score,
        iterations,
        starting_score=starting_score,
        accepted_mutations=accepted,
        candidates_tested=candidates_tested,
        constraint_rejections=constraint_rejections,
        benchmark_score=benchmark_score,
        benchmark_route=benchmark_route,
        debug_data=debug_data,
    )


def _ensure_closed(graph: nx.MultiGraph, nodes: list[Any]) -> list[Any]:
    if nodes[0] == nodes[-1]:
        return nodes
    return nodes + shortest_path(graph, nodes[-1], nodes[0])[1:]


def _route_from_nodes(graph: nx.MultiGraph, nodes: list[Any]) -> RouteData:
    return RouteData(graph_route_coordinates(graph, nodes), source_format="osm", graph_nodes=list(nodes))


def _region_key(
    graph: nx.MultiGraph, nodes: list[Any], x_scale: float, grid_m: float
) -> tuple[int, int]:
    """Bucket a route (or single node) by the grid cell of its centroid."""

    sum_x = 0.0
    sum_y = 0.0
    count = 0
    for node in nodes:
        data = graph.nodes[node]
        sum_x += float(data["x"])
        sum_y += float(data["y"])
        count += 1
    centroid_x = (sum_x / count) * x_scale
    centroid_y = (sum_y / count) * 111_320
    return (int(round(centroid_x / grid_m)), int(round(centroid_y / grid_m)))


def _best_coverage_arc(
    coverage: Any, loop: list[Any], max_length_m: float
) -> list[Any] | None:
    """Return the contiguous arc of a loop covering the most spawns within a length."""

    nodes = loop[:-1] if len(loop) > 1 and loop[0] == loop[-1] else loop
    count = len(nodes)
    if count < 2:
        return None
    sequence = nodes + nodes  # allow the window to wrap around the cycle
    best_arc: list[Any] | None = None
    best_cover = -1
    for start in range(count):
        length = 0.0
        covered: set[int] = set()
        end = start
        while end < start + count:
            edge = frozenset((sequence[end], sequence[end + 1]))
            edge_length = coverage.edge_lengths.get(edge, 0.0)
            if length + edge_length > max_length_m:
                break
            length += edge_length
            covered.update(coverage.edge_points.get(edge, ()))
            end += 1
        if len(covered) > best_cover and end > start:
            best_cover = len(covered)
            best_arc = sequence[start : end + 1]
    return best_arc


def _merge_clusters(
    graph: nx.MultiGraph,
    coverage: Any,
    loop_a: list[Any],
    loop_b: list[Any],
    budget_m: float,
) -> list[Any] | None:
    """Splice the best arcs of two loops into one spanning route.

    Two full-budget loops cannot simply be joined (that doubles the distance), so
    we take the highest-coverage ~half of each loop and connect the two arcs with
    two short road connectors — entering and leaving each cluster by different
    streets to keep overlap low. The result is a single budget-sized loop that
    covers both clusters, which the optimiser then scores like any candidate.
    """

    # Reserve distance for the two connectors (out and back between clusters),
    # so the spanning loop lands within budget. If the clusters are too far apart
    # to bridge and still cover meaningful arcs, spanning isn't feasible here.
    connector_reserve = 2.0 * 1.4 * _min_loop_distance_m(graph, loop_a, loop_b)
    arc_total = budget_m - connector_reserve
    if arc_total < budget_m * 0.30:
        return None
    arc_length = arc_total / 2.0
    arc_a = _best_coverage_arc(coverage, loop_a, arc_length)
    arc_b = _best_coverage_arc(coverage, loop_b, arc_length)
    if not arc_a or not arc_b or len(arc_a) < 2 or len(arc_b) < 2:
        return None
    start_a, end_a = arc_a[0], arc_a[-1]
    best: tuple[list[Any], float] | None = None
    for oriented_b in (arc_b, arc_b[::-1]):
        start_b, end_b = oriented_b[0], oriented_b[-1]
        try:
            connector_1 = shortest_path(graph, end_a, start_b)
            connector_2 = shortest_path(graph, end_b, start_a)
        except nx.NetworkXNoPath:
            continue
        merged = arc_a + connector_1[1:] + oriented_b[1:] + connector_2[1:]
        length = path_length_m(graph, merged)
        if best is None or length < best[1]:
            best = (merged, length)
    if best is None:
        return None
    merged, merged_length = best
    if merged[0] != merged[-1]:
        try:
            tail = shortest_path(graph, merged[-1], merged[0])[1:]
        except nx.NetworkXNoPath:
            return None
        merged = merged + tail
        merged_length = path_length_m(graph, merged)
    if merged_length > budget_m or len(merged) < 3:
        return None
    return merged


def _min_loop_distance_m(
    graph: nx.MultiGraph, loop_a: list[Any], loop_b: list[Any]
) -> float:
    """Approximate the closest distance in metres between two loops' nodes."""

    a_nodes = list(set(loop_a))
    b_coords = [
        (float(graph.nodes[n]["x"]), float(graph.nodes[n]["y"])) for n in set(loop_b)
    ]
    if not a_nodes or not b_coords:
        return math.inf
    mean_lat = sum(float(graph.nodes[n]["y"]) for n in a_nodes) / len(a_nodes)
    lon_scale = 111_320 * math.cos(math.radians(mean_lat))
    best = math.inf
    for node in a_nodes:
        xa = float(graph.nodes[node]["x"]) * lon_scale
        ya = float(graph.nodes[node]["y"]) * 111_320
        for xb, yb in b_coords:
            distance = (xa - xb * lon_scale) ** 2 + (ya - yb * 111_320) ** 2
            if distance < best:
                best = distance
    return math.sqrt(best)


def _dense_point_regions(
    points: list[PointOfInterest],
    x_scale: float,
    grid_m: float,
    *,
    count: int,
) -> set[tuple[int, int]]:
    """Return the region cells holding the most spawns.

    These are protected in the beam regardless of their current loop quality, so
    a dense cluster always keeps a niche and a refinement budget instead of being
    culled while its loop is still raw.
    """

    counts: Counter[tuple[int, int]] = Counter()
    for point in points:
        counts[
            (
                int(round(point.lon * x_scale / grid_m)),
                int(round(point.lat * 111_320 / grid_m)),
            )
        ] += 1
    return {key for key, _ in counts.most_common(count)}


def _group_regions(
    beam: list[tuple[list[Any], RouteData, RouteScore]],
    key_fn: Callable[[list[Any]], tuple[int, int]],
    gen_key: Callable[[RouteScore], tuple[int, float, float]],
) -> dict[tuple[int, int], list[tuple[list[Any], RouteData, RouteScore]]]:
    groups: dict[tuple[int, int], list[tuple[list[Any], RouteData, RouteScore]]] = {}
    for state in beam:
        groups.setdefault(key_fn(state[0]), []).append(state)
    for members in groups.values():
        members.sort(key=lambda state: gen_key(state[2]), reverse=True)
    return groups


def _niche_beam(
    beam: list[tuple[list[Any], RouteData, RouteScore]],
    key_fn: Callable[[list[Any]], tuple[int, int]],
    gen_key: Callable[[RouteScore], tuple[int, float, float]],
    *,
    per_region: int,
    max_regions: int,
    hard_cap: int,
    protected: set[tuple[int, int]] | None = None,
) -> tuple[
    list[tuple[list[Any], RouteData, RouteScore]],
    dict[tuple[int, int], list[tuple[list[Any], RouteData, RouteScore]]],
]:
    """Trim the beam while preserving the strongest loops of each region.

    Keeps up to ``per_region`` elites from each of the best ``max_regions``
    regions, then applies an overall ``hard_cap``. The returned beam is sorted
    best-first so ``beam[0]`` is the global best, but distinct regions survive
    instead of being swamped by many near-identical loops from one area.

    ``protected`` regions are always retained (their elites survive regardless
    of rank or ``hard_cap``). This gives a newly discovered dense region time to
    be refined before it has to out-score established regions — without it, a
    raw low-coverage loop in a better area is culled on the iteration it appears.
    """

    protected = protected or set()
    groups = _group_regions(beam, key_fn, gen_key)
    capped = {key: members[:per_region] for key, members in groups.items()}
    ranked_keys = [
        key
        for key, _ in sorted(
            capped.items(), key=lambda item: gen_key(item[1][0][2]), reverse=True
        )
    ]
    keep_keys = ranked_keys[:max_regions]
    keep_keys += [
        key for key in ranked_keys if key in protected and key not in keep_keys
    ]
    pinned = [
        state for key in keep_keys if key in protected for state in capped[key]
    ]
    others = [
        state for key in keep_keys if key not in protected for state in capped[key]
    ]
    others.sort(key=lambda state: gen_key(state[2]), reverse=True)
    # Pinned (protected) members are never dropped; the cap only trims the rest.
    trimmed = pinned + others[: max(0, hard_cap - len(pinned))]
    trimmed.sort(key=lambda state: gen_key(state[2]), reverse=True)
    return trimmed, _group_regions(trimmed, key_fn, gen_key)


def _generation_key(score: RouteScore, distance_budget_km: float) -> tuple[int, float, float]:
    """Maximise spawns caught; distance is only a ceiling, enforced elsewhere.

    Coverage is the goal, so a shorter route that catches more must win — it is
    never out-ranked for being "too short". Among equal coverage we prefer the
    more efficient route (higher catches per km, then fewer penalties), which
    keeps loops tight without ever sacrificing a catch.
    """

    return (
        score.covered_count,
        score.points_per_km,
        score.final_score - score.overlap_ratio,
    )


def _coords_length_km(coordinates: list[tuple[float, float]]) -> float:
    """Approximate the length of a (lon, lat) polyline in kilometres."""

    total = 0.0
    for (lon1, lat1), (lon2, lat2) in zip(coordinates, coordinates[1:]):
        mean_lat = math.radians((lat1 + lat2) / 2)
        total += math.hypot(
            (lon2 - lon1) * 111_320 * math.cos(mean_lat),
            (lat2 - lat1) * 111_320,
        )
    return total / 1000


def _route_signature(nodes: list[Any]) -> frozenset[frozenset[Any]]:
    return frozenset(frozenset((u, v)) for u, v in zip(nodes, nodes[1:]))


def _stop_requested(stop_event: Any | None) -> bool:
    return bool(stop_event is not None and stop_event.is_set())


def _history_entry(
    iteration: int,
    score: RouteScore,
    benchmark: RouteScore | None,
    source: str,
) -> dict[str, Any]:
    return {
        "iteration": iteration,
        "source": source,
        "covered_points": score.covered_count,
        "distance_km": score.distance_km,
        "points_per_km": score.points_per_km,
        "score": score.final_score,
        "difference_vs_benchmark": (
            None
            if benchmark is None
            else score.covered_count - benchmark.covered_count
        ),
    }


def _mutation_log(
    iteration: int,
    mutation_type: str,
    before: RouteScore,
    after: RouteScore,
    reason: str,
) -> dict[str, Any]:
    return {
        "iteration": iteration,
        "mutation_type": mutation_type,
        "covered_before": before.covered_count,
        "covered_after": after.covered_count,
        "distance_before_km": before.distance_km,
        "distance_after_km": after.distance_km,
        "score_before": before.final_score,
        "score_after": after.final_score,
        "reason": reason,
    }


def _acceptance_reason(before: RouteScore, after: RouteScore) -> str:
    if after.covered_count > before.covered_count:
        return "more_unique_covered_points"
    if after.points_per_km > before.points_per_km:
        return "same_coverage_better_points_per_km"
    return "same_primary_metrics_better_penalties"


def _compare_to_benchmark(
    generated: RouteScore,
    benchmark: RouteScore | None,
    target_distance_km: float,
) -> dict[str, Any]:
    if benchmark is None:
        return {"beats_benchmark": None, "reason": "no_benchmark_supplied"}
    # Distance is only a ceiling now: a route "beats" the benchmark by catching
    # more spawns within the budget, regardless of being shorter.
    generated_within_ceiling = generated.distance_km <= target_distance_km * 1.20
    more_covered = (
        generated.covered_count > benchmark.covered_count
        and generated_within_ceiling
    )
    efficient_with_acceptable_loss = (
        generated.points_per_km > benchmark.points_per_km
        and generated.covered_count >= benchmark.covered_count * 0.90
        and generated_within_ceiling
    )
    beats = more_covered or efficient_with_acceptable_loss
    return {
        "beats_benchmark": beats,
        "covered_points_difference": (
            generated.covered_count - benchmark.covered_count
        ),
        "distance_difference_km": round(
            generated.distance_km - benchmark.distance_km, 4
        ),
        "points_per_km_difference": round(
            generated.points_per_km - benchmark.points_per_km, 3
        ),
        "reason": (
            "more_covered_points_at_similar_distance"
            if more_covered
            else (
                "better_efficiency_with_acceptable_coverage_loss"
                if efficient_with_acceptable_loss
                else "generated_route_did_not_beat_benchmark"
            )
        ),
    }


def _notify(callback: ProgressCallback | None, **event: Any) -> None:
    if callback is not None:
        callback(event)
