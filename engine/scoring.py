from __future__ import annotations

from collections.abc import Iterable

from shapely.geometry import LineString

from .coverage import calculate_coverage, wasted_distance_km
from .geometry import line_overlap_ratio, project_route_and_points, route_line
from .models import PointOfInterest, RouteData, RouteScore, ensure_points


def score_route(
    route: RouteData | LineString | Iterable[tuple[float, float]],
    points: Iterable[PointOfInterest | dict],
    radius_m: float = 80,
    target_distance_km: float | None = None,
    *,
    walking_speed_kmh: float = 5,
) -> RouteScore:
    """Score a WGS84 route using distance to its full geometry.

    The dominant term is unique covered points. Efficiency, target adherence,
    repeated segments and route length outside all point buffers refine the score.
    """

    if radius_m <= 0:
        raise ValueError("radius_m must be positive")
    if walking_speed_kmh <= 0:
        raise ValueError("walking_speed_kmh must be positive")
    normalised_points = ensure_points(points)
    line_wgs84 = route_line(route)
    if line_wgs84.is_empty or len(line_wgs84.coords) < 2:
        raise ValueError("Route must be a non-empty line with at least two coordinates")
    line_m, projected_points, _ = project_route_and_points(
        line_wgs84, [(point.lon, point.lat) for point in normalised_points]
    )
    point_results = calculate_coverage(line_m, normalised_points, projected_points, radius_m)
    covered = sum(item.covered for item in point_results)
    total = len(point_results)
    distance_km = line_m.length / 1000
    points_per_km = covered / distance_km if distance_km > 0 else 0.0
    overlap = line_overlap_ratio(line_m)
    wasted = wasted_distance_km(line_m, projected_points, radius_m)
    if target_distance_km is None:
        distance_excess = 0.0
    else:
        tolerance_km = target_distance_km * 0.20
        distance_excess = max(
            0.0, abs(distance_km - target_distance_km) - tolerance_km
        )
    # Coverage is the primary term and efficiency is secondary. Distance has
    # no penalty within ±20%; outside that band it becomes progressively less
    # competitive without making the candidate impossible to explore.
    coverage_component = covered * 100.0
    efficiency_component = points_per_km * 10.0
    distance_penalty = distance_excess * 250.0
    overlap_penalty = overlap * 100.0
    wasted_penalty = wasted * 5.0
    final_score = (
        coverage_component
        + efficiency_component
        - distance_penalty
        - overlap_penalty
        - wasted_penalty
    )
    return RouteScore(
        covered_count=covered,
        uncovered_count=total - covered,
        total_points=total,
        coverage_percent=round(100 * covered / total, 2) if total else 0.0,
        distance_km=round(distance_km, 4),
        estimated_minutes=round(distance_km / walking_speed_kmh * 60, 2),
        points_per_km=round(points_per_km, 3),
        point_distances=point_results,
        final_score=round(final_score, 3),
        radius_m=float(radius_m),
        target_distance_km=target_distance_km,
        overlap_ratio=round(overlap, 4),
        wasted_distance_km=round(wasted, 4),
        score_breakdown={
            "unique_covered_points": round(coverage_component, 3),
            "points_per_km": round(efficiency_component, 3),
            "distance_penalty": round(-distance_penalty, 3),
            "overlap_penalty": round(-overlap_penalty, 3),
            "wasted_distance_penalty": round(-wasted_penalty, 3),
        },
    )
