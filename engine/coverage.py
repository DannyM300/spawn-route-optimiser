from __future__ import annotations

from shapely.geometry import LineString, Point
from shapely.ops import unary_union
from shapely.strtree import STRtree

from .models import PointDistance, PointOfInterest


def colour_band(distance_m: float, radius_m: float) -> str:
    missed_by = distance_m - radius_m
    if missed_by <= 0:
        return "green"
    if missed_by <= 20:
        return "yellow"
    if missed_by <= 50:
        return "orange"
    if missed_by <= 100:
        return "red"
    return "dark_red"


def calculate_coverage(
    route_m: LineString,
    points: list[PointOfInterest],
    projected_points: list[Point],
    radius_m: float,
) -> list[PointDistance]:
    """Measure every point against the complete route LineString."""

    # The index cheaply identifies likely covered points. Exact LineString
    # distance is still calculated for every point for exports and colour bands.
    tree = STRtree(projected_points)
    covered_candidates = {int(index) for index in tree.query(route_m.buffer(radius_m))}
    return [
        PointDistance(
            id=source.id,
            lat=source.lat,
            lon=source.lon,
            distance_to_route_m=round(distance, 3),
            colour_band=colour_band(distance, radius_m),
            covered=index in covered_candidates and distance <= radius_m,
        )
        for index, (source, projected) in enumerate(zip(points, projected_points))
        for distance in [projected.distance(route_m)]
    ]


def wasted_distance_km(route_m: LineString, projected_points: list[Point], radius_m: float) -> float:
    """Length of route lying outside every point's collection radius."""

    if not projected_points:
        return route_m.length / 1000
    useful_area = unary_union([point.buffer(radius_m) for point in projected_points])
    return route_m.difference(useful_area).length / 1000
