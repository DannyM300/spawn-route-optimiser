from __future__ import annotations

from spawn_route_optimiser.engine.models import PointOfInterest, RouteData
from spawn_route_optimiser.engine.scoring import score_route


def test_scores_full_geometry_not_only_waypoints() -> None:
    route = RouteData([(-2.174, 53.395), (-2.166, 53.395)])
    points = [PointOfInterest("midpoint", 53.395, -2.170)]

    result = score_route(route, points, radius_m=80)

    assert result.covered_count == 1
    assert result.point_distances[0].distance_to_route_m < 0.1
    assert result.point_distances[0].colour_band == "green"


def test_colour_bands_are_relative_to_radius() -> None:
    route = RouteData([(-2.17, 53.39), (-2.17, 53.40)])
    # Longitude offsets at this latitude are approximately 67 m per 0.001 degree.
    points = [
        PointOfInterest("covered", 53.395, -2.1710),
        PointOfInterest("yellow", 53.395, -2.1714),
        PointOfInterest("orange", 53.395, -2.1718),
        PointOfInterest("red", 53.395, -2.1724),
        PointOfInterest("dark", 53.395, -2.1730),
    ]

    result = score_route(route, points, radius_m=80)

    assert [item.colour_band for item in result.point_distances] == [
        "green",
        "yellow",
        "orange",
        "red",
        "dark_red",
    ]


def test_score_result_exposes_distance_and_band_maps() -> None:
    route = RouteData([(-2.17, 53.39), (-2.17, 53.40)])
    result = score_route(route, [{"i": "v0", "p": [53.395, -2.17]}])

    assert result.distance_to_route_m["v0"] < 0.1
    assert result.colour_bands["v0"] == "green"
    assert result.total_points == 1
    assert result.estimated_minutes > 0


def test_distance_has_no_penalty_inside_twenty_percent_tolerance() -> None:
    route = RouteData([(-2.17, 53.39), (-2.17, 53.40)])
    point = PointOfInterest("v0", 53.395, -2.17)
    result = score_route(route, [point], target_distance_km=1.0)

    assert result.score_breakdown["distance_penalty"] == 0
