from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from shapely.geometry import LineString


@dataclass(frozen=True)
class PointOfInterest:
    id: str
    lat: float
    lon: float
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class RouteData:
    """A route represented as (longitude, latitude) WGS84 coordinates."""

    coordinates: list[tuple[float, float]]
    source_path: Path | None = None
    source_format: str | None = None
    graph_nodes: list[Any] | None = None

    @property
    def line(self) -> LineString:
        if len(self.coordinates) < 2:
            raise ValueError("A route requires at least two coordinates")
        return LineString(self.coordinates)


@dataclass(frozen=True)
class PointDistance:
    id: str
    lat: float
    lon: float
    distance_to_route_m: float
    colour_band: str
    covered: bool


@dataclass
class RouteScore:
    covered_count: int
    uncovered_count: int
    total_points: int
    coverage_percent: float
    distance_km: float
    estimated_minutes: float
    points_per_km: float
    point_distances: list[PointDistance]
    final_score: float
    radius_m: float
    target_distance_km: float | None
    overlap_ratio: float = 0.0
    wasted_distance_km: float = 0.0
    score_breakdown: dict[str, float] = field(default_factory=dict)

    @property
    def distance_to_route_m(self) -> dict[str, float]:
        return {item.id: item.distance_to_route_m for item in self.point_distances}

    @property
    def colour_bands(self) -> dict[str, str]:
        return {item.id: item.colour_band for item in self.point_distances}

    def to_dict(self, include_points: bool = True) -> dict[str, Any]:
        result = asdict(self)
        result["distance_to_route_m"] = self.distance_to_route_m
        result["colour_bands"] = self.colour_bands
        if not include_points:
            result.pop("point_distances", None)
            result.pop("distance_to_route_m", None)
            result.pop("colour_bands", None)
        return result


def ensure_points(points: Iterable[PointOfInterest | dict[str, Any]]) -> list[PointOfInterest]:
    normalised: list[PointOfInterest] = []
    for index, point in enumerate(points):
        if isinstance(point, PointOfInterest):
            normalised.append(point)
            continue
        point_id = str(point.get("id", point.get("i", index)))
        if "p" in point:
            lat, lon = point["p"]
        else:
            lat, lon = point["lat"], point["lon"]
        properties = {
            key: value
            for key, value in point.items()
            if key not in {"id", "i", "p", "lat", "lon"}
        }
        normalised.append(PointOfInterest(point_id, float(lat), float(lon), properties))
    return normalised
