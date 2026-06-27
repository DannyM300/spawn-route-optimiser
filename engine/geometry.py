from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from pyproj import CRS, Transformer
from shapely.geometry import LineString, Point
from shapely.ops import transform

from .models import RouteData


def route_line(route: RouteData | LineString | Iterable[tuple[float, float]]) -> LineString:
    if isinstance(route, RouteData):
        return route.line
    if isinstance(route, LineString):
        return route
    line = LineString(list(route))
    if len(line.coords) < 2:
        raise ValueError("A route requires at least two coordinates")
    return line


def local_metric_crs(longitude: float, latitude: float) -> CRS:
    """Return the local WGS84 UTM CRS, suitable for metre measurements."""

    zone = min(60, max(1, int((longitude + 180) / 6) + 1))
    epsg = (32600 if latitude >= 0 else 32700) + zone
    return CRS.from_epsg(epsg)


def project_route_and_points(
    line_wgs84: LineString, point_coords: Iterable[tuple[float, float]]
) -> tuple[LineString, list[Point], CRS]:
    center = line_wgs84.centroid
    crs = local_metric_crs(center.x, center.y)
    transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    projected_line = transform(transformer.transform, line_wgs84)
    projected_points = [Point(*transformer.transform(lon, lat)) for lon, lat in point_coords]
    return projected_line, projected_points, crs


def line_overlap_ratio(line_m: LineString) -> float:
    """Estimate exact/retraced overlap from repeated projected route segments."""

    totals: dict[tuple[tuple[float, float], tuple[float, float]], float] = defaultdict(float)
    unique_lengths: dict[tuple[tuple[float, float], tuple[float, float]], float] = {}
    coordinates = list(line_m.coords)
    for start, end in zip(coordinates, coordinates[1:]):
        a = (round(start[0], 1), round(start[1], 1))
        b = (round(end[0], 1), round(end[1], 1))
        key = tuple(sorted((a, b)))  # type: ignore[assignment]
        length = Point(start).distance(Point(end))
        totals[key] += length
        unique_lengths[key] = max(unique_lengths.get(key, 0.0), length)
    total = sum(totals.values())
    if total == 0:
        return 0.0
    return max(0.0, min(1.0, 1.0 - sum(unique_lengths.values()) / total))


def graph_route_coordinates(graph: Any, nodes: list[Any]) -> list[tuple[float, float]]:
    """Expand graph node paths using each OSM edge's actual geometry."""

    if len(nodes) < 2:
        raise ValueError("A graph route requires at least two nodes")
    coordinates: list[tuple[float, float]] = []
    for u, v in zip(nodes, nodes[1:]):
        edge_map = graph.get_edge_data(u, v)
        if not edge_map:
            raise ValueError(f"Graph route contains a missing edge: {u!r} -> {v!r}")
        edge = min(edge_map.values(), key=lambda item: float(item.get("length", float("inf"))))
        geometry = edge.get("geometry")
        expected_start = (float(graph.nodes[u]["x"]), float(graph.nodes[u]["y"]))
        expected_end = (float(graph.nodes[v]["x"]), float(graph.nodes[v]["y"]))
        segment = list(geometry.coords) if geometry is not None else [
            expected_start,
            expected_end,
        ]
        if Point(segment[-1]).distance(Point(expected_start)) < Point(segment[0]).distance(Point(expected_start)):
            segment.reverse()
        # OSMnx edge geometries should terminate at their nodes, but some
        # undirected/simplified edges retain slightly offset endpoint values.
        # Pin them to the actual edge nodes so a graph loop exports as a loop.
        segment[0] = expected_start
        segment[-1] = expected_end
        coordinates.extend(segment if not coordinates else segment[1:])
    return [(float(lon), float(lat)) for lon, lat in coordinates]
