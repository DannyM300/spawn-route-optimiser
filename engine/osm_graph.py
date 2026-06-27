from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import networkx as nx
import osmnx as ox
from scipy.spatial import cKDTree

from .models import PointOfInterest, RouteData


def load_walkable_graph(
    points: Iterable[PointOfInterest],
    route: RouteData | None = None,
    margin_m: float = 800,
) -> nx.MultiGraph:
    """Download the connected OSM walking graph around the supplied data."""

    coords = [(point.lon, point.lat) for point in points]
    if route is not None:
        coords.extend(route.coordinates)
    if not coords:
        raise ValueError("Cannot load an OSM graph without coordinates")
    west, east = min(c[0] for c in coords), max(c[0] for c in coords)
    south, north = min(c[1] for c in coords), max(c[1] for c in coords)
    mean_lat = (south + north) / 2
    lat_pad = margin_m / 111_320
    lon_pad = margin_m / max(1.0, 111_320 * math.cos(math.radians(mean_lat)))
    bbox = (west - lon_pad, south - lat_pad, east + lon_pad, north + lat_pad)
    try:
        graph = ox.graph.graph_from_bbox(bbox, network_type="walk", simplify=True)
    except (TypeError, AttributeError):
        # Compatibility with OSMnx 1.x: north, south, east, west.
        graph = ox.graph_from_bbox(bbox[3], bbox[1], bbox[2], bbox[0], network_type="walk", simplify=True)
    undirected = ox.convert.to_undirected(graph) if hasattr(ox, "convert") else ox.utils_graph.get_undirected(graph)
    if not nx.is_connected(undirected):
        largest = max(nx.connected_components(undirected), key=len)
        undirected = undirected.subgraph(largest).copy()
    return undirected


def nearest_node(graph: nx.MultiGraph, lon: float, lat: float) -> Any:
    """Find a nearby graph node without OSMnx's optional sklearn dependency."""

    cache = graph.graph.get("_spawn_node_index")
    if cache is None:
        nodes = list(graph.nodes)
        mean_lat = sum(float(graph.nodes[node]["y"]) for node in nodes) / len(nodes)
        lon_scale = math.cos(math.radians(mean_lat))
        coordinates = [
            (float(graph.nodes[node]["x"]) * lon_scale, float(graph.nodes[node]["y"]))
            for node in nodes
        ]
        cache = (nodes, lon_scale, cKDTree(coordinates))
        graph.graph["_spawn_node_index"] = cache
    nodes, lon_scale, tree = cache
    _, index = tree.query((lon * lon_scale, lat))
    return nodes[int(index)]


def shortest_path(graph: nx.MultiGraph, start: Any, end: Any) -> list[Any]:
    if start == end:
        return [start]
    path = nx.shortest_path(graph, start, end, weight="length")
    return list(path)


def path_length_m(graph: nx.MultiGraph, nodes: list[Any]) -> float:
    total = 0.0
    for u, v in zip(nodes, nodes[1:]):
        edge_data = graph.get_edge_data(u, v)
        total += min(float(edge.get("length", 0.0)) for edge in edge_data.values())
    return total


def snap_route_to_graph(graph: nx.MultiGraph, route: RouteData, max_anchors: int = 50) -> list[Any]:
    """Map route samples to OSM and connect anchors along walkable roads."""

    step = max(1, math.ceil(len(route.coordinates) / max_anchors))
    anchors = route.coordinates[::step]
    if anchors[-1] != route.coordinates[-1]:
        anchors.append(route.coordinates[-1])
    nearest = [nearest_node(graph, lon, lat) for lon, lat in anchors]
    nearest = [node for i, node in enumerate(nearest) if i == 0 or node != nearest[i - 1]]
    result: list[Any] = []
    for start, end in zip(nearest, nearest[1:]):
        segment = shortest_path(graph, start, end)
        result.extend(segment if not result else segment[1:])
    if len(result) < 2:
        raise ValueError("Could not snap the input route to a usable OSM path")
    return result
