from __future__ import annotations

import folium

from .models import RouteData, RouteScore


COLOURS = {
    "green": "#2ca25f",
    "yellow": "#ffd92f",
    "orange": "#f28e2b",
    "red": "#e15759",
    "dark_red": "#7f0000",
}


def create_preview_map(route: RouteData, score: RouteScore) -> folium.Map:
    center_lat = sum(lat for _, lat in route.coordinates) / len(route.coordinates)
    center_lon = sum(lon for lon, _ in route.coordinates) / len(route.coordinates)
    preview = folium.Map(location=[center_lat, center_lon], zoom_start=15, control_scale=True)
    folium.PolyLine(
        [(lat, lon) for lon, lat in route.coordinates],
        color="#2563eb",
        weight=5,
        opacity=0.9,
        tooltip=f"Route: {score.distance_km:.2f} km",
    ).add_to(preview)
    for point in score.point_distances:
        folium.CircleMarker(
            location=[point.lat, point.lon],
            radius=4,
            color=COLOURS[point.colour_band],
            fill=True,
            fill_opacity=0.9,
            tooltip=(
                f"{point.id}: {point.distance_to_route_m:.1f} m "
                f"({point.colour_band.replace('_', ' ')})"
            ),
        ).add_to(preview)
    bounds = [(lat, lon) for lon, lat in route.coordinates]
    bounds.extend((item.lat, item.lon) for item in score.point_distances)
    if bounds:
        preview.fit_bounds(bounds, padding=(20, 20))
    return preview


def create_debug_map(
    route: RouteData,
    score: RouteScore,
    *,
    benchmark_route: RouteData | None = None,
    seed_segments: list[dict] | None = None,
) -> folium.Map:
    debug_map = create_preview_map(route, score)
    if benchmark_route is not None:
        folium.PolyLine(
            [(lat, lon) for lon, lat in benchmark_route.coordinates],
            color="#e879f9",
            weight=4,
            opacity=0.8,
            tooltip="Benchmark route",
        ).add_to(debug_map)
    for rank, segment in enumerate(seed_segments or [], start=1):
        coordinates = segment.get("coordinates", [])
        folium.PolyLine(
            [(lat, lon) for lon, lat in coordinates],
            color="#f97316" if rank <= 10 else "#facc15",
            weight=7 if rank <= 10 else 5,
            opacity=0.8,
            tooltip=(
                f"Seed #{rank}: {segment.get('road_name', 'Unnamed road')} — "
                f"{segment.get('covered_points', 0)} points, "
                f"{segment.get('covered_per_m', 0):.3f}/m"
            ),
        ).add_to(debug_map)
    return debug_map
