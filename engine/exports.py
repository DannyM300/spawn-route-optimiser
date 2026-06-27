from __future__ import annotations

import json
from pathlib import Path

import gpxpy
import gpxpy.gpx
import pandas as pd

from .maps import create_debug_map, create_preview_map
from .models import RouteData, RouteScore


def export_gpx(route: RouteData, destination: str | Path, name: str = "Optimised route") -> Path:
    destination = Path(destination)
    gpx = gpxpy.gpx.GPX()
    track = gpxpy.gpx.GPXTrack(name=name)
    segment = gpxpy.gpx.GPXTrackSegment()
    segment.points = [
        gpxpy.gpx.GPXTrackPoint(latitude=lat, longitude=lon)
        for lon, lat in route.coordinates
    ]
    track.segments.append(segment)
    gpx.tracks.append(track)
    destination.write_text(gpx.to_xml(), encoding="utf-8")
    return destination


def export_results(
    route: RouteData,
    score: RouteScore,
    output_dir: str | Path,
    *,
    route_filename: str = "best_route.gpx",
    debug_data: dict | None = None,
    benchmark_route: RouteData | None = None,
) -> dict[str, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "id": item.id,
            "lat": item.lat,
            "lon": item.lon,
            "distance_to_route_m": item.distance_to_route_m,
            "colour_band": item.colour_band,
            "covered": item.covered,
        }
        for item in score.point_distances
    ]
    frame = pd.DataFrame(
        rows,
        columns=["id", "lat", "lon", "distance_to_route_m", "colour_band", "covered"],
    )
    paths = {
        "route": export_gpx(route, output / route_filename),
        "map": output / "preview_map.html",
        "covered": output / "covered_points.csv",
        "uncovered": output / "uncovered_points.csv",
        "all_points": output / "all_points_with_distances.csv",
        "stats": output / "stats.json",
    }
    frame[frame["covered"]].to_csv(paths["covered"], index=False)
    frame[~frame["covered"]].to_csv(paths["uncovered"], index=False)
    frame.to_csv(paths["all_points"], index=False)
    paths["stats"].write_text(
        json.dumps(score.to_dict(include_points=False), indent=2),
        encoding="utf-8",
    )
    create_preview_map(route, score).save(str(paths["map"]))
    if debug_data is not None:
        paths["optimiser_debug"] = output / "optimiser_debug.json"
        paths["debug_map"] = output / "debug_map.html"
        paths["optimiser_debug"].write_text(
            json.dumps(debug_data, indent=2, default=str),
            encoding="utf-8",
        )
        create_debug_map(
            route,
            score,
            benchmark_route=benchmark_route,
            seed_segments=debug_data.get("top_seed_segments", []),
        ).save(str(paths["debug_map"]))
    return paths
