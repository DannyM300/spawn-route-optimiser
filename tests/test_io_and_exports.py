from __future__ import annotations

import io
import json
import zipfile

from spawn_route_optimiser.engine.exports import export_results
from spawn_route_optimiser.engine.input_loader import load_points
from spawn_route_optimiser.engine.models import PointOfInterest, RouteData
from spawn_route_optimiser.engine.route_parser import load_route
from spawn_route_optimiser.engine.scoring import score_route


def test_load_documented_json_and_csv_formats() -> None:
    json_points = load_points(
        io.BytesIO(b'[{"i":"v0","p":[53.395,-2.17]}]'), "points.json"
    )
    csv_points = load_points(io.BytesIO(b"id,lat,lon\nv1,53.396,-2.171\n"), "points.csv")

    assert json_points[0] == PointOfInterest("v0", 53.395, -2.17)
    assert csv_points[0].id == "v1"


def test_load_json_content_from_txt_file() -> None:
    points = load_points(
        io.BytesIO(b'[{"i":"v0","p":[53.395,-2.17]}]'), "message.txt"
    )

    assert points[0] == PointOfInterest("v0", 53.395, -2.17)


def test_load_gpx_and_kmz() -> None:
    gpx = b"""<?xml version="1.0"?>
<gpx version="1.1" creator="test" xmlns="http://www.topografix.com/GPX/1/1">
  <trk><trkseg><trkpt lat="53.395" lon="-2.17"/><trkpt lat="53.396" lon="-2.169"/></trkseg></trk>
</gpx>"""
    assert len(load_route(io.BytesIO(gpx), "route.gpx").coordinates) == 2
    kml = b"""<kml xmlns="http://www.opengis.net/kml/2.2"><Document><Placemark>
<LineString><coordinates>-2.17,53.395,0 -2.169,53.396,0</coordinates></LineString>
</Placemark></Document></kml>"""
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as kmz:
        kmz.writestr("doc.kml", kml)
    assert load_route(io.BytesIO(archive.getvalue()), "route.kmz").source_format == "kmz"


def test_export_bundle(tmp_path) -> None:
    route = RouteData([(-2.17, 53.395), (-2.169, 53.396)])
    score = score_route(route, [PointOfInterest("v0", 53.395, -2.17)])

    paths = export_results(
        route,
        score,
        tmp_path,
        debug_data={
            "top_seed_segments": [],
            "benchmark_stats": None,
            "best_generated_stats": score.to_dict(include_points=False),
        },
    )

    assert all(path.exists() for path in paths.values())
    stats = json.loads(paths["stats"].read_text(encoding="utf-8"))
    assert stats["covered_count"] == 1
    assert "point_distances" not in stats
    assert paths["optimiser_debug"].exists()
    assert paths["debug_map"].exists()
