from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path
from typing import IO
from xml.etree import ElementTree

import gpxpy

from .models import RouteData


def load_route(source: str | Path | IO[bytes], filename: str | None = None) -> RouteData:
    name = filename or getattr(source, "name", None) or str(source)
    suffix = Path(name).suffix.lower()
    data = source.read() if hasattr(source, "read") else Path(source).read_bytes()
    if isinstance(data, str):
        data = data.encode("utf-8")
    source_path = Path(source) if isinstance(source, (str, Path)) else None
    if suffix == ".gpx":
        coords = _parse_gpx(data)
    elif suffix == ".kmz":
        coords = _parse_kmz(data)
    elif suffix == ".kml":
        coords = _parse_kml(data)
    else:
        raise ValueError(f"Unsupported route format: {suffix or name}")
    coords = _deduplicate_consecutive(coords)
    if len(coords) < 2:
        raise ValueError("Route file did not contain a usable line with at least two points")
    return RouteData(coords, source_path=source_path, source_format=suffix.lstrip("."))


def _parse_gpx(data: bytes) -> list[tuple[float, float]]:
    gpx = gpxpy.parse(data.decode("utf-8-sig"))
    tracks = [
        (point.longitude, point.latitude)
        for track in gpx.tracks
        for segment in track.segments
        for point in segment.points
    ]
    if tracks:
        return tracks
    return [(point.longitude, point.latitude) for route in gpx.routes for point in route.points]


def _parse_kmz(data: bytes) -> list[tuple[float, float]]:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith(".kml")]
        if not names:
            raise ValueError("KMZ contains no KML file")
        candidates = [_parse_kml(archive.read(name)) for name in names]
    return max(candidates, key=len)


def _parse_kml(data: bytes) -> list[tuple[float, float]]:
    root = ElementTree.fromstring(data)
    candidates: list[list[tuple[float, float]]] = []
    for element in root.iter():
        tag = element.tag.split("}")[-1]
        if tag == "coordinates" and element.text:
            coords = []
            for token in re.split(r"\s+", element.text.strip()):
                values = token.split(",")
                if len(values) >= 2:
                    coords.append((float(values[0]), float(values[1])))
            if len(coords) >= 2:
                candidates.append(coords)
    # Google gx:Track stores lon lat altitude in individual <coord> elements.
    for track in (e for e in root.iter() if e.tag.split("}")[-1] == "Track"):
        coords = []
        for element in track.iter():
            if element.tag.split("}")[-1] == "coord" and element.text:
                values = element.text.split()
                if len(values) >= 2:
                    coords.append((float(values[0]), float(values[1])))
        if len(coords) >= 2:
            candidates.append(coords)
    if not candidates:
        return []
    return max(candidates, key=len)


def _deduplicate_consecutive(coords: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return [coord for index, coord in enumerate(coords) if index == 0 or coord != coords[index - 1]]
