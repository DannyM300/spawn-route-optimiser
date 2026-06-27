from __future__ import annotations

import json
from pathlib import Path
from typing import IO

import pandas as pd

from .models import PointOfInterest


def load_points(source: str | Path | IO[bytes] | IO[str], filename: str | None = None) -> list[PointOfInterest]:
    """Load points from the documented JSON or CSV format."""

    name = filename or getattr(source, "name", None) or str(source)
    suffix = Path(name).suffix.lower()
    if suffix in {".json", ".txt"}:
        if hasattr(source, "read"):
            raw = json.load(source)
        else:
            with Path(source).open("r", encoding="utf-8") as handle:
                raw = json.load(handle)
        if not isinstance(raw, list):
            raise ValueError("Point JSON must contain a top-level list")
        points = []
        for index, item in enumerate(raw):
            if "p" in item:
                lat, lon = item["p"]
            else:
                lat, lon = item["lat"], item["lon"]
            points.append(
                PointOfInterest(
                    id=str(item.get("i", item.get("id", index))),
                    lat=float(lat),
                    lon=float(lon),
                    properties={k: v for k, v in item.items() if k not in {"i", "id", "p", "lat", "lon"}},
                )
            )
        return _validate_points(points)
    if suffix == ".csv":
        frame = pd.read_csv(source)
        required = {"id", "lat", "lon"}
        if not required.issubset(frame.columns):
            raise ValueError("Point CSV must contain id,lat,lon columns")
        points = [
            PointOfInterest(
                str(row["id"]),
                float(row["lat"]),
                float(row["lon"]),
                {k: row[k] for k in frame.columns if k not in required and not pd.isna(row[k])},
            )
            for _, row in frame.iterrows()
        ]
        return _validate_points(points)
    raise ValueError(f"Unsupported point format: {suffix or name}")


def _validate_points(points: list[PointOfInterest]) -> list[PointOfInterest]:
    if not points:
        raise ValueError("Point file contains no points")
    ids: set[str] = set()
    for point in points:
        if not (-90 <= point.lat <= 90 and -180 <= point.lon <= 180):
            raise ValueError(f"Invalid coordinates for point {point.id}")
        if point.id in ids:
            raise ValueError(f"Duplicate point id: {point.id}")
        ids.add(point.id)
    return points
