from __future__ import annotations

from typing import Any


def console_progress(event: dict[str, Any]) -> None:
    """Print meaningful optimiser milestones without flooding the terminal."""

    if event.get("phase") in {
        "loading_graph",
        "graph_ready",
        "benchmark",
        "seed_diagnostic",
        "snapping",
        "baseline",
        "iteration",
        "accepted",
        "complete",
    }:
        message = event.get("message", "Working...")
        if event.get("phase") == "iteration":
            message += (
                f" | best covered={event.get('covered')} "
                f"distance={event.get('distance_km')}km "
                f"points/km={event.get('points_per_km')} "
                f"score={event.get('score')} "
                f"vs benchmark={event.get('benchmark_difference')}"
            )
        print(message, flush=True)
