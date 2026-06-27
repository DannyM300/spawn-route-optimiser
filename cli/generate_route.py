from __future__ import annotations

import argparse
import signal
import sys
import threading
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from spawn_route_optimiser.engine.exports import export_results
from spawn_route_optimiser.engine.input_loader import load_points
from spawn_route_optimiser.engine.optimiser import generate_route
from spawn_route_optimiser.engine.route_parser import load_route
from spawn_route_optimiser.cli.progress import console_progress


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an OSM walking loop")
    parser.add_argument("--points", required=True)
    parser.add_argument("--radius", type=float, default=80)
    parser.add_argument("--target-minutes", type=float, default=60)
    parser.add_argument("--walking-speed-kmh", type=float, default=5)
    parser.add_argument("--max-runtime", type=float, default=90)
    parser.add_argument(
        "--benchmark-route",
        help="Optional GPX/KMZ route to compare against every best result",
    )
    parser.add_argument("--output", default="output")
    args = parser.parse_args()
    target_km = args.walking_speed_kmh * args.target_minutes / 60
    stop_event = threading.Event()

    def request_stop(_signum, _frame):
        print("Stopping after the current candidate; preserving best route...", flush=True)
        stop_event.set()

    signal.signal(signal.SIGINT, request_stop)
    result = generate_route(
        load_points(args.points),
        args.radius,
        target_km,
        walking_speed_kmh=args.walking_speed_kmh,
        max_runtime_s=None if args.max_runtime <= 0 else args.max_runtime,
        progress_callback=console_progress,
        benchmark_route=(
            load_route(args.benchmark_route) if args.benchmark_route else None
        ),
        stop_event=stop_event,
    )
    export_results(
        result.route,
        result.score,
        args.output,
        debug_data=result.debug_data,
        benchmark_route=result.benchmark_route,
    )
    print(
        f"Covered {result.score.covered_count}/{result.score.total_points}; "
        f"score {result.score.final_score}; {result.iterations} iterations"
    )
    print(f"Outputs written to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
