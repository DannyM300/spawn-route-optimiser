from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from spawn_route_optimiser.engine.exports import export_results
from spawn_route_optimiser.engine.input_loader import load_points
from spawn_route_optimiser.engine.route_parser import load_route
from spawn_route_optimiser.engine.scoring import score_route


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse full-route point coverage")
    parser.add_argument("--route", required=True)
    parser.add_argument("--points", required=True)
    parser.add_argument("--radius", type=float, default=80)
    parser.add_argument("--target-distance-km", type=float)
    parser.add_argument("--walking-speed-kmh", type=float, default=5)
    parser.add_argument("--output", default="output")
    args = parser.parse_args()
    route = load_route(args.route)
    points = load_points(args.points)
    score = score_route(
        route,
        points,
        args.radius,
        args.target_distance_km,
        walking_speed_kmh=args.walking_speed_kmh,
    )
    paths = export_results(route, score, args.output)
    print(f"Covered {score.covered_count}/{score.total_points}; score {score.final_score}")
    print(f"Outputs written to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
