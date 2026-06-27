from __future__ import annotations

import io
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
import altair as alt
import pandas as pd

from spawn_route_optimiser.engine.exports import export_results
from spawn_route_optimiser.engine.input_loader import load_points
from spawn_route_optimiser.engine.maps import create_preview_map
from spawn_route_optimiser.engine.optimiser import generate_route, improve_route
from spawn_route_optimiser.engine.route_parser import load_route
from spawn_route_optimiser.engine.scoring import score_route


st.set_page_config(page_title="Spawn Route Optimiser", layout="wide")
st.title("Spawn Route Optimiser")
st.caption("Coverage is measured against the complete walked route geometry.")


def settings(prefix: str) -> tuple[float, float, float, float]:
    columns = st.columns(4)
    radius = columns[0].number_input(
        "Collection radius (m)", min_value=1.0, value=80.0, key=f"{prefix}_radius"
    )
    minutes = columns[1].number_input(
        "Target minutes", min_value=1.0, value=60.0, key=f"{prefix}_minutes"
    )
    speed = columns[2].number_input(
        "Walking speed (km/h)", min_value=0.1, value=5.0, key=f"{prefix}_speed"
    )
    runtime = columns[3].number_input(
        "Maximum runtime (s)", min_value=1.0, value=60.0, key=f"{prefix}_runtime"
    )
    return radius, minutes, speed, runtime


def uploaded_points(upload) -> list:
    return load_points(io.BytesIO(upload.getvalue()), upload.name)


def uploaded_route(upload):
    return load_route(io.BytesIO(upload.getvalue()), upload.name)


def show_result(route, score, result=None) -> None:
    stats = st.columns(5)
    stats[0].metric("Covered", f"{score.covered_count}/{score.total_points}")
    stats[1].metric("Coverage", f"{score.coverage_percent:.1f}%")
    stats[2].metric("Distance", f"{score.distance_km:.2f} km")
    stats[3].metric("Time", f"{score.estimated_minutes:.0f} min")
    stats[4].metric("Points/km", f"{score.points_per_km:.2f}")
    preview = create_preview_map(route, score)
    st.iframe(preview.get_root().render(), height=600)
    output = Path(tempfile.mkdtemp(prefix="spawn_route_"))
    paths = export_results(
        route,
        score,
        output,
        debug_data=None if result is None else result.debug_data,
        benchmark_route=None if result is None else result.benchmark_route,
    )
    columns = st.columns(3)
    for index, (label, path) in enumerate(paths.items()):
        columns[index % 3].download_button(
            f"Download {path.name}",
            data=path.read_bytes(),
            file_name=path.name,
            mime="text/html" if path.suffix == ".html" else "application/octet-stream",
            key=f"{output.name}_{label}",
        )


@dataclass
class GenerationJob:
    stop_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    thread: threading.Thread | None = None
    latest_event: dict[str, Any] = field(default_factory=dict)
    logs: list[str] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    seed_rows: list[dict[str, Any]] = field(default_factory=list)
    best_route: Any = None
    best_score: Any = None
    result: Any = None
    paths: dict[str, Path] | None = None
    error: str | None = None
    benchmark_difference: int | None = None
    candidates_tested_live: int = 0

    def report(self, event: dict[str, Any]) -> None:
        with self.lock:
            self.latest_event = event
            phase = event.get("phase")
            if event.get("benchmark_difference") is not None:
                self.benchmark_difference = int(event["benchmark_difference"])
            if phase == "testing":
                self.candidates_tested_live += 1
            if phase in {"accepted", "benchmark", "complete", "iteration"}:
                self.logs.append(event.get("message", phase))
                self.logs = self.logs[-40:]
            if phase == "seed_diagnostic":
                self.seed_rows.append(
                    {
                        "rank": event.get("rank"),
                        "road": event.get("road_name"),
                        "covered": event.get("covered_points"),
                        "length_m": event.get("edge_length_m"),
                        "covered_per_m": event.get("covered_per_m"),
                        "lat": event.get("lat"),
                        "lon": event.get("lon"),
                    }
                )
            if phase in {"baseline", "accepted"} and event.get("route") is not None:
                self.best_route = event["route"]
                self.best_score = event["route_score"]
            if (
                phase in {"baseline", "accepted", "iteration"}
                and event.get("score") is not None
            ):
                self.history.append(
                    {
                        "iteration": event.get("iteration", 0),
                        "covered": event.get("covered"),
                        "score": event.get("score"),
                    }
                )
                self.history = self.history[-5_000:]

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()


def progress_reporter():
    progress = st.progress(0.01)
    headline = st.empty()
    detail = st.empty()
    accepted_messages: list[str] = []

    def report(event: dict) -> None:
        phase = event.get("phase", "")
        iteration = int(event.get("iteration", 0))
        maximum = max(1, int(event.get("max_iterations", 80)))
        fraction = 1.0 if phase == "complete" else min(0.99, max(0.01, iteration / maximum))
        progress.progress(fraction)
        headline.info(event.get("message", "Working..."))
        if phase == "accepted":
            accepted_messages.append(event["message"])
        score = event.get("score")
        covered = event.get("covered")
        accepted = event.get("accepted", len(accepted_messages))
        values = []
        if score is not None:
            values.append(f"Current score: **{float(score):,.3f}**")
        if covered is not None:
            values.append(f"Covered: **{covered}**")
        values.append(f"Accepted mutations: **{accepted}**")
        if phase == "complete":
            values.append(
                f"Candidates tested: **{event.get('candidates_tested', 0)}**"
            )
            values.append(
                f"Constraint-rejected: **{event.get('constraint_rejections', 0)}**"
            )
        if accepted_messages:
            values.append(f"Latest improvement: {accepted_messages[-1]}")
        detail.markdown(" · ".join(values))

    return report


def show_optimisation_summary(result) -> None:
    if result.original_score is not None:
        snap_score_delta = (
            result.starting_score.final_score - result.original_score.final_score
        )
        mutation_score_delta = (
            result.score.final_score - result.starting_score.final_score
        )
        mutation_covered_delta = (
            result.score.covered_count - result.starting_score.covered_count
        )
        columns = st.columns(5)
        columns[0].metric(
            "Uploaded route score",
            f"{result.original_score.final_score:,.3f}",
        )
        columns[1].metric(
            "OSM-snapped baseline",
            f"{result.starting_score.final_score:,.3f}",
            f"{snap_score_delta:+,.3f} from upload",
        )
        columns[2].metric(
            "Final optimised score",
            f"{result.score.final_score:,.3f}",
            f"{mutation_score_delta:+,.3f} from baseline",
        )
        columns[3].metric(
            "Final covered points",
            result.score.covered_count,
            f"{mutation_covered_delta:+d} from baseline",
        )
        columns[4].metric("Accepted mutations", result.accepted_mutations)
    else:
        covered_delta = (
            result.score.covered_count - result.starting_score.covered_count
        )
        columns = st.columns(4)
        columns[0].metric(
            "Initial covered points",
            result.starting_score.covered_count,
        )
        columns[1].metric(
            "Best covered this run",
            result.score.covered_count,
            f"{covered_delta:+d} from initial",
        )
        columns[2].metric(
            "Walking time",
            f"{result.score.estimated_minutes:.1f} min",
        )
        columns[3].metric("Route overlap", f"{result.score.overlap_ratio:.1%}")
    st.caption(
        f"Search tested {result.candidates_tested} candidate mutations over "
        f"{result.iterations} iterations. "
        f"{result.constraint_rejections} candidates were rejected by hard "
        "distance/overlap constraints."
    )
    if result.accepted_mutations:
        st.success(
            f"The optimiser accepted {result.accepted_mutations} mutation(s) "
            f"over {result.iterations} iterations."
        )
    else:
        if result.original_score is not None:
            st.warning(
                "No post-snap mutation improved the baseline score. The final "
                "output is unchanged from the OSM-snapped baseline. Any difference "
                "from the uploaded route came from road snapping, not optimisation."
            )
        else:
            st.warning(
                "No mutation improved the initial generated route. The final "
                "output is unchanged from that initial road loop."
            )


def start_generation_job(
    points,
    benchmark,
    radius: float,
    target_km: float,
    speed: float,
    runtime_s: float | None,
    population_size: int,
    elite_size: int,
    annealing_start: float,
    annealing_end: float,
) -> GenerationJob:
    job = GenerationJob()

    def run() -> None:
        try:
            result = generate_route(
                points,
                radius,
                target_km,
                walking_speed_kmh=speed,
                max_runtime_s=runtime_s,
                progress_callback=job.report,
                benchmark_route=benchmark,
                stop_event=job.stop_event,
                population_size=population_size,
                elite_size=elite_size,
                annealing_start_temp=annealing_start,
                annealing_end_temp=annealing_end,
            )
            output = Path(tempfile.mkdtemp(prefix="spawn_route_generation_"))
            paths = export_results(
                result.route,
                result.score,
                output,
                debug_data=result.debug_data,
                benchmark_route=result.benchmark_route,
            )
            with job.lock:
                job.result = result
                job.paths = paths
                job.best_route = result.route
                job.best_score = result.score
        except Exception as exc:
            with job.lock:
                job.error = f"{type(exc).__name__}: {exc}"

    job.thread = threading.Thread(
        target=run, name="spawn-route-generator", daemon=True
    )
    job.thread.start()
    return job


@st.fragment(run_every=2)
def render_generation_job(map_slot) -> None:
    job: GenerationJob | None = st.session_state.get("generation_job")
    if job is None:
        return
    with job.lock:
        latest = dict(job.latest_event)
        logs = list(job.logs)
        history = list(job.history)
        seed_rows = list(job.seed_rows)
        best_route = job.best_route
        best_score = job.best_score
        result = job.result
        paths = dict(job.paths) if job.paths else None
        error = job.error
        benchmark_difference = job.benchmark_difference
        candidates_tested_live = getattr(job, "candidates_tested_live", 0)
    if best_route is not None and best_score is not None:
        map_version = (
            best_score.covered_count,
            best_score.distance_km,
            best_score.final_score,
        )
        rendered = st.session_state.get("generation_map_rendered")
        slot_identity = id(map_slot)
        if rendered != (slot_identity, map_version):
            map_slot.empty()
            with map_slot.container():
                st.subheader("Best route found so far")
                st.caption(
                    "Updates only when a new global best is accepted. Candidate "
                    "routes being tested are shown in the status text."
                )
                live_map = create_preview_map(best_route, best_score)
                st.iframe(live_map.get_root().render(), height=600)
            st.session_state["generation_map_rendered"] = (
                slot_identity,
                map_version,
            )
    status_columns = st.columns([3, 1])
    status_columns[0].info(
        latest.get("message", "Starting optimiser...")
        if job.running
        else "Generation stopped or complete."
    )
    if job.running:
        if status_columns[1].button("Stop and keep best", type="primary"):
            job.stop_event.set()
    if error:
        st.error(error)
        return
    if best_score is not None:
        metrics = st.columns(6)
        metrics[0].metric("Best covered so far", best_score.covered_count)
        metrics[1].metric("Distance", f"{best_score.distance_km:.2f} km")
        metrics[2].metric("Points/km", f"{best_score.points_per_km:.2f}")
        metrics[3].metric("Score", f"{best_score.final_score:,.2f}")
        metrics[4].metric(
            "Vs benchmark",
            benchmark_difference if benchmark_difference is not None else "—",
        )
        metrics[5].metric("Candidates tested", candidates_tested_live)
    left, right = st.columns([2, 1])
    with left:
        if history:
            frame = pd.DataFrame(history)
            st.subheader("Best score over time")
            score_chart = (
                alt.Chart(frame)
                .mark_line(point=True)
                .encode(
                    x=alt.X("iteration:Q", title="Iteration"),
                    y=alt.Y("score:Q", title="Best score", scale=alt.Scale(zero=False)),
                    tooltip=["iteration:Q", "score:Q", "covered:Q"],
                )
                .properties(height=220)
            )
            st.altair_chart(score_chart, width="stretch")
        if seed_rows:
            st.subheader("Top seed roads by actual 80 m edge coverage")
            st.dataframe(pd.DataFrame(seed_rows).head(20), hide_index=True)
    with right:
        st.subheader("Generation log")
        st.code("\n".join(logs[-20:]) or "Waiting for events...")
        st.caption(
            f"Iteration: {latest.get('iteration', 0)} · "
            f"Accepted: {latest.get('accepted', 0)}"
        )
    if result is not None and paths is not None:
        comparison = (result.debug_data or {}).get("benchmark_comparison", {})
        if comparison.get("beats_benchmark") is True:
            st.success("Generated route beat the supplied benchmark.")
        elif comparison.get("beats_benchmark") is False:
            st.warning(
                "Generated route did not beat the benchmark. The best attempt "
                "has still been preserved for download."
            )
        show_optimisation_summary(result)
        downloads = st.columns(3)
        for index, path in enumerate(paths.values()):
            downloads[index % 3].download_button(
                f"Download {path.name}",
                data=path.read_bytes(),
                file_name=path.name,
                key=f"job_{path.name}",
            )




analyse_tab, improve_tab, generate_tab = st.tabs(
    ["Analyse Route", "Improve Existing Route", "Generate Route"]
)

with analyse_tab:
    route_upload = st.file_uploader("Route (GPX or KMZ)", type=["gpx", "kmz"], key="analyse_route")
    point_upload = st.file_uploader(
        "Points (JSON, JSON-formatted TXT, or CSV)",
        type=["json", "txt", "csv"],
        key="analyse_points",
    )
    radius, minutes, speed, _ = settings("analyse")
    if st.button("Analyse", disabled=not (route_upload and point_upload)):
        try:
            route = uploaded_route(route_upload)
            points = uploaded_points(point_upload)
            score = score_route(route, points, radius, speed * minutes / 60, walking_speed_kmh=speed)
            show_result(route, score)
        except Exception as exc:
            st.exception(exc)

with improve_tab:
    route_upload = st.file_uploader("Route (GPX or KMZ)", type=["gpx", "kmz"], key="improve_route")
    point_upload = st.file_uploader(
        "Points (JSON, JSON-formatted TXT, or CSV)",
        type=["json", "txt", "csv"],
        key="improve_points",
    )
    radius, minutes, speed, runtime = settings("improve")
    if st.button("Improve route", disabled=not (route_upload and point_upload)):
        try:
            report_progress = progress_reporter()
            with st.spinner("Downloading OSM walking data and testing route mutations..."):
                result = improve_route(
                    uploaded_route(route_upload),
                    uploaded_points(point_upload),
                    radius,
                    speed * minutes / 60,
                    walking_speed_kmh=speed,
                    max_runtime_s=runtime,
                    progress_callback=report_progress,
                )
            show_optimisation_summary(result)
            show_result(result.route, result.score)
        except Exception as exc:
            st.exception(exc)

with generate_tab:
    st.info(
        "Generation uses a bounded local search. The result is the best route "
        "found in this run, not a proven global optimum. Use Improve Existing "
        "Route when you already have a strong route to compare or refine."
    )
    point_upload = st.file_uploader(
        "Points (JSON, JSON-formatted TXT, or CSV)",
        type=["json", "txt", "csv"],
        key="generate_points",
    )
    benchmark_upload = st.file_uploader(
        "Benchmark route (optional GPX or KMZ)",
        type=["gpx", "kmz"],
        key="generate_benchmark",
    )
    setting_columns = st.columns(4)
    radius = setting_columns[0].number_input(
        "Collection radius (m)", min_value=1.0, value=80.0, key="generate_radius"
    )
    minutes = setting_columns[1].number_input(
        "Target minutes", min_value=1.0, value=60.0, key="generate_minutes"
    )
    speed = setting_columns[2].number_input(
        "Walking speed (km/h)", min_value=0.1, value=5.0, key="generate_speed"
    )
    runtime_minutes = setting_columns[3].number_input(
        "Max runtime (minutes)", min_value=1.0, value=30.0, key="generate_runtime_minutes"
    )
    advanced = st.columns(5)
    continuous = advanced[0].toggle("Run until stopped", value=False)
    population_size = int(
        advanced[1].number_input("Population", 20, 100, 50)
    )
    elite_size = int(advanced[2].number_input("Elite keep", 10, 50, 30))
    annealing_start = advanced[3].number_input(
        "Anneal start", 0.1, 20.0, 6.0
    )
    annealing_end = advanced[4].number_input(
        "Anneal end", 0.01, 5.0, 0.25
    )
    existing_job: GenerationJob | None = st.session_state.get("generation_job")
    if st.button(
        "Run generation",
        type="primary",
        disabled=not point_upload or bool(existing_job and existing_job.running),
    ):
        try:
            st.session_state["generation_job"] = start_generation_job(
                uploaded_points(point_upload),
                uploaded_route(benchmark_upload) if benchmark_upload else None,
                radius,
                speed * minutes / 60,
                speed,
                None if continuous else runtime_minutes * 60,
                population_size,
                min(elite_size, population_size),
                annealing_start,
                annealing_end,
            )
        except Exception as exc:
            st.exception(exc)
    generation_map_slot = st.empty()
    render_generation_job(generation_map_slot)
