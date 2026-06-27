# Spawn Route Optimiser

`spawn-route-optimiser` is an API-first Python MVP for analysing, improving and
generating walking routes around latitude/longitude points of interest. Pokémon
GO spawn points are the initial use case, but the engine has no game-specific
logic.

The single scoring entry point is:

```python
from spawn_route_optimiser import score_route

result = score_route(route, points, radius_m=80, target_distance_km=5)
```

## How coverage works

The route is treated as one complete WGS84 `LineString`, projected into the
local UTM coordinate system, then buffered conceptually by the collection
radius. A point is covered when its exact shortest distance to **any part of the
line** is at most 80 metres. Route waypoints and OSM nodes are not used as
coverage proxies.

Every point receives its distance to the route and one band:

- green: within the radius
- yellow: missed by up to 20 m
- orange: missed by 20–50 m
- red: missed by 50–100 m
- dark red: missed by more than 100 m

The score strongly prioritises unique covered points, then points per kilometre,
distance near the requested target, low repeated-edge overlap and little route
distance outside all point buffers. The exact formula is documented in
`engine/scoring.py`.

## Install

Python 3.11 or newer is recommended.

```powershell
cd spawn_route_optimiser
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Improve and generate modes query OpenStreetMap through OSMnx, so they require
internet access on the first run for an area. Analyse mode is entirely local.

## Command line

Run these commands from the `spawn_route_optimiser` directory:

```powershell
python cli/analyse_route.py --route route.kmz --points spawns.json --radius 80 --output output
python cli/improve_route.py --route route.kmz --points spawns.json --radius 80 --target-minutes 60 --output output
python cli/generate_route.py --points spawns.json --radius 80 --target-minutes 60 --output output
```

Optional optimisation controls include `--walking-speed-kmh` and
`--max-runtime`. Set `--max-runtime 0` to continue until `Ctrl+C`; the best
route found so far is then finalised and exported. Use `--benchmark-route
my_route.gpx` to compare generation against a manual route. The default target
distance is 5 km: 5 km/h for 60 minutes.

## Streamlit

```powershell
streamlit run ui/streamlit_app.py
```

The UI has Analyse, Improve and Generate tabs. Generate runs in a background
job, refreshes diagnostics and the best map every two seconds, and supports
**Run until stopped** plus **Stop and keep best**. An optional benchmark upload
is scored and compared throughout the run.

## Inputs

Routes may be GPX or KMZ. Point JSON uses:

```json
[
  {"i": "v0", "p": [53.39557532861703, -2.1720195139766]},
  {"i": "v1", "p": [53.39559755875458, -2.17079470480048]}
]
```

The same JSON content can also be uploaded with a `.txt` extension. CSV uses:

```csv
id,lat,lon
v0,53.39557532861703,-2.1720195139766
```

## Outputs

Each mode writes:

- `best_route.gpx`
- `preview_map.html`
- `covered_points.csv`
- `uncovered_points.csv`
- `all_points_with_distances.csv`
- `stats.json`
- `optimiser_debug.json` (Generate)
- `debug_map.html` (Generate)

When an analysed route was supplied as KMZ, `best_route.gpx` is also its GPX
conversion.

## Optimisation behaviour

Improve mode snaps the uploaded route to the OSM walking network, tries
road-following detours toward near misses, shortcuts low-value sections and adds
real nearby road cycles. Each candidate is retained only if `score_route()`
improves.

Generate mode buffers every OSM edge by the selected radius, ranks edges by
actual unique covered points per metre, samples random loops from 200
high-value seeds, retains an elite beam of 30 routes, performs random restarts,
and applies named local mutations with simulated-annealing acceptance.
Coordinates are expanded from OSM edge geometries; it does not draw straight
lines between points or construct a bounding box.

Generation is a bounded local search. Its output is the best route found during
that run, not a mathematically proven global optimum. Use Improve mode to refine
an existing strong route rather than assuming Generate will always replace it.

Routes within ±20% of the time-derived target receive no distance penalty.
Unique covered points are primary and points/km secondary. Missed colour bands
are mutation hints only: they add no positive score unless the route moves
within the collection radius.

## Tests

From the parent directory:

```powershell
python -m pytest spawn_route_optimiser/tests
```
