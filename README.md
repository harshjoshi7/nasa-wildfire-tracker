# Wildfire Tracker from Space (NASA FIRMS + DBSCAN)

![Hotspots grouped into fires, California, 14-18 Nov 2026](outputs/fires_map.png)

Groups NASA FIRMS satellite fire hotspots into individual fires with DBSCAN (haversine
distance) and tracks each fire day by day: hotspot count, total fire radiative power (FRP),
centre point, convex-hull area and direction of spread.

**Result (California box `-125,32,-114,42`, 14-18 Nov 2026 UTC, VIIRS NOAA-20):**
499 detections, 487 after dropping low confidence, grouped into **54 fires**
(286 hotspots) plus 201 isolated noise hotspots.

**[Open the interactive map, 14-18 Nov 2026](https://harshjoshi7.github.io/nasa-wildfire-tracker/outputs/fires_map.html)**
(a saved result for those dates, not a live feed; hosted with GitHub Pages; source: [`outputs/fires_map.html`](outputs/fires_map.html)).

> Learning project. Not an emergency alert tool. For real fire information use official
> sources such as NASA FIRMS, CAL FIRE or InciWeb.

## How it works

- FIRMS publishes active-fire detections from the VIIRS and MODIS instruments, usually within
  ~3 hours of the satellite pass. Each row is one hotspot: latitude, longitude, date, time,
  confidence and FRP (MW, roughly fire intensity).
- One large fire appears as many separate hotspots and nothing says which belong together.
- **DBSCAN** groups points that have at least `min_samples` neighbours within `eps`, links
  such dense points into clusters, and labels isolated points as noise (`-1`). Each cluster
  is treated as one fire.
- Distances are great-circle distances (`metric="haversine"`), which requires coordinates in
  **radians** and `eps` in radians too: `eps = 1.5 km / 6371 km = 2.354e-4 rad`.

```python
coords = np.radians(df[["latitude", "longitude"]])
labels = DBSCAN(eps=1.5 / 6371, min_samples=3, metric="haversine").fit_predict(coords)
```

All days are clustered together, so a fire that grows over several days keeps one ID.

## Parameters

| Parameter | Value | Reason |
|---|---|---|
| `eps` | 1.5 km | about 4 VIIRS pixels (375 m); hotspots of one fire front sit well inside this |
| `min_samples` | 3 | a fire needs at least 3 nearby detections; single hotspots become noise |
| confidence | drop `low` | removes the least reliable detections (12 rows here) |
| days | 5 | most recent 5 UTC dates in the data |

## Results

| Fire | Days active | Hotspots | Total FRP (MW) | Centre (lat, lon) | Spread |
|---|---|---|---|---|---|
| 9 | 2 | 30 | 269.5 | 37.431, -119.592 | 0.15 km |
| 15 | 2 | 21 | 340.9 | 41.657, -122.036 | 0.68 km W |
| 24 | 2 | 18 | 83.9 | 39.259, -123.766 | 0.72 km N |
| 28 | 1 | 15 | 190.7 | 41.257, -121.648 | - |
| 39 | 1 | 11 | 130.7 | 38.830, -120.379 | - |

![Hotspots per day for the five largest fires](outputs/top5_fires.png)

November is outside California's main fire season: the clusters are small (largest daily
convex hull 4.7 km2) and short-lived (1-3 days). They are consistent with small or managed
burns, but this project cannot tell which; it only groups detections.
Note that the most recent UTC date in the file is usually incomplete, so its counts are low.

Full outputs: `outputs/fires_summary.csv` (one row per fire per day),
`outputs/fires_overview.csv` (one row per fire), `outputs/run_info.json`, `outputs/run_log.txt`.

## Checks performed

- **Radians:** running the same data with `eps=1.5` and no conversion puts every hotspot into
  one giant cluster; with the conversion clusters are tight blobs.
- **No chaining:** the widest cluster spans 3.5 km end to end (median 0.7 km).
- **Noise:** isolated hotspots are labelled `-1` and drawn light grey.
- **Static heat sources:** gas flares and industrial sites show up as a cluster in the same
  place every day with steady intensity. The tracker flags clusters that are seen on every
  day, move < 0.5 km and have a daily-FRP coefficient of variation < 0.5
  (`possible_static_source`). None were flagged in this run, but the rule is a heuristic,
  not a confirmed classification.
- **Cross-check:** compare the largest fires with the
  [FIRMS Fire Map](https://firms.modaps.eosdis.nasa.gov/map/) for the same dates.

## Data source and a deviation from the original plan

- The plan was VIIRS **S-NPP** from the FIRMS area API (needs a free `FIRMS_MAP_KEY`).
- On 18 Nov 2026 the public S-NPP 7-day file contained only a header (no detections), so this
  run uses **VIIRS NOAA-20** (`VIIRS_NOAA20_NRT`): the same instrument type at the same 375 m
  resolution on a sister satellite.
- Without a MAP_KEY the code downloads FIRMS's public 7-day global CSV and filters it to the
  area box; with a key it uses the area API (and falls back to one day per request if the
  API rejects the day range). The key is read from the environment only and never written or
  printed.

## Run it

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe track_fires.py --area -125,32,-114,42 --days 5
```

Options: `--source VIIRS_SNPP_NRT|VIIRS_NOAA20_NRT|VIIRS_NOAA21_NRT`,
`--mode auto|api|public`, `--eps-km`, `--min-samples`. To use the API, set the key in your
shell first (`$env:FIRMS_MAP_KEY = "..."`). Raw downloads are cached in `data/raw/`
(not committed). Results will differ on every run date because FIRMS data is near real time.

## Files

- `track_fires.py` - filtering, DBSCAN, per-day tracking, map and charts
- `firms.py` - FIRMS download (API or public file), caching, confidence filter

## Edge cases and tests

- **Antimeridian:** longitudes are averaged on the circle, and hull areas are projected about that mean. Four hotspots at ±179.997° covering 0.006° × 0.005° give a 0.371 km² cluster centred on 180° (previously 22,255 km² centred on 0°). Maps draw the points in one continuous frame.
- **Output folder (`--out`):**
  - The top level holds the **current results**: the maps, tables and `run_info.json`, whose `files` list names them.
  - A run writes into a private staging folder first. Only after it has fully succeeded do the current results move to `previous/` and the new ones take their place. If that swap fails part-way, everything is moved back.
  - A run that fails or finds nothing to map leaves the current results byte-for-byte unchanged. It is recorded in `attempts/<time>_<status>/run_info.json`, and every run updates `last_attempt.json`, which says whether the results were replaced and which run they come from.
  - Before anything is written, the run stops if:
    - the input file is missing;
    - the input is one of the output files, or inside `previous/` or `attempts/` (case-insensitive, relative or absolute paths);
    - `--out` holds a file with an output name that this tool did not write.
  - Other files in `--out` are never touched.
- **Statuses:**
  - `ok`
  - Completed with nothing to map: `no_detections` (including empty, whitespace-only or header-only files), `no_usable_detections` and `no_fires`.
  - Failed (exit code 1): `input_missing`, `input_output_collision`, `output_conflict`, `invalid_input`, `download_failed`, `export_failed`.
- **Row checks:** a row is dropped (never repaired) and counted by reason in `invalid_reasons` if it has any of the following:
  - a latitude or longitude that is missing, not a finite number (including NaN, ±inf, text or true/false) or out of range;
  - an FRP that is missing, not finite or negative;
  - an `acq_date` that is not a real `YYYY-MM-DD` date;
  - a confidence that is not a VIIRS class (`l`/`n`/`h` in API files, `low`/`nominal`/`high` in the public files).
- **Duplicates:** rows identical in every supplied column are copies of one record (for example the same file or day fetched twice), so only one is kept and `duplicates_removed` counts the rest. Detections of the same place from another overpass (`acq_time`), satellite or instrument differ in those columns and are kept. A file without those columns cannot tell a copy from a genuine repeat, so identical rows are treated as copies.
- `--input FILE.csv` runs on a local FIRMS CSV without downloading.
- Tests (local fixtures only, no key, no download):

  ```powershell
  .\.venv\Scripts\python.exe -m pip install pytest
  .\.venv\Scripts\python.exe -m pytest -q tests
  ```

## Limitations

- **Hull areas** use a local flat projection about the cluster centre. Against the exact spherical area of square clusters:
  - Below 0.05 % up to 60° latitude, even for 200 km clusters.
  - At 85°: 0.13 % for 50 km clusters and 2.2 % for 200 km clusters.
  - At 89°: 3.5 % for 50 km clusters and 85 % for 200 km clusters.
  - Fires are usually far smaller than this, but polar or very large clusters are not reliable.
- **Offline:** `fires_map.html` loads Leaflet and the map tiles from the internet. Without a connection it shows the static `fires_map.png` of the same run with an explanation instead of a blank page.
- **Size:**
  - 80,000 detections take about 2 minutes, with 1.1 GB peak memory and a 77 MB interactive map (one marker per detection).
  - 20,000 detections take 34 s, with 420 MB peak memory and a 19 MB map.
- Hotspots are thermal anomalies, not confirmed wildfires (agricultural burns, prescribed
  burns, industry and volcanoes also appear).
- Satellite overpasses, clouds and smoke cause missed detections, so daily counts are noisy.
- Convex-hull area of hotspot centres is a rough footprint, not a burned-area estimate.
- One fixed `eps` for all fires; very large fires with gaps over 1.5 km may split into several IDs.

## Credits

NASA FIRMS (Fire Information for Resource Management System), VIIRS 375 m active fire product
(NOAA-20, Collection 2 NRT). We acknowledge the use of data and imagery from LANCE FIRMS
operated by NASA's Earth Science Data and Information System (ESDIS).

## Licence

MIT, see [LICENSE](LICENSE). It covers the code. The NASA FIRMS data and the OpenStreetMap background of the interactive
map keep their own terms.
