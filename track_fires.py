"""Group NASA FIRMS VIIRS hotspots into individual fires with DBSCAN and track them daily.

Usage:
  python track_fires.py --area -125,32,-114,42 --days 5
  python track_fires.py --mode api --source VIIRS_SNPP_NRT     # needs FIRMS_MAP_KEY
  python track_fires.py --input my_firms_export.csv           # local FIRMS CSV, no download

Longitudes are handled on the circle, so a fire that straddles the antimeridian (180 deg) keeps
its true centre, area and spread.

Outputs are generated in a staging folder inside --out and replace the current results only
after the whole run has succeeded; the results they replace move to --out/previous/. A run that
fails or ends without fires leaves the current results untouched and is recorded in
--out/attempts/ and --out/last_attempt.json. The input file is never one of the outputs, and
files in --out that this tool did not write are never overwritten.
"""
import argparse
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import folium
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from scipy.spatial import ConvexHull, QhullError
from sklearn.cluster import DBSCAN

import firms

PINK, INK, GREY = "#E8447A", "#3A1C2B", "#BDBDBD"
EARTH_RADIUS_KM = 6371.0
REQUIRED = ["latitude", "longitude", "acq_date", "confidence", "frp"]
GENERATED = ["fires_summary.csv", "fires_overview.csv", "fires_map.html", "top5_fires.png",
             "fires_map.png", "run_info.json"]
# Output layout in --out: the current successful results at the top level (GENERATED, listed in
# run_info.json "files"); the results they replaced in previous/; one record per run that produced
# no new results in attempts/<time>_<status>/run_info.json; and last_attempt.json for the latest run.
TOOL, ATTEMPT, PREVIOUS, ATTEMPTS, STAGING = "track_fires", "last_attempt.json", "previous", "attempts", ".staging-"
NO_RESULT = {"no_detections", "no_usable_detections", "no_fires"}   # completed runs with nothing to map
# VIIRS confidence classes: l/n/h in FIRMS API files, low/nominal/high in the public 7-day files.
VIIRS_CONFIDENCE = {"l", "n", "h", "low", "nominal", "high"}
PALETTE = ["#E8447A", "#3A1C2B", "#F28C28", "#2A9D8F", "#7B2CBF", "#1D4ED8", "#B5179E",
           "#8D6E63", "#C1121F", "#588157", "#0096C7", "#FFB703"]


def cluster(df: pd.DataFrame, eps_km: float, min_samples: int) -> np.ndarray:
    """DBSCAN with great-circle (haversine) distance; inputs and eps both in radians."""
    coords = np.radians(df[["latitude", "longitude"]].to_numpy())
    return DBSCAN(eps=eps_km / EARTH_RADIUS_KM, min_samples=min_samples,
                  metric="haversine", algorithm="ball_tree").fit_predict(coords)


def wrap_lon(lon):
    """Longitude(s) wrapped to [-180, 180)."""
    return (np.asarray(lon, float) + 180.0) % 360.0 - 180.0


def mean_lon(lon) -> float:
    """Circular mean longitude, so points at +179.99 and -179.99 average to 180, not 0."""
    r = np.radians(np.asarray(lon, float))
    return float(wrap_lon(np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean()))))


def lon_frame(lon) -> np.ndarray:
    """Longitudes in one continuous frame for plotting: [-180, 180) or, when the points
    straddle the antimeridian (smaller span that way), [0, 360)."""
    lon = wrap_lon(lon)
    if len(lon) == 0:
        return lon
    alt = np.where(lon < 0, lon + 360.0, lon)
    return alt if np.ptp(alt) < np.ptp(lon) else lon


def hull_area_km2(lat, lon) -> float:
    """Convex-hull area after a local equirectangular projection to km, centred on the
    circular-mean longitude (correct across the antimeridian)."""
    if len(lat) < 3:
        return 0.0
    lat0 = np.radians(np.mean(lat))
    x = EARTH_RADIUS_KM * np.radians(wrap_lon(np.asarray(lon, float) - mean_lon(lon))) * np.cos(lat0)
    y = EARTH_RADIUS_KM * np.radians(lat)
    try:
        return float(ConvexHull(np.column_stack([x, y])).volume)  # 2-D "volume" is area
    except QhullError:  # all points collinear or identical
        return 0.0


def bearing_deg(lat1, lon1, lat2, lon2) -> float:
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    x = np.sin(dl) * np.cos(p2)
    y = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return float((np.degrees(np.arctan2(x, y)) + 360) % 360)


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2)
    return float(2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a)))


def compass(deg: float) -> str:
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int((deg + 22.5) // 45) % 8]


def daily_summary(fires: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (fid, day), g in fires.groupby(["fire_id", "acq_date"]):
        rows.append({"fire_id": int(fid), "date": day, "hotspots": len(g),
                     "total_frp_mw": round(float(g["frp"].sum()), 1),
                     "center_lat": round(float(g["latitude"].mean()), 5),
                     "center_lon": round(mean_lon(g["longitude"]), 5),
                     "area_km2": round(hull_area_km2(g["latitude"].to_numpy(),
                                                     g["longitude"].to_numpy()), 3)})
    return pd.DataFrame(rows).sort_values(["fire_id", "date"]).reset_index(drop=True)


def fire_overview(fires: pd.DataFrame, summary: pd.DataFrame, n_days_total: int) -> pd.DataFrame:
    rows = []
    for fid, s in summary.groupby("fire_id"):
        g = fires[fires.fire_id == fid]
        first, last = s.iloc[0], s.iloc[-1]
        move = haversine_km(first.center_lat, first.center_lon, last.center_lat, last.center_lon)
        direction = compass(bearing_deg(first.center_lat, first.center_lon,
                                        last.center_lat, last.center_lon)) if move >= 0.5 else "-"
        frp_cv = float(s.total_frp_mw.std(ddof=0) / s.total_frp_mw.mean()) if len(s) > 1 else np.nan
        # Heuristic for non-wildfire heat sources (gas flares, industry): seen on every day,
        # centre barely moves, steady intensity.
        static = (len(s) == n_days_total and n_days_total >= 3 and move < 0.5
                  and g.latitude.std() * 111 < 0.6 and frp_cv < 0.5)
        rows.append({"fire_id": int(fid), "first_day": first.date, "last_day": last.date,
                     "days_active": len(s), "hotspots": len(g),
                     "total_frp_mw": round(float(g.frp.sum()), 1),
                     "max_daily_area_km2": float(s.area_km2.max()),
                     "center_lat": round(float(g.latitude.mean()), 4),
                     "center_lon": round(mean_lon(g.longitude), 4),
                     "spread_km": round(move, 2), "spread_direction": direction,
                     "possible_static_source": bool(static)})
    return pd.DataFrame(rows).sort_values("hotspots", ascending=False).reset_index(drop=True)


def make_map(df: pd.DataFrame, overview: pd.DataFrame, path: Path):
    df = df.assign(longitude=lon_frame(df.longitude))     # continuous across the antimeridian
    lat, lon = df.latitude.astype(float), df.longitude.astype(float)   # native floats for JSON
    m = folium.Map(location=[float(lat.mean()), float(lon.mean())], zoom_start=6, tiles="OpenStreetMap")
    m.fit_bounds([[float(lat.min()), float(lon.min())], [float(lat.max()), float(lon.max())]])
    noise = folium.FeatureGroup(name="Noise (isolated hotspots)")
    for r in df[df.fire_id == -1].itertuples():
        folium.CircleMarker([float(r.latitude), float(r.longitude)], radius=2, color=GREY, fill=True,
                            fill_opacity=0.7, weight=0).add_to(noise)
    noise.add_to(m)
    fires_layer = folium.FeatureGroup(name="Fires (DBSCAN clusters)")
    for i, fire in enumerate(overview.itertuples()):
        color = PALETTE[i % len(PALETTE)]
        g = df[df.fire_id == fire.fire_id]
        popup = (f"<b>Fire {fire.fire_id}</b><br>Days active: {fire.days_active} "
                 f"({fire.first_day} to {fire.last_day})<br>Hotspots: {fire.hotspots}<br>"
                 f"Total FRP: {fire.total_frp_mw:,.0f} MW<br>Spread: {fire.spread_km} km "
                 f"{fire.spread_direction}"
                 + ("<br><i>Possible static heat source</i>" if fire.possible_static_source else ""))
        for r in g.itertuples():
            folium.CircleMarker([float(r.latitude), float(r.longitude)], radius=3, color=color, fill=True,
                                fill_opacity=0.85, weight=0,
                                popup=folium.Popup(popup, max_width=260)).add_to(fires_layer)
    fires_layer.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    m.get_root().title = f"Wildfire hotspots {df.acq_date.min()} to {df.acq_date.max()} (NASA FIRMS)"
    m.save(str(path))
    # The interactive map loads Leaflet and map tiles from the internet. Without a connection the
    # page would stay blank, so show the static map of the same run (fires_map.png) instead.
    html = path.read_text(encoding="utf-8")
    if OFFLINE_FALLBACK not in html and "</html>" in html:                  # after folium's map script
        head, _, tail = html.rpartition("</html>")
        path.write_text(head + OFFLINE_FALLBACK + "\n</html>" + tail, encoding="utf-8")


OFFLINE_FALLBACK = """<script id="offline-fallback">
(function () {
  if (typeof L !== "undefined") return;               // Leaflet loaded: the interactive map works
  document.body.innerHTML =
    '<div style="font:15px/1.5 system-ui,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#3A1C2B">' +
    '<h2 style="margin:0 0 8px">Interactive map unavailable</h2>' +
    '<p>This page loads the Leaflet map library and map tiles from the internet, and they could not be reached. ' +
    'The static map from the same run (fires_map.png) is shown instead; the tables are in fires_overview.csv and fires_summary.csv.</p>' +
    '<img src="fires_map.png" alt="Static map of the detected fires from the same run" style="max-width:100%;height:auto"></div>';
})();
</script>"""


def static_map(df: pd.DataFrame, overview: pd.DataFrame, area: str, path: Path, label_top: int = 5):
    """PNG preview of the clusters (the interactive version is fires_map.html)."""
    west, south, east, north = firms.parse_area(area)
    framed = lon_frame(df.longitude)
    shifted = bool((framed > 180).any())                  # points straddle the antimeridian
    df = df.assign(longitude=framed)
    if shifted:
        # The request box cannot cross 180 deg, so frame the data instead (labels wrapped back).
        pad = max(0.05, 0.05 * float(np.ptp(framed)))
        west, east = float(framed.min()) - pad, float(framed.max()) + pad
        south, north = (max(-90.0, float(df.latitude.min()) - pad), min(90.0, float(df.latitude.max()) + pad))
    fig, ax = plt.subplots(figsize=(7, 7.5))
    noise = df[df.fire_id == -1]
    ax.scatter(noise.longitude, noise.latitude, s=6, color=GREY, label=f"Noise ({len(noise)})")
    for i, fid in enumerate(overview.fire_id):
        g = df[df.fire_id == fid]
        ax.scatter(g.longitude, g.latitude, s=12, color=PALETTE[i % len(PALETTE)],
                   label=f"{len(overview)} fires (DBSCAN clusters)" if i == 0 else None)
    for fire in overview.head(label_top).itertuples():
        x = fire.center_lon + 360.0 if shifted and fire.center_lon < 0 else fire.center_lon
        ax.annotate(f"Fire {fire.fire_id}", (x, fire.center_lat), xytext=(6, 6),
                    textcoords="offset points", color=INK, fontsize=9)
    ax.set(xlim=(west, east), ylim=(south, north), xlabel="Longitude", ylabel="Latitude",
           title="FIRMS VIIRS hotspots grouped into fires")
    if shifted:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{float(wrap_lon(v)):g}"))
    ax.set_aspect(1 / np.cos(np.radians((south + north) / 2)))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.title.set_color(INK)
    ax.legend(frameon=False, labelcolor=INK, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def top_fires_chart(summary: pd.DataFrame, overview: pd.DataFrame, path: Path, k: int = 5):
    top = overview.head(k)
    dates = sorted(summary.date.unique())
    fig, ax = plt.subplots(figsize=(9, 4.8))
    colors = [PINK, INK, "#F28C28", "#2A9D8F", "#7B2CBF"]
    for color, fid in zip(colors, top.fire_id):
        s = summary[summary.fire_id == fid].set_index("date").reindex(dates, fill_value=0)
        ax.plot(dates, s.hotspots, marker="o", color=color, lw=2, label=f"Fire {fid}")
    ax.set(xlabel="Date (UTC)", ylabel="Hotspots per day", title=f"{len(top)} largest fires")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
    ax.tick_params(colors=INK)
    ax.title.set_color(INK)
    ax.legend(frameon=False, labelcolor=INK)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def clean_input(raw: pd.DataFrame) -> tuple[pd.DataFrame, int, dict]:
    """Check the FIRMS columns and drop rows with unusable values.

    Returns (rows, n_dropped, reasons). A row is dropped, never repaired, if its latitude or
    longitude is missing, not a finite number or out of range, its FRP is missing, not finite or
    negative, its acq_date is not a YYYY-MM-DD date, or its confidence is not a VIIRS class.
    reasons counts the rows failing each check (one row can fail more than one).
    """
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise RunError("invalid_input", f"Input is missing required FIRMS column(s): {', '.join(missing)}")
    df = raw.copy()
    def numeric(s: pd.Series) -> pd.Series:
        """Numbers (or numeric text) only; booleans are an unsupported type, not 0/1."""
        is_bool = s.map(lambda v: isinstance(v, (bool, np.bool_))).astype(bool)
        return pd.to_numeric(s.mask(is_bool), errors="coerce").astype(float)
    num = {c: numeric(df[c]) for c in ("latitude", "longitude", "frp")}
    date = pd.to_datetime(df["acq_date"].astype("string").str.strip(), format="%Y-%m-%d", errors="coerce")
    conf = df["confidence"].astype("string").str.strip().str.lower()
    checks = {
        "latitude missing or not a finite number": ~np.isfinite(num["latitude"]),
        "latitude outside -90..90": np.isfinite(num["latitude"]) & ~num["latitude"].between(-90, 90),
        "longitude missing or not a finite number": ~np.isfinite(num["longitude"]),
        "longitude outside -180..180": np.isfinite(num["longitude"]) & ~num["longitude"].between(-180, 180),
        "frp missing or not a finite number": ~np.isfinite(num["frp"]),
        "frp negative": num["frp"] < 0,
        "acq_date not a YYYY-MM-DD date": date.isna(),
        "confidence not a VIIRS class (l/n/h, low/nominal/high)": ~conf.isin(sorted(VIIRS_CONFIDENCE)).fillna(False),
    }
    bad = np.zeros(len(df), bool)
    reasons = {}
    for why, mask in checks.items():
        mask = np.asarray(mask, bool)
        if mask.any():
            reasons[why] = int(mask.sum())
        bad |= mask
    for c, v in num.items():
        df[c] = v                                           # native float64, also for integer input
    df["acq_date"] = date.dt.strftime("%Y-%m-%d")
    df["confidence"] = conf
    return df[~bad].reset_index(drop=True), int(bad.sum()), reasons


def drop_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove rows identical in every supplied column (after the value checks above).

    FIRMS records of the same place from another overpass, satellite or instrument differ in
    acq_time, satellite, instrument or the measured values, so they are kept; only a repeated
    copy of the same record (for example the same file or day fetched twice) is removed, so its
    FRP is not counted twice. If the input has no acq_time/satellite columns, two identical rows
    cannot be told apart from a genuine repeat and are treated as duplicates.
    """
    dup = df.duplicated(keep="first")
    return df[~dup].reset_index(drop=True), int(dup.sum())


# ------------------------------------------------------------------ safe output handling
class RunError(Exception):
    """A run that ends without new results. status is written to the attempt record."""
    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status, self.message = status, message


def _same_path(a: Path, b: Path) -> bool:
    """True if a and b name the same file: resolved, case-insensitive on Windows, or same inode."""
    if os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b)):
        return True
    try:
        return a.exists() and b.exists() and os.path.samefile(a, b)
    except OSError:
        return False


def _inside(p: Path, folder: Path) -> bool:
    rp, rf = os.path.normcase(os.path.realpath(p)), os.path.normcase(os.path.realpath(folder))
    return rp.startswith(rf.rstrip(os.sep) + os.sep)


def check_paths(inp: Path | None, out: Path):
    """Refuse, before anything is written, an input that is missing or is one of the files or
    folders this tool writes in --out."""
    if inp is None:
        return
    if not inp.is_file():
        raise RunError("input_missing", f"Input file not found: {inp}")
    for name in GENERATED + [ATTEMPT]:
        if _same_path(inp, out / name):
            raise RunError("input_output_collision",
                           f"The input {inp} is the output file {name} in {out}; use another --out folder.")
    for sub in (PREVIOUS, ATTEMPTS):
        if _inside(inp, out / sub):
            raise RunError("input_output_collision",
                           f"The input {inp} is inside the managed folder {out / sub}; move it or use another --out folder.")
    if inp.parent.name.startswith(STAGING) and _same_path(inp.parent.parent, out):
        raise RunError("input_output_collision", f"The input {inp} is inside a staging folder of {out}.")


def owned_outputs(out: Path) -> set:
    """Names of the files in --out written by this tool (listed by its run_info.json)."""
    try:
        meta = json.loads((out / "run_info.json").read_text())
    except (OSError, ValueError):
        return set()
    if not isinstance(meta, dict) or "eps_km" not in meta:       # not a run_info.json of this tool
        return set()
    return set(meta.get("files") or GENERATED)                   # older runs did not list their files


def check_ownership(out: Path):
    """Refuse to touch output names in --out that this tool did not write."""
    owned = owned_outputs(out)
    foreign = [n for n in GENERATED if (out / n).exists() and n not in owned]
    if foreign:
        raise RunError("output_conflict",
                       f"{out} already contains {', '.join(foreign)} not written by this tool; "
                       "nothing was changed. Use an empty or dedicated --out folder.")
    a = out / ATTEMPT
    if a.exists():
        try:
            ok = json.loads(a.read_text()).get("tool") == TOOL
        except (OSError, ValueError, AttributeError):
            ok = False
        if not ok:
            raise RunError("output_conflict", f"{a} was not written by this tool; nothing was changed.")


def promote(stage: Path, out: Path, names: list, stamp: str):
    """Replace the current results with the staged ones. The current set becomes previous/
    (the set before it is discarded). If any move fails, everything is moved back."""
    old = [n for n in GENERATED if (out / n).exists()]
    hold = Path(tempfile.mkdtemp(prefix=".previous-", dir=out))
    moved, placed = [], []
    try:
        for n in old:
            os.replace(out / n, hold / n)
            moved.append(n)
        for n in names:
            os.replace(stage / n, out / n)
            placed.append(n)
    except Exception:
        for n in placed:
            os.replace(out / n, stage / n)
        for n in moved:
            os.replace(hold / n, out / n)
        shutil.rmtree(hold, ignore_errors=True)
        raise
    if not old:
        hold.rmdir()
        return
    prev = out / PREVIOUS
    if prev.exists():
        for n in GENERATED:
            (prev / n).unlink(missing_ok=True)                    # only this tool's files are removed
        try:
            prev.rmdir()
        except OSError:                                           # other files in previous/: keep them
            prev = out / f"{PREVIOUS}_{stamp}"
    os.replace(hold, prev)


def record_attempt(out: Path, meta: dict, status: str, message: str, replaced: bool, stamp: str):
    """Write last_attempt.json (and, for runs without new results, attempts/<stamp>_<status>/run_info.json)."""
    try:
        current = json.loads((out / "run_info.json").read_text()) if (out / "run_info.json").exists() else None
    except (OSError, ValueError):
        current = None
    rec = {"tool": TOOL, "attempt_utc": meta.get("generated_utc"), "status": status, "message": message,
           "results_replaced": replaced,
           "current_results": None if current is None else
           {"generated_utc": current.get("generated_utc"), "status": current.get("status", "ok"),
            "data": current.get("data")}}
    if not replaced:
        folder = out / ATTEMPTS / f"{stamp}_{status}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "run_info.json").write_text(json.dumps(dict(meta, status=status, message=message), indent=2))
        rec["record"] = str(Path(ATTEMPTS) / folder.name / "run_info.json")
    (out / ATTEMPT).write_text(json.dumps(rec, indent=2))


def read_input(inp: Path) -> pd.DataFrame:
    """Read a local FIRMS CSV. Empty or whitespace-only files give an empty table."""
    try:
        return pd.read_csv(inp)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as e:
        raise RunError("invalid_input", f"Could not read {inp.name} as a CSV file: {e}") from e


def analyse(args, inp: Path | None, stage: Path, meta: dict) -> list:
    """Run the analysis, writing every output into stage. Returns the file names written."""
    if inp is not None:
        raw, how = read_input(inp), f"local file ({inp.name})"
    else:
        try:
            raw, how = firms.download(args.area, args.days, args.source, args.mode)
        except (Exception, SystemExit) as e:                     # no key, HTTP error, bad response
            raise RunError("download_failed", f"FIRMS download failed: {e}") from e
    print(f"Data: {how}; {len(raw)} raw detections")
    meta.update(data=how, raw_rows=int(len(raw)))
    if raw.empty:
        raise RunError("no_detections", "The input contains no observations (empty file, header only, "
                       "or no detections in this box for these days).")
    raw, n_bad, reasons = clean_input(raw)
    meta["rows_dropped_invalid"] = n_bad
    meta["invalid_reasons"] = reasons
    if n_bad:
        print(f"Dropped {n_bad} invalid rows: " + "; ".join(f"{k}: {v}" for k, v in reasons.items()))
    raw, n_dup = drop_exact_duplicates(raw)
    meta["duplicates_removed"] = n_dup
    if n_dup:
        print(f"Removed {n_dup} exact duplicate records (identical in every column)")
    df = firms.drop_low_confidence(raw).reset_index(drop=True)
    print(f"After dropping low-confidence detections: {len(df)} rows "
          f"({len(raw) - len(df)} removed)")
    meta["rows_after_confidence_filter"] = int(len(df))
    if df.empty:
        raise RunError("no_usable_detections", "No usable observations left after removing invalid, "
                       "duplicate and low-confidence rows.")
    days = sorted(df.acq_date.unique())
    meta["dates"] = [str(d) for d in days]
    print(f"Dates covered: {days[0]} to {days[-1]} ({len(days)} days)")

    # All days clustered together so a growing fire keeps one ID.
    df["fire_id"] = cluster(df, args.eps_km, args.min_samples)
    fires = df[df.fire_id >= 0]
    n_fires = fires.fire_id.nunique()
    n_noise = int((df.fire_id == -1).sum())
    print(f"DBSCAN eps={args.eps_km} km ({args.eps_km / EARTH_RADIUS_KM:.3e} rad), "
          f"min_samples={args.min_samples}: {n_fires} fires, {n_noise} noise hotspots")
    meta.update(n_fires=int(n_fires), n_noise=n_noise, hotspots_in_fires=int(len(fires)))
    if n_fires == 0:
        raise RunError("no_fires", "No clusters found (all hotspots are isolated noise); "
                       "try a busier region or smaller min_samples.")

    summary = daily_summary(fires)
    overview = fire_overview(fires, summary, len(days))
    try:
        summary.to_csv(stage / "fires_summary.csv", index=False)
        overview.to_csv(stage / "fires_overview.csv", index=False)
        make_map(df, overview, stage / "fires_map.html")
        top_fires_chart(summary, overview, stage / "top5_fires.png")
        static_map(df, overview, args.area, stage / "fires_map.png")
    except Exception as e:
        raise RunError("export_failed", f"Writing the maps or tables failed: {type(e).__name__}: {e}") from e

    widest = max(hull_area_km2(g.latitude.to_numpy(), g.longitude.to_numpy())
                 for _, g in fires.groupby("fire_id"))
    print("\nLargest fires:")
    print(overview.head(5)[["fire_id", "days_active", "hotspots", "total_frp_mw",
                            "center_lat", "center_lon", "spread_km", "spread_direction",
                            "possible_static_source"]].to_string(index=False))
    static = overview[overview.possible_static_source]
    print(f"\nPossible static heat sources (not wildfires): {len(static)}"
          + (f" -> fire IDs {static.fire_id.tolist()}" if len(static) else ""))
    print(f"Largest single-cluster hull area: {widest:.1f} km2")
    names = [n for n in GENERATED if n != "run_info.json"] + ["run_info.json"]
    meta.update(status="ok", possible_static_sources=static.fire_id.tolist(),
                largest_cluster_hull_km2=round(widest, 2), tool=TOOL, files=names)
    (stage / "run_info.json").write_text(json.dumps(meta, indent=2))
    return names


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--area", default="-125,32,-114,42", help="west,south,east,north in degrees")
    ap.add_argument("--days", type=int, default=5)
    ap.add_argument("--source", default="VIIRS_NOAA20_NRT",
                    help="VIIRS_NOAA20_NRT (default), VIIRS_SNPP_NRT or VIIRS_NOAA21_NRT")
    ap.add_argument("--mode", choices=["auto", "api", "public"], default="auto",
                    help="auto = API if FIRMS_MAP_KEY is set, else public 7-day file")
    ap.add_argument("--eps-km", type=float, default=1.5)
    ap.add_argument("--min-samples", type=int, default=3)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--input", help="local FIRMS CSV to use instead of downloading (no key needed)")
    args = ap.parse_args(argv)
    firms.parse_area(args.area)
    out = Path(args.out)
    inp = Path(args.input) if args.input else None
    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%S") + f"_{os.getpid()}"
    meta = {"generated_utc": now.isoformat(timespec="seconds"),
            "area": args.area, "days_requested": args.days, "source": args.source,
            "eps_km": args.eps_km, "eps_rad": args.eps_km / EARTH_RADIUS_KM, "min_samples": args.min_samples}

    # 1. Checks that must pass before anything in --out is created, moved or deleted.
    try:
        check_paths(inp, out)
        if out.exists():
            check_ownership(out)
    except RunError as e:
        raise SystemExit(f"{e.status}: {e.message}")

    # 2. Analysis into a private staging folder; the current results are untouched until it succeeds.
    out.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=STAGING, dir=out))
    try:
        try:
            names = analyse(args, inp, stage, meta)
            promote(stage, out, names, stamp)
        except RunError as e:
            record_attempt(out, meta, e.status, e.message, replaced=False, stamp=stamp)
            kept = (" The previous results in this folder were kept unchanged."
                    if (out / "run_info.json").exists() else "")
            if e.status in NO_RESULT:            # completed, but nothing to map
                print(f"{e.message}\nNo new maps or tables.{kept} See {out / ATTEMPT}.")
                return e.status
            raise SystemExit(f"{e.status}: {e.message}{kept}")
        except Exception as e:                   # unexpected error: record it, keep previous results
            record_attempt(out, meta, "failed", f"{type(e).__name__}: {e}", replaced=False, stamp=stamp)
            raise
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    record_attempt(out, meta, "ok", "New results written.", replaced=True, stamp=stamp)
    print(f"\nSaved map, CSVs and chart to {out}/ (the earlier results, if any, are in {out / PREVIOUS}/)")
    return "ok"


if __name__ == "__main__":
    main()
