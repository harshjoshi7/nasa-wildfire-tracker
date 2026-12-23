"""Data preservation, input validation, duplicates and geometry cases.

Every test works in pytest's temporary folder with synthetic CSVs; nothing touches outputs/ or
data/ of the project, and no request reaches the network (requests.get is replaced).
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import firms  # noqa: E402
import track_fires as tf  # noqa: E402

COLS = ["latitude", "longitude", "acq_date", "confidence", "frp"]
DATELINE = [(0.0, 179.997, "2026-11-18", "n", 1.0), (0.0, -179.997, "2026-11-18", "n", 1.0),
            (0.005, 179.997, "2026-11-18", "n", 1.0), (0.005, -179.997, "2026-11-18", "n", 1.0)]
OTHER = [(37.0, -120.0, "2026-11-18", "h", 2.0), (37.003, -120.0, "2026-11-18", "h", 2.0),
         (37.0, -120.004, "2026-11-18", "h", 2.0)]


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def refuse(*a, **k):
        raise AssertionError("tests must not reach the network")
    monkeypatch.setattr(firms.requests, "get", refuse)
    monkeypatch.setattr(firms, "RAW", tmp_path / "raw_cache")


def csv(path, rows, cols=COLS):
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)
    return path


def main(*args):
    return tf.main([str(a) for a in args])


def snapshot(folder):
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def assert_kept(before, out, ignore=(tf.ATTEMPT,)):
    after = snapshot(out)
    for k, v in before.items():
        if k not in ignore:
            assert k in after and after[k] == v, f"{k} changed or removed"
    assert not list(out.glob(".staging-*")) and not list(out.glob(".previous-*"))


@pytest.fixture
def good(tmp_path):
    """An output folder holding one successful run, plus an unrelated user file and folder."""
    out = tmp_path / "out"
    assert main("--input", csv(tmp_path / "good.csv", DATELINE), "--out", out, "--area=-180,-1,180,1") == "ok"
    (out / "my_notes.txt").write_text("user file")
    (out / "mine").mkdir()
    (out / "mine" / "data.csv").write_text("a,b\n1,2\n")
    return out


# ---------------------------------------------------------------- input/output collisions
@pytest.mark.parametrize("name", ["fires_summary.csv", "FIRES_SUMMARY.CSV", "Run_Info.json", "fires_map.png"])
def test_input_named_like_an_output_is_refused_untouched(tmp_path, name):
    out = tmp_path / "out"
    out.mkdir()
    src = csv(out / name, DATELINE)
    before = src.read_bytes()
    with pytest.raises(SystemExit, match="input_output_collision"):
        main("--input", src, "--out", out, "--area=-180,-1,180,1")
    assert src.read_bytes() == before                                     # Codex reproduction: was deleted
    assert sorted(p.name for p in out.iterdir()) == [name]               # nothing written


@pytest.mark.parametrize("spelling", ["out/fires_summary.csv", "OUT/Fires_Summary.CSV",
                                      "out/../out/fires_summary.csv", "./out/./FIRES_summary.csv", "absolute"])
def test_collision_detected_for_equivalent_paths(tmp_path, monkeypatch, spelling):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "out").mkdir()
    src = csv(tmp_path / "out" / "fires_summary.csv", DATELINE)
    before = src.read_bytes()
    given = str(src) if spelling == "absolute" else spelling
    with pytest.raises(SystemExit, match="input_output_collision"):
        main("--input", given, "--out", "out" if spelling != "absolute" else str(tmp_path / "OUT"))
    assert src.read_bytes() == before


def test_collision_with_previous_and_attempt_folders(tmp_path, good):
    main("--input", csv(tmp_path / "second.csv", OTHER + DATELINE), "--out", good, "--area=-180,-1,180,1")
    prev = good / tf.PREVIOUS / "fires_summary.csv"
    assert prev.exists()
    before = snapshot(good)
    with pytest.raises(SystemExit, match="input_output_collision"):
        main("--input", prev, "--out", good)
    with pytest.raises(SystemExit, match="input_output_collision"):
        main("--input", good / tf.ATTEMPT, "--out", good)
    assert snapshot(good) == before


def test_input_elsewhere_in_out_folder_is_allowed_and_kept(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    src = csv(out / "firms_export.csv", DATELINE)
    before = src.read_bytes()
    assert main("--input", src, "--out", out, "--area=-180,-1,180,1") == "ok"
    assert src.read_bytes() == before


# ------------------------------------------------------------------- failed runs keep results
def test_missing_input_changes_nothing(tmp_path, good):
    before = snapshot(good)
    with pytest.raises(SystemExit, match="input_missing"):
        main("--input", tmp_path / "nope.csv", "--out", good)
    assert snapshot(good) == before


@pytest.mark.parametrize("content", [b'latitude,longitude\n"1,2\n3,4', b"\xff\xfe\x00\x81garbage\x00\n\x00"])
def test_unreadable_csv_keeps_results(tmp_path, good, content):
    bad = tmp_path / "bad.csv"
    bad.write_bytes(content)
    before = snapshot(good)
    with pytest.raises(SystemExit, match="invalid_input|no_detections|missing required"):
        main("--input", bad, "--out", good)
    assert_kept(before, good)
    assert json.loads((good / tf.ATTEMPT).read_text())["results_replaced"] is False


@pytest.mark.parametrize("content, status", [(b"", "no_detections"), (b"  \r\n\n \t\n", "no_detections"),
                                             (b"latitude,longitude,acq_date,confidence,frp\n", "no_detections")])
def test_empty_inputs_are_reported_and_keep_results(tmp_path, good, content, status):
    f = tmp_path / "empty.csv"
    f.write_bytes(content)
    before = snapshot(good)
    assert main("--input", f, "--out", good) == status               # zero-byte: EmptyDataError before
    assert_kept(before, good)
    last = json.loads((good / tf.ATTEMPT).read_text())
    assert last["status"] == status and "no observations" in last["message"]
    assert json.loads((good / last["record"]).read_text())["raw_rows"] == 0


def test_all_noise_keeps_results(tmp_path, good):
    before = snapshot(good)
    rows = [(10.0 + i, 20.0, "2026-11-18", "h", 1.0) for i in range(4)]
    assert main("--input", csv(tmp_path / "noise.csv", rows), "--out", good) == "no_fires"
    assert_kept(before, good)


def test_failed_download_with_mocked_http_error_keeps_results(tmp_path, good, monkeypatch):
    class Resp:
        status_code, text = 503, "Service Unavailable"
    monkeypatch.setattr(firms.requests, "get", lambda *a, **k: Resp())
    monkeypatch.delenv("FIRMS_MAP_KEY", raising=False)
    before = snapshot(good)
    with pytest.raises(SystemExit, match="download_failed.*HTTP 503"):
        main("--out", good, "--mode", "public")
    assert_kept(before, good)
    last = json.loads((good / tf.ATTEMPT).read_text())
    assert last["status"] == "download_failed" and last["current_results"]["status"] == "ok"


def test_failed_download_with_exception_and_missing_key_keep_results(tmp_path, good, monkeypatch):
    def boom(*a, **k):
        raise ConnectionError("connection reset")
    monkeypatch.setattr(firms.requests, "get", boom)
    monkeypatch.delenv("FIRMS_MAP_KEY", raising=False)
    before = snapshot(good)
    with pytest.raises(SystemExit, match="download_failed"):
        main("--out", good, "--mode", "public")
    with pytest.raises(SystemExit, match="download_failed.*FIRMS_MAP_KEY"):
        main("--out", good, "--mode", "api")
    assert_kept(before, good)


def test_failed_export_keeps_results(tmp_path, good, monkeypatch):
    def broken(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(tf, "static_map", broken)
    before = snapshot(good)
    with pytest.raises(SystemExit, match="export_failed.*disk full"):
        main("--input", csv(tmp_path / "next.csv", OTHER), "--out", good)
    assert_kept(before, good)


def test_failure_while_replacing_results_rolls_back(tmp_path, good, monkeypatch):
    real, calls = os.replace, {"n": 0}

    def flaky(a, b):
        calls["n"] += 1
        if calls["n"] == 9:                       # after the 6 current files moved and 2 new placed
            raise OSError("simulated failure during replacement")
        return real(a, b)
    monkeypatch.setattr(tf.os, "replace", flaky)
    before = snapshot(good)
    with pytest.raises(OSError, match="simulated"):
        main("--input", csv(tmp_path / "next.csv", OTHER), "--out", good)
    assert_kept(before, good)
    assert json.loads((good / tf.ATTEMPT).read_text())["status"] == "failed"


def test_files_not_written_by_the_tool_are_never_overwritten(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "fires_map.png").write_bytes(b"my own picture")
    before = snapshot(out)
    with pytest.raises(SystemExit, match="output_conflict"):
        main("--input", csv(tmp_path / "in.csv", DATELINE), "--out", out, "--area=-180,-1,180,1")
    assert snapshot(out) == before
    (out / "fires_map.png").unlink()
    (out / tf.ATTEMPT).write_text("not ours")
    with pytest.raises(SystemExit, match="output_conflict"):
        main("--input", csv(tmp_path / "in.csv", DATELINE), "--out", out, "--area=-180,-1,180,1")
    assert (out / tf.ATTEMPT).read_text() == "not ours"


def test_repeated_runs_rotate_current_and_previous(tmp_path, good):
    first = snapshot(good)
    assert main("--input", csv(tmp_path / "b.csv", OTHER), "--out", good) == "ok"
    second = snapshot(good)
    for n in ("fires_summary.csv", "fires_overview.csv", "fires_map.html"):
        assert second[f"previous{os.sep}{n}"] == first[n]                # first run kept as previous
    assert pd.read_csv(good / "fires_summary.csv").center_lat[0] == pytest.approx(37.001, abs=1e-3)
    assert main("--input", csv(tmp_path / "c.csv", DATELINE), "--out", good, "--area=-180,-1,180,1") == "ok"
    third = snapshot(good)
    assert third[f"previous{os.sep}fires_summary.csv"] == second["fires_summary.csv"]
    assert third["my_notes.txt"] == b"user file" and third[f"mine{os.sep}data.csv"] == first[f"mine{os.sep}data.csv"]
    info = json.loads((good / "run_info.json").read_text())
    assert info["status"] == "ok" and sorted(info["files"]) == sorted(tf.GENERATED)


def test_recovery_after_failure(tmp_path, good):
    first = snapshot(good)
    (tmp_path / "bad.csv").write_bytes(b"")
    assert main("--input", tmp_path / "bad.csv", "--out", good) == "no_detections"
    assert main("--input", csv(tmp_path / "b.csv", OTHER), "--out", good) == "ok"
    assert snapshot(good)[f"previous{os.sep}fires_summary.csv"] == first["fires_summary.csv"]
    last = json.loads((good / tf.ATTEMPT).read_text())
    assert last["status"] == "ok" and last["results_replaced"]
    assert len(list((good / tf.ATTEMPTS).iterdir())) == 1               # the failed attempt stays recorded


def test_legacy_output_folder_is_recognised(tmp_path):
    """The committed outputs/ (run_info.json without a file list) are replaced into previous/."""
    out = tmp_path / "out"
    shutil.copytree(ROOT / "outputs", out)
    before = snapshot(out)
    assert main("--input", csv(tmp_path / "in.csv", OTHER), "--out", out) == "ok"
    after = snapshot(out)
    assert after[f"previous{os.sep}fires_overview.csv"] == before["fires_overview.csv"]
    assert after["run_log.txt"] == before["run_log.txt"]                 # not a generated file: untouched


# --------------------------------------------------------------------------- input validation
def test_invalid_observations_rejected_with_reasons(tmp_path):
    rows = [(0.0, 0.0, "not-a-date", "unknown", -3.0)] * 4             # Codex: accepted, total -12 MW
    out = tmp_path / "out"
    assert main("--input", csv(tmp_path / "bad.csv", rows), "--out", out) == "no_usable_detections"
    rec = json.loads((out / json.loads((out / tf.ATTEMPT).read_text())["record"]).read_text())
    assert rec["rows_dropped_invalid"] == 4
    r = rec["invalid_reasons"]
    assert r["frp negative"] == 4 and r["acq_date not a YYYY-MM-DD date"] == 4
    assert r["confidence not a VIIRS class (l/n/h, low/nominal/high)"] == 4


def test_each_field_check_and_nonfinite_values():
    raw = pd.DataFrame([
        (0.0, 0.0, "2026-11-18", "n", 1.0),         # valid
        ("inf", 0.0, "2026-11-18", "n", 1.0), (0.0, "-inf", "2026-11-18", "n", 1.0),
        (0.0, 0.0, "2026-11-18", "n", "inf"), (0.0, 0.0, "2026-11-18", "n", np.nan),
        (90.5, 0.0, "2026-11-18", "n", 1.0), (0.0, -180.5, "2026-11-18", "n", 1.0),
        ("abc", 0.0, "2026-11-18", "n", 1.0), (0.0, 0.0, "2026/11/18", "n", 1.0),
        (0.0, 0.0, "2026-02-30", "n", 1.0), (0.0, 0.0, None, "n", 1.0), (0.0, 0.0, "2026-11-18", None, 1.0),
        (0.0, 0.0, "2026-11-18", "50", 1.0), (0.0, 0.0, "2026-11-18", "n", -0.1), (True, 0.0, "2026-11-18", "n", 1.0),
        (90, -180, "2026-11-18", " High ", 0),        # valid edge values: lat 90, lon -180, FRP 0
    ], columns=COLS)
    df, n_bad, reasons = tf.clean_input(raw)
    assert len(df) == 2 and n_bad == 14
    assert df.latitude.dtype == float and df.longitude.dtype == float and (df.frp >= 0).all()
    assert list(df.confidence) == ["n", "high"]
    assert reasons["latitude missing or not a finite number"] == 3      # inf, 'abc', True
    assert reasons["longitude missing or not a finite number"] == 1
    assert reasons["frp missing or not a finite number"] == 2
    assert reasons["latitude outside -90..90"] == 1 and reasons["longitude outside -180..180"] == 1
    assert reasons["acq_date not a YYYY-MM-DD date"] == 3 and reasons["frp negative"] == 1
    assert reasons["confidence not a VIIRS class (l/n/h, low/nominal/high)"] == 2


def test_missing_columns_message(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"latitude": [1.0], "longitude": [2.0]}).to_csv(p, index=False)
    with pytest.raises(SystemExit, match="acq_date, confidence, frp"):
        main("--input", p, "--out", tmp_path / "out")


# --------------------------------------------------------------------------------- duplicates
def test_exact_duplicates_removed_once(tmp_path):
    out = tmp_path / "out"
    main("--input", csv(tmp_path / "dup.csv", DATELINE * 2), "--out", out, "--area=-180,-1,180,1")
    s = pd.read_csv(out / "fires_summary.csv")
    info = json.loads((out / "run_info.json").read_text())
    assert info["duplicates_removed"] == 4 and s.hotspots[0] == 4
    assert s.total_frp_mw[0] == pytest.approx(4.0) and s.area_km2[0] == pytest.approx(0.371, abs=1e-3)
    assert abs(abs(s.center_lon[0]) - 180) < 1e-6


def test_same_place_from_other_overpass_or_satellite_kept(tmp_path):
    cols = COLS + ["acq_time", "satellite"]
    rows = ([r + (130, "N20") for r in DATELINE] + [r + (1012, "N20") for r in DATELINE]
            + [r + (130, "N") for r in DATELINE])
    out = tmp_path / "out"
    main("--input", csv(tmp_path / "rep.csv", rows, cols), "--out", out, "--area=-180,-1,180,1")
    info = json.loads((out / "run_info.json").read_text())
    s = pd.read_csv(out / "fires_summary.csv")
    assert info["duplicates_removed"] == 0 and s.hotspots[0] == 12 and s.total_frp_mw[0] == pytest.approx(12.0)


# ------------------------------------------------------------------------- geometry and types
@pytest.mark.parametrize("lats", [[0, 0, 0], [0.0, 0.0, 0.0], [0, 0.0, 0]])
def test_integer_and_mixed_coordinates_make_maps(tmp_path, lats):
    rows = [(la, lo, "2026-11-18", "h", 1) for la, lo in zip(lats, [0.001, 0.002, 0.003])]
    out = tmp_path / "out"
    assert main("--input", csv(tmp_path / "int.csv", rows), "--out", out, "--area=-1,-1,1,1") == "ok"
    html = (out / "fires_map.html").read_text(encoding="utf-8")
    assert "fitBounds" in html and (out / "fires_map.png").stat().st_size > 0
    s = pd.read_csv(out / "fires_summary.csv")
    assert s.area_km2[0] == 0.0 and s.total_frp_mw[0] == pytest.approx(3.0)   # collinear: zero area


def test_integer_longitudes_zero_and_identical_points(tmp_path):
    rows = [(10, 0, "2026-11-18", "h", 2)] * 2 + [(10, 0, "2026-11-18", "n", 2)]   # same place, other class
    out = tmp_path / "out"
    assert main("--input", csv(tmp_path / "same.csv", rows), "--out", out, "--area=-1,9,1,11", "--min-samples", 2) == "ok"
    info = json.loads((out / "run_info.json").read_text())
    s = pd.read_csv(out / "fires_summary.csv")
    assert info["duplicates_removed"] == 1 and s.hotspots[0] == 2 and s.area_km2[0] == 0.0
    assert s.center_lon[0] == 0.0 and s.center_lat[0] == 10.0


def test_single_point_clusters_with_min_samples_1(tmp_path):
    rows = [(10.0 + i, 20.0, "2026-11-18", "h", 1.0) for i in range(3)]
    out = tmp_path / "out"
    assert main("--input", csv(tmp_path / "one.csv", rows), "--out", out, "--min-samples", 1) == "ok"
    o = pd.read_csv(out / "fires_overview.csv")
    assert len(o) == 3 and (o.hotspots == 1).all() and (o.max_daily_area_km2 == 0).all()


@pytest.mark.parametrize("lat0", [-60.0, -0.004, 45.0, 75.0, 85.0])
def test_square_cluster_area_and_centre_by_latitude(tmp_path, lat0):
    """0.005 deg (lat) x 0.005/cos(lat) deg (lon) square: about 0.556 km x 0.556 km everywhere."""
    d = 0.005
    dlon = d / np.cos(np.radians(lat0 + d / 2))
    rows = [(lat0 + a, 30.0 + b, "2026-11-18", "h", 1.0) for a in (0, d) for b in (0, dlon)]
    out = tmp_path / "out"
    main("--input", csv(tmp_path / "sq.csv", rows), "--out", out, "--area=-180,-90,180,90")
    s = pd.read_csv(out / "fires_summary.csv")
    side = 6371.0 * np.radians(d)
    assert s.area_km2[0] == pytest.approx(side * side, rel=2e-3)
    assert s.center_lat[0] == pytest.approx(lat0 + d / 2, abs=1e-5)


@pytest.mark.parametrize("dlat, dlon, lat0, expect", [(0.02, 0, 40.0, "N"), (-0.02, 0, -40.0, "S"),
                                                      (0, -0.02, -10.0, "W"), (0.02, 0.02, 70.0, "N"),
                                                      (0.02, 0.0585, 70.0, "NE")])  # 0.02 deg lon at 70 N is only 0.76 km
def test_movement_direction_in_both_hemispheres(tmp_path, dlat, dlon, lat0, expect):
    day1 = [(lat0 + a, 100.0 + b, "2026-11-17", "h", 1.0) for a, b in ((0, 0), (0.002, 0), (0, 0.002))]
    day2 = [(la + dlat, lo + dlon, "2026-11-18", "h", 1.0) for la, lo, *_ in day1]
    out = tmp_path / "out"
    main("--input", csv(tmp_path / "mv.csv", day1 + day2), "--out", out, "--area=-180,-90,180,90", "--eps-km", 5)
    o = pd.read_csv(out / "fires_overview.csv")
    assert len(o) == 1 and o.spread_direction[0] == expect and o.days_active[0] == 2
    want = tf.haversine_km(lat0, 100.0, lat0 + dlat, 100.0 + dlon)
    assert o.spread_km[0] == pytest.approx(want, abs=0.01)


def test_neighbouring_fires_and_export_consistency(tmp_path):
    """Two fires 5 km apart over three days plus noise: tables, run_info and map agree."""
    rng = np.random.default_rng(7)
    rows = []
    for day in ("2026-11-16", "2026-11-17", "2026-11-18"):
        for cx in (-120.0, -120.06):                                     # about 5.3 km apart at 37 N
            for _ in range(6):
                rows.append((37.0 + rng.normal(0, 0.002), cx + rng.normal(0, 0.002), day, "n", round(rng.uniform(1, 9), 2)))
    rows += [(36.0, -119.0, "2026-11-18", "h", 3.0), (38.0, -121.0, "2026-11-16", "h", 4.0)]
    out = tmp_path / "out"
    main("--input", csv(tmp_path / "two.csv", rows), "--out", out, "--area=-122,35,-118,39")
    s, o = pd.read_csv(out / "fires_summary.csv"), pd.read_csv(out / "fires_overview.csv")
    info = json.loads((out / "run_info.json").read_text())
    assert info["n_fires"] == 2 and info["n_noise"] == 2 and len(s) == 6
    assert o.hotspots.sum() == s.hotspots.sum() == info["hotspots_in_fires"] == 36
    fire_frp = sum(r[4] for r in rows[:36])
    assert o.total_frp_mw.sum() == pytest.approx(fire_frp, abs=0.11) and s.total_frp_mw.sum() == pytest.approx(fire_frp, abs=0.31)
    html = (out / "fires_map.html").read_text(encoding="utf-8")
    assert html.count("L.circleMarker(") == len(rows)                     # every observation drawn once
    assert (out / "fires_map.png").stat().st_size > 10_000 and (out / "top5_fires.png").stat().st_size > 10_000


def test_map_title_gives_the_dates(tmp_path):
    out = tmp_path / "out"
    main("--input", csv(tmp_path / "f.csv", DATELINE), "--out", out, "--area=-180,-1,180,1")
    html = (out / "fires_map.html").read_text(encoding="utf-8")
    days = sorted(pd.read_csv(out / "fires_summary.csv").iloc[:, 1].astype(str))
    assert html.count("<title>") == 1 and html.index("<title>") < html.index("</head>")
    assert days[0] in html.split("<title>")[1].split("</title>")[0]


def test_map_has_offline_fallback_to_static_png(tmp_path):
    out = tmp_path / "out"
    main("--input", csv(tmp_path / "f.csv", DATELINE), "--out", out, "--area=-180,-1,180,1")
    html = (out / "fires_map.html").read_text(encoding="utf-8")
    assert html.count('id="offline-fallback"') == 1 and "fires_map.png" in html
    assert html.index('id="offline-fallback"') > html.index("L.map(")      # runs after the map script
    assert (out / "fires_map.png").exists()


@pytest.mark.parametrize("failure", ["network", "http"])
def test_failed_api_download_never_reveals_the_key(tmp_path, monkeypatch, capsys, failure):
    key = "FAKEKEY0123456789"
    monkeypatch.setenv("FIRMS_MAP_KEY", key)

    class Page:
        status_code = 404

    def get(url, **k):
        assert key in url
        if failure == "network":
            raise firms.requests.ConnectionError(f"Max retries exceeded with url: {url}")
        Page.text = f"Not found: {url}"
        return Page
    monkeypatch.setattr(firms.requests, "get", get)
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="download_failed") as e:
        main("--mode", "api", "--out", out)
    printed = capsys.readouterr()
    assert key not in str(e.value) + printed.out + printed.err
    assert json.loads((out / tf.ATTEMPT).read_text())["status"] == "download_failed"
    assert not [n for n, data in snapshot(out).items() if key.encode() in data]
