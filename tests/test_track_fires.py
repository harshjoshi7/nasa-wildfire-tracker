"""Regression tests with local fixtures only (no FIRMS download, no key)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import firms  # noqa: E402
import track_fires as tf  # noqa: E402

CACHED = ROOT / "data" / "raw" / "public_VIIRS_NOAA20_NRT_-125_32_-114_42_5d_20261118.csv"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("tests must not download")
    monkeypatch.setattr(firms, "download", refuse)


def fx(rows, path):
    df = pd.DataFrame(rows, columns=["latitude", "longitude", "acq_date", "confidence", "frp"])
    df.to_csv(path, index=False)
    return path


def run(tmp_path, rows, *extra, name="in.csv"):
    out = tmp_path / "out"
    tf.main(["--input", str(fx(rows, tmp_path / name)), "--out", str(out), *extra])
    return out


DATELINE = [(0.0, 179.997, "2026-11-18", "n", 1.0), (0.0, -179.997, "2026-11-18", "n", 1.0),
            (0.005, 179.997, "2026-11-18", "n", 1.0), (0.005, -179.997, "2026-11-18", "n", 1.0)]


def test_dateline_cluster(tmp_path):
    out = run(tmp_path, DATELINE, "--area=-180,-1,180,1")
    s = pd.read_csv(out / "fires_summary.csv")
    o = pd.read_csv(out / "fires_overview.csv")
    assert len(s) == 1 and len(o) == 1
    # 0.006 deg x 0.005 deg at the equator: 0.6672 km x 0.5560 km
    expected = (6371.0 * np.radians(0.006)) * (6371.0 * np.radians(0.005))
    assert s.area_km2[0] == pytest.approx(expected, abs=1e-3) and s.area_km2[0] == pytest.approx(0.371, abs=1e-3)
    assert abs(abs(s.center_lon[0]) - 180.0) < 1e-6 and abs(abs(o.center_lon[0]) - 180.0) < 1e-6
    assert s.total_frp_mw[0] == pytest.approx(4.0) and o.total_frp_mw[0] == pytest.approx(4.0)
    info = json.loads((out / "run_info.json").read_text())
    assert info["status"] == "ok" and info["largest_cluster_hull_km2"] == pytest.approx(0.37, abs=0.005)
    html = (out / "fires_map.html").read_text(encoding="utf-8")
    assert "-179.997" not in html and "180.003" in html                # one continuous frame on the map
    assert (out / "fires_map.png").exists()


def test_fire_moving_across_dateline(tmp_path):
    # centre moves 0.01 deg east across 180 deg (1.09 km at 10 N); HEAD would see ~39,000 km west
    rows = [(10.0, 179.995 + d, "2026-11-17", "n", 2.0) for d in (0, 0.0003, 0.0006)] + \
           [(10.0, -179.995 + d, "2026-11-18", "n", 2.0) for d in (0, 0.0003, 0.0006)]
    o = pd.read_csv(run(tmp_path, rows) / "fires_overview.csv")
    assert len(o) == 1
    assert o.spread_km[0] == pytest.approx(6371.0 * np.radians(0.010) * np.cos(np.radians(10)), abs=0.01)
    assert o.spread_direction[0] == "E"


def test_helpers():
    assert tf.mean_lon([179.0, -179.0]) in (-180.0, 180.0) or abs(abs(tf.mean_lon([179.0, -179.0])) - 180) < 1e-9
    assert tf.mean_lon([10.0, 20.0]) == pytest.approx(15.0)
    assert list(tf.lon_frame(np.array([179.5, -179.5]))) == [179.5, 180.5]
    assert list(tf.lon_frame(np.array([-120.0, -119.0]))) == [-120.0, -119.0]
    # same hull area whether or not the cluster crosses the antimeridian
    lat = np.array([0, 0, 0.005, 0.005])
    a1 = tf.hull_area_km2(lat, np.array([179.997, -179.997, 179.997, -179.997]))
    a2 = tf.hull_area_km2(lat, np.array([9.997, 10.003, 9.997, 10.003]))
    assert a1 == pytest.approx(a2, rel=1e-9)


def snapshot(folder):
    """Bytes of every file under folder, keyed by relative path."""
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def good_run(tmp_path, name="good.csv"):
    out = tmp_path / "out"
    assert run(tmp_path, DATELINE, "--area=-180,-1,180,1", name=name) == out
    return out


# Runs that complete without fires. Behaviour change (Dec 2026): they used to delete the previous
# results; they now keep them byte-for-byte and record the attempt instead.
@pytest.mark.parametrize("rows, status", [
    ([(37.0, -120.0, "2026-11-18", "l", 5.0)] * 5, "no_usable_detections"),     # IndexError at HEAD
    ([(37.0 + i, -120.0, "2026-11-18", "n", 5.0) for i in range(5)], "no_fires"),
    ([(np.nan, -120.0, "2026-11-18", "n", 5.0)] * 5, "no_usable_detections"),
    ([], "no_detections"),
])
def test_no_fires_cases_keep_previous_results_and_record_attempt(tmp_path, rows, status):
    out = good_run(tmp_path)
    before = snapshot(out)
    assert tf.main(["--input", str(fx(rows, tmp_path / "next.csv")), "--out", str(out)]) == status
    after = snapshot(out)
    for k, v in before.items():
        if k != tf.ATTEMPT:
            assert after[k] == v, k                                      # earlier results intact
    last = json.loads((out / tf.ATTEMPT).read_text())
    assert last["status"] == status and not last["results_replaced"] and last["current_results"]["status"] == "ok"
    rec = json.loads((out / last["record"]).read_text())
    assert rec["status"] == status and rec["message"]
    assert not list(out.glob(".staging-*")) and not list(out.glob(".previous-*"))


def test_missing_column(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"latitude": [1.0], "longitude": [2.0], "acq_date": ["2026-11-18"], "confidence": ["n"]}).to_csv(path, index=False)
    with pytest.raises(SystemExit, match="frp"):
        tf.main(["--input", str(path), "--out", str(tmp_path / "out")])


def test_invalid_rows_dropped_and_counted(tmp_path):
    rows = DATELINE + [(95.0, 0.0, "2026-11-18", "n", 1.0), (0.0, 0.0, "2026-11-18", "n", "bad")]
    out = run(tmp_path, rows, "--area=-180,-1,180,1")
    info = json.loads((out / "run_info.json").read_text())
    assert info["rows_dropped_invalid"] == 2 and info["n_fires"] == 1


@pytest.mark.skipif(not CACHED.exists(), reason="cached FIRMS file not present")
def test_reference_run_reproduced(tmp_path):
    """The committed outputs (cached 18 Nov 2026 public file) are reproduced exactly."""
    out = tmp_path / "out"
    tf.main(["--input", str(CACHED), "--out", str(out)])
    info = json.loads((out / "run_info.json").read_text())
    ref = json.loads((ROOT / "outputs" / "run_info.json").read_text())
    for k in ("raw_rows", "rows_after_confidence_filter", "dates", "n_fires", "n_noise", "hotspots_in_fires",
              "possible_static_sources", "largest_cluster_hull_km2"):
        assert info[k] == ref[k], k
    for name in ("fires_overview.csv", "fires_summary.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(out / name), pd.read_csv(ROOT / "outputs" / name))
