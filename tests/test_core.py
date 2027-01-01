import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surfbreak import rating
from surfbreak.config import load_config
from surfbreak.insitu import interp_at

CFG = load_config()
BLACKS = next(b for b in CFG["breaks"] if b.id == "blacks")   # faces ~W (265)


def test_aoi_box_points_seaward():
    lon, lat = BLACKS.local_to_lonlat(0, 500)    # 500 m seaward of a west-facing beach
    assert lon < BLACKS.lon and abs(lat - BLACKS.lat) < 0.001


def test_swell_window_and_head_on_swell():
    hb_on = rating.breaking_height(2.0, 14, 265, BLACKS)
    hb_out = rating.breaking_height(2.0, 14, 120, BLACKS)
    hb_angle = rating.breaking_height(2.0, 14, 300, BLACKS)
    assert hb_out == 0
    assert hb_on > hb_angle > 0
    assert 1.5 < hb_on < 4.0      # 2 m @ 14 s should break overhead-ish, not 10 m


def test_wind_from_offshore_direction():
    # wind blowing FROM 85 deg (offshore for Black's) -> vector points west
    u, v = -5 * np.sin(np.radians(85)), -5 * np.cos(np.radians(85))
    assert rating.wind_class([u], [v], BLACKS, CFG["rating"])[0] == "offshore"
    assert rating.wind_class([-u], [-v], BLACKS, CFG["rating"])[0] == "onshore"
    assert rating.wind_class([0.5], [0.5], BLACKS, CFG["rating"])[0] == "glassy"


def test_circular_interpolation_crosses_north():
    t = pd.date_range("2020-01-01", periods=2, freq="h", tz="UTC")
    df = pd.DataFrame({"time": t, "x_deg": [350.0, 10.0]})
    v = interp_at(df, pd.Series([t[0] + pd.Timedelta("30min")]), ["x_deg"])["x_deg"].iloc[0]
    assert min(v, 360 - v) < 1e-6     # midpoint is north, not 180


def test_interp_gap_is_nan():
    t = pd.DatetimeIndex(["2020-01-01 00:00", "2020-01-01 12:00"], tz="UTC")
    df = pd.DataFrame({"time": t, "h": [1.0, 2.0]})
    v = interp_at(df, pd.Series([t[0] + pd.Timedelta("6h")]), ["h"], max_gap="3h")["h"].iloc[0]
    assert np.isnan(v)


def test_cutoff_split_and_ties():
    from surfbreak.calibrate import _best_split
    w = np.array([5, 7, 30, 40, 90, 120.0])
    assert 7 < _best_split(w, w >= 30) < 30          # clean separation lands in the gap
    assert _best_split(w, np.ones(6, bool)) is None   # one class only -> no cutoff


def test_auto_quality_rules():
    from surfbreak.quality import auto_label
    q = CFG["quality"]
    # glassy / fresh onshore / offshore+swell / light cross on a flat day / cross with wind sea / light onshore
    lab = auto_label(["glassy", "onshore", "offshore", "cross-light", "cross", "onshore"],
                     [1, 8, 3, 3, 4.5, 3], [0.2, 0.7, 0.8, 0.1, 0.3, 0.1],
                     [0.9, 0.1, 0.1, 0.1, 0.8, 0.8], q)
    assert list(lab) == ["clean", "messy", "clean", "ok", "messy", "ok"]


def test_parse_asos_variable_and_calm():
    from surfbreak.quality import parse_asos_csv
    d = parse_asos_csv("station,valid,sknt,drct\nSBA,2020-01-01 18:53,10,270\nSBA,2020-01-01 19:53,0,0\nSBA,2020-01-01 20:53,3,VRB\n")
    assert abs(d.loc[0, "wind_ms"] - 5.14) < 0.01 and d.loc[1, "wind_ms"] == 0 and np.isnan(d.loc[2, "wind_from_deg"])


def test_forecast_offline():
    """Whole forecast step with fake APIs: model in, size words out."""
    import pandas as pd
    from surfbreak import forecast
    from surfbreak.learn import design, features, _ridge
    rng = np.random.default_rng(0)
    ids = [b.id for b in CFG["breaks"]]
    n = 400
    t = pd.DataFrame({"break_id": rng.choice(ids, n),
                      "time": pd.date_range("2018-01-01 19:00", periods=n, freq="D", tz="UTC"),
                      "swell_hs_m": rng.uniform(0.3, 2.5, n), "swell_tm_s": rng.uniform(7, 16, n),
                      "swell_dir_deg": rng.uniform(180, 300, n), "tide_m": rng.uniform(0, 1.8, n),
                      "u10": rng.normal(0, 3, n), "v10": rng.normal(0, 3, n)})
    t["mean_width_m"] = 20 * t["swell_hs_m"] + rng.normal(0, 3, n)
    F = features(t, CFG)
    X = design(F, ids)
    trained = {"model": _ridge().fit(X, t.groupby("break_id")["mean_width_m"].rank(pct=True)),
               "columns": list(X.columns), "breaks": ids}
    hours = pd.date_range(pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1), periods=24 * 6, freq="h")
    def waves(lat, lon, days):
        return pd.DataFrame({"time": hours, "swell_hs_m": 1.5, "swell_tm_s": 13.0,
                             "swell_dir_deg": 265.0, "wave_model": "fake"})
    def wind(lat, lon, days):
        return pd.DataFrame({"time": hours, "u10": 1.0, "v10": 1.0})
    def tide(st, s, e):
        return pd.DataFrame({"time": hours, "tide_m": np.sin(np.arange(len(hours)) / 2), "tide_station": st})
    inp = forecast.inputs(CFG, {b: (33.0, -118.0) for b in ids}, 3, waves, wind, tide)
    hist = pd.DataFrame({"break_id": t["break_id"], "pred_pct": trained["model"].predict(X)})
    d = forecast.predict(inp, trained, CFG, hist, t)
    assert len(d) == 3 * len(ids) * len(forecast.LOCAL_HOURS)
    assert d["checked"].sum() == 3 * len(ids) and d["best_hour"].isin(forecast.LOCAL_HOURS).all()
    assert "tides" in inp.attrs
    assert d["size"].isin(["flat", "small", "good-size"]).all()
    assert d["rank_vs_history"].between(0, 1).all()
    assert "bigger than" in forecast.report(d, CFG)


def test_analogs_pick_and_match():
    import pandas as pd
    from surfbreak import forecast
    obs = pd.DataFrame({"break_id": ["a"] * 50, "image_id": [f"i{k}" for k in range(50)],
                        "time": pd.date_range("2020-01-01", periods=50, tz="UTC"),
                        "mean_width_m": np.linspace(1, 100, 50)})
    lib = forecast.pick_analog_scenes(obs, per_break=6)
    assert len(lib) == 6 and lib["image_id"].is_unique
    lib["rgb"], lib["foam"] = "x.png", "y.png"
    d = pd.DataFrame({"break_id": ["a", "a"], "width_m": [2.0, 95.0]})
    m = forecast.match_analogs(d, lib)
    w = lib.set_index("analog_date" if False else "image_id")
    assert m["analog_date"].notna().all()


def test_forecast_map_builds(tmp_path):
    import pandas as pd
    from surfbreak import forecast
    ids = [b.id for b in CFG["breaks"]]
    t0 = pd.Timestamp.now(tz="UTC").normalize() + pd.Timedelta(hours=19)
    d = pd.DataFrame([dict(time=t0 + pd.Timedelta(days=k), break_id=b, size=s, width_m=20.0,
                           rank_vs_history=.6, swell_hs_m=1.1, swell_tm_s=12, swell_dir_deg=265,
                           tide_m=.9, wind="glassy", wind_ms=1.2)
                      for k, s in enumerate(["flat", "small", "good-size"]) for b in ids])
    out = tmp_path / "m.html"
    forecast.build_map(forecast.match_analogs(d, None), CFG, None, out)
    h = out.read_text()
    assert "'good-size':'#1f5fb0'" in h and "Surf forecast" in h


def test_point_size_measure():
    import pandas as pd
    from surfbreak.calibrate import apply_size_measure
    obs = pd.DataFrame({"break_id": ["malibu", "malibu", "huntington"], "mean_width_m": [4.0, 3.0, 40.0],
                        "point_zone_m": [60.0, 0.0, 90.0]})
    import copy
    cfg = copy.deepcopy(CFG)
    for b in cfg["breaks"]:
        if b.id == "malibu":
            b.extra["size_measure"] = "point"
    o = apply_size_measure(obs, cfg)
    assert list(o["mean_width_m"]) == [60.0, 0.0, 40.0]       # point breaks switch, beach breaks don't
    assert list(o["foam_width_m"]) == [4.0, 3.0, 40.0]
    assert apply_size_measure(obs.drop(columns="point_zone_m"), cfg)["mean_width_m"].tolist() == [4.0, 3.0, 40.0]


def _fake_scan(n=60, seed=1):
    import pandas as pd
    rng = np.random.default_rng(seed)
    lat = np.linspace(32.6, 34.4, n); lon = -117.2 - (lat - 32.6) * 1.2
    f = rng.uniform(0, 0.5, n)
    # plant a strong spot right at Black's Beach
    blk = [b for b in CFG["breaks"] if b.id == "blacks"][0]
    lat[5], lon[5], f[5] = blk.lat, blk.lon - 0.003, 0.6
    fsum = f * 200
    return pd.DataFrame({"cell": range(n), "lon": lon, "lat": lat, "f_p95": f, "fw_p95": f * 1.2, "fs_p95": f * 0.6,
                         "f_sum": fsum, "f_count": 800, "fd_sum": fsum * 150, "fx_sum": fsum * lon,
                         "fy_sum": fsum * lat, "zone_sum": f * 300, "n_p95": 120})


def test_coastscan_scoring_and_map(tmp_path):
    from surfbreak import coastscan
    d = coastscan.dedupe(coastscan.score(_fake_scan()))
    assert d["break_freq"].is_monotonic_decreasing
    assert abs(d["offshore_m"].iloc[0] - 150) < 1e-6
    known = coastscan.check_known(d, CFG)
    blk = known[known["break"] == "Black's Beach"].iloc[0]
    assert blk["found"] and blk["rank"] == 1
    out = tmp_path / "c.html"
    coastscan.build_map(d, known, CFG, CFG["coastscan"], out)
    assert "Where the waves break" in out.read_text()


def test_coastscan_dedupe_keeps_stronger():
    import pandas as pd
    from surfbreak import coastscan
    d = pd.DataFrame({"spot_lat": [33.0, 33.001, 33.1], "spot_lon": [-117.3, -117.3, -117.3], "break_freq": [0.2, 0.4, 0.3]})
    out = coastscan.dedupe(d)
    assert len(out) == 2 and out["break_freq"].max() == 0.4


def _js_ok(html: str, tmp_path) -> bool:
    """Syntax-check the page's inline script with node, when node is installed."""
    import re
    import shutil
    import subprocess
    if not shutil.which("node"):
        return True
    js = "\n".join(re.findall(r"<script>(.*?)</script>", html, flags=re.S))
    f = tmp_path / "page.js"
    f.write_text(js)
    return subprocess.run(["node", "--check", str(f)], capture_output=True).returncode == 0


def test_map_scripts_parse(tmp_path):
    import pandas as pd
    from surfbreak import coastscan, forecast
    ids = [b.id for b in CFG["breaks"]]
    t0 = pd.Timestamp.now(tz="UTC").normalize() + pd.Timedelta(hours=19)
    d = pd.DataFrame([dict(time=t0 + pd.Timedelta(days=k), break_id=b, size="small", width_m=20.0,
                           rank_vs_history=.6, swell_hs_m=1.1, swell_tm_s=12, swell_dir_deg=265,
                           tide_m=.9, wind="glassy", wind_ms=1.2, best_hour=9)
                      for k in range(2) for b in ids])
    forecast.build_map(forecast.match_analogs(d, None), CFG, None, tmp_path / "f.html")
    assert _js_ok((tmp_path / "f.html").read_text(), tmp_path)
    s = coastscan.dedupe(coastscan.score(_fake_scan()))
    coastscan.build_map(s, coastscan.check_known(s, CFG), CFG, CFG["coastscan"], tmp_path / "c.html")
    assert _js_ok((tmp_path / "c.html").read_text(), tmp_path)
