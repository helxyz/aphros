#!/usr/bin/env python3
"""Surfbreak map pipeline.

  python run.py demo                      # synthetic end-to-end run, no accounts needed
  python run.py whitewater --project P    # 1. Sentinel-2 foam metrics via Earth Engine
  python run.py era5                      # 2. ERA5 waves + wind (Copernicus CDS)
  python run.py insitu                    # 3. CDIP buoys + NOAA tides
  python run.py analyze                   # 4. join, score, figures, map
  python run.py train                     # 5. learned model, shelter map, reconstructed record
  python run.py label --project P         # hand-labelling page for calibration + quality
  python run.py calibrate                 # per-break cutoffs (+ haze check) from hand labels
  python run.py quality                   # automatic quality labels: airport wind + buoy spectra
  python run.py forecast [--days 7]       # live: next week's surf at each break from the trained model
  python run.py analogs --project P       # once: past satellite photos for the forecast map
  python run.py coastscan --project P     # find surf along the whole SoCal coast from Sentinel-2 alone
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import pandas as pd

from surfbreak import analysis, webmap
from surfbreak.config import load_config
from surfbreak.join import build_overpass_table

DATA = Path("data")
OUT = Path("outputs")


def cmd_whitewater(cfg, a):
    from surfbreak import whitewater_gee
    out = DATA / "observed_whitewater.csv"
    if a.breaks:  # redo only some breaks, keep everyone else's rows
        keep = set(a.breaks.split(","))
        cfg = {**cfg, "breaks": [b for b in cfg["breaks"] if b.id in keep]}
    df = whitewater_gee.extract_all(cfg, project=a.project)
    DATA.mkdir(exist_ok=True)
    if a.breaks and out.exists():
        old = pd.read_csv(out)
        df = pd.concat([old[~old["break_id"].isin(keep)], df], ignore_index=True)
    df.to_csv(out, index=False)
    print(f"saved {len(df)} clear overpasses")


def cmd_era5(cfg, a):
    from surfbreak import era5
    raw = DATA / "era5_raw"
    s, e = pd.Timestamp(cfg["study_period"]["start"]), pd.Timestamp(cfg["study_period"]["end"])
    months = pd.period_range(s, e, freq="M")
    for i, p in enumerate(months, 1):
        print(f"  ERA5 {p} ({i}/{len(months)}) ...", flush=True)
        era5.download_month(p.year, p.month, raw)
    waves, wind = sorted(raw.glob("era5_waves_*.nc")), sorted(raw.glob("era5_wind_*.nc"))
    df = pd.concat([era5.extract_break(waves, wind, b) for b in cfg["breaks"]], ignore_index=True)
    df.to_csv(DATA / "model_era5.csv", index=False)
    print(df.groupby("break_id")["node_dist_km"].first().rename("ERA5 node distance (km)"))


def cmd_insitu(cfg, a):
    """Buoys + tides. A break's cdip_buoy can list candidates ("130,107,111"):
    each is tried and the one with the most data in the study period is used."""
    from surfbreak import insitu
    s, e = cfg["study_period"]["start"], cfg["study_period"]["end"]
    cache, buoys = {}, []

    def fetch(st):
        if st not in cache:
            try:
                b = insitu.cdip_buoy(st, s, e)
            except Exception as ex:
                b, why = None, str(ex)
            if b is None or b.empty:
                print(f"  buoy {st}: no data in {s[:4]}-{e[:4]}" + ("" if b is not None else f" ({why})"))
                cache[st] = None
            else:
                yrs = ", ".join(str(y) for y in sorted(b["time"].dt.year.unique()))
                print(f"  buoy {st}: {len(b):,} records, {b['time'].min():%Y-%m-%d} to {b['time'].max():%Y-%m-%d}  (years: {yrs})")
                cache[st] = b
        return cache[st]

    for key in sorted({b.cdip_buoy for b in cfg["breaks"]}):
        cands = [c.strip().zfill(3) for c in key.split(",")]
        got = [(fetch(c), c) for c in cands]
        got = [(b, c) for b, c in got if b is not None]
        if not got:
            print(f"  -> {key}: no usable buoy")
            continue
        # Candidates are listed nearest-first: take the first with >= 80% of the best coverage.
        most = max(len(b) for b, _ in got)
        best, st = next((b, c) for b, c in got if len(b) >= 0.8 * most)
        if len(cands) > 1:
            print(f"  -> using buoy {st} for {key}")
        buoys.append(best.assign(buoy_station=key))
    if buoys:
        pd.concat(buoys).to_csv(DATA / "buoys_cdip.csv", index=False)
    tides = [insitu.tide_predictions(st, s, e) for st in sorted({b.tide_station for b in cfg["breaks"]})]
    pd.concat(tides).to_csv(DATA / "tides_noaa.csv", index=False)


def _read(name):
    p = DATA / name
    if not p.exists():
        return None
    df = pd.read_csv(p, dtype={"buoy_station": str, "tide_station": str, "image_id": str})
    df["time"] = pd.to_datetime(df["time"], utc=True, format="ISO8601")
    for c in ("cdip_buoy", "buoy_station", "tide_station"):
        if c in df:
            df[c] = df[c].astype(str).map(lambda v: v if "," in v else v.zfill(3 if "buoy" in c else 7))
    return df


def _obs(cfg):
    """Satellite observations with each break's size measure applied (see calibrate.apply_size_measure)."""
    from surfbreak.calibrate import apply_size_measure
    return apply_size_measure(_read("observed_whitewater.csv"), cfg)


def analyze(cfg, obs, model, buoys, tides, out):
    t = build_overpass_table(obs, model, buoys, tides, cfg)
    s = analysis.run_all(t, out)
    sc = out / "train" / "scores.csv"
    webmap.build(cfg, s, t, out / "surfbreak_map.html", pd.read_csv(sc) if sc.exists() else None)
    print(s.to_string(index=False))
    print(f"\nfigures, tables and map -> {out}/")


def cmd_analyze(cfg, a):
    analyze(cfg, _obs(cfg), _read("model_era5.csv"),
            _read("buoys_cdip.csv"), _read("tides_noaa.csv"), OUT)


def train_and_reconstruct(cfg, obs, model, buoys, tides, out):
    from surfbreak import learn
    t = build_overpass_table(obs, model, buoys, tides, cfg)
    res = learn.train(t, cfg, out)
    print(res["scores"].to_string(index=False))
    learn.reconstruct(res, model, tides, cfg, obs, out)
    summ = out.parent / "summary.csv"
    if summ.exists():   # redraw the map coloured by the learned model's gain
        webmap.build(cfg, pd.read_csv(summ), t, out.parent / "surfbreak_map.html", res["scores"])
        print(f"map -> {out.parent / 'surfbreak_map.html'}")
    print(f"\nscores, held-out predictions, shelter map, reconstructed record, model -> {out}/")


def cmd_train(cfg, a):
    train_and_reconstruct(cfg, _obs(cfg), _read("model_era5.csv"),
                          _read("buoys_cdip.csv"), _read("tides_noaa.csv"), OUT / "train")


def cmd_label(cfg, a):
    from surfbreak import labeling, whitewater_gee
    from surfbreak.join import qc_filter
    out = DATA / "labels"
    out.mkdir(parents=True, exist_ok=True)
    obs = qc_filter(_obs(cfg), cfg)
    scenes = labeling.sample_scenes(obs, per_break=a.per_break)
    print(f"fetching images for {len(scenes)} scenes (about 2 per second)...")
    whitewater_gee.init(a.project)
    scenes = labeling.fetch_images(scenes, cfg, out)
    page = labeling.write_page(scenes, cfg, out)
    print(f"\nlabelling page -> {page}\nopen it with:  open {page}")


def cmd_calibrate(cfg, a):
    """Per-break size cutoffs + haze check from hand labels."""
    from surfbreak import calibrate, labeling
    labels = labeling.load_labels(DATA / "labels")
    if labels.empty:
        sys.exit("no labels found: put labels_<name>.csv files in data/labels/")
    obs = _obs(cfg)
    cutoffs, table = calibrate.fit_cutoffs(labels, obs, cfg)
    calibrate.save(cutoffs, DATA / "labels" / "cutoffs.json")
    print("Per-break cutoffs from hand labels (surf-zone width, m):")
    print(table.to_string(index=False))
    hz = calibrate.haze_report(labels, obs, cfg)
    if hz is None:
        print("\nHaze check: rerun the whitewater step to get land texture (land_std), then calibrate again.")
    else:
        print("\nLand sharpness (1.0 = this break's usual; haze lowers it):")
        print(hz.to_string())
        print(f"Current haze cutoff: {cfg['whitewater'].get('haze_sharpness_min', 0.6)} "
              "(edit haze_sharpness_min in config/breaks.yaml)")
    print(f"\nsaved -> {DATA / 'labels' / 'cutoffs.json'}  (analyze and train now use these)")


def cmd_quality(cfg, a):
    """Automatic clean/ok/messy labels from airport wind + buoy spectra, checked against hand labels."""
    from surfbreak import labeling, quality
    from surfbreak.join import qc_filter
    obs = qc_filter(_obs(cfg), cfg)
    auto = quality.build(obs, cfg, DATA / "quality_raw")
    auto.to_csv(DATA / "quality_auto.csv", index=False)
    print("\nAutomatic quality labels by break (% of clear passes):")
    print((pd.crosstab(auto["break_id"], auto["auto_quality"], normalize="index") * 100).round(0).to_string())
    labels = labeling.load_labels(DATA / "labels")
    if not labels.empty:
        tab, stats = quality.compare(auto, labels)
        print(f"\nYour labels (rows) vs automatic (columns), n={stats['n']}, "
              f"agreement {stats['agreement']}, kappa {stats['kappa']}:")
        print(tab.to_string())
        print(f"Baseline: predicting each label from the other labels at the same break "
              f"(no weather) agrees {stats['break_only']}.")
    print(f"\nsaved -> {DATA / 'quality_auto.csv'}")


def cmd_forecast(cfg, a):
    from surfbreak import forecast
    mp = OUT / "train" / "model_ridge.pkl"
    if not mp.exists():
        sys.exit("No trained model yet: run `python run.py train` first.")
    trained = forecast.load_model(mp)
    hist_p = OUT / "train" / "reconstructed_daily.csv"
    history = pd.read_csv(hist_p) if hist_p.exists() else None
    obs = _obs(cfg)
    pts = forecast.forecast_points(cfg, _read("model_era5.csv"))
    print(f"fetching {a.days}-day wave, wind and tide forecasts for {len(pts)} breaks ...")
    inp = forecast.inputs(cfg, pts, a.days)
    d = forecast.predict(inp, trained, cfg, history, obs)
    lib_p = OUT / "analogs" / "analogs.csv"
    d = forecast.match_analogs(d, pd.read_csv(lib_p) if lib_p.exists() else None)
    if not lib_p.exists():
        print("no analog photos yet: `python run.py analogs --project P` adds them to the map")
    print(forecast.report(d, cfg))
    keep = ["time", "local_date", "local_hour", "checked", "best_hour", "break_id", "size", "surfable", "width_m", "rank_vs_history", "pred_pct",
            "swell_hs_m", "swell_tm_s", "swell_dir_deg", "tide_m", "wind", "wind_ms", "wave_model"]
    arch = DATA / "forecasts"
    arch.mkdir(parents=True, exist_ok=True)
    f = arch / f"forecast_{pd.Timestamp.now(tz='UTC'):%Y%m%d}.csv"
    d[keep].to_csv(f, index=False)
    d[keep].to_csv(OUT / "forecast.csv", index=False)
    sc = OUT / "train" / "scores.csv"
    forecast.build_map(d, cfg, pd.read_csv(sc) if sc.exists() else None, OUT / "forecast_map.html",
                       tides=inp.attrs.get("tides"))
    print(f"map -> {OUT / 'forecast_map.html'}")
    print(f"\nsaved -> {OUT / 'forecast.csv'} (and {f}, to check against later satellite passes)")


def cmd_analogs(cfg, a):
    """Download a small library of past satellite photos per break for the forecast map."""
    from surfbreak import forecast, labeling, whitewater_gee
    from surfbreak.join import qc_filter
    out = OUT / "analogs"
    obs = qc_filter(_obs(cfg), cfg)
    labels = labeling.load_labels(DATA / "labels")
    lib = forecast.pick_analog_scenes(obs, per_break=12, labels=labels if not labels.empty else None)
    print(f"fetching {len(lib)} past satellite photos (about a minute)...")
    whitewater_gee.init(a.project)
    lib = labeling.fetch_images(lib, cfg, out, dim=640, buffer_m=700)   # wider view: shore + lineup
    lib["rgb"] = "analogs/" + lib["rgb"]
    lib["foam"] = "analogs/" + lib["foam"]
    lib[["break_id", "image_id", "time", "mean_width_m", "rgb", "foam"]].to_csv(out / "analogs.csv", index=False)
    print(f"saved -> {out / 'analogs.csv'}; now rerun `python run.py forecast`")


def cmd_coastscan(cfg, a):
    """Find surfable coast from Sentinel-2 alone and map it."""
    from surfbreak import coastscan
    sc, ww = cfg["coastscan"], cfg["whitewater"]
    raw = coastscan.run_scan(sc, ww, DATA / "coastscan", project=a.project)
    d = coastscan.dedupe(coastscan.score(raw))
    known = coastscan.check_known(d, cfg)
    d.to_csv(DATA / "coastscan.csv", index=False)
    OUT.mkdir(exist_ok=True)
    coastscan.build_map(d, known, cfg, sc, OUT / "coastscan_map.html")
    print("\nWhere the known breaks rank (1 = breaks most often):")
    print(known.to_string(index=False))
    print("\nTop 15 spots:")
    print(d.head(15)[["spot_lat", "spot_lon", "break_freq", "break_freq_winter", "break_freq_summer",
                      "offshore_m", "pattern"]].round(3).to_string())
    print(f"\nsaved -> {DATA / 'coastscan.csv'}, map -> {OUT / 'coastscan_map.html'}")


def cmd_demo(cfg, a):
    from surfbreak import synthetic
    print("SYNTHETIC DATA - checks the pipeline, says nothing about real breaks")
    data = synthetic.make(cfg)
    analyze(cfg, *data, OUT / "demo_synthetic")
    train_and_reconstruct(cfg, *data, OUT / "demo_synthetic" / "train")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["demo", "whitewater", "era5", "insitu", "analyze", "train", "label", "calibrate", "quality", "forecast", "analogs", "coastscan"])
    p.add_argument("--config", default=None)
    p.add_argument("--project", default=None, help="Google Cloud project registered for Earth Engine")
    p.add_argument("--per-break", type=int, default=40, help="scenes to label per break (label step)")
    p.add_argument("--days", type=int, default=7, help="days ahead (forecast step)")
    p.add_argument("--breaks", default=None, help="comma-separated break ids to (re)run, e.g. malibu")
    a = p.parse_args()
    cfg = load_config(a.config)
    from surfbreak import calibrate as _cal
    cfg["cutoffs"] = _cal.load(DATA / "labels" / "cutoffs.json")  # per-break cutoffs, if calibrated
    globals()[f"cmd_{a.step}"](cfg, a)
