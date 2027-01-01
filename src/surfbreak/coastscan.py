"""Coast scan: find surfable stretches of coast from Sentinel-2 alone, no forecast, no buoys.

Idea: waves break in the same places again and again, because the seafloor (reef, point,
sandbar) decides where they break. So for every pixel just offshore, count how often it shows
breaking-wave foam across years of clear satellite passes. Places that break often, and break
out past the shorebreak, are surf spots.

Steps
  1. Coastal cells   - the coast is found from a Sentinel-2 water mask and cut into ~500 m cells.
  2. Breaking map    - per 10 m pixel: share of clear passes with foam (same detector as the
                       five breaks), only 30-700 m offshore (no swash, no open-ocean whitecaps),
                       minus fixed bright objects (piers, rocks: foam on >= 80% of passes).
  3. Cell scores     - how often the busiest spot in the cell breaks (the surf score), winter vs
                       summer, how far out it breaks, how big the regularly-breaking area is, and
                       whether it breaks in one concentrated spot (reef/point-like) or spread along
                       a beach, plus where the breaking is centred (the dot on the map).
  4. Check           - do the known breaks in config/breaks.yaml rank near the top?

Earth Engine work is done in chunks of cells, each cached in data/coastscan/, so an interrupted
run picks up where it stopped.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

S2 = "COPERNICUS/S2_SR_HARMONIZED"
CSPLUS = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
WINTER, SUMMER = [11, 12, 1, 2, 3], [5, 6, 7, 8, 9]


# ------------------------------------------------------------------------------ Earth Engine
def _ee():
    import ee
    return ee


def _collection(region, start, end):
    ee = _ee()
    return (ee.ImageCollection(S2).filterBounds(region).filterDate(start, end)
            .linkCollection(ee.ImageCollection(CSPLUS), ["cs_cdf"]))


def _water(region, sc: dict, ww: dict):
    """Permanent water from the median MNDWI of one year of clear pixels."""
    ee = _ee()

    def clean(img):
        img = img.select(["B3", "B11", "cs_cdf"])
        return img.updateMask(img.select("cs_cdf").gte(ww["clear_cs_cdf"]))

    med = _collection(region, sc["water_ref_start"], sc["water_ref_end"]).map(clean).median()
    return med.normalizedDifference(["B3", "B11"]).gt(ww["water_mndwi_min"]).unmask(0).rename("water")


def coastal_points(sc: dict, ww: dict, tile_deg: float = 0.5) -> pd.DataFrame:
    """Centres of ~cell_m cells on the open-ocean coast inside the scan box."""
    ee = _ee()
    lon0, lat0, lon1, lat1 = sc["bbox"]
    proj = ee.Projection(sc["crs"]).atScale(sc["cell_m"])
    rows = []
    for x in np.arange(lon0, lon1, tile_deg):
        for y in np.arange(lat0, lat1, tile_deg):
            tile = ee.Geometry.Rectangle([float(x), float(y), float(min(x + tile_deg, lon1)), float(min(y + tile_deg, lat1))])
            water = _water(tile.buffer(6000), sc, ww).reproject(proj)
            edge = water.focalMax(1).neq(water.focalMin(1)).And(water)   # water side of the shoreline
            # open coast only: plenty of water within ~5 km (drops lakes, reservoirs, small lagoons)
            ocean = water.focalMean(10).gt(sc.get("min_ocean_share", 0.25))
            pts = edge.And(ocean).selfMask().rename("c").sample(
                region=tile, projection=proj, geometries=True, dropNulls=True)
            for f in pts.getInfo()["features"]:
                lon, lat = f["geometry"]["coordinates"]
                rows.append({"lon": lon, "lat": lat})
            print(f"  coast in tile {x:.1f},{y:.1f}: {len(rows)} cells so far", flush=True)
    pts = pd.DataFrame(rows).drop_duplicates().reset_index(drop=True)
    for x0, y0, x1, y1 in sc.get("skip_boxes", []):    # e.g. offshore islands
        pts = pts[~(pts["lon"].between(x0, x1) & pts["lat"].between(y0, y1))]
    return pts.reset_index(drop=True)


def _chunk_image(region, sc: dict, ww: dict):
    """Per-pixel breaking frequency and helper bands for one chunk of cells."""
    ee = _ee()
    water = _water(region, sc, ww)
    # distance offshore from the median waterline, in metres
    land = water.Not()
    dist = land.fastDistanceTransform(90).sqrt().multiply(ee.Image.pixelArea().sqrt()).rename("d")
    band = water.And(dist.gte(sc["min_offshore_m"])).And(dist.lte(sc["max_offshore_m"]))

    def foam_of(img):
        refl = img.select(["B2", "B8", "B11"]).divide(10_000)
        clear = img.select("cs_cdf").gte(ww["clear_cs_cdf"])
        f = (refl.select("B8").gt(ww["nir_min"])
             .And(refl.select("B11").divide(refl.select("B8")).lt(ww["swir_nir_ratio_max"]))
             .And(refl.select("B2").gt(ww["blue_min"])))
        return f.updateMask(clear).rename("f").set("month", img.date().get("month"))

    col = _collection(region, sc["start"], sc["end"]).map(foam_of)
    freq_all = col.mean()
    static = freq_all.gt(ww.get("static_freq_min", 0.8)).unmask(0).focalMax(1)
    keep = band.And(static.Not())
    f = freq_all.updateMask(keep).rename("f")
    fw = col.filter(ee.Filter.inList("month", WINTER)).mean().updateMask(keep).rename("fw")
    fs = col.filter(ee.Filter.inList("month", SUMMER)).mean().updateMask(keep).rename("fs")
    n = col.count().updateMask(keep).rename("n")
    ll = ee.Image.pixelLonLat()
    return ee.Image.cat([
        f, fw, fs, n,
        f.multiply(dist).rename("fd"),
        f.multiply(ll.select("longitude")).rename("fx"),
        f.multiply(ll.select("latitude")).rename("fy"),
        f.gte(sc["surf_freq_pixel"]).rename("zone"),
    ])


def scan_chunk(cells: pd.DataFrame, sc: dict, ww: dict) -> list[dict]:
    ee = _ee()
    half = sc["cell_m"] / 2 + sc.get("cell_overlap_m", 100)
    feats = [ee.Feature(ee.Geometry.Point([r.lon, r.lat]).buffer(half).bounds(1), {"cell": int(r.cell)})
             for r in cells.itertuples()]
    fc = ee.FeatureCollection(feats)
    img = _chunk_image(fc.geometry().bounds().buffer(1500), sc, ww)
    red = (ee.Reducer.sum().combine(ee.Reducer.percentile([95]), sharedInputs=True)
           .combine(ee.Reducer.count(), sharedInputs=True))
    out = img.reduceRegions(collection=fc, reducer=red, scale=10, crs=sc["crs"], tileScale=4)
    return [f["properties"] for f in out.getInfo()["features"]]


def run_scan(sc: dict, ww: dict, cache: Path, project: str | None = None) -> pd.DataFrame:
    from .whitewater_gee import init
    init(project)
    cache.mkdir(parents=True, exist_ok=True)
    pts_f = cache / "cells.csv"
    if pts_f.exists():
        cells = pd.read_csv(pts_f)
    else:
        print("finding the coastline ...")
        cells = coastal_points(sc, ww)
        cells = cells.sort_values(["lat", "lon"], ascending=[False, True]).reset_index(drop=True)
        cells["cell"] = np.arange(len(cells))
        cells.to_csv(pts_f, index=False)
    size = sc.get("chunk_cells", 25)
    chunks = [cells.iloc[i:i + size] for i in range(0, len(cells), size)]
    print(f"{len(cells)} coastal cells in {len(chunks)} chunks")
    rows = []
    for k, ch in enumerate(chunks):
        f = cache / f"chunk_{k:04d}.json"
        if not f.exists():
            for attempt in range(3):
                try:
                    f.write_text(json.dumps(scan_chunk(ch, sc, ww)))
                    break
                except Exception as ex:   # EE time-outs happen; retry, then halve the chunk
                    print(f"  chunk {k}: {ex}", flush=True)
                    if attempt == 2:
                        half = [ch.iloc[: len(ch) // 2], ch.iloc[len(ch) // 2:]]
                        f.write_text(json.dumps(sum((scan_chunk(h, sc, ww) for h in half if len(h)), [])))
        rows += json.loads(f.read_text())
        print(f"  chunk {k + 1}/{len(chunks)} done", flush=True)
    return cells.merge(pd.DataFrame(rows), on="cell", how="left")


# ------------------------------------------------------------------------------ scoring
def score(raw: pd.DataFrame, min_passes: int = 30) -> pd.DataFrame:
    """Turn reducer output into readable columns, one row per cell."""
    g = lambda c: pd.to_numeric(raw.get(c), errors="coerce") if c in raw else pd.Series(np.nan, index=raw.index)
    d = pd.DataFrame({"cell": raw["cell"], "lon": raw["lon"], "lat": raw["lat"]})
    fsum = g("f_sum")
    d["break_freq"] = g("f_p95")                       # how often the busiest spot breaks
    d["break_freq_winter"] = g("fw_p95")
    d["break_freq_summer"] = g("fs_p95")
    d["mean_freq"] = fsum / g("f_count")
    d["concentration"] = d["break_freq"] / d["mean_freq"]
    d["offshore_m"] = g("fd_sum") / fsum
    d["zone_area_m2"] = g("zone_sum").fillna(0) * 100
    d["clear_passes"] = g("n_p95")
    ok = fsum > 0
    d["spot_lon"] = np.where(ok, g("fx_sum") / fsum, d["lon"])
    d["spot_lat"] = np.where(ok, g("fy_sum") / fsum, d["lat"])
    d = d[d["clear_passes"].fillna(0) >= min_passes].copy()
    d["pattern"] = np.where(d["concentration"] >= 2.0, "concentrated", "spread")
    return d.sort_values("break_freq", ascending=False).reset_index(drop=True)


def _km(lat1, lon1, lat2, lon2):
    return np.hypot((lat2 - lat1) * 110.6, (lon2 - lon1) * 111.3 * np.cos(np.radians((lat1 + lat2) / 2)))


def dedupe(d: pd.DataFrame, within_m: float = 350) -> pd.DataFrame:
    """Overlapping cells can find the same spot twice; keep the stronger one."""
    keep, taken = [], []
    for i, r in d.sort_values("break_freq", ascending=False).iterrows():
        if any(_km(r.spot_lat, r.spot_lon, a, b) * 1000 < within_m for a, b in taken):
            continue
        keep.append(i)
        taken.append((r.spot_lat, r.spot_lon))
    return d.loc[keep].reset_index(drop=True)


def check_known(d: pd.DataFrame, cfg: dict, within_km: float = 1.0) -> pd.DataFrame:
    """Where do the known breaks land in the ranking?"""
    d = d.sort_values("break_freq", ascending=False).reset_index(drop=True)
    d["rank"] = np.arange(1, len(d) + 1)
    rows = []
    for b in cfg["breaks"]:
        dist = _km(b.lat, b.lon, d["spot_lat"].to_numpy(), d["spot_lon"].to_numpy())
        near = d[dist <= within_km]
        if near.empty:
            rows.append({"break": b.name, "found": False})
            continue
        r = near.iloc[0]   # best-ranked spot within 1 km
        rows.append({"break": b.name, "found": True, "rank": int(r["rank"]), "of": len(d),
                     "top_pct": round(100 * r["rank"] / len(d), 1), "break_freq": round(float(r["break_freq"]), 2)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------ map
STEPS = [(0.40, "#0b3d91", "breaks very often (40%+ of clear passes)"),
         (0.25, "#2f6fbf", "breaks often (25-40%)"),
         (0.12, "#7fb3ee", "breaks sometimes (12-25%)"),
         (0.00, "#d6e6f8", "rarely breaks")]


def build_map(d: pd.DataFrame, known: pd.DataFrame, cfg: dict, sc: dict, out_html: Path, top_n: int = 25,
              leaflet_js: str = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.js",
              leaflet_css: str = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"):
    d = d.sort_values("break_freq", ascending=False).reset_index(drop=True)
    kb = [(b.lat, b.lon, b.name) for b in cfg["breaks"]]

    def color(v):
        return next(c for lo, c, _ in STEPS if (v if np.isfinite(v) else 0) >= lo)

    def near_known(lat, lon):
        for a, b, n in kb:
            if _km(lat, lon, a, b) <= 1.0:
                return n
        return None

    spots = []
    for i, r in d.iterrows():
        spots.append({
            "rank": i + 1, "lat": round(float(r.spot_lat), 5), "lon": round(float(r.spot_lon), 5),
            "c": color(r.break_freq), "f": round(float(r.break_freq), 3),
            "fw": None if pd.isna(r.break_freq_winter) else round(float(r.break_freq_winter), 3),
            "fs": None if pd.isna(r.break_freq_summer) else round(float(r.break_freq_summer), 3),
            "off": None if pd.isna(r.offshore_m) else int(r.offshore_m),
            "area": int(r.zone_area_m2), "pat": r.pattern, "n": int(r.clear_passes),
            "known": near_known(r.spot_lat, r.spot_lon)})
    found = known[known["found"]] if "found" in known else known.iloc[0:0]
    check = ("".join(f"<li>{r['break']}: #{int(r['rank'])} of {int(r['of'])} (top {r['top_pct']}%)</li>"
                     for _, r in found.iterrows())
             + ("".join(f"<li>{r['break']}: not found within 1 km</li>" for _, r in known[~known["found"]].iterrows())
                if "found" in known else ""))
    legend = "".join(f'<div class="row"><span class="dot" style="background:{c}"></span>{t}</div>' for _, c, t in STEPS)
    years = f"{sc['start'][:4]}–{int(sc['end'][:4]) - 1}"
    data = json.dumps({"spots": spots, "top": top_n, "kb": [{"lat": a, "lon": b, "name": n} for a, b, n in kb]})
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Where the waves break · Southern California coast scan</title>
<link rel="stylesheet" href="{leaflet_css}"><script src="{leaflet_js}"></script>
<style>
 html,body,#map{{height:100%;margin:0;font-family:system-ui,-apple-system,sans-serif;color:#191919}}
 .panel{{position:absolute;z-index:1000;background:#fff;border-radius:10px;box-shadow:0 2px 10px rgba(0,0,0,.18);padding:12px 14px}}
 #side{{top:14px;right:14px;width:300px;max-height:calc(100% - 60px);overflow:auto;font-size:13px}}
 #side h1{{font-size:17px;margin:0 0 4px}} #side p{{margin:0 0 8px;color:#555}}
 #side ol{{padding-left:22px;margin:4px 0 10px}} #side li{{margin:2px 0}} #side a{{color:#1f5fb0;cursor:pointer;text-decoration:none}}
 #side .known{{color:#666}} #side h2{{font-size:13px;margin:10px 0 2px}}
 #legend{{bottom:22px;left:14px;font-size:13px}} .row{{display:flex;align-items:center;gap:8px;margin:3px 0}}
 .dot{{width:12px;height:12px;border-radius:50%;display:inline-block;border:1px solid #fff;box-shadow:0 0 0 1px #bbb}}
 .ring{{width:12px;height:12px;border-radius:50%;display:inline-block;border:2px solid #191919;background:transparent}}
 .pop h3{{margin:0 0 4px;font-size:15px}} .pop p{{margin:3px 0;font-size:13px}} .pop .m{{color:#666;font-size:12px}}
</style></head><body><div id="map"></div>
<div id="side" class="panel"><h1>Where the waves break</h1>
<p>Every stretch of the Southern California coast, scored by how often the satellite saw waves breaking there
({years}), with no forecast and no local knowledge.</p>
<h2>Check: where the known breaks rank</h2><ul>{check}</ul>
<h2>Top {top_n} spots</h2><ol id="top"></ol>
<p class="m" style="font-size:11.5px;color:#777">Breaking often doesn't guarantee good surf: rocks, harbour mouths and
closeouts break too. Treat new spots as leads to check, and respect local spots.</p></div>
<div id="legend" class="panel"><b>How often waves break</b>{legend}
<div class="row"><span class="ring"></span>known break (for comparison)</div></div>
<script>
const D = {data};
const map = L.map('map').setView([33.75,-118.9], 8);
L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}',
  {{attribution:'Imagery © Esri', maxZoom:18}}).addTo(map);
const pct = v => v==null ? '–' : Math.round(v*100)+'%';
const marks = [];
D.spots.slice().reverse().forEach(s => {{
  const pop = `<div class="pop"><h3>#${{s.rank}}${{s.known ? ' · near '+s.known : ''}}</h3>
    <p>Waves break here on <b>${{pct(s.f)}}</b> of clear satellite passes (winter ${{pct(s.fw)}}, summer ${{pct(s.fs)}}).</p>
    <p>Breaking about ${{s.off==null?'?':s.off}} m offshore, over about ${{(s.area/10000).toFixed(1)}} ha that breaks regularly.</p>
    <p>${{s.pat==='concentrated' ? 'Breaks in one concentrated spot, like a reef, point or fixed sandbar.'
                                 : 'Breaks spread along the shore, like an open beach.'}}</p>
    <p class="m">Based on ${{s.n}} clear passes. ${{s.lat.toFixed(4)}}, ${{s.lon.toFixed(4)}}</p></div>`;
  const m = L.circleMarker([s.lat,s.lon], {{radius: s.rank<=D.top?7:5, color:'#fff', weight:1, fillColor:s.c, fillOpacity:.95}})
    .bindPopup(pop, {{maxWidth:300}}).addTo(map);
  marks[s.rank] = m;
}});
D.kb.forEach(k => L.circleMarker([k.lat,k.lon], {{radius:11, color:'#191919', weight:2, fill:false}})
  .bindTooltip(k.name, {{permanent:true, direction:'left', offset:[-12,0]}}).addTo(map));
const ol = document.getElementById('top');
D.spots.slice(0, D.top).forEach(s => {{
  const li = document.createElement('li');
  li.innerHTML = `<a>${{pct(s.f)}} of passes</a> <span class="known">${{s.known ? '· '+s.known : '· '+s.lat.toFixed(3)+', '+s.lon.toFixed(3)}}</span>`;
  li.querySelector('a').onclick = () => {{ map.setView([s.lat,s.lon], 15); marks[s.rank].openPopup(); }};
  ol.appendChild(li);
}});
</script></body></html>"""
    out_html.write_text(html, encoding="utf-8")
