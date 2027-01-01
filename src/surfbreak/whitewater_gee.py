"""Extract observed surf (whitewater) metrics from Sentinel-2 with Google Earth Engine.

For every clear Sentinel-2 overpass of each break this returns:
  foam_area_m2     area of breaking-wave foam inside the break's box
  mean_width_m     foam area / alongshore length  (average surf-zone width)
  outer_break_m    95th-percentile seaward distance of foam pixels (where waves start breaking)
  clear_fraction   share of the box that Cloud Score+ rates clear

Requires: `pip install earthengine-api` and `earthengine authenticate` (free for academic use),
plus a Google Cloud project registered for Earth Engine.
"""
from __future__ import annotations

import math

import ee
import pandas as pd

from .config import Break, aoi_for

S2 = "COPERNICUS/S2_SR_HARMONIZED"
CSPLUS = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"


def init(project: str | None = None) -> None:
    ee.Initialize(project=project)


def _aoi(brk: Break, aoi_cfg: dict) -> ee.Geometry:
    return ee.Geometry.Polygon([brk.aoi_polygon(aoi_cfg["alongshore_m"], aoi_cfg["landward_m"], aoi_cfg["seaward_m"])])


def _cross_shore_image(brk: Break) -> ee.Image:
    """Image whose pixel value is seaward distance (m) from the break's reference point."""
    th = math.radians(brk.shore_normal_deg)
    ll = ee.Image.pixelLonLat()
    m_per_deg_lat = 110_540.0
    m_per_deg_lon = 111_320.0 * math.cos(math.radians(brk.lat))
    dx = ll.select("longitude").subtract(brk.lon).multiply(m_per_deg_lon)
    dy = ll.select("latitude").subtract(brk.lat).multiply(m_per_deg_lat)
    return dx.multiply(math.sin(th)).add(dy.multiply(math.cos(th))).rename("cross")


def _along_shore_image(brk: Break) -> ee.Image:
    """Image whose pixel value is alongshore distance (m) from the break's reference point."""
    th = math.radians(brk.shore_normal_deg)
    ll = ee.Image.pixelLonLat()
    dx = ll.select("longitude").subtract(brk.lon).multiply(111_320.0 * math.cos(math.radians(brk.lat)))
    dy = ll.select("latitude").subtract(brk.lat).multiply(110_540.0)
    return dx.multiply(math.cos(th)).subtract(dy.multiply(math.sin(th))).rename("along")


def _first(d):
    """Value of a one-key reducer dictionary (EE names the key differently across versions)."""
    d = ee.Dictionary(d)
    return ee.Algorithms.If(d.size().gt(0), d.values().get(0), None)


def _collection(aoi: ee.Geometry, start: str, end: str) -> ee.ImageCollection:
    return (
        ee.ImageCollection(S2)
        .filterBounds(aoi)
        .filterDate(start, end)
        .linkCollection(ee.ImageCollection(CSPLUS), ["cs_cdf"])
    )


def water_mask(brk: Break, cfg: dict) -> ee.Image:
    """Permanent-water mask from the median MNDWI of clear pixels over one reference year.

    One year of ~5-day passes covers the full tide range, and is ~9x lighter than the
    whole study period (the full-period median exceeded Earth Engine's interactive
    memory limit when drawing thumbnails).
    """
    aoi = _aoi(brk, aoi_for(brk, cfg))
    ww = cfg["whitewater"]
    start = ww.get("water_ref_start", "2023-01-01")
    end = ww.get("water_ref_end", "2024-01-01")
    region = aoi.buffer(300)

    def clean(img):
        img = img.select(["B3", "B11", "cs_cdf"]).clip(region)
        return img.updateMask(img.select("cs_cdf").gte(ww["clear_cs_cdf"]))

    med = _collection(aoi, start, end).map(clean).median()
    mndwi = med.normalizedDifference(["B3", "B11"])
    return mndwi.gt(ww["water_mndwi_min"]).rename("water")


_REPORTED: set[str] = set()


def static_mask(brk: Break, cfg: dict, water: ee.Image) -> ee.Image:
    """1 on pixels that look like foam on most clear passes of the reference year: piers, boats on
    moorings, rocks, breakwaters. Waves move with swell and tide; these don't, so they're removed
    from every scene before measuring. Off with `static_mask: false` on a break."""
    ww = cfg["whitewater"]
    aoi = _aoi(brk, aoi_for(brk, cfg))
    region = aoi.buffer(800)
    if brk.extra.get("static_mask") is False:
        return ee.Image(0).rename("static")
    start = ww.get("water_ref_start", "2023-01-01")
    end = ww.get("water_ref_end", "2024-01-01")

    def one(img):
        img = img.clip(region)
        clear = img.select("cs_cdf").gte(ww["clear_cs_cdf"])
        return _raw_foam(img, water, ww).updateMask(clear)

    freq = _collection(aoi, start, end).map(one).mean()
    # grow by one pixel: mixed pixels along a pier's edges flicker in and out
    return freq.gt(ww.get("static_freq_min", 0.8)).unmask(0).focalMax(1).rename("static")


def _foam(img: ee.Image, water: ee.Image, ww: dict, static: ee.Image | None = None) -> ee.Image:
    """1 where a pixel looks like breaking-wave foam (needs B2, B8, B11 and cs_cdf bands),
    minus fixed bright objects if a static mask is given."""
    f = _raw_foam(img, water, ww)
    return f.And(static.Not()).rename("foam") if static is not None else f


def _raw_foam(img: ee.Image, water: ee.Image, ww: dict) -> ee.Image:
    refl = img.select(["B2", "B8", "B11"]).divide(10_000)
    return (
        refl.select("B8").gt(ww["nir_min"])
        .And(refl.select("B11").divide(refl.select("B8")).lt(ww["swir_nir_ratio_max"]))
        .And(refl.select("B2").gt(ww["blue_min"]))
        .And(water)
        .And(img.select("cs_cdf").gte(ww["clear_cs_cdf"]))
    ).rename("foam")


def scene_metrics(brk: Break, cfg: dict, start: str, end: str) -> pd.DataFrame:
    aoi = _aoi(brk, aoi_for(brk, cfg))
    ww = cfg["whitewater"]
    water = water_mask(brk, cfg)
    static = static_mask(brk, cfg, water)
    if brk.id not in _REPORTED:   # once per break, not once per year
        _REPORTED.add(brk.id)
        masked_m2 = ee.Number(ee.Image.pixelArea().updateMask(static).reduceRegion(
            ee.Reducer.sum(), aoi, 10, maxPixels=1e8).values().get(0)).getInfo() or 0
        print(f"    {brk.id}: masking {masked_m2:,.0f} m2 of fixed bright objects (pier, rocks, moorings)", flush=True)
    cross = _cross_shore_image(brk)
    # Where the median waterline sits relative to the break's reference point. The point is
    # often up the beach or on a cliff, so outer-break distances are re-measured from here.
    shore_d = ee.Dictionary(cross.updateMask(water.selfMask()).reduceRegion(
        ee.Reducer.percentile([2]), _aoi(brk, aoi_for(brk, cfg)), 10, maxPixels=1e8))
    shoreline_m = ee.Number(ee.Algorithms.If(shore_d.size().gt(0), shore_d.values().get(0), 0)).getInfo() or 0.0
    alongshore = aoi_for(brk, cfg)["alongshore_m"]
    # Land strip behind the beach (for the haze test): haze washes out land texture.
    land_poly = ee.Geometry.Polygon([brk.aoi_polygon(alongshore, 350, 0)])
    land = water.unmask(1).Not().And(cross.lt(shoreline_m - 40))  # dry land only, not swash
    # Point-break measure: at a point, size shows up as how far out waves start breaking and how
    # much of the point the foam line runs along, not as foam width. Foam within 20 m of the
    # waterline is shorebreak/swash and doesn't count.
    along_bin = _along_shore_image(brk).divide(20).floor().int().rename("bin")
    swash_m = shoreline_m + 20

    def per_image(img):
        clear = img.select("cs_cdf").gte(ww["clear_cs_cdf"])
        foam = _foam(img, water, ww, static)
        stack = (
            ee.Image.pixelArea().updateMask(foam).rename("foam_area")
            .addBands(clear.rename("clear"))
            .addBands(cross.updateMask(foam).rename("foam_cross"))
        )
        area = stack.select("foam_area").reduceRegion(ee.Reducer.sum(), aoi, 10, maxPixels=1e8)
        clear_frac = stack.select("clear").reduceRegion(ee.Reducer.mean(), aoi, 10, maxPixels=1e8)
        # Haze check: blue reflectance of open water well beyond the surf zone. Cloud Score+
        # misses thin marine layer; clear ocean is ~0.02-0.05, haze pushes it up.
        far = water.And(cross.gt(shoreline_m + 400)).And(foam.Not())
        haze = img.select("B2").divide(10_000).updateMask(far).reduceRegion(
            ee.Reducer.median(), aoi, 10, maxPixels=1e8)
        land_tex = img.select("B4").divide(10_000).updateMask(land).reduceRegion(
            ee.Reducer.stdDev(), land_poly, 10, maxPixels=1e8)
        beyond = foam.And(cross.gt(swash_m))
        pt_px = beyond.rename("px").reduceRegion(ee.Reducer.sum(), aoi, 10, maxPixels=1e8)
        pt_outer = cross.updateMask(beyond).reduceRegion(ee.Reducer.percentile([90]), aoi, 10, maxPixels=1e8)
        pt_bins = along_bin.updateMask(beyond).reduceRegion(ee.Reducer.countDistinct(), aoi, 10, maxPixels=1e8)
        outer_d = ee.Dictionary(stack.select("foam_cross").reduceRegion(
            ee.Reducer.percentile([95]), aoi, 10, maxPixels=1e8))
        # EE names this output differently across versions; it's the only key, so take it by position.
        outer_v = ee.Algorithms.If(outer_d.size().gt(0), outer_d.values().get(0), None)
        return ee.Feature(None, {
            "time_ms": img.get("system:time_start"),
            "image_id": img.get("system:index"),
            "foam_area_m2": area.get("foam_area"),
            "clear_fraction": clear_frac.get("clear"),
            "outer_break_m": outer_v,
            "sun_zenith": img.get("MEAN_SOLAR_ZENITH_ANGLE"),
            "offshore_blue": haze.get("B2"),   # mostly sun glint, not haze (see notes)
            "rel_orbit": img.get("SENSING_ORBIT_NUMBER"),
            "land_std": land_tex.get("B4"),     # land texture; low vs. the break's usual = haze
            "pt_foam_px": pt_px.get("px"),
            "pt_outer_raw": _first(pt_outer),
            "pt_bins": _first(pt_bins),
        })

    fc = ee.FeatureCollection(_collection(aoi, start, end).map(per_image))
    rows = [f["properties"] for f in fc.getInfo()["features"]]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["time"] = pd.to_datetime(df.pop("time_ms"), unit="ms", utc=True)
    df["foam_area_m2"] = df["foam_area_m2"].fillna(0.0)
    df["mean_width_m"] = df["foam_area_m2"] / alongshore
    df["shoreline_offset_m"] = round(shoreline_m, 1)
    df["outer_break_m"] = df["outer_break_m"] - shoreline_m   # now measured from the waterline
    # With only a few foam pixels the 95th percentile is set by strays, not a break line.
    df.loc[df["foam_area_m2"] < ww.get("min_foam_area_for_outer_m2", 3000), "outer_break_m"] = float("nan")
    # Point-break size: breaking-zone width = how far out it breaks x share of the point that's lit up.
    px = pd.to_numeric(df.get("pt_foam_px"), errors="coerce").fillna(0)
    outer = (pd.to_numeric(df.get("pt_outer_raw"), errors="coerce") - shoreline_m).clip(lower=0)
    line = (pd.to_numeric(df.get("pt_bins"), errors="coerce").fillna(0) * 20).clip(upper=alongshore)
    df["point_outer_m"] = outer.where(px >= 5)
    df["point_line_m"] = line.where(px >= 5, 0.0)
    df["point_zone_m"] = (outer * line / alongshore).where(px >= 5, 0.0)
    df = df.drop(columns=["pt_foam_px", "pt_outer_raw", "pt_bins"], errors="ignore")
    df["break_id"] = brk.id
    df = df[df["clear_fraction"] >= ww["min_clear_fraction"]]
    # Same-day duplicates happen where two S2 tiles overlap; keep the clearest.
    df = df.sort_values("clear_fraction").groupby(df["time"].dt.floor("h")).tail(1)
    return df.sort_values("time").reset_index(drop=True)


def extract_all(cfg: dict, project: str | None = None) -> pd.DataFrame:
    """Loop breaks x years (yearly chunks keep getInfo under EE's payload limits)."""
    init(project)
    start, end = pd.Timestamp(cfg["study_period"]["start"]), pd.Timestamp(cfg["study_period"]["end"])
    out = []
    for brk in cfg["breaks"]:
        for y in range(start.year, end.year + 1):
            s = max(start, pd.Timestamp(f"{y}-01-01"))
            e = min(end + pd.Timedelta(days=1), pd.Timestamp(f"{y + 1}-01-01"))
            print(f"  {brk.id} {y} ...", flush=True)
            out.append(scene_metrics(brk, cfg, s.strftime("%Y-%m-%d"), e.strftime("%Y-%m-%d")))
    return pd.concat([d for d in out if not d.empty], ignore_index=True)


def label_thumbnails(brk: Break, cfg: dict, image_ids: list[str], dim: int = 512) -> dict[str, str]:
    """True-colour thumbnail URLs for hand-labelling scenes (use these to calibrate thresholds)."""
    aoi = _aoi(brk, aoi_for(brk, cfg)).buffer(150)
    urls = {}
    for iid in image_ids:
        img = ee.Image(f"{S2}/{iid}")
        urls[iid] = img.getThumbURL({
            "region": aoi, "dimensions": dim, "bands": ["B4", "B3", "B2"], "min": 0, "max": 2500,
        })
    return urls


def foam_overlay_thumbnails(brk: Break, cfg: dict, image_ids: list[str], dim: int = 512,
                            buffer_m: float = 200) -> dict[str, str]:
    """True colour with detected foam in red and the analysis box in yellow.
    Use these to check the detector: red should sit on whitewater, never on sand, glint or kelp."""
    aoi = _aoi(brk, aoi_for(brk, cfg))
    water = water_mask(brk, cfg)
    static = static_mask(brk, cfg, water)
    region = aoi.buffer(buffer_m)
    outline = ee.Image().byte().paint(ee.FeatureCollection([ee.Feature(aoi)]), 1, 2)
    urls = {}
    for iid in image_ids:
        img = ee.Image(f"{S2}/{iid}").clip(region).addBands(ee.Image(f"{CSPLUS}/{iid}").select("cs_cdf"))
        rgb = img.visualize(bands=["B4", "B3", "B2"], min=0, max=2500)
        red = _foam(img, water, cfg["whitewater"], static).selfMask().visualize(palette=["ff2020"], opacity=0.75)
        fixed = static.selfMask().visualize(palette=["ff40ff"], opacity=0.6)   # masked pier/rocks in magenta
        box = outline.visualize(palette=["ffd400"])
        urls[iid] = ee.ImageCollection([rgb, fixed, red, box]).mosaic().getThumbURL(
            {"region": region, "dimensions": dim})
    return urls
