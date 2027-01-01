"""Live surf forecast: run the trained model on the next few days of wave, wind and tide forecasts.

Satellite imagery is only needed for training; prediction uses forecast inputs alone. For each
break and each late morning (19 UTC, the hour the model was trained on) it takes:
  - swell height, mean period and direction from the ECMWF WAM wave forecast (Open-Meteo Marine API,
    free, no key), at the same offshore grid point the model was trained on (the ERA5 node);
    ERA5 itself comes from the ECMWF wave model, so the inputs are the closest available match
  - 10 m wind from the ECMWF IFS forecast (Open-Meteo Forecast API)
  - NOAA tide predictions
and predicts how big the surf will be *at that break*, with its shelter and tide response built in.

Turning the model's output into words:
  the model predicts a percentile (0 = smallest clear-sky day on record, 1 = biggest). Ridge
  predictions bunch toward the middle, so the forecast is first ranked against the same model's
  predictions for every morning since 2017 (reconstructed_daily.csv), then that rank is mapped
  onto the break's observed foam widths, then the hand-label cutoffs turn width into
  flat / small / good-size.

Every run is saved to data/forecasts/, so later Sentinel-2 passes can check how it did.
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .calibrate import size_class
from .insitu import interp_at, tide_predictions
from .learn import design, features
from .rating import wind_class

MARINE_API = "https://marine-api.open-meteo.com/v1/marine"
WEATHER_API = "https://api.open-meteo.com/v1/forecast"
PASS_HOUR_UTC = 19
SIZE_WORDS = {1: "flat", 2: "small", 3: "good-size"}


def _get(url: str, params: dict, tries: int = 3) -> dict:
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def _hourly(js: dict) -> pd.DataFrame:
    h = pd.DataFrame(js["hourly"])
    h["time"] = pd.to_datetime(h.pop("time")).dt.tz_localize("UTC")
    return h


def fetch_waves(lat: float, lon: float, days: int) -> pd.DataFrame:
    """Swell partition from ECMWF WAM; falls back to Open-Meteo's best model if WAM has no data there."""
    base = {"latitude": lat, "longitude": lon, "forecast_days": days, "timezone": "GMT",
            "hourly": "swell_wave_height,swell_wave_period,swell_wave_direction"}
    for model in ("ecmwf_wam025", "best_match"):
        h = _hourly(_get(MARINE_API, {**base, "models": model}))
        h.columns = [c.replace(f"_{model}", "") for c in h.columns]
        if h["swell_wave_height"].notna().any():
            h["wave_model"] = model
            return h.rename(columns={"swell_wave_height": "swell_hs_m", "swell_wave_period": "swell_tm_s",
                                     "swell_wave_direction": "swell_dir_deg"})
    raise RuntimeError(f"no wave forecast at {lat:.2f}, {lon:.2f}")


def fetch_wind(lat: float, lon: float, days: int) -> pd.DataFrame:
    h = _hourly(_get(WEATHER_API, {"latitude": lat, "longitude": lon, "forecast_days": days,
                                   "timezone": "GMT", "wind_speed_unit": "ms",
                                   "hourly": "wind_speed_10m,wind_direction_10m"}))
    rad = np.radians(h["wind_direction_10m"])
    h["u10"] = -h["wind_speed_10m"] * np.sin(rad)      # 'from' direction -> components
    h["v10"] = -h["wind_speed_10m"] * np.cos(rad)
    return h[["time", "u10", "v10"]]


def forecast_points(cfg: dict, model_era5: pd.DataFrame | None) -> dict:
    """Use each break's ERA5 training node, so the model sees inputs from the same spot."""
    pts = {}
    for b in cfg["breaks"]:
        g = model_era5[model_era5["break_id"] == b.id] if model_era5 is not None else pd.DataFrame()
        if not g.empty and {"node_lat", "node_lon"} <= set(g.columns) and g["node_lat"].notna().any():
            pts[b.id] = (float(g["node_lat"].dropna().iloc[0]), float(g["node_lon"].dropna().iloc[0]))
        else:
            pts[b.id] = (b.lat, b.lon)
    return pts


LOCAL_TZ = "America/Los_Angeles"
LOCAL_HOURS = [7, 9, 11, 13, 15, 17]   # forecast times, local clock
CHECKED_HOUR = 11                      # ~ the Sentinel-2 pass: the only hour the model is verified at
CURVE_HOURS = list(range(5, 20))       # tide curve drawn on the map


def forecast_times(days: int, hours=LOCAL_HOURS) -> pd.Series:
    today = pd.Timestamp.now(tz=LOCAL_TZ).normalize()
    t = [today + pd.Timedelta(days=k, hours=h) for k in range(days) for h in hours]
    return pd.Series(pd.DatetimeIndex(t).tz_convert("UTC"))


def inputs(cfg: dict, points: dict, days: int, fetch_waves=fetch_waves, fetch_wind=fetch_wind,
           fetch_tide=tide_predictions, hours=LOCAL_HOURS) -> pd.DataFrame:
    """One row per break per forecast time, with everything the model needs. Hourly tide
    predictions for each station are attached as `.attrs["tides"]` (for the map's tide curves)."""
    when = forecast_times(days, hours)
    start = (when.min() - pd.Timedelta(days=1)).date()
    tides, rows = {}, []
    for b in cfg["breaks"]:
        lat, lon = points[b.id]
        w = fetch_waves(lat, lon, days + 1)
        wi = fetch_wind(b.lat, b.lon, days + 1)   # wind at the beach, as in training
        r = pd.DataFrame({"time": when, "break_id": b.id})
        for c in ("swell_hs_m", "swell_tm_s"):
            r[c] = interp_at(w, when, [c])[c].to_numpy()
        r["swell_dir_deg"] = interp_at(w.rename(columns={"swell_dir_deg": "dir_deg"}), when, ["dir_deg"])["dir_deg"].to_numpy()
        for c in ("u10", "v10"):
            r[c] = interp_at(wi, when, [c])[c].to_numpy()
        if b.tide_station not in tides:
            try:
                tides[b.tide_station] = fetch_tide(b.tide_station, str(start),
                                                   str((when.max() + pd.Timedelta(days=1)).date()))
            except Exception as ex:
                print(f"  tide {b.tide_station}: unavailable ({ex}); using mean tide")
                tides[b.tide_station] = None
        td = tides[b.tide_station]
        r["tide_m"] = interp_at(td, when, ["tide_m"])["tide_m"].to_numpy() if td is not None else np.nan
        r["wave_model"] = w["wave_model"].iloc[0] if "wave_model" in w else ""
        rows.append(r)
    out = pd.concat(rows, ignore_index=True)
    # plain lists, not DataFrames: pandas compares attrs when combining frames
    out.attrs["tides"] = {k: {"time": [t.isoformat() for t in v["time"]], "tide_m": v["tide_m"].round(3).tolist()}
                          for k, v in tides.items() if v is not None}
    return out


def predict(inp: pd.DataFrame, trained: dict, cfg: dict, history: pd.DataFrame | None,
            obs: pd.DataFrame | None) -> pd.DataFrame:
    d = inp[inp["break_id"].isin(trained["breaks"])].dropna(subset=["swell_hs_m", "swell_tm_s", "swell_dir_deg"]).copy()
    X = design(features(d, cfg), trained["breaks"]).reindex(columns=trained["columns"], fill_value=0.0)
    d["pred_pct"] = trained["model"].predict(X)
    d["rank_vs_history"] = np.nan
    d["width_m"] = np.nan
    for b, g in d.groupby("break_id"):
        if history is not None:
            h = np.sort(history.loc[history["break_id"] == b, "pred_pct"].dropna().to_numpy())
            if len(h):
                d.loc[g.index, "rank_vs_history"] = np.searchsorted(h, g["pred_pct"], side="right") / len(h)
        rk = d.loc[g.index, "rank_vs_history"].fillna(g["pred_pct"].clip(0, 1))
        if obs is not None:
            w = obs.loc[obs["break_id"] == b, "mean_width_m"].dropna()
            if len(w):
                d.loc[g.index, "width_m"] = np.quantile(w, rk.clip(0, 1))
    d["size"] = [SIZE_WORDS[int(size_class([wm], cfg, b)[0])] if np.isfinite(wm) else None
                 for wm, b in zip(d["width_m"], d["break_id"])]
    d["surfable"] = d["size"].isin(["small", "good-size"])
    brk = {b.id: b for b in cfg["breaks"]}
    d["wind"] = [wind_class([u], [v], brk[b], cfg["rating"])[0] if np.isfinite(u) else None
                 for u, v, b in zip(d["u10"], d["v10"], d["break_id"])]
    d["wind_ms"] = np.hypot(d["u10"], d["v10"])
    local = pd.to_datetime(d["time"]).dt.tz_convert(LOCAL_TZ)
    d["local_date"], d["local_hour"] = local.dt.date, local.dt.hour
    d["checked"] = d["local_hour"] == CHECKED_HOUR
    best = d.loc[d.groupby(["break_id", "local_date"])["pred_pct"].idxmax(), ["break_id", "local_date", "local_hour"]]
    d = d.merge(best.rename(columns={"local_hour": "best_hour"}), on=["break_id", "local_date"], how="left")
    return d


def _clock(h: int) -> str:
    return f"{(h - 1) % 12 + 1} {'am' if h < 12 else 'pm'}"


def report(d: pd.DataFrame, cfg: dict) -> str:
    """Late-morning forecast (the satellite-checked hour) per break per day, plus the best time."""
    names = {b.id: b.name for b in cfg["breaks"]}
    lines = []
    main = d[d["checked"]] if "checked" in d and d["checked"].any() else d
    for day, g in main.groupby("local_date", sort=True):
        lines.append(f"\n{pd.Timestamp(day):%a %d %b}  ({_clock(CHECKED_HOUR)}; best time from {_clock(min(LOCAL_HOURS))}-{_clock(max(LOCAL_HOURS))})")
        for _, r in g.iterrows():
            size = (r["size"] or "?").upper() if r["size"] == "good-size" else (r["size"] or "?")
            pct = f"bigger than {100 * r['rank_vs_history']:.0f}% of mornings" if pd.notna(r["rank_vs_history"]) else ""
            tide = f"tide {r['tide_m']:.1f} m" if pd.notna(r["tide_m"]) else "tide ?"
            wind = f"{r['wind']} {r['wind_ms']:.0f} m/s" if r["wind"] else "wind ?"
            best = f"  best {_clock(int(r['best_hour']))}" if pd.notna(r.get("best_hour")) else ""
            lines.append(f"  {names[r['break_id']]:<22} {size:<10} ~{r['width_m']:>4.0f} m surf zone  {pct:<30}"
                         f" swell {r['swell_hs_m']:.1f} m @ {r['swell_tm_s']:.0f} s from {r['swell_dir_deg']:.0f}°,"
                         f" {tide}, {wind}{best}")
    return "\n".join(lines)


def load_model(path: Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


# ------------------------------------------------------------------------------ surfer map
SIZE_COLORS = {"flat": "#a3a3a3", "small": "#7fb3ee", "good-size": "#1f5fb0"}
WIND_WORDS = {"glassy": "calm (glassy)", "offshore": "offshore (clean)", "cross-light": "light cross-shore",
              "cross": "cross-shore (a bit bumpy)", "onshore": "onshore (choppy)"}


def _compass(deg: float) -> str:
    return ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"][
        int(((deg % 360) + 22.5) // 45) % 8]


def _reliability(rho: float | None) -> tuple[str, str]:
    if rho is None or not np.isfinite(rho):
        return "unknown", "Not enough satellite history to say."
    if rho >= 0.75:
        return "high", "The model tracks this break's surf well."
    if rho >= 0.65:
        return "medium", "Usually right about the size, sometimes off by a category."
    return "low", "Treat as a rough guide: this point break is hard to measure from space so far."


def _curves(d: pd.DataFrame, cfg: dict, tides: dict | None) -> dict:
    """Hourly tide (CURVE_HOURS, local) per day index and station, for the popup tide curve."""
    out = {}
    if not tides:
        return out
    days = sorted(d["local_date"].unique())
    for st, t in tides.items():
        ser = pd.DataFrame({"time": pd.to_datetime(t["time"], utc=True), "tide_m": t["tide_m"]})
        for i, day in enumerate(days):
            when = pd.Series([pd.Timestamp(day).tz_localize(LOCAL_TZ) + pd.Timedelta(hours=h) for h in CURVE_HOURS]).dt.tz_convert("UTC")
            v = interp_at(ser, when, ["tide_m"])["tide_m"].round(2).tolist()
            out.setdefault(str(i), {})[st] = [None if not np.isfinite(x) else x for x in v]
    return out


def build_map(d: pd.DataFrame, cfg: dict, scores: pd.DataFrame | None, out_html: Path,
              tides: dict | None = None,
              leaflet_js: str = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.js",
              leaflet_css: str = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"):
    """A map for surfers: pick a day and a time, see which breaks will be flat, small or good-size."""
    import json
    brk = {b.id: b for b in cfg["breaks"]}
    rho = scores.set_index("break_id")["rho_ridge"].to_dict() if scores is not None else {}
    if "local_date" not in d:   # older callers: derive local time columns
        local = pd.to_datetime(d["time"]).dt.tz_convert(LOCAL_TZ)
        d = d.assign(local_date=local.dt.date, local_hour=local.dt.hour)
    if "checked" not in d:
        d = d.assign(checked=d["local_hour"] == CHECKED_HOUR)
    hours = sorted(d["local_hour"].unique())
    start_hour = hours.index(CHECKED_HOUR) if CHECKED_HOUR in hours else 0
    days, spots = [], []
    for i, (day, g) in enumerate(d.groupby("local_date", sort=True)):
        ts = pd.Timestamp(day)
        days.append({"label": "Today" if i == 0 else ("Tomorrow" if i == 1 else f"{ts:%a %-d}"),
                     "long": f"{ts:%A %-d %B}"})
        for _, r in g.iterrows():
            b = brk[r["break_id"]]
            rel, rel_txt = _reliability(rho.get(b.id))
            size = r["size"] or "flat"
            pct = r["rank_vs_history"]
            bh = r.get("best_hour")
            spots.append({
                "day": i, "hour": hours.index(r["local_hour"]), "checked": bool(r["checked"]),
                "id": b.id, "station": b.tide_station, "name": b.name.split(" (")[0], "lat": b.lat, "lon": b.lon,
                "type": b.type, "size": size, "color": SIZE_COLORS[size],
                "headline": {"flat": "Flat or close to it", "small": "Small but surfable",
                             "good-size": "Good-size"}[size],
                "compare": (f"Bigger than {100 * pct:.0f}% of late mornings here since 2017."
                            if pd.notna(pct) else ""),
                "swell": (f"{r['swell_hs_m']:.1f} m at {r['swell_tm_s']:.0f} seconds, from the "
                          f"{_compass(r['swell_dir_deg'])}"),
                "tide": f"{r['tide_m']:.1f} m above low water" if pd.notna(r["tide_m"]) else "unknown",
                "wind": (f"{WIND_WORDS.get(r['wind'], r['wind'])}, {r['wind_ms'] * 2.237:.0f} mph"
                         if r["wind"] else "unknown"),
                "best": _clock(int(bh)) if pd.notna(bh) else None, "best_h": int(bh) if pd.notna(bh) else None,
                "rel": rel, "rel_txt": rel_txt,
                "a_rgb": r.get("analog_rgb"), "a_foam": r.get("analog_foam"), "a_date": r.get("analog_date")})
    data = json.dumps({"days": days, "hours": [{"h": int(h), "label": _clock(int(h))} for h in hours],
                       "start_hour": start_hour, "checked_h": CHECKED_HOUR, "curve_hours": CURVE_HOURS,
                       "curves": _curves(d, cfg, tides), "spots": spots})
    legend = "".join(f'<div class="row"><span class="dot" style="background:{c}"></span>{w}</div>'
                     for w, c in [("Good-size", SIZE_COLORS["good-size"]), ("Small but surfable", SIZE_COLORS["small"]),
                                  ("Flat", SIZE_COLORS["flat"])])
    html = HTML_TEMPLATE.replace("__CSS__", leaflet_css).replace("__JS__", leaflet_js) \
        .replace("__LEGEND__", legend).replace("__DATA__", data)
    out_html.write_text(html, encoding="utf-8")


HTML_TEMPLATE = """<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Aphros · Surf forecast · Southern California</title>
<link rel="stylesheet" href="__CSS__"><script src="__JS__"></script>
<style>
 html,body,#map{height:100%;margin:0;font-family:system-ui,-apple-system,sans-serif;color:#191919}
 .panel{position:absolute;z-index:1000;background:#fff;border-radius:10px;box-shadow:0 2px 10px rgba(0,0,0,.18);padding:12px 14px}
 #top{top:14px;left:60px;max-width:min(600px, calc(100% - 440px))}
 #detail{top:14px;right:14px;width:320px;max-height:calc(100% - 52px);overflow:auto}
 #detail .x{position:absolute;top:6px;right:8px;border:0;background:none;font-size:20px;color:#666;cursor:pointer}
 @media (max-width:760px){#top{max-width:none;right:14px} #detail{top:auto;bottom:14px;left:14px;right:14px;width:auto;max-height:55%}}
 #top h1{font-size:17px;margin:0 0 2px} #top p{margin:0 0 8px;font-size:13px;color:#555}
 .btns{display:flex;gap:6px;flex-wrap:wrap;margin-top:6px}
 .btns button{border:1px solid #d0d0d0;background:#fff;border-radius:16px;padding:5px 12px;font-size:13px;cursor:pointer}
 .btns button.on{background:#191919;color:#fff;border-color:#191919}
 .btns button.chk{font-weight:600}
 .btns .lab{font-size:12px;color:#666;align-self:center;min-width:34px}
 .est{color:#8a5a00} .ok{color:#2a7a3a}
 #legend{bottom:22px;left:14px;font-size:13px} #legend .row{display:flex;align-items:center;gap:8px;margin:3px 0}
 .dot{width:12px;height:12px;border-radius:50%;display:inline-block;border:2px solid #fff;box-shadow:0 0 0 1px #bbb}
 #legend small{display:block;color:#666;margin-top:6px;max-width:240px}
 .lbl{font:600 13px system-ui;color:#191919;white-space:nowrap;text-shadow:0 0 3px #fff,0 0 3px #fff,0 0 3px #fff}
 .lbl span{font-weight:400;color:#333}
 .pop h3{margin:0;font-size:15px} .pop .type{color:#666;font-size:12px;margin-bottom:8px}
 .pop .big{font-size:16px;font-weight:700;margin:2px 0} .pop .cmp{font-size:13px;color:#444;margin-bottom:6px}
 .pop .note{font-size:12px;margin-bottom:6px}
 .pop table{font-size:13px;border-collapse:collapse} .pop td{padding:2px 8px 2px 0;vertical-align:top}
 .pop td:first-child{color:#666}
 .tide{margin-top:8px} .tide-h{font-size:12px;font-weight:600;margin-bottom:2px}
 .ana{margin-top:8px} .ana-h{font-size:12px;font-weight:600;margin-bottom:4px}
 .ana img{width:100%;height:190px;object-fit:cover;border-radius:6px;display:block;background:#123} .ana-c{font-size:11.5px;color:#555;margin-top:4px}
 .ana-c a{color:#1f5fb0} .pop .rel{margin-top:8px;padding-top:8px;border-top:1px solid #eee;font-size:12px;color:#444}
</style></head><body><div id="map"></div>
<div id="top" class="panel"><h1>Surf forecast</h1><p id="sub"></p>
<div class="btns" id="days"><span class="lab">Day</span></div>
<div class="btns" id="hours"><span class="lab">Time</span></div></div>
<div id="detail" class="panel" style="display:none"></div>
<div id="legend" class="panel"><b>Expected surf</b>__LEGEND__
<small>Model trained on 9 years of satellite images. The satellite passes in late morning, so
only 11 am is verified; other times are estimates. Tides shift about 50 minutes a day, so those
passes cover the whole tide cycle. Tap a break for details.</small></div>
<script>
const D = __DATA__;
const map = L.map('map', {zoomControl:true}).setView([33.75,-118.15], 8);
L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  {attribution:'Imagery © Esri', maxZoom:17}).addTo(map);
let layer = L.layerGroup().addTo(map);
const cur = {day:0, hour:D.start_hour};
let sel = null;   // selected break id: its details stay open across days and times
const COL = {'flat':'#555','small':'#2f6fbf','good-size':'#1f5fb0'};
const clock = h => ((h+11)%12+1) + (h<12?' am':' pm');

function tideSvg(vals, selH, bestH) {
  if (!vals || vals.every(v=>v===null)) return '';
  const W=250, H=64, P=14, hs=D.curve_hours, ok=vals.filter(v=>v!==null);
  const lo=Math.min(...ok), hi=Math.max(...ok), x=i=>P+i*(W-2*P)/(hs.length-1), y=v=>H-P-(v-lo)/((hi-lo)||1)*(H-2*P);
  const pts = vals.map((v,i)=>v===null?null:`${x(i).toFixed(1)},${y(v).toFixed(1)}`).filter(Boolean).join(' ');
  const mark = (h,c,r) => { const i=hs.indexOf(h); if(i<0||vals[i]===null) return '';
    return `<circle cx="${x(i)}" cy="${y(vals[i])}" r="${r}" fill="${c}" stroke="#fff" stroke-width="1.5"/>`; };
  const ticks = hs.filter(h=>h%3===0).map(h=>`<text x="${x(hs.indexOf(h))}" y="${H-1}" font-size="9" fill="#888" text-anchor="middle">${clock(h).replace(' ','')}</text>`).join('');
  return `<svg width="${W}" height="${H}" role="img" aria-label="Tide curve">
    <polyline points="${pts}" fill="none" stroke="#7fb3ee" stroke-width="2"/>${ticks}
    ${bestH!==null?mark(bestH,'#2a7a3a',4):''}${mark(selH,'#191919',4.5)}
    <text x="2" y="${y(hi)+3}" font-size="9" fill="#888">${hi.toFixed(1)} m</text>
    <text x="2" y="${y(lo)+3}" font-size="9" fill="#888">${lo.toFixed(1)} m</text></svg>`;
}

function show() {
  layer.clearLayers();
  document.querySelectorAll('#days button').forEach((b,j)=>b.classList.toggle('on', cur.day===j));
  document.querySelectorAll('#hours button').forEach((b,j)=>b.classList.toggle('on', cur.hour===j));
  const h = D.hours[cur.hour];
  const checked = h.h === D.checked_h;
  document.getElementById('sub').innerHTML = `${D.days[cur.day].long} · ${h.label} · ` +
    (checked ? '<span class="ok">checked against satellite images</span>' : '<span class="est">estimated (not satellite-verified)</span>');
  D.spots.filter(s=>s.day===cur.day && s.hour===cur.hour).forEach(s=>{
    const on = s.id === sel;
    L.circleMarker([s.lat,s.lon], {radius: on ? 13 : 10, color: on ? '#191919' : '#fff', weight: on ? 3 : 2,
        fillColor:s.color, fillOpacity:1, dashArray: (s.checked || on) ? null : '3 3'})
      .on('click', () => { sel = s.id; show();
        // keep the chosen break clear of the details panel
        const wide = window.innerWidth > 760;
        map.panInside([s.lat, s.lon], {paddingTopLeft: [20, 170],
          paddingBottomRight: wide ? [360, 20] : [20, Math.round(window.innerHeight * 0.6)]}); }).addTo(layer);
    L.marker([s.lat,s.lon], {interactive:false, icon:L.divIcon({className:'', iconSize:[160,18], iconAnchor:[-14,9],
      html:`<div class="lbl">${s.name} <span>· ${s.headline.split(' ')[0]}</span></div>`})}).addTo(layer);
  });
  const s = D.spots.find(x => x.id===sel && x.day===cur.day && x.hour===cur.hour);
  const box = document.getElementById('detail');
  if (!s) { box.style.display = 'none'; return; }
  const curve = ((D.curves[String(s.day)]||{})[s.station]);
  box.innerHTML = `<button class="x" aria-label="Close" onclick="sel=null; show();">×</button>
    <div class="pop"><h3>${s.name}</h3><div class="type">${s.type} · ${D.days[cur.day].label}, ${h.label}</div>
      <div class="big" style="color:${COL[s.size]}">${s.headline}</div>
      <div class="cmp">${s.compare}</div>
      ${s.best ? `<div class="note">Best time this day: <b>${s.best}</b></div>` : ''}
      <table><tr><td>Swell</td><td>${s.swell}</td></tr><tr><td>Tide</td><td>${s.tide}</td></tr>
      <tr><td>Wind</td><td>${s.wind}</td></tr></table>
      ${curve ? `<div class="tide"><div class="tide-h">Tide</div>${tideSvg(curve, h.h, s.best_h)}
        <div style="font-size:11px;color:#666">black: selected time · green: best time</div></div>` : ''}
      ${s.a_rgb ? `<div class="ana"><div class="ana-h">A past day like this</div>
        <img src="${s.a_rgb}" data-rgb="${s.a_rgb}" data-foam="${s.a_foam}"
             onerror="this.parentNode.style.display='none'">
        <div class="ana-c">Sentinel-2, ${s.a_date}, late morning: similar whitewater to this forecast. <a href="#" onclick="const im=this.closest('.ana').querySelector('img');
          const f=im.src.endsWith(im.dataset.foam); im.src=f?im.dataset.rgb:im.dataset.foam;
          this.textContent=f?'Show detected foam':'Show plain photo'; return false;">Show detected foam</a></div></div>` : ''}
    </div>`;
  box.style.display = 'block';
}
D.days.forEach((d,i)=>{const b=document.createElement('button'); b.textContent=d.label; b.onclick=()=>{cur.day=i; show();};
  document.getElementById('days').appendChild(b);});
D.hours.forEach((h,i)=>{const b=document.createElement('button'); b.textContent=h.label; if(h.h===D.checked_h) b.className='chk';
  b.title = h.h===D.checked_h ? 'Satellite-checked time' : 'Estimate'; b.onclick=()=>{cur.hour=i; show();};
  document.getElementById('hours').appendChild(b);});
show();
</script></body></html>"""


# ------------------------------------------------------------------------------ analog days
def photo_quality(obs: pd.DataFrame, labels: pd.DataFrame | None = None) -> pd.DataFrame:
    """Keep scenes that make a good photo: fully clear, little glint or haze, sharp land, and
    not one marked can't-tell in the hand labels. Hand-labelled scenes are preferred."""
    from .calibrate import add_land_sharpness
    o = add_land_sharpness(obs)
    keep = pd.Series(True, index=o.index)
    if "clear_fraction" in o:
        keep &= o["clear_fraction"].fillna(0) >= 0.98
    if "offshore_blue" in o:   # glint / haze brighten the open water
        keep &= o["offshore_blue"] <= o.groupby("break_id")["offshore_blue"].transform("quantile", 0.5)
    if o["land_sharpness"].notna().any():
        keep &= o["land_sharpness"].fillna(1) >= 0.9
    o["labelled"] = False
    if labels is not None and not labels.empty:
        bad = set(labels.loc[labels["cant_tell"] == 1, "image_id"])
        keep &= ~o["image_id"].isin(bad)
        o["labelled"] = o["image_id"].isin(set(labels.loc[labels["cant_tell"] == 0, "image_id"]))
    return o[keep]


def pick_analog_scenes(obs: pd.DataFrame, per_break: int = 12, labels: pd.DataFrame | None = None) -> pd.DataFrame:
    """A small library of clean past photos per break, spread from the smallest to the biggest
    surf on record, so any forecast can be shown next to 'a past day that looked like this'."""
    rows = []
    good = photo_quality(obs, labels)
    for b, g in good.dropna(subset=["mean_width_m"]).groupby("break_id"):
        allw = obs.loc[obs["break_id"] == b, "mean_width_m"].dropna()
        targets = np.quantile(allw, np.linspace(0.03, 0.97, per_break))
        used = set()
        for t in targets:
            cand = g[~g["image_id"].isin(used)].copy()
            if cand.empty:
                break
            cand["gap"] = (np.log1p(cand["mean_width_m"]) - np.log1p(t)).abs()
            near = cand[cand["gap"] <= cand["gap"].min() + 0.1]      # about the same size...
            sort = ["labelled", "offshore_blue"] if "offshore_blue" in near else ["labelled"]
            r = near.sort_values(sort, ascending=[False] + [True] * (len(sort) - 1)).iloc[0]  # ...then cleanest
            used.add(r["image_id"])
            rows.append(r)
    return pd.DataFrame(rows).reset_index(drop=True)


def match_analogs(d: pd.DataFrame, library: pd.DataFrame | None) -> pd.DataFrame:
    """For each forecast row, the library scene at the same break with the closest foam width."""
    d = d.copy()
    for c in ("analog_rgb", "analog_foam", "analog_date"):
        d[c] = None
    if library is None or library.empty:
        return d
    for i, r in d.iterrows():
        lib = library[library["break_id"] == r["break_id"]]
        if lib.empty or not np.isfinite(r["width_m"]):
            continue
        a = lib.iloc[(np.log1p(lib["mean_width_m"]) - np.log1p(r["width_m"])).abs().argmin()]
        d.at[i, "analog_rgb"], d.at[i, "analog_foam"] = a["rgb"], a["foam"]
        d.at[i, "analog_date"] = f"{pd.Timestamp(a['time']):%-d %B %Y}"
    return d
