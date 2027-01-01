"""Automatic surf-quality labels from instruments, for every satellite pass.

Two measured ingredients at the moment of each Sentinel-2 overpass:
  1. Wind at the nearest airport weather station (METAR/ASOS, via the Iowa Environmental
     Mesonet archive): light or offshore = clean, onshore and fresh = messy.
  2. How organised the sea is, from the CDIP buoy's measured wave spectrum: the share of
     wave energy in groundswell (periods >= 10 s) vs local wind chop (periods <= 8 s).

Rule (thresholds in config `quality:`), applied in order:
  messy  - onshore or cross-shore wind at/above `messy_wind_ms`, or a real wind sea
           (wave height in periods <= 8 s at/above `chop_hs_messy_m`) with onshore or
           cross wind at/above the light-wind limit. Wave height, not share: on a flat day
           almost all the little energy left is short-period, so the share looks "choppy"
           even when the water is calm.
  clean  - glassy, or offshore / light cross wind with a groundswell-dominated sea
           (swell share >= `swell_frac_clean`)
  ok     - everything else
These are labels from measurements, not from the satellite, so they can be checked against
the hand labels and later used as targets for a quality model.

Limitation: airports sit inland or along the coast 10-30 km from each break, so local
morning offshores and sea breezes are only approximately captured.
"""
from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xarray as xr

from .config import Break
from .insitu import CDIP_THREDDS, interp_at
from .rating import wind_class

IEM_ASOS = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
KNOT = 0.514444


# --------------------------------------------------------------------------- airport wind
def parse_asos_csv(text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text), comment="#", na_values=["M", ""], low_memory=False)
    df = df.rename(columns=str.strip)
    if df.empty or "valid" not in df:
        return pd.DataFrame(columns=["time", "wind_ms", "wind_from_deg", "station"])
    out = pd.DataFrame({
        "time": pd.to_datetime(df["valid"], utc=True),
        "wind_ms": pd.to_numeric(df["sknt"], errors="coerce") * KNOT,
        "wind_from_deg": pd.to_numeric(df["drct"], errors="coerce"),  # 'VRB' -> NaN
        "station": df["station"].astype(str),
    })
    calm = out["wind_ms"].eq(0)
    out.loc[calm, "wind_from_deg"] = out.loc[calm, "wind_from_deg"].fillna(0.0)
    return out.dropna(subset=["wind_ms"]).sort_values("time").reset_index(drop=True)


def fetch_asos(station: str, start: str, end: str, cache: Path) -> pd.DataFrame:
    cache.mkdir(parents=True, exist_ok=True)
    frames = []
    for y in range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1):
        f = cache / f"asos_{station}_{y}.csv"
        if not f.exists():
            params = [("station", station), ("data", "sknt"), ("data", "drct"),
                      ("sts", f"{y}-01-01T00:00Z"), ("ets", f"{y + 1}-01-01T00:00Z"),
                      ("tz", "Etc/UTC"), ("format", "onlycomma"), ("missing", "empty"),
                      ("report_type", "3"), ("report_type", "4")]
            for attempt in range(4):  # the service rate-limits; back off and retry
                r = requests.get(IEM_ASOS, params=params, timeout=120)
                if r.status_code == 200:
                    break
                time.sleep(5 * (attempt + 1))
            r.raise_for_status()
            f.write_text(r.text)
            time.sleep(1)
        frames.append(parse_asos_csv(f.read_text()))
    df = pd.concat(frames, ignore_index=True)
    return df[(df["time"] >= pd.Timestamp(start, tz="UTC")) & (df["time"] <= pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1))]


def first_working_station(candidates: str, start: str, end: str, cache: Path) -> tuple[str | None, pd.DataFrame]:
    best = (None, pd.DataFrame())
    for st in [c.strip() for c in candidates.split(",") if c.strip()]:
        try:
            df = fetch_asos(st, start, end, cache)
        except Exception as ex:
            print(f"  wind {st}: failed ({ex})")
            continue
        print(f"  wind {st}: {len(df):,} reports")
        if len(df) > len(best[1]):
            best = (st, df)
        if len(df) > 0.7 * 24 * 365 * (pd.Timestamp(end).year - pd.Timestamp(start).year + 1):
            break  # good enough coverage, keep the nearest station
    return best


# ---------------------------------------------------------------------- buoy wave spectrum
def spectrum_shares(ds: xr.Dataset, swell_period_s=10.0, chop_period_s=8.0) -> pd.DataFrame:
    """Share of wave energy in groundswell vs wind chop, from a CDIP spectral dataset."""
    f = ds["waveFrequency"].values
    bw = ds["waveBandwidth"].values
    e = ds["waveEnergyDensity"].values * bw[None, :]
    tot = np.nansum(e, axis=1)
    swell = np.nansum(e[:, f <= 1 / swell_period_s], axis=1)
    chop = np.nansum(e[:, f >= 1 / chop_period_s], axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = pd.DataFrame({"swell_frac": swell / tot, "windsea_frac": chop / tot,
                            "windsea_hs_m": 4 * np.sqrt(chop), "hs_m": 4 * np.sqrt(tot)})
    out["time"] = pd.to_datetime(ds["waveTime"].values).tz_localize("UTC")
    return out[np.isfinite(out["swell_frac"])]


def cdip_spectrum(station: str, start: str, end: str, cache: Path) -> pd.DataFrame:
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / f"spectrum_v2_{station}.csv"   # v2 adds wave heights
    if f.exists():
        d = pd.read_csv(f)
        d["time"] = pd.to_datetime(d["time"], utc=True, format="ISO8601")
        return d
    frames = []
    for url in (f"{CDIP_THREDDS}/archive/{station}p1/{station}p1_historic.nc",
                f"{CDIP_THREDDS}/realtime/{station}p1_rt.nc"):
        try:
            ds = xr.open_dataset(url)
        except OSError:
            continue
        for y in range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1):
            sub = ds[["waveEnergyDensity", "waveBandwidth"]].sel(
                waveTime=slice(f"{y}-01-01", f"{y}-12-31T23:59")).load()
            if sub.sizes.get("waveTime", 0):
                frames.append(spectrum_shares(sub))
                print(f"  spectrum {station} {y}: {sub.sizes['waveTime']:,} records", flush=True)
    if not frames:
        raise RuntimeError(f"no CDIP spectra for {station}")
    d = pd.concat(frames).drop_duplicates("time").sort_values("time")
    d["buoy_station"] = station
    d.to_csv(f, index=False)
    return d


# ------------------------------------------------------------------------------ labelling
def auto_label(wind_class_s, wind_ms, swell_frac, windsea_hs_m, qcfg: dict,
               light_ms: float = 4.0) -> np.ndarray:
    wc = np.asarray(wind_class_s, dtype=object)
    w = np.asarray(wind_ms, float)
    sf = np.asarray(swell_frac, float)
    ch = np.asarray(windsea_hs_m, float)
    lab = np.full(len(wc), "ok", dtype=object)
    have_sea = np.isfinite(sf)
    clean = (wc == "glassy") | (np.isin(wc, ["offshore", "cross-light"]) &
                                (~have_sea | (sf >= qcfg["swell_frac_clean"])))
    messy = (np.isin(wc, ["onshore", "cross"]) & (w >= qcfg["messy_wind_ms"])) | \
            (np.isin(wc, ["onshore", "cross"]) & (w >= light_ms) & (ch >= qcfg["chop_hs_messy_m"]))
    lab[clean] = "clean"
    lab[messy] = "messy"           # messy wins if both fire
    lab[pd.isna(wc)] = None
    return lab


def build(obs: pd.DataFrame, cfg: dict, cache: Path) -> pd.DataFrame:
    s, e = cfg["study_period"]["start"], cfg["study_period"]["end"]
    q = cfg["quality"]
    winds, spectra, rows = {}, {}, []
    for brk in cfg["breaks"]:
        o = obs[obs["break_id"] == brk.id].sort_values("time").reset_index(drop=True)
        if o.empty:
            continue
        key = brk.extra.get("wind_station", "")
        if key not in winds:
            winds[key] = first_working_station(key, s, e, cache)
        st, w = winds[key]
        t = o[["break_id", "image_id", "time"]].copy()
        if st is not None and not w.empty:
            # nearest airport report (METARs are ~hourly) within 75 minutes of the pass
            near = pd.merge_asof(t[["time"]].sort_values("time"), w.sort_values("time"), on="time",
                                 direction="nearest", tolerance=pd.Timedelta("75min"))
            spd, wdir = near["wind_ms"].to_numpy(float), near["wind_from_deg"].to_numpy(float)
            rad = np.radians(np.nan_to_num(wdir))
            wc = wind_class(-spd * np.sin(rad), -spd * np.cos(rad), brk, cfg["rating"])
            vrb = np.isnan(wdir) & np.isfinite(spd)  # variable direction: classify on speed alone
            rc = cfg["rating"]
            wc[vrb] = np.where(spd[vrb] < rc["glassy_ms"], "glassy",
                               np.where(spd[vrb] < rc["light_ms"], "cross-light", "cross"))
            wc[np.isnan(spd)] = None
            t["wind_station"], t["wind_ms_obs"], t["wind_from_obs"], t["wind_class_obs"] = st, spd, wdir, wc
        else:
            t["wind_station"], t["wind_ms_obs"], t["wind_from_obs"], t["wind_class_obs"] = None, np.nan, np.nan, None
        buoy_used = str(brk.extra.get("spectrum_buoy") or brk.cdip_buoy.split(",")[0]).zfill(3)
        if buoy_used and buoy_used not in spectra:
            try:
                spectra[buoy_used] = cdip_spectrum(buoy_used, s, e, cache)
            except Exception as ex:
                print(f"  spectrum {buoy_used}: skipped ({ex})")
                spectra[buoy_used] = pd.DataFrame()
        sp = spectra.get(buoy_used, pd.DataFrame())
        if not sp.empty:
            cols = ["swell_frac", "windsea_frac", "windsea_hs_m", "hs_m"]
            si = interp_at(sp, t["time"], cols, max_gap="2h")
            for c in cols:
                t[c] = si[c].to_numpy()
        else:
            t["swell_frac"] = t["windsea_frac"] = t["windsea_hs_m"] = t["hs_m"] = np.nan
        # a buoy outside a sheltered break measures chop the break never sees: skip the chop rule
        chop = t["windsea_hs_m"] if brk.extra.get("chop_rule", True) else np.full(len(t), np.nan)
        t["auto_quality"] = auto_label(t["wind_class_obs"], t["wind_ms_obs"], t["swell_frac"],
                                       chop, q, cfg["rating"]["light_ms"])
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def compare(auto: pd.DataFrame, labels: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    hand = labels[(labels.get("cant_tell", 0) == 0) & labels["quality"].notna()]
    m = hand.merge(auto, on=["break_id", "image_id"], how="inner").dropna(subset=["auto_quality"])
    order = ["clean", "ok", "messy"]
    tab = pd.crosstab(m["quality"], m["auto_quality"]).reindex(index=order, columns=order, fill_value=0)
    n = tab.values.sum()
    po = np.trace(tab.values) / n if n else np.nan
    pe = (tab.sum(1).values * tab.sum(0).values).sum() / n ** 2 if n else np.nan
    kappa = (po - pe) / (1 - pe) if n and pe < 1 else np.nan
    # baseline: guess each scene's label from the other labels at the same break (no weather)
    hit = [m.loc[(m.break_id == r.break_id) & (m.index != i), "quality"].mode().iloc[0] == r.quality
           if ((m.break_id == r.break_id) & (m.index != i)).any() else False
           for i, r in m.iterrows()]
    return tab, {"n": int(n), "agreement": round(float(po), 2), "kappa": round(float(kappa), 2),
                 "break_only": round(float(np.mean(hit)), 2) if n else np.nan}
