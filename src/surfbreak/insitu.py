"""In-situ data: CDIP wave buoys (Scripps) and NOAA CO-OPS tide predictions.

CDIP buoys are the reference truth for the *offshore* wave field. Comparing
ERA5 vs buoy vs satellite separates two failure modes:
  ERA5 wrong offshore      -> ERA5 disagrees with the buoy
  nearshore transformation -> buoy agrees with ERA5, but the beach does something else
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import requests
import xarray as xr

CDIP_THREDDS = "https://thredds.cdip.ucsd.edu/thredds/dodsC/cdip"
COOPS_API = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"


def cdip_buoy(station: str, start: str, end: str) -> pd.DataFrame:
    """Hs, Tp, Dp from the archive (historic) and realtime files, over OPeNDAP."""
    urls = [f"{CDIP_THREDDS}/archive/{station}p1/{station}p1_historic.nc",
            f"{CDIP_THREDDS}/realtime/{station}p1_rt.nc"]
    frames = []
    for url in urls:
        try:
            ds = xr.open_dataset(url)
        except OSError:
            continue
        sub = ds[["waveHs", "waveTp", "waveDp"]].sel(waveTime=slice(start, end)).load()
        frames.append(sub.to_dataframe())
    if not frames:
        raise RuntimeError(f"No CDIP data reachable for station {station}")
    df = pd.concat(frames)
    df = df[~df.index.duplicated()].sort_index()
    df.index = pd.to_datetime(df.index).tz_localize("UTC")
    df.index.name = "time"
    df = df.rename(columns={"waveHs": "buoy_hs_m", "waveTp": "buoy_tp_s", "waveDp": "buoy_dp_deg"})
    df["buoy_station"] = station
    return df.reset_index()


def tide_predictions(station: str, start: str, end: str) -> pd.DataFrame:
    """Hourly tide predictions (m above MLLW). Chunked by year (API limit)."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    rows = []
    for y in range(s.year, e.year + 1):
        a = max(s, pd.Timestamp(f"{y}-01-01"))
        b = min(e, pd.Timestamp(f"{y}-12-31"))
        r = requests.get(COOPS_API, params={
            "station": station, "product": "predictions", "datum": "MLLW", "interval": "h",
            "units": "metric", "time_zone": "gmt", "format": "json",
            "begin_date": a.strftime("%Y%m%d"), "end_date": b.strftime("%Y%m%d"),
            "application": "surfbreak-map",
        }, timeout=60)
        r.raise_for_status()
        rows += r.json().get("predictions", [])
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["t"]).dt.tz_localize("UTC")
    df["tide_m"] = df["v"].astype(float)
    df["tide_station"] = station
    return df[["time", "tide_m", "tide_station"]]


def interp_at(df: pd.DataFrame, times: pd.Series, cols: list[str], max_gap: str = "3h") -> pd.DataFrame:
    """Linear-interpolate columns of a time series to arbitrary times; NaN across gaps > max_gap."""
    src_all = df.set_index("time").sort_index()
    t_new = pd.DatetimeIndex(times).as_unit("ns").asi8.astype(float)
    gap_ns = pd.Timedelta(max_gap).value
    out = {}
    for c in cols:
        s_c = src_all[c].dropna()
        if s_c.empty:
            out[c] = np.full(len(t_new), np.nan)
            continue
        t_src = s_c.index.as_unit("ns").asi8.astype(float)
        idx = np.searchsorted(t_src, t_new)
        lo = np.clip(idx - 1, 0, len(t_src) - 1)
        hi = np.clip(idx, 0, len(t_src) - 1)
        bad = (t_src[hi] - t_src[lo] > gap_ns) | (t_new < t_src[0]) | (t_new > t_src[-1])
        vals = s_c.to_numpy(float)
        if c.endswith("_deg"):  # circular interpolation for directions
            rad = np.radians(vals)
            v = np.degrees(np.arctan2(np.interp(t_new, t_src, np.sin(rad)),
                                      np.interp(t_new, t_src, np.cos(rad)))) % 360
        else:
            v = np.interp(t_new, t_src, vals)
        v[bad] = np.nan
        out[c] = v
    return pd.DataFrame(out, index=pd.RangeIndex(len(t_new)))
