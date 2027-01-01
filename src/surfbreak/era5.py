"""The 'model' side: ERA5 offshore waves + 10 m wind at the nearest grid node.

This deliberately mirrors how sites like Surf-Forecast build their per-spot stats:
take a global wave model, pick the nearest offshore grid node, ignore the nearshore.
ERA5 waves are on a 0.5 deg grid (~50 km) - so the Channel Islands, Point Conception
and the Santa Barbara Channel are mostly invisible to it. That's the point.

Requires a free Copernicus Climate Data Store account and ~/.cdsapirc.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .config import Break

DATASET = "reanalysis-era5-single-levels"
WAVE_VARS = [
    "significant_height_of_total_swell",
    "mean_direction_of_total_swell",
    "mean_period_of_total_swell",
    "significant_height_of_combined_wind_waves_and_swell",
    "peak_wave_period",
]
WIND_VARS = ["10m_u_component_of_wind", "10m_v_component_of_wind"]

# SoCal bounding box [N, W, S, E]
SOCAL_AREA = [35.0, -121.0, 32.0, -116.5]


# Sentinel-2 crosses Southern California at ~18:30-19:00 UTC. Only the hours
# around the overpass are needed (for interpolation), which cuts each request ~3x and keeps
# it under the CDS cost limit. Widen for full-day statistics.
OVERPASS_HOURS_UTC = list(range(16, 22))


def download_month(year: int, month: int, out_dir: Path, area=SOCAL_AREA,
                   hours=OVERPASS_HOURS_UTC) -> list[Path]:
    """One request per month per variable group: small enough for CDS cost limits.
    Files that already exist are skipped, so re-running resumes where it stopped."""
    import cdsapi

    out_dir.mkdir(parents=True, exist_ok=True)
    c = cdsapi.Client()
    paths = []
    for tag, variables in (("waves", WAVE_VARS), ("wind", WIND_VARS)):
        target = out_dir / f"era5_{tag}_{year}_{month:02d}.nc"
        if target.exists() and target.stat().st_size > 0:
            paths.append(target)
            continue
        tmp = target.with_suffix(".part")
        c.retrieve(DATASET, {
            "product_type": ["reanalysis"],
            "variable": variables,
            "year": [str(year)],
            "month": [f"{month:02d}"],
            "day": [f"{d:02d}" for d in range(1, 32)],
            "time": [f"{h:02d}:00" for h in hours],
            "area": area,
            "data_format": "netcdf",
            "download_format": "unarchived",
        }, str(tmp))
        tmp.rename(target)  # only a finished download gets the real name
        paths.append(target)
    return paths


def _open(paths: list[Path]) -> xr.Dataset:
    parts = []
    for p in paths:  # monthly files; plain concat avoids needing dask
        ds = xr.open_dataset(str(p)).load()
        # New CDS output uses valid_time; older files use time.
        if "valid_time" in ds.dims or "valid_time" in ds.coords:
            ds = ds.rename({"valid_time": "time"})
        ds = ds.drop_vars([v for v in ("number", "expver") if v in ds.variables])
        parts.append(ds)
    return xr.concat(parts, dim="time").sortby("time")


def nearest_valid_node(da: xr.DataArray, lat: float, lon: float) -> tuple[float, float]:
    """Nearest grid cell that is ocean (wave fields are NaN over land)."""
    sample = da.isel(time=0).load()
    lats, lons = np.meshgrid(sample.latitude.values, sample.longitude.values, indexing="ij")
    valid = np.isfinite(sample.values)
    d2 = (lats - lat) ** 2 + ((lons - lon) * np.cos(np.radians(lat))) ** 2
    d2[~valid] = np.inf
    i, j = np.unravel_index(np.argmin(d2), d2.shape)
    return float(lats[i, j]), float(lons[i, j])


def extract_break(wave_paths: list[Path], wind_paths: list[Path], brk: Break) -> pd.DataFrame:
    waves = _open(wave_paths)
    wind = _open(wind_paths)
    nlat, nlon = nearest_valid_node(waves["shts"], brk.lat, brk.lon)
    w = waves.sel(latitude=nlat, longitude=nlon).to_dataframe()
    # Wind grid is 0.25 deg; take the cell nearest the break itself (over water if possible).
    u = wind.sel(latitude=brk.lat, longitude=brk.lon, method="nearest").to_dataframe()
    df = pd.DataFrame({
        "swell_hs_m": w["shts"],
        "swell_dir_deg": w["mdts"],
        "swell_tm_s": w["mpts"],
        "hs_m": w["swh"],
        "tp_s": w["pp1d"],
        "u10": u["u10"].reindex(w.index),
        "v10": u["v10"].reindex(w.index),
    })
    df.index = pd.to_datetime(df.index).tz_localize("UTC")
    df.index.name = "time"
    df["break_id"] = brk.id
    df["node_lat"], df["node_lon"] = nlat, nlon
    km = np.hypot((nlat - brk.lat) * 110.5, (nlon - brk.lon) * 111.3 * np.cos(np.radians(brk.lat)))
    df["node_dist_km"] = round(float(km), 1)
    return df.reset_index()
