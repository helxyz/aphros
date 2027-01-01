"""Synthetic stand-in data so the whole pipeline can run end-to-end without accounts.

NOT REAL DATA. It encodes one known effect - Channel Islands swell shadowing that a
coarse offshore model can't see - as a check that the analysis recovers it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Break
from .rating import breaking_height

# Fraction of offshore swell energy that actually reaches each break, by swell direction.
SHADOW = {
    "rincon":     [((180, 245), 0.25), ((245, 270), 0.70)],
    "malibu":     [((255, 320), 0.45)],
    "huntington": [((255, 320), 0.35)],
    "trestles":   [((260, 320), 0.35)],
    "blacks":     [((285, 320), 0.75)],
}


def _shadow(bid, d):
    f = np.ones_like(d, dtype=float)
    for (lo, hi), k in SHADOW.get(bid, []):
        f[(d >= lo) & (d < hi)] = k
    return f


def make(cfg: dict, start="2018-01-01", end="2024-12-31", seed=7):
    rng = np.random.default_rng(seed)
    hours = pd.date_range(start, end, freq="h", tz="UTC")
    n = len(hours)
    doy = hours.dayofyear.to_numpy()
    winter = 0.5 * (1 + np.cos(2 * np.pi * (doy - 15) / 365.25))  # 1 in mid-Jan

    # Offshore swell: slowly varying (AR(1)) so swell events last days
    def ar1(sigma, phi=0.995):
        x = np.zeros(n)
        e = rng.normal(0, sigma, n)
        for i in range(1, n):
            x[i] = phi * x[i - 1] + e[i]
        return x

    is_nw = rng.random(n) < (0.25 + 0.6 * winter)
    is_nw = pd.Series(is_nw.astype(float)).rolling(96, min_periods=1, center=True).mean().to_numpy() > 0.5
    dir_ = np.where(is_nw, 285 + ar1(0.6) % 30 - 15, 200 + ar1(0.6) % 25 - 12) % 360
    hs = np.exp(np.log(1.1 + 0.6 * winter * is_nw) + 0.35 * np.tanh(ar1(0.05)))
    tm = np.clip(np.where(is_nw, 12.5, 14.0) + ar1(0.08) % 3 - 1.5, 7, 18)

    # Wind: light mornings, onshore sea breeze afternoons, occasional offshore (Santa Ana) in winter
    local_hr = (hours.hour.to_numpy() - 8) % 24
    breeze = np.clip(np.sin(np.pi * (local_hr - 10) / 10), 0, None) * 6
    santa_ana = (rng.random(n) < 0.04 * winter).astype(float)
    santa_ana = pd.Series(santa_ana).rolling(36, min_periods=1).max().to_numpy()

    tide_t = (hours - hours[0]).total_seconds().to_numpy() / 3600
    tide = 0.8 + 0.55 * np.sin(2 * np.pi * tide_t / 12.42) + 0.3 * np.sin(2 * np.pi * tide_t / 23.93 + 1)

    model_rows, buoy_rows, tide_rows, obs_rows = [], [], [], []
    overpass = hours[(hours.hour == 18)][::5]  # every 5 days at 18 UTC (~10-11am local)
    overpass = overpass + pd.Timedelta(minutes=40)
    rc = cfg["rating"]
    for brk in cfg["breaks"]:
        onshore = (brk.offshore_wind_from_deg + 180) % 360
        wfrom = np.where(santa_ana > 0, brk.offshore_wind_from_deg, onshore) + rng.normal(0, 25, n)
        wspd = np.where(santa_ana > 0, 7, breeze) + np.abs(rng.normal(0, 1.2, n))
        u10 = -wspd * np.sin(np.radians(wfrom))
        v10 = -wspd * np.cos(np.radians(wfrom))
        model_rows.append(pd.DataFrame({
            "time": hours, "swell_hs_m": hs, "swell_dir_deg": dir_, "swell_tm_s": tm,
            "hs_m": hs * 1.1, "tp_s": tm * 1.15, "u10": u10, "v10": v10, "break_id": brk.id,
            "node_lat": round(brk.lat * 2) / 2, "node_lon": round(brk.lon * 2) / 2, "node_dist_km": 30.0,
        }))
        true_h0 = hs * np.sqrt(_shadow(brk.id, dir_))
        buoy_rows.append(pd.DataFrame({
            "time": hours[::1], "buoy_hs_m": true_h0 * rng.normal(1, 0.08, n), "buoy_tp_s": tm * 1.15,
            "buoy_dp_deg": (dir_ + rng.normal(0, 6, n)) % 360, "buoy_station": brk.cdip_buoy,
        }))
        tide_rows.append(pd.DataFrame({"time": hours, "tide_m": tide, "tide_station": brk.tide_station}))

        idx = hours.get_indexer(overpass.floor("h"))
        hb_true = breaking_height(true_h0[idx], tm[idx], dir_[idx], brk)
        whitecap = np.where(wspd[idx] > 6, 8, 0) * (np.abs(((wfrom[idx] - onshore + 180) % 360) - 180) < 60)
        tide_eff = -6 * (tide[idx] - 0.8)  # higher tide -> narrower surf zone
        width = np.clip(28 * hb_true + whitecap + tide_eff + rng.normal(0, 6, len(idx)), 0, None)
        month = overpass.month.to_numpy()
        cloudy = rng.random(len(idx)) < np.where(np.isin(month, [5, 6, 7]), 0.6, 0.3)  # June gloom
        obs_rows.append(pd.DataFrame({
            "time": overpass, "image_id": [f"SYN_{brk.id}_{i}" for i in range(len(idx))],
            "foam_area_m2": width * cfg["aoi"]["alongshore_m"], "mean_width_m": width,
            "outer_break_m": width * 1.6, "clear_fraction": np.where(cloudy, 0.4, 0.98),
            "break_id": brk.id,
        })[~cloudy])

    cat = lambda xs: pd.concat(xs, ignore_index=True)
    tides = cat(tide_rows).drop_duplicates(["time", "tide_station"])
    return cat(obs_rows), cat(model_rows), cat(buoy_rows), tides
