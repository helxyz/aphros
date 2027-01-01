"""Turn offshore wave + wind numbers into a surf rating, the way forecast sites do.

Kept intentionally simple and transparent: the goal is to reproduce a *typical*
spot-forecast logic, then measure where it disagrees with what the satellite saw.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Break

G = 9.81


def angdiff(a, b):
    """Smallest signed difference a - b in degrees, in [-180, 180)."""
    return (np.asarray(a, float) - np.asarray(b, float) + 180.0) % 360.0 - 180.0


def in_window(direction, window: tuple[float, float]):
    lo, hi = window
    d = np.asarray(direction, float) % 360
    if lo <= hi:
        return (d >= lo) & (d <= hi)
    return (d >= lo) | (d <= hi)  # window crossing north


def breaking_height(h0, t, swell_from_deg, brk: Break):
    """Estimated breaker height (m) at the break.

    Komar & Gaudiano (1984) empirical breaker height
        Hb = 0.39 * g^0.2 * (T * H0^2)^0.4
    applied to deep-water height reduced by a crude refraction factor sqrt(cos(dtheta)),
    where dtheta is the angle between swell direction and the shore normal.
    Swell from outside the break's window contributes nothing.
    """
    h0 = np.asarray(h0, float)
    t = np.asarray(t, float)
    # swell arriving FROM bearing d travels toward d+180; it hits the shore head-on when
    # d equals the shore-normal bearing (which points seaward).
    dth = np.radians(np.abs(angdiff(swell_from_deg, brk.shore_normal_deg)))
    refr = np.sqrt(np.clip(np.cos(dth), 0, None))
    h_eff = h0 * refr * in_window(swell_from_deg, brk.swell_window_deg)
    return 0.39 * G ** 0.2 * (t * h_eff ** 2) ** 0.4


def raw_breaking_height(h0, t):
    """Komar & Gaudiano breaker height with NO swell window or refraction factor.

    In the first real run, the hand-set swell windows made the model worse at 4 of 5 breaks
    (they zero out swell the coarse model mislabels by direction), so this is the main predictor.
    """
    h0 = np.asarray(h0, float)
    t = np.asarray(t, float)
    return 0.39 * G ** 0.2 * (t * h0 ** 2) ** 0.4


def wind_class(u10, v10, brk: Break, cfg_rating: dict) -> np.ndarray:
    """glassy / offshore / cross-light / cross / onshore."""
    u10 = np.asarray(u10, float)
    v10 = np.asarray(v10, float)
    speed = np.hypot(u10, v10)
    # meteorological 'from' direction
    wfrom = (np.degrees(np.arctan2(-u10, -v10))) % 360
    off = np.abs(angdiff(wfrom, brk.offshore_wind_from_deg)) <= cfg_rating["offshore_halfwidth_deg"]
    on = np.abs(angdiff(wfrom, (brk.offshore_wind_from_deg + 180) % 360)) <= cfg_rating["offshore_halfwidth_deg"]
    out = np.full(speed.shape, "cross", dtype=object)
    out[on] = "onshore"
    out[off] = "offshore"
    out[(~on) & (~off) & (speed < cfg_rating["light_ms"])] = "cross-light"
    out[speed < cfg_rating["glassy_ms"]] = "glassy"
    out[np.isnan(speed)] = None
    return out


def model_rating(df: pd.DataFrame, brk: Break, cfg_rating: dict, prefix: str = "") -> pd.DataFrame:
    """Add model_hb_m, wind_class, model_surfable, model_good columns.

    Expects columns swell_hs_m, swell_tm_s, swell_dir_deg, u10, v10 (ERA5 names),
    or pass prefix='buoy_' with buoy_hs_m, buoy_tp_s, buoy_dp_deg.
    """
    out = df.copy()
    if prefix == "buoy_":
        hb = breaking_height(out["buoy_hs_m"], out["buoy_tp_s"], out["buoy_dp_deg"], brk)
        out["buoy_hb_m"] = hb
        out["buoy_hb_raw"] = raw_breaking_height(out["buoy_hs_m"], out["buoy_tp_s"])
        out["buoy_surfable"] = hb >= cfg_rating["flat_hb_m"]
        return out
    hb = breaking_height(out["swell_hs_m"], out["swell_tm_s"], out["swell_dir_deg"], brk)
    out["model_hb_m"] = hb
    out["model_hb_raw"] = raw_breaking_height(out["swell_hs_m"], out["swell_tm_s"])
    out["wind_class"] = wind_class(out["u10"], out["v10"], brk, cfg_rating)
    out["model_surfable"] = hb >= cfg_rating["flat_hb_m"]
    out["model_good"] = out["model_surfable"] & out["wind_class"].isin(["glassy", "offshore", "cross-light"])
    return out


def observed_surfable(mean_width_m, cfg_rating: dict):
    return np.asarray(mean_width_m, float) >= cfg_rating["observed_flat_width_m"]
