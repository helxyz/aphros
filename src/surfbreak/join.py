"""Put satellite observations, model, buoy and tide on one row per overpass."""
from __future__ import annotations

import pandas as pd

from . import rating
from .calibrate import add_land_sharpness, size_class, surfable_cutoff
from .insitu import interp_at


def qc_filter(obs: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Drop scenes where 'foam' fills the box: smoke, fog or turbid plumes, not surf.

    Seen in the real run: Thomas Fire smoke at Rincon (Dec 2017), the Sept 2020 wildfire
    smoke at Rincon and Black's. Rules: no clear open water left to measure, or a surf
    zone wider than qc_max_width_m.
    """
    max_w = cfg["whitewater"].get("qc_max_width_m", 350)
    bad = obs["mean_width_m"].gt(max_w)
    if "offshore_blue" in obs:
        bad |= obs["offshore_blue"].isna()
    n_smoke = int(bad.sum())
    n_haze = 0
    if "land_std" in obs:  # haze washes out the land: low land sharpness = hazy scene
        o = add_land_sharpness(obs)
        hazy = o["land_sharpness"].lt(cfg["whitewater"].get("haze_sharpness_min", 0.6)) & ~bad
        n_haze = int(hazy.sum())
        bad |= hazy
    if bad.any():
        print(f"QC: dropped {n_smoke} smoke/fog/plume + {n_haze} hazy scenes of {len(obs)}")
    return obs[~bad].copy()


def build_overpass_table(obs: pd.DataFrame, model: pd.DataFrame, buoys: pd.DataFrame | None,
                         tides: pd.DataFrame | None, cfg: dict) -> pd.DataFrame:
    """obs: whitewater metrics (break_id, time, mean_width_m, ...)
    model: ERA5 per break (break_id, time, swell_*, u10, v10, ...)
    buoys: CDIP per station (buoy_station, time, buoy_*)
    tides: per station (tide_station, time, tide_m)
    """
    rc = cfg["rating"]
    obs = qc_filter(obs, cfg)
    rows = []
    for brk in cfg["breaks"]:
        o = obs[obs["break_id"] == brk.id].sort_values("time").reset_index(drop=True)
        if o.empty:
            continue
        m = model[model["break_id"] == brk.id]
        mv = interp_at(m, o["time"], ["swell_hs_m", "swell_tm_s", "swell_dir_deg", "u10", "v10", "hs_m", "tp_s"])
        t = pd.concat([o, mv], axis=1)
        t["node_dist_km"] = m["node_dist_km"].iloc[0] if "node_dist_km" in m else float("nan")
        t = rating.model_rating(t, brk, rc)
        if buoys is not None and not buoys.empty:
            b = buoys[buoys["buoy_station"] == brk.cdip_buoy]
            if not b.empty:
                bv = interp_at(b, o["time"], ["buoy_hs_m", "buoy_tp_s", "buoy_dp_deg"], max_gap="2h")
                t = pd.concat([t, bv], axis=1)
                t = rating.model_rating(t, brk, rc, prefix="buoy_")
        if tides is not None and not tides.empty:
            td = tides[tides["tide_station"] == brk.tide_station]
            if not td.empty:
                t["tide_m"] = interp_at(td, o["time"], ["tide_m"])["tide_m"].to_numpy()
        t["obs_surfable"] = t["mean_width_m"] >= surfable_cutoff(cfg, brk.id)
        t["obs_size_class"] = size_class(t["mean_width_m"], cfg, brk.id)
        t["swell_in_window"] = rating.in_window(t["swell_dir_deg"], brk.swell_window_deg)
        t["break_name"] = brk.name
        rows.append(t)
    out = pd.concat(rows, ignore_index=True)
    out["month"] = out["time"].dt.month
    return out
