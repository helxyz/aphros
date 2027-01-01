"""Turn hand labels into per-break cutoffs and a haze rule.

Size cutoffs: for each break, the surf-zone widths that best separate the labeller's
'flat' from 'small' (= surfable or not) and 'small' from 'good-size'. Chosen by scanning
midpoints between observed widths and keeping the one with the best balanced accuracy.
Validation: leave-one-out accuracy (each label is classified with cutoffs fitted
without it).

Haze rule: hazy scenes wash out the land, so the texture (standard deviation of red
reflectance) over land drops. For each scene, land_std / that break's median land_std
is the 'land sharpness'. Scenes the labeller marked can't-tell show where to set the line.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SIZE_ORDER = {"flat": 1, "small": 2, "good-size": 3}


def _best_split(w: np.ndarray, above: np.ndarray) -> float | None:
    """Width threshold maximising balanced accuracy for 'above' (bool) vs not.
    Ties (common with few labels, or one odd scene) go to the middle of the tied range,
    so a single outlier can't drag the cutoff to an extreme."""
    if above.all() or (~above).all():
        return None
    ws = np.unique(w)
    cands = (ws[:-1] + ws[1:]) / 2
    scores = []
    for t in cands:
        pred = w >= t
        tpr = (pred & above).sum() / above.sum()
        tnr = (~pred & ~above).sum() / (~above).sum()
        scores.append((tpr + tnr) / 2)
    scores = np.array(scores)
    best = cands[scores >= scores.max() - 1e-9]
    return float((best.min() + best.max()) / 2)


def _fit(g: pd.DataFrame) -> dict:
    w = g["mean_width_m"].to_numpy(float)
    s = g["size_n"].to_numpy(int)
    return {"flat_small": _best_split(w, s >= 2), "small_good": _best_split(w, s >= 3)}


def _classify(w: float, c: dict, default_flat: float) -> int:
    t1 = c["flat_small"] if c["flat_small"] is not None else default_flat
    t2 = c["small_good"]
    if w < t1:
        return 1
    return 3 if (t2 is not None and w >= t2) else 2


def fit_cutoffs(labels: pd.DataFrame, obs: pd.DataFrame, cfg: dict) -> tuple[dict, pd.DataFrame]:
    default_flat = cfg["rating"]["observed_flat_width_m"]
    m = labels.merge(obs, on=["break_id", "image_id"], how="inner")
    m = m[(m.get("cant_tell", 0) == 0) & m["size"].isin(SIZE_ORDER)].copy()
    m["size_n"] = m["size"].map(SIZE_ORDER)
    # one label per scene: if several labellers, use the median label
    m = m.groupby(["break_id", "image_id"], as_index=False).agg(
        size_n=("size_n", "median"), mean_width_m=("mean_width_m", "first"))
    m["size_n"] = m["size_n"].round().astype(int)

    cutoffs, rows = {}, []
    for bid, g in m.groupby("break_id"):
        c = _fit(g)
        loo_ok = []
        for i in g.index:
            ci = _fit(g.drop(index=i))
            loo_ok.append(_classify(g.at[i, "mean_width_m"], ci, default_flat) == g.at[i, "size_n"])
        fit_ok = [_classify(w, c, default_flat) == s for w, s in zip(g["mean_width_m"], g["size_n"])]
        cutoffs[bid] = {**{k: (round(v, 1) if v is not None else None) for k, v in c.items()},
                        "n_labels": int(len(g))}
        rows.append({"break_id": bid, "n_labels": len(g),
                     "flat_small_m": cutoffs[bid]["flat_small"], "small_good_m": cutoffs[bid]["small_good"],
                     "accuracy_fit": round(float(np.mean(fit_ok)), 2),
                     "accuracy_leave_one_out": round(float(np.mean(loo_ok)), 2)})
    return cutoffs, pd.DataFrame(rows)


def haze_report(labels: pd.DataFrame, obs: pd.DataFrame, cfg: dict) -> pd.DataFrame | None:
    """Land sharpness for can't-tell vs labelled scenes (needs the land_std column)."""
    if "land_std" not in obs:
        return None
    o = add_land_sharpness(obs)
    m = labels.merge(o, on=["break_id", "image_id"], how="inner")
    m["group"] = np.where(m.get("cant_tell", 0) == 1, "can't tell", "labelled")
    return m.groupby("group")["land_sharpness"].describe().round(2)


def add_land_sharpness(obs: pd.DataFrame) -> pd.DataFrame:
    o = obs.copy()
    if "land_std" not in o:
        o["land_sharpness"] = np.nan
        return o
    ref = o.groupby("break_id")["land_std"].transform("median")
    o["land_sharpness"] = o["land_std"] / ref
    return o


def save(cutoffs: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cutoffs, indent=2))


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def surfable_cutoff(cfg: dict, break_id: str) -> float:
    c = (cfg.get("cutoffs") or {}).get(break_id) or {}
    return c.get("flat_small") or cfg["rating"]["observed_flat_width_m"]


def size_class(width, cfg: dict, break_id: str) -> np.ndarray:
    c = (cfg.get("cutoffs") or {}).get(break_id) or {}
    t1 = c.get("flat_small") or cfg["rating"]["observed_flat_width_m"]
    t2 = c.get("small_good")
    w = np.asarray(width, float)
    out = np.where(w < t1, 1, 2)
    if t2 is not None:
        out = np.where(w >= t2, 3, out)
    return out


def apply_size_measure(obs: pd.DataFrame | None, cfg: dict) -> pd.DataFrame | None:
    """Pick each break's size measure. `mean_width_m` is what the rest of the pipeline uses:
    foam width at beach breaks; at breaks with `size_measure: point`, the breaking-zone width
    (how far out it breaks x share of the point the foam line covers). The raw foam width is kept
    as `foam_width_m`."""
    if obs is None or "point_zone_m" not in obs:
        return obs
    o = obs.copy()
    o["foam_width_m"] = o["mean_width_m"]
    pts = [b.id for b in cfg["breaks"] if b.extra.get("size_measure") == "point"]
    sel = o["break_id"].isin(pts) & o["point_zone_m"].notna()
    o.loc[sel, "mean_width_m"] = o.loc[sel, "point_zone_m"]
    return o
