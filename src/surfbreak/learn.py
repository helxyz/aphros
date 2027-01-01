"""Learned surf model: teach the forecast how each beach responds, using Sentinel-2 as ground truth.

Target  : each overpass's surf-zone width as a percentile within its break
          (0 = smallest day on record, 1 = biggest), so breaks on different scales compare.
Inputs  : only what a forecast has - ERA5 swell + wind, tide, time of year,
          with swell angle and wind expressed relative to each beach's shore normal.
Models  : baseline   - breaking height alone (what a spot forecast does)
          ridge      - linear, with per-break height / tide / swell-angle effects (main model)
          boosted    - shallow gradient-boosted trees, for comparison
Scoring : leave-one-year-out. Each year is predicted by a model that never saw it, because
          neighbouring days are near-copies and a random split would overstate skill.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .analysis import INK, INK2, SERIES, _style
from .rating import raw_breaking_height

BASE_FEATS = ["hb_raw", "swell_hs_m", "swell_tm_s", "rel_sin", "rel_cos", "tide_m",
              "wind_onshore", "wind_along", "mon_sin", "mon_cos"]
PER_BREAK = ["hb_raw", "tide_m", "rel_sin", "rel_cos"]   # effects each break gets its own copy of


def features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Forecast-only inputs. Works on overpass rows or on any ERA5 + tide table."""
    normal = {b.id: b.shore_normal_deg for b in cfg["breaks"]}
    out = pd.DataFrame(index=df.index)
    n = df["break_id"].map(normal)
    out["break_id"] = df["break_id"]
    out["hb_raw"] = raw_breaking_height(df["swell_hs_m"], df["swell_tm_s"])
    out["swell_hs_m"], out["swell_tm_s"] = df["swell_hs_m"], df["swell_tm_s"]
    rel = np.radians(((df["swell_dir_deg"] - n + 180) % 360) - 180)   # 0 = swell straight onto the beach
    out["rel_sin"], out["rel_cos"] = np.sin(rel), np.cos(rel)
    out["tide_m"] = df["tide_m"] if "tide_m" in df else np.nan
    wfrom = np.degrees(np.arctan2(-df["u10"], -df["v10"])) % 360
    wrel = np.radians(((wfrom - n + 180) % 360) - 180)               # 0 = blowing straight onshore
    spd = np.hypot(df["u10"], df["v10"])
    out["wind_onshore"], out["wind_along"] = spd * np.cos(wrel), spd * np.sin(wrel)
    month = pd.to_datetime(df["time"], utc=True).dt.month
    out["mon_sin"], out["mon_cos"] = np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)
    return out


def design(F: pd.DataFrame, breaks: list[str]) -> pd.DataFrame:
    X = F[BASE_FEATS].copy()
    for b in breaks:
        is_b = (F["break_id"] == b).astype(float)
        X[f"is_{b}"] = is_b
        for f in PER_BREAK:
            X[f"{f}*{b}"] = F[f] * is_b
    return X.fillna(X.median(numeric_only=True))


def _ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 11)))


def _boosted():
    return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=250,
                                         min_samples_leaf=20, l2_regularization=1.0, random_state=0)


MODELS = {"ridge": _ridge, "boosted": _boosted}


def train(t: pd.DataFrame, cfg: dict, out: Path) -> dict:
    """t = overpass table from join.build_overpass_table. Writes scores, predictions, figures, model."""
    _style()
    out.mkdir(parents=True, exist_ok=True)
    t = t.dropna(subset=["mean_width_m", "swell_hs_m", "swell_tm_s", "swell_dir_deg"]).copy()
    breaks = [b.id for b in cfg["breaks"] if b.id in set(t["break_id"])]
    F = features(t, cfg)
    X = design(F, breaks)
    y = t.groupby("break_id")["mean_width_m"].rank(pct=True)
    years = pd.to_datetime(t["time"], utc=True).dt.year

    oof = pd.DataFrame(index=t.index)
    oof["baseline"] = F["hb_raw"]
    for name, make in MODELS.items():
        p = pd.Series(np.nan, index=t.index)
        for yr in sorted(years.unique()):
            tr, te = years != yr, years == yr
            m = make().fit(X[tr], y[tr])
            p[te] = m.predict(X[te])
        oof[name] = p

    rows = []
    for b in breaks:
        g = t["break_id"] == b
        r = {"break_id": b, "n": int(g.sum())}
        for c in oof:
            r[f"rho_{c}"] = spearmanr(oof.loc[g, c], t.loc[g, "mean_width_m"]).statistic
        if "buoy_hb_raw" in t:
            gb = g & t["buoy_hb_raw"].notna()
            r["rho_buoy"] = spearmanr(t.loc[gb, "buoy_hb_raw"], t.loc[gb, "mean_width_m"]).statistic
        rows.append(r)
    scores = pd.DataFrame(rows).round(3)
    scores.to_csv(out / "scores.csv", index=False)
    pd.concat([t[["break_id", "time", "mean_width_m"]], oof.add_prefix("pred_")], axis=1) \
        .to_csv(out / "predictions_heldout.csv", index=False)

    final = _ridge().fit(X, y)  # main model, fit on everything, for prediction and the shelter map
    with open(out / "model_ridge.pkl", "wb") as f:
        pickle.dump({"model": final, "columns": list(X.columns), "breaks": breaks}, f)

    fig_shelter(final, F, X.columns, breaks, cfg, out)
    fig_scores(scores, cfg, out)
    return {"scores": scores, "model": final, "columns": list(X.columns), "breaks": breaks}


def fig_scores(scores: pd.DataFrame, cfg: dict, out: Path):
    names = {b.id: b.name.split(" (")[0].replace(" Beach Pier", "").replace("Lower ", "") for b in cfg["breaks"]}
    cols = [("rho_baseline", "Forecast as-is", "#c2c2c2"), ("rho_buoy", "Nearby buoy", INK2),
            ("rho_ridge", "Learned (ridge)", SERIES[0]), ("rho_boosted", "Learned (boosted)", SERIES[1])]
    cols = [c for c in cols if c[0] in scores]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    w = 0.8 / len(cols)
    x = np.arange(len(scores))
    for i, (c, lab, colr) in enumerate(cols):
        ax.bar(x + (i - (len(cols) - 1) / 2) * w, scores[c], width=w * 0.9, color=colr, label=lab)
    ax.set_xticks(x, [names[b] for b in scores["break_id"]])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Rank correlation with observed surf")
    ax.legend(frameon=False, ncol=len(cols), loc="upper left", fontsize=8.5)
    fig.suptitle("Learned models beat the raw forecast on years they never saw", x=0.01, ha="left", color=INK)
    fig.savefig(out / "01_scores_heldout_years.png")
    plt.close(fig)


def fig_shelter(model, F: pd.DataFrame, columns, breaks: list[str], cfg: dict, out: Path):
    """Learned 'shelter map': predicted surf percentile vs swell direction, with swell height and
    tide held at that break's median. Directions are compass bearings the swell comes FROM."""
    normal = {b.id: b.shore_normal_deg for b in cfg["breaks"]}
    names = {b.id: b.name for b in cfg["breaks"]}
    fig, axes = plt.subplots(1, len(breaks), figsize=(3.1 * len(breaks), 3.0), sharey=True)
    for ax, b, colr in zip(np.atleast_1d(axes), breaks, SERIES):
        Fb = F[F["break_id"] == b]
        rel_obs = np.degrees(np.arctan2(Fb["rel_sin"], Fb["rel_cos"]))
        lo, hi = np.percentile(rel_obs, [2, 98])
        rel = np.linspace(lo, hi, 60)
        grid = pd.DataFrame({c: [Fb[c].median()] * len(rel) for c in BASE_FEATS})
        grid["break_id"] = b
        grid["rel_sin"], grid["rel_cos"] = np.sin(np.radians(rel)), np.cos(np.radians(rel))
        Xg = design(grid, breaks).reindex(columns=columns, fill_value=0.0)
        pred = model.predict(Xg)
        compass = (normal[b] + rel) % 360
        order = np.argsort(compass)
        ax.plot(compass[order], pred[order], color=colr)
        x0, x1 = compass.min() - 5, compass.max() + 5
        ax.set_xlim(x0, x1)
        if x0 <= normal[b] <= x1:
            ax.axvline(normal[b], color="#c2c2c2", linestyle="--", linewidth=1)
            ax.text(normal[b], 0.97, " beach faces", fontsize=7.5, color=INK2, va="top")
        else:
            ax.text(x0, 0.97, f" beach faces {normal[b]:.0f}°", fontsize=7.5, color=INK2, va="top")
        ax.set_title(names[b], fontsize=9.5)
        ax.set_xlabel("Swell from (°)")
        ax.set_ylim(0, 1)
    np.atleast_1d(axes)[0].set_ylabel("Predicted surf (percentile)")
    fig.suptitle("Learned shelter map: how much surf each swell direction delivers (median swell and tide)",
                 x=0.01, y=1.04, ha="left", color=INK)
    fig.savefig(out / "02_learned_shelter_map.png")
    plt.close(fig)


def reconstruct(trained: dict, model_df: pd.DataFrame, tides: pd.DataFrame | None, cfg: dict,
                obs: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Predict every morning in the ERA5 record (not just clear passes), at the overpass hour,
    then compare 'share of surfable mornings by month' from the full record vs satellite days only."""
    from .insitu import interp_at

    rows = []
    for brk in cfg["breaks"]:
        if brk.id not in trained["breaks"]:
            continue
        m = model_df[model_df["break_id"] == brk.id].copy()
        m["time"] = pd.to_datetime(m["time"], utc=True)
        m = m[m["time"].dt.hour == 19]                      # closest ERA5 hour to the ~18:40 UTC pass
        if tides is not None:
            td = tides[tides["tide_station"] == brk.tide_station]
            m["tide_m"] = interp_at(td, m["time"].reset_index(drop=True), ["tide_m"])["tide_m"].to_numpy()
        rows.append(m)
    daily = pd.concat(rows, ignore_index=True).dropna(subset=["swell_hs_m", "swell_tm_s", "swell_dir_deg"])
    X = design(features(daily, cfg), trained["breaks"]).reindex(columns=trained["columns"], fill_value=0.0)
    daily["pred_pct"] = trained["model"].predict(X)
    # Surfable cutoff per break: the same share of days the satellite called surfable,
    # using the per-break cutoffs fitted from hand labels when they exist.
    from .calibrate import surfable_cutoff
    share = obs.groupby("break_id").apply(
        lambda g: (g["mean_width_m"] >= surfable_cutoff(cfg, g.name)).mean())
    daily["surfable"] = False
    for b, s in share.items():
        sel = daily["break_id"] == b
        if sel.any() and 0 < s < 1:
            daily.loc[sel, "surfable"] = daily.loc[sel, "pred_pct"] >= daily.loc[sel, "pred_pct"].quantile(1 - s)
    daily[["break_id", "time", "swell_hs_m", "swell_tm_s", "swell_dir_deg", "tide_m", "pred_pct", "surfable"]] \
        .to_csv(out / "reconstructed_daily.csv", index=False)
    fig_reconstructed(daily, obs, cfg, out)
    return daily


def fig_reconstructed(daily: pd.DataFrame, obs: pd.DataFrame, cfg: dict, out: Path):
    from .calibrate import surfable_cutoff
    names = {b.id: b.name for b in cfg["breaks"]}
    breaks = list(dict.fromkeys(daily["break_id"]))
    months = np.arange(1, 13)
    fig, axes = plt.subplots(1, len(breaks), figsize=(3.1 * len(breaks), 3.0), sharey=True)
    for ax, b, colr in zip(np.atleast_1d(axes), breaks, SERIES):
        d = daily[daily["break_id"] == b]
        o = obs[obs["break_id"] == b]
        full = 100 * d.groupby(pd.to_datetime(d["time"], utc=True).dt.month)["surfable"].mean().reindex(months)
        sat = 100 * (o["mean_width_m"] >= surfable_cutoff(cfg, b)).groupby(pd.to_datetime(o["time"], utc=True).dt.month).mean().reindex(months)
        ax.plot(months, sat, color=INK2, linestyle="--", linewidth=1.6, label="clear passes only")
        ax.plot(months, full, color=colr, marker="o", markersize=4, label="every morning (model)")
        ax.set_xticks([1, 4, 7, 10], ["Jan", "Apr", "Jul", "Oct"])
        ax.set_xlim(0.5, 12.5)
        ax.set_ylim(0, 100)
        ax.set_title(names[b], fontsize=9.5)
    np.atleast_1d(axes)[0].set_ylabel("% of mornings surfable")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.suptitle("Reconstructed record: every morning since 2017, not just cloud-free ones", x=0.01, y=1.04,
                 ha="left", color=INK)
    fig.savefig(out / "03_reconstructed_seasonality.png")
    plt.close(fig)
