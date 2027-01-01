"""Metrics and figures: where does the forecast model disagree with the beach?"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# Validated categorical palette (fixed order, one hue per break) + text/grid inks.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DIV_NEG, DIV_MID, DIV_POS = "#ec4647", "#efefef", "#257de0"


def _style():
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2, "axes.axisbelow": True, "figure.dpi": 130, "savefig.bbox": "tight",
    })


def _kappa(a, b) -> float:
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = np.mean(a == b)
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def _rho(x, y):
    ok = np.isfinite(np.asarray(x, float)) & np.isfinite(np.asarray(y, float))
    return spearmanr(np.asarray(x)[ok], np.asarray(y)[ok]).statistic if ok.sum() > 5 else np.nan


def _boot_gap(a, b, y, n=500, seed=0):
    """95% bootstrap interval for rho(b, y) - rho(a, y) on the same days."""
    a, b, y = (np.asarray(v, float) for v in (a, b, y))
    rng = np.random.default_rng(seed)
    k = len(y)
    gaps = []
    for _ in range(n):
        i = rng.integers(0, k, k)
        gaps.append(spearmanr(b[i], y[i]).statistic - spearmanr(a[i], y[i]).statistic)
    return np.percentile(gaps, [2.5, 97.5])


def summary(t: pd.DataFrame) -> pd.DataFrame:
    """Per break. Model and buoy are compared on the SAME days (where the buoy has data)."""
    rows = []
    for (bid, name), g in t.groupby(["break_id", "break_name"], sort=False):
        g = g.dropna(subset=["model_hb_raw", "mean_width_m"])
        r = {"break_id": bid, "break": name, "n_overpasses": len(g),
             "era5_node_km": g["node_dist_km"].iloc[0] if len(g) else np.nan,
             "rho_model": _rho(g["model_hb_raw"], g["mean_width_m"]),
             "rho_model_windowed": _rho(g["model_hb_m"], g["mean_width_m"])}
        if "buoy_hb_raw" in g:
            c = g.dropna(subset=["buoy_hb_raw"])
            r["n_with_buoy"] = len(c)
            if len(c) > 20:
                r["rho_model_same_days"] = _rho(c["model_hb_raw"], c["mean_width_m"])
                r["rho_buoy_same_days"] = _rho(c["buoy_hb_raw"], c["mean_width_m"])
                lo, hi = _boot_gap(c["model_hb_raw"], c["buoy_hb_raw"], c["mean_width_m"])
                r["buoy_minus_model"] = r["rho_buoy_same_days"] - r["rho_model_same_days"]
                r["gap_ci_lo"], r["gap_ci_hi"] = lo, hi
        if "tide_coef" in g:
            r["tide_effect_per_m"] = g["tide_coef"].iloc[0]
        r["obs_surfable_pct"] = 100 * g["obs_surfable"].mean()
        r["kappa_matched"] = _kappa(g["model_surfable_m"], g["obs_surfable"])
        rows.append(r)
    return pd.DataFrame(rows).round(3)


def add_rank_residual(t: pd.DataFrame) -> pd.DataFrame:
    """Per break, regress observed-width percentile on model percentile + tide.

    resid      = what the model AND tide can't explain (positive = more surf than expected);
                 this is what the direction figure shows.
    resid_raw  = observed percentile - model percentile (tide not removed), for the tide panel.
    Also sets model_surfable_m: the model threshold matched so model and satellite call the
    same share of days surfable, so kappa measures whether they pick the same days.
    """
    parts = []
    for _, g in t.groupby("break_id", sort=False):
        g = g.copy()
        y = g["mean_width_m"].rank(pct=True)
        x = g["model_hb_raw"].rank(pct=True)
        g["obs_pct"], g["model_pct"] = y, x
        g["resid_raw"] = y - x
        cols = [np.ones(len(g)), x.fillna(x.mean())]
        has_tide = "tide_m" in g and g["tide_m"].notna().mean() > 0.5
        if has_tide:
            cols.append(g["tide_m"].fillna(g["tide_m"].mean()))
        X = np.column_stack(cols)
        beta, *_ = np.linalg.lstsq(X, y.fillna(y.mean()), rcond=None)
        g["resid"] = y - X @ beta
        g["tide_coef"] = round(float(beta[2]), 3) if has_tide else np.nan
        share = g["obs_surfable"].mean()
        thr = g["model_hb_raw"].quantile(1 - share) if 0 < share < 1 else np.inf
        g["model_surfable_m"] = g["model_hb_raw"] >= thr
        parts.append(g)
    return pd.concat(parts)


def _breaks(t):
    return list(dict.fromkeys(zip(t["break_id"], t["break_name"])))


def fig_scatter(t: pd.DataFrame, out: Path):
    bks = _breaks(t)
    fig, axes = plt.subplots(1, len(bks), figsize=(3.1 * len(bks), 3.2), sharey=True)
    for ax, (bid, name), col in zip(np.atleast_1d(axes), bks, SERIES):
        g = t[t["break_id"] == bid]
        ax.scatter(g["model_hb_raw"], g["mean_width_m"], s=14, color=col, alpha=0.55,
                   edgecolor="white", linewidth=0.5)
        rho = spearmanr(g["model_hb_raw"], g["mean_width_m"], nan_policy="omit").statistic
        ax.set_title(f"{name}\nSpearman ρ = {rho:.2f}", fontsize=9.5)
        ax.set_xlabel("Model breaking height (m)")
    np.atleast_1d(axes)[0].set_ylabel("Observed surf-zone width (m)")
    fig.suptitle("Does the offshore model predict what Sentinel-2 saw?", x=0.01, y=1.04, ha="left", color=INK)
    fig.savefig(out / "01_model_vs_observed.png")
    plt.close(fig)


def fig_direction_residual(t: pd.DataFrame, out: Path, bin_deg: int = 15):
    """Mean rank residual by swell direction: the Channel Islands shadow test."""
    bks = _breaks(t)
    fig, axes = plt.subplots(1, len(bks), figsize=(3.1 * len(bks), 3.4),
                             subplot_kw={"projection": "polar"})
    edges = np.arange(0, 361, bin_deg)
    for ax, (bid, name) in zip(np.atleast_1d(axes), bks):
        g = t[t["break_id"] == bid]
        b = pd.cut(g["swell_dir_deg"] % 360, edges, right=False)
        stats = g.groupby(b, observed=True)["resid"].agg(["mean", "count"])
        stats = stats[stats["count"] >= 5]
        centers = np.radians([iv.left + bin_deg / 2 for iv in stats.index])
        colors = [DIV_POS if v > 0.05 else DIV_NEG if v < -0.05 else "#9c9c9c" for v in stats["mean"]]
        ax.bar(centers, np.abs(stats["mean"]), width=np.radians(bin_deg) * 0.9, color=colors,
               edgecolor="white", linewidth=1)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_thetagrids([0, 90, 180, 270], ["N", "E", "S", "W"])
        ax.set_yticklabels([])
        ax.set_title(name, fontsize=9.5, pad=16)
    fig.subplots_adjust(wspace=0.45)
    fig.suptitle("Model error by ERA5 swell direction, after removing tide (bar length = mean rank error)\n"
                 "red = model overcalls the surf · blue = model undercalls · gray = about right",
                 x=0.01, y=1.12, ha="left", fontsize=10, color=INK)
    fig.savefig(out / "02_residual_by_swell_direction.png")
    plt.close(fig)


def fig_monthly(t: pd.DataFrame, out: Path):
    """Seasonal 'when does it work': % of overpasses surfable, model vs observed."""
    bks = _breaks(t)
    fig, axes = plt.subplots(1, len(bks), figsize=(3.1 * len(bks), 3.0), sharey=True)
    months = np.arange(1, 13)
    for ax, (bid, name), col in zip(np.atleast_1d(axes), bks, SERIES):
        g = t[t["break_id"] == bid].groupby("month")
        m = 100 * g["model_surfable_m"].mean().reindex(months)
        o = 100 * g["obs_surfable"].mean().reindex(months)
        ax.plot(months, m, color=INK2, linestyle="--", linewidth=1.6)
        ax.plot(months, o, color=col, marker="o", markersize=4)
        ym, yo = m.iloc[-1], o.iloc[-1]
        if abs(ym - yo) < 9:  # nudge labels apart when the lines end together
            mid = (ym + yo) / 2
            ym, yo = (mid - 5, mid + 5) if ym <= yo else (mid + 5, mid - 5)
        ax.text(12.3, ym, "model", color=INK2, fontsize=8, va="center")
        ax.text(12.3, yo, "observed", color=INK, fontsize=8, va="center")
        ax.set_xticks([1, 4, 7, 10], ["Jan", "Apr", "Jul", "Oct"])
        ax.set_xlim(0.5, 14.5)
        ax.set_ylim(0, 100)
        ax.set_title(name, fontsize=9.5)
    np.atleast_1d(axes)[0].set_ylabel("% of clear overpasses with surf")
    fig.suptitle("When does each break actually work?  (model threshold set to call the same share of days surfable)", x=0.01, y=1.04, ha="left", color=INK)
    fig.savefig(out / "03_seasonality_model_vs_observed.png")
    plt.close(fig)


def fig_wind_tide(t: pd.DataFrame, out: Path):
    """Two confound checks: onshore-wind whitecaps (false foam) and tide."""
    _style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
    order = ["glassy", "offshore", "cross-light", "cross", "onshore"]
    s = t.groupby("wind_class")["resid"].mean().reindex(order)
    a1.bar(["glassy", "offshore", "light\ncross", "cross", "onshore"], s.values, color=[DIV_POS if v > 0 else DIV_NEG for v in s.fillna(0)], width=0.6)
    a1.axhline(0, color=AXIS, linewidth=1)
    a1.set_title("Rank error by wind (positive = more foam than model expects)", fontsize=9.5)
    if "tide_m" in t:
        bins = pd.cut(t["tide_m"], 6)
        s2 = t.groupby(bins, observed=True)["resid_raw"].mean()
        a2.plot([iv.mid for iv in s2.index], s2.values, color=SERIES[0], marker="o", markersize=5)
        a2.axhline(0, color=AXIS, linewidth=1)
        a2.set_xlabel("Tide (m above MLLW)")
        a2.set_title("Rank error by tide (positive = wider surf zone than model expects)", fontsize=9.5)
    fig.savefig(out / "04_confounds_wind_tide.png")
    plt.close(fig)


def run_all(t: pd.DataFrame, out: Path) -> pd.DataFrame:
    _style()
    out.mkdir(parents=True, exist_ok=True)
    t = add_rank_residual(t)
    s = summary(t)
    s.to_csv(out / "summary.csv", index=False)
    t.to_csv(out / "overpasses.csv", index=False)
    fig_scatter(t, out)
    fig_direction_residual(t, out)
    fig_monthly(t, out)
    fig_wind_tide(t, out)
    return s
