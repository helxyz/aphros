"""Interactive Leaflet map: each break's analysis box, the ERA5 node it was rated from, and its scores."""
from __future__ import annotations

from pathlib import Path

import folium
import pandas as pd

from .config import aoi_for
from .analysis import DIV_NEG, DIV_POS, INK


def _score_table(k, gain) -> str:
    if k is None:
        return ""
    return f"""<div style="margin-top:8px">
      <b>How well each one predicted the surf</b><br>
      <span style="color:#666">0 = no better than guessing, 1 = perfect. Tested on years the model never saw.</span>
      <table style="margin-top:4px;border-collapse:collapse">
        <tr><td>Standard surf forecast</td><td align=right>{k['rho_baseline']:.2f}</td></tr>
        <tr><td>Nearest buoy</td><td align=right>{k['rho_buoy']:.2f}</td></tr>
        <tr><td><b>Learned model</b></td><td align=right><b>{k['rho_ridge']:.2f}</b></td></tr>
        <tr><td>Improvement</td><td align=right>{gain:+.2f}</td></tr>
      </table></div>"""


def _agreement_color(kappa: float) -> str:
    if pd.isna(kappa):
        return "#9c9c9c"
    return DIV_POS if kappa >= 0.4 else DIV_NEG if kappa < 0.2 else "#9c9c9c"


# learned-model gain over the raw forecast (held-out Spearman rho): one hue, light -> dark
GAIN_STEPS = [(0.20, "#1f5fb0", "a lot better"),
              (0.08, "#5b9be6", "clearly better"),
              (-9.0, "#b5d2f4", "slightly better")]


def _gain_color(g: float) -> str:
    if pd.isna(g):
        return "#9c9c9c"
    return next(c for lo, c, _ in GAIN_STEPS if g >= lo)


def build(cfg: dict, summary: pd.DataFrame, overpasses: pd.DataFrame, out_html: Path,
          scores: pd.DataFrame | None = None):
    """If `scores` (outputs/train/scores.csv) is given, colour each break by how much the learned
    model beats the raw forecast; otherwise by forecast-vs-satellite agreement (kappa)."""
    m = folium.Map(location=[33.6, -118.3], zoom_start=8, tiles="OpenStreetMap")
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery", name="Satellite").add_to(m)
    s = summary.set_index("break_id")
    sc = scores.set_index("break_id") if scores is not None and not scores.empty else None
    for brk in cfg["breaks"]:
        if brk.id not in s.index:
            continue
        r = s.loc[brk.id]
        if sc is not None and brk.id in sc.index:
            k = sc.loc[brk.id]
            gain = k["rho_ridge"] - k["rho_baseline"]
            col = _gain_color(gain)
        else:
            k, gain = None, float("nan")
            col = _agreement_color(r.get("kappa_matched"))
        a = aoi_for(brk, cfg)
        poly = [[lat, lon] for lon, lat in brk.aoi_polygon(a["alongshore_m"], a["landward_m"], a["seaward_m"])]
        folium.Polygon(poly, color=col, weight=2, fill=True, fill_opacity=0.25,
                       tooltip=f"{brk.name} analysis box").add_to(m)
        g = overpasses[overpasses["break_id"] == brk.id]
        if {"node_lat", "node_lon"} <= set(g.columns) and g["node_lat"].notna().any():
            nl, nn = g["node_lat"].dropna().iloc[0], g["node_lon"].dropna().iloc[0]
            folium.PolyLine([[brk.lat, brk.lon], [nl, nn]], color=INK, weight=1, dash_array="4 4").add_to(m)
            folium.CircleMarker([nl, nn], radius=4, color=INK, fill=True,
                                tooltip=f"ERA5 node used for {brk.name}").add_to(m)
        if k is not None:   # plain-language popup
            te = r.get("tide_effect_per_m", float("nan"))
            tide_txt = ("Surf gets noticeably smaller as the tide rises." if te <= -0.15 else
                        "Surf gets a little smaller as the tide rises." if te <= -0.05 else
                        "Tide makes little difference here.")
            html = f"""
        <div style="font-family:system-ui;font-size:12.5px;color:{INK};min-width:240px">
          <b style="font-size:14px">{brk.name}</b><br><span style="color:#666">{brk.type}</span>
          {_score_table(k, gain)}
          <div style="margin-top:8px;color:#444">{tide_txt}<br>
          Checked against {int(r['n_overpasses'])} cloud-free satellite images.<br>
          The standard forecast comes from a point {r['era5_node_km']:.0f} km offshore (dashed line).</div></div>"""
        else:
            html = f"""
        <div style="font-family:system-ui;font-size:12px;color:{INK};min-width:220px">
          <b style="font-size:13px">{brk.name}</b><br><span style="color:#666">{brk.type}</span>
          <table style="margin-top:6px;border-collapse:collapse">
            <tr><td>Clear overpasses</td><td align=right>{int(r['n_overpasses'])}</td></tr>
            <tr><td>ERA5 node distance</td><td align=right>{r['era5_node_km']:.0f} km</td></tr>
            <tr><td>Rank corr. (model)</td><td align=right>{r['rho_model']:.2f}</td></tr>
            <tr><td>Same days: model / buoy</td><td align=right>{r.get('rho_model_same_days', float('nan')):.2f} / {r.get('rho_buoy_same_days', float('nan')):.2f}</td></tr>
            <tr><td>Tide effect (per m)</td><td align=right>{r.get('tide_effect_per_m', float('nan')):+.2f}</td></tr>
            <tr><td>Agreement (κ, matched)</td><td align=right>{r['kappa_matched']:.2f}</td></tr>
          </table></div>"""
        folium.CircleMarker([brk.lat, brk.lon], radius=8, color="white", weight=2, fill=True,
                            fill_color=col, fill_opacity=1, popup=folium.Popup(html, max_width=300),
                            tooltip=None if pd.notna(gain) else brk.name).add_to(m)
        if pd.notna(gain):   # direct label: the headline number next to each break
            folium.Marker([brk.lat, brk.lon], icon=folium.DivIcon(
                icon_size=(150, 20), icon_anchor=(-12, 9),
                html=f'<div style="font:600 12px system-ui;color:{INK};text-shadow:0 0 3px #fff,0 0 3px #fff;'
                     f'white-space:nowrap">{brk.name.split(" (")[0]} {gain:+.2f}</div>')).add_to(m)
    if sc is not None:
        rows = "".join(f'<span style="color:{c}">●</span> {lab}<br>' for _, c, lab in GAIN_STEPS)
        legend = f"""<div style="position:fixed;bottom:18px;left:18px;z-index:999;background:white;padding:8px 10px;
      border-radius:6px;font:12px system-ui;color:{INK};box-shadow:0 1px 4px rgba(0,0,0,.2);max-width:270px">
      <b>How much better the learned model predicts the surf than a standard forecast</b><br>
      <span style="color:#666">Checked against 9 years of satellite images of each break</span><br>
      {rows}<span style="color:#666">Number = improvement in prediction score (0–1 scale).<br>
      Dashed line → the offshore point the forecast comes from. Click a break for details.</span></div>"""
    else:
        legend = None
    legend = legend or f"""<div style="position:fixed;bottom:18px;left:18px;z-index:999;background:white;padding:8px 10px;
      border-radius:6px;font:12px system-ui;color:{INK};box-shadow:0 1px 4px rgba(0,0,0,.2)">
      <b>Model vs. Sentinel-2 agreement</b><br>
      <span style="color:{DIV_POS}">●</span> good (κ ≥ 0.4)&nbsp;
      <span style="color:#9c9c9c">●</span> fair&nbsp; <span style="color:{DIV_NEG}">●</span> poor (κ &lt; 0.2)<br>
      <span style="color:#666">dashed line → offshore model node</span></div>"""
    m.get_root().html.add_child(folium.Element(legend))
    folium.LayerControl().add_to(m)
    m.save(str(out_html))
