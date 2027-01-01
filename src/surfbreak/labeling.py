"""Hand-labelling kit: pick scenes, fetch images, write a keyboard-driven labelling page.

    python run.py label --project YOUR_PROJECT            # builds data/labels/label.html
    open data/labels/label.html                           # label in the browser, download CSV

Scenes are sampled per break across the whole range of measured surf-zone widths (so flat,
small and big days all get labels), excluding QC-dropped scenes. The first `shared` scenes per
break form an agreement set for comparing labellers.

Scenes are shown in true colour by default. The red foam overlay is one key away, but labelling
from it would bias the labels toward the detector's own output.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import requests

SIZE = {"1": "flat", "2": "small", "3": "good-size"}
QUALITY = {"q": "clean", "w": "ok", "e": "messy"}


def sample_scenes(obs: pd.DataFrame, per_break: int = 40, shared: int = 10, seed: int = 7) -> pd.DataFrame:
    rows = []
    for bid, g in obs.groupby("break_id", sort=False):
        g = g.copy()
        g["bin"] = pd.qcut(g["mean_width_m"].rank(method="first"), 5, labels=False)  # 5 size bins
        take = (g.groupby("bin", group_keys=False)
                 .apply(lambda b: b.sample(min(len(b), -(-per_break // 5)), random_state=seed)))
        take = take.sample(frac=1, random_state=seed).head(per_break)  # shuffle so sizes are mixed
        take["agreement_set"] = [i < shared for i in range(len(take))]
        rows.append(take)
    out = pd.concat(rows, ignore_index=True)
    # Interleave breaks so a labelling session isn't 40 Rincons in a row.
    out["k"] = out.groupby("break_id").cumcount()
    return out.sort_values(["k", "break_id"]).drop(columns=["k", "bin"], errors="ignore").reset_index(drop=True)


def fetch_images(scenes: pd.DataFrame, cfg: dict, out_dir: Path, dim: int = 420,
                 buffer_m: float = 200) -> pd.DataFrame:
    """Download a true-colour and a foam-overlay image per scene (EE thumbnail links expire)."""
    import ee
    from . import whitewater_gee as wg
    from .config import aoi_for

    img_dir = out_dir / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    brks = {b.id: b for b in cfg["breaks"]}
    ok = []
    for i, r in scenes.iterrows():
        brk = brks[r["break_id"]]
        stem = f"{r['break_id']}_{str(r['image_id'])[:15]}"
        rgb_p, ovl_p = img_dir / f"{stem}_rgb.png", img_dir / f"{stem}_foam.png"
        try:
            if not rgb_p.exists():
                region = wg._aoi(brk, aoi_for(brk, cfg)).buffer(buffer_m)
                img = ee.Image(f"{wg.S2}/{r['image_id']}")
                url = img.visualize(bands=["B4", "B3", "B2"], min=0, max=2500).getThumbURL(
                    {"region": region, "dimensions": dim})
                rgb_p.write_bytes(requests.get(url, timeout=120).content)
            if not ovl_p.exists():
                url = wg.foam_overlay_thumbnails(brk, cfg, [r["image_id"]], dim=dim, buffer_m=buffer_m)[r["image_id"]]
                ovl_p.write_bytes(requests.get(url, timeout=120).content)
            ok.append(i)
            print(f"  {len(ok)}/{len(scenes)} {stem}", flush=True)
        except Exception as ex:  # skip a bad scene, keep going
            print(f"  skipped {stem}: {ex}", flush=True)
    s = scenes.loc[ok].copy()
    s["rgb"] = [f"img/{r['break_id']}_{str(r['image_id'])[:15]}_rgb.png" for _, r in s.iterrows()]
    s["foam"] = [f"img/{r['break_id']}_{str(r['image_id'])[:15]}_foam.png" for _, r in s.iterrows()]
    return s


def write_page(scenes: pd.DataFrame, cfg: dict, out_dir: Path) -> Path:
    names = {b.id: b.name for b in cfg["breaks"]}
    items = [{
        "id": f"{r['break_id']}|{r['image_id']}", "break_id": r["break_id"], "break": names[r["break_id"]],
        "image_id": str(r["image_id"]), "date": pd.Timestamp(r["time"]).strftime("%Y-%m-%d"),
        "rgb": r["rgb"], "foam": r["foam"], "agreement_set": bool(r["agreement_set"]),
    } for _, r in scenes.iterrows()]
    scenes.drop(columns=["rgb", "foam"]).to_csv(out_dir / "scenes.csv", index=False)
    html = PAGE.replace("__ITEMS__", json.dumps(items)).replace("__SIZE__", json.dumps(SIZE)) \
               .replace("__QUALITY__", json.dumps(QUALITY))
    p = out_dir / "label.html"
    p.write_text(html, encoding="utf-8")
    return p


def load_labels(label_dir: Path) -> pd.DataFrame:
    """All downloaded label CSVs (labels_<name>.csv), stacked, with a `labeler` column."""
    frames = []
    for f in sorted(label_dir.glob("labels_*.csv")):
        d = pd.read_csv(f, dtype={"image_id": str})
        d["labeler"] = f.stem.removeprefix("labels_")
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Surfbreak labelling</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { --ink:#191919; --ink2:#666; --line:#e2e2e2; --accent:#257de0; --bg:#fafaf8; }
  * { box-sizing: border-box; }
  body { margin:0; font:15px/1.45 -apple-system, system-ui, sans-serif; color:var(--ink); background:var(--bg); }
  header { display:flex; gap:16px; align-items:center; padding:12px 20px; border-bottom:1px solid var(--line); background:#fff; }
  header h1 { font-size:16px; margin:0; font-weight:600; }
  .bar { flex:1; height:6px; background:var(--line); border-radius:3px; overflow:hidden; }
  .bar > div { height:100%; background:var(--accent); width:0; transition:width .2s; }
  input[type=text] { font:inherit; padding:6px 8px; border:1px solid var(--line); border-radius:6px; width:150px; }
  button { font:inherit; padding:6px 12px; border:1px solid var(--line); border-radius:6px; background:#fff; cursor:pointer; }
  button.primary { background:var(--accent); color:#fff; border-color:var(--accent); }
  main { display:grid; grid-template-columns: minmax(0,1fr) 320px; gap:20px; padding:20px; max-width:1180px; margin:0 auto; }
  .stage { background:#fff; border:1px solid var(--line); border-radius:10px; padding:14px; }
  .meta { display:flex; justify-content:space-between; color:var(--ink2); font-size:13px; margin-bottom:8px; }
  .meta b { color:var(--ink); }
  .stage img { width:100%; border-radius:6px; display:block; image-rendering:pixelated; }
  .toggle { font-size:13px; color:var(--ink2); margin-top:8px; }
  .panel { background:#fff; border:1px solid var(--line); border-radius:10px; padding:16px; align-self:start; }
  .group { margin-bottom:18px; }
  .group h2 { font-size:13px; text-transform:uppercase; letter-spacing:.04em; color:var(--ink2); margin:0 0 8px; }
  .opt { display:flex; align-items:center; gap:10px; width:100%; text-align:left; margin-bottom:6px; padding:8px 10px; }
  .opt kbd { font:600 12px ui-monospace, monospace; border:1px solid var(--line); border-radius:4px; padding:1px 6px; color:var(--ink2); }
  .opt.on { border-color:var(--accent); background:#eef5fd; }
  .opt small { color:var(--ink2); display:block; font-size:12px; }
  .help { font-size:12.5px; color:var(--ink2); border-top:1px solid var(--line); padding-top:12px; }
  .done { text-align:center; padding:60px 20px; }
</style></head>
<body>
<header>
  <h1>Surfbreak labelling</h1>
  <div class="bar"><div id="prog"></div></div>
  <span id="count" style="color:var(--ink2);font-size:13px"></span>
  <input id="who" type="text" placeholder="Labeller name" aria-label="Labeller name">
  <label style="font-size:13px;color:var(--ink2)"><input id="agreeOnly" type="checkbox"> agreement set only</label>
  <button class="primary" id="dl">Download CSV</button>
</header>
<main>
  <section class="stage" id="stage"></section>
  <aside class="panel">
    <div class="group"><h2>Size</h2><div id="size"></div></div>
    <div class="group"><h2>Quality</h2><div id="quality"></div></div>
    <div class="group"><h2>Other</h2>
      <button class="opt" data-k="x"><kbd>X</kbd><span>Can't tell<small>cloud, haze, glint, image problem</small></span></button>
    </div>
    <div class="help">
      <b>F</b> show/hide detected foam (red) · <b>←</b> <b>→</b> previous / next<br>
      A scene moves on once it has a size and a quality (or <b>X</b>). Labels are saved in this browser automatically; <b>Download CSV</b> exports them at any time.
    </div>
  </aside>
</main>
<script>
const ITEMS = __ITEMS__, SIZE = __SIZE__, QUALITY = __QUALITY__;
const HINT = { flat:"no breaking, or only shorebreak", small:"thin, broken foam lines", "good-size":"wide surf zone, several lines",
               clean:"neat parallel lines, smooth water", ok:"some texture, lines mostly intact", messy:"scattered whitecaps, broken lines, chop" };
const KEY = "surfbreak-labels-v1";
let store = {}; try { store = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
let who = ""; try { who = localStorage.getItem(KEY + "-who") || ""; } catch (e) {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(store)); } catch (e) {} };
let i = 0, showFoam = false;
const list = () => document.getElementById("agreeOnly").checked ? ITEMS.filter(x => x.agreement_set) : ITEMS;
const firstOpen = () => { const L = list(); const k = L.findIndex(x => !complete(store[x.id])); return k < 0 ? 0 : k; };
const complete = l => l && (l.cant_tell || (l.size && l.quality));

function opts(el, map, field) {
  el.innerHTML = Object.entries(map).map(([k, v]) =>
    `<button class="opt" data-k="${k}" data-f="${field}" data-v="${v}"><kbd>${k.toUpperCase()}</kbd><span>${v}<small>${HINT[v]}</small></span></button>`).join("");
}
opts(document.getElementById("size"), SIZE, "size");
opts(document.getElementById("quality"), QUALITY, "quality");

function render() {
  const L = list(), n = L.length, done = L.filter(x => complete(store[x.id])).length;
  document.getElementById("prog").style.width = (100 * done / Math.max(n, 1)) + "%";
  document.getElementById("count").textContent = `${done} / ${n} labelled`;
  const st = document.getElementById("stage");
  if (!n) { st.innerHTML = '<div class="done">No scenes.</div>'; return; }
  if (i >= n) { st.innerHTML = `<div class="done"><h2>All ${n} labelled.</h2><p>Press <b>Download CSV</b>.</p></div>`; return; }
  const it = L[i], lab = store[it.id] || {};
  st.innerHTML = `<div class="meta"><span><b>${it.break}</b> · ${it.date}${it.agreement_set ? " · agreement set" : ""}</span><span>${i + 1} of ${n}</span></div>
    <img src="${showFoam ? it.foam : it.rgb}" alt="${it.break} on ${it.date}, ${showFoam ? "detected foam in red" : "true colour"}">
    <div class="toggle">${showFoam ? "Showing detected foam (red) — press F for true colour" : "True colour — press F to see detected foam"}</div>`;
  document.querySelectorAll(".opt").forEach(b => {
    const on = b.dataset.k === "x" ? !!lab.cant_tell : lab[b.dataset.f] === b.dataset.v;
    b.classList.toggle("on", on);
  });
}

function set(k) {
  const L = list(); if (i >= L.length) return;
  const it = L[i], lab = store[it.id] || { break_id: it.break_id, image_id: it.image_id, date: it.date };
  if (k === "x") { lab.cant_tell = !lab.cant_tell; }
  else if (SIZE[k]) { lab.size = SIZE[k]; lab.cant_tell = false; }
  else if (QUALITY[k]) { lab.quality = QUALITY[k]; lab.cant_tell = false; }
  lab.t = new Date().toISOString(); store[it.id] = lab; save();
  if (complete(lab)) { i++; showFoam = false; }
  render();
}

document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT") return;
  const k = e.key.toLowerCase();
  if (k === "arrowright") { i = Math.min(i + 1, list().length); showFoam = false; render(); }
  else if (k === "arrowleft") { i = Math.max(i - 1, 0); showFoam = false; render(); }
  else if (k === "f") { showFoam = !showFoam; render(); }
  else if (SIZE[k] || QUALITY[k] || k === "x") set(k);
});
document.querySelectorAll(".panel").forEach(p => p.addEventListener("click", e => {
  const b = e.target.closest(".opt"); if (b) set(b.dataset.k);
}));
const whoEl = document.getElementById("who"); whoEl.value = who;
whoEl.addEventListener("input", () => { who = whoEl.value.trim(); try { localStorage.setItem(KEY + "-who", who); } catch (e) {} });
document.getElementById("agreeOnly").addEventListener("change", () => { i = firstOpen(); render(); });
document.getElementById("dl").addEventListener("click", () => {
  const rows = [["break_id", "image_id", "date", "size", "quality", "cant_tell", "labelled_at"]];
  ITEMS.forEach(it => { const l = store[it.id]; if (l) rows.push([it.break_id, it.image_id, it.date, l.size || "", l.quality || "", l.cant_tell ? 1 : 0, l.t || ""]); });
  const csv = rows.map(r => r.map(v => `"${String(v).replace(/"/g, '""')}"`).join(",")).join("\n");
  const name = (who || "me").toLowerCase().replace(/[^a-z0-9]+/g, "-");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  a.download = `labels_${name}.csv`; a.click();
});
i = firstOpen(); render();
</script>
</body></html>
"""
