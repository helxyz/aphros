"""Load study configuration and build per-break geometry."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from pyproj import Transformer

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "breaks.yaml"


@dataclass
class Break:
    id: str
    name: str
    type: str
    lat: float
    lon: float
    shore_normal_deg: float
    swell_window_deg: tuple[float, float]
    offshore_wind_from_deg: float
    cdip_buoy: str
    tide_station: str
    extra: dict = field(default_factory=dict)

    # ---- local metric frame -------------------------------------------------
    # x = alongshore (m, positive to the right when looking out to sea)
    # y = cross-shore (m, positive seaward)
    def _transformers(self):
        aeqd = f"+proj=aeqd +lat_0={self.lat} +lon_0={self.lon} +units=m +datum=WGS84"
        fwd = Transformer.from_crs("EPSG:4326", aeqd, always_xy=True)
        inv = Transformer.from_crs(aeqd, "EPSG:4326", always_xy=True)
        return fwd, inv

    def local_to_lonlat(self, x_along: float, y_cross: float) -> tuple[float, float]:
        th = math.radians(self.shore_normal_deg)
        # seaward unit vector n (east, north); alongshore unit vector t = n rotated +90 deg clockwise
        n = (math.sin(th), math.cos(th))
        t = (math.cos(th), -math.sin(th))
        e = x_along * t[0] + y_cross * n[0]
        nn = x_along * t[1] + y_cross * n[1]
        _, inv = self._transformers()
        return inv.transform(e, nn)

    def aoi_polygon(self, alongshore_m: float, landward_m: float, seaward_m: float):
        """Rectangle (list of [lon, lat]) aligned with the shoreline."""
        h = alongshore_m / 2
        corners = [(-h, -landward_m), (h, -landward_m), (h, seaward_m), (-h, seaward_m), (-h, -landward_m)]
        return [list(self.local_to_lonlat(x, y)) for x, y in corners]


def load_config(path: str | Path | None = None) -> dict:
    with open(path or DEFAULT_CONFIG) as f:
        cfg = yaml.safe_load(f)
    known = set(Break.__dataclass_fields__) - {"extra"}
    breaks = []
    for b in cfg["breaks"]:
        core = {k: v for k, v in b.items() if k in known}
        core["swell_window_deg"] = tuple(core["swell_window_deg"])
        core["cdip_buoy"] = ",".join(c.strip().zfill(3) for c in str(core["cdip_buoy"]).split(","))
        core["tide_station"] = str(core["tide_station"])
        breaks.append(Break(**core, extra={k: v for k, v in b.items() if k not in known}))
    cfg["breaks"] = breaks
    return cfg


def aoi_for(brk: Break, cfg: dict) -> dict:
    """Box size for one break: the shared `aoi:` block, overridden by an `aoi:` under the break."""
    return {**cfg["aoi"], **(brk.extra.get("aoi") or {})}
