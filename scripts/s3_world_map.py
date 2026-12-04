"""Voyage track over a world map (Robinson, centred at 100 W so the route never crosses the map edge)."""
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shipgnss import config
from shipgnss.viz.style import PALETTE, apply_style

CASES = [
    ("C1 Trieste berth", "20250926", (6, 8)),
    ("C2 Adriatic", "20251005", (8, -14)),
    ("C3 equatorial Pacific", "20251102", (8, -4)),
    ("C4 Lyttelton berth", "20251124", (8, 4)),
    ("C5 Southern Ocean", "20251201", (8, -4)),
    ("C6 Ross Sea ice", "20251210", (-120, -16)),
]


def track_points():
    """Daily header positions, densified with any cached 5 s ship tracks (every 10 min)."""
    v = pd.read_csv(config.TABLES / "voyage_index.csv", dtype={"day": str})
    v = v[np.isfinite(v.lat) & (np.abs(v.h) < 1000)]       # drop one corrupt header (h = -40 km)
    pts = [v[["day", "lat", "lon"]].assign(t=v.day.astype(float))]
    for p in sorted((config.CACHE / "laura_bassi").glob("*/track_5s.parquet")):
        tr = pd.read_parquet(p).iloc[::120]
        day = p.parent.name
        frac = (tr.gpst - tr.gpst.iloc[0]) / 86400.0
        pts.append(pd.DataFrame({"day": day, "lat": tr.lat, "lon": tr.lon, "t": float(day) + frac * 0.99}))
    d = pd.concat(pts).sort_values("t").reset_index(drop=True)
    return d, v


def main():
    apply_style()
    d, v = track_points()
    proj = ccrs.Robinson(central_longitude=-100)
    fig = plt.figure(figsize=(13, 7.2), layout="constrained")
    ax = plt.axes(projection=proj)
    ax.set_global()
    ax.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor="#E8EFF1", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#D9D6CC", edgecolor="#B8B3A6", lw=0.5, zorder=1)
    ax.gridlines(color=PALETTE["grid"], lw=0.6, xlocs=range(-180, 181, 60), ylocs=range(-60, 61, 30))
    ax.plot(d.lon, d.lat, transform=ccrs.Geodetic(), color=PALETTE["series"][0], lw=2.2, zorder=3,
            label="Ship track, 26 Sep 2025 – 29 Apr 2026")
    for i, (name, day, off) in enumerate(CASES):
        r = v[v.day == day].iloc[0]
        ax.scatter(r.lon, r.lat, transform=ccrs.PlateCarree(), s=90, zorder=5,
                   color=PALETTE["series"][1], edgecolors=PALETTE["surface"], linewidths=1.6,
                   label="Case-study days" if i == 0 else None)
        ax.annotate(name, xy=(r.lon, r.lat), xycoords=ccrs.PlateCarree()._as_mpl_transform(ax),
                    xytext=off, textcoords="offset points", fontsize=11, color=PALETTE["ink"],
                    bbox=dict(boxstyle="round,pad=0.2", fc="#FCFCFBDD", ec="none"))
    ax.set_title("R/V Laura Bassi 2025/26: Trieste → Panama → New Zealand → Ross Sea → Cape Horn → Trieste",
                 loc="left", fontsize=13)
    ax.legend(loc="lower left", fontsize=11, framealpha=0.9)
    fig.savefig(config.FIGURES / "s3_world_map.png", dpi=200)
    (config.FIGURES / "slides").mkdir(exist_ok=True)
    fig.savefig(config.FIGURES / "slides" / "slide_world_map.png", dpi=200)
    print("saved")


if __name__ == "__main__":
    main()
