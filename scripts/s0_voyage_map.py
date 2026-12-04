"""Voyage map from the per-day header positions, with the case-study days marked."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shipgnss import config
from shipgnss.viz.style import apply_style, PALETTE

CASES = {
    "C1 Trieste berth": ["20250926", "20251004"],
    "C2 departure / Adriatic": ["20251004", "20251005"],
    "C3 equatorial Pacific": ["20251102"],
    "C4 Lyttelton berth": ["20251124"],
    "C5 Southern Ocean": ["20251201"],
    "C6 Ross Sea ice": ["20251210", "20260114"],
}

apply_style()
v = pd.read_csv(config.TABLES / "voyage_index.csv", dtype={"day": str})
v = v[np.isfinite(v.lat)]
lon = np.where(v.lon < 0, v.lon + 360, v.lon)  # Pacific-centred
fig, ax = plt.subplots(figsize=(10, 5.6), layout="constrained")
lon_l, lat_l = lon.astype(float).copy(), v.lat.to_numpy(float).copy()
jump = np.r_[False, np.abs(np.diff(lon_l)) > 180]
lon_l[jump] = np.nan  # break the line where longitude wraps (Gibraltar)
ax.plot(lon_l, lat_l, color=PALETTE["muted"], lw=1.5, zorder=1, label="Daily start positions")
for i, (name, days) in enumerate(CASES.items()):
    sel = v.day.isin(days)
    ax.scatter(lon[sel], v.lat[sel], s=70, color=PALETTE["series"][i % len(PALETTE["series"])],
               edgecolors=PALETTE["surface"], linewidths=1.5, zorder=3, label=name)
ax.set_xlabel("Longitude (°E, Pacific-centred)")
ax.set_ylabel("Latitude (°)")
ax.set_title("R/V Laura Bassi 2025/26: 216 days, Trieste → Ross Sea → Trieste", loc="left")
ax.set_xticks(range(0, 361, 60))
ax.set_xticklabels([f"{t if t <= 180 else t - 360}" for t in range(0, 361, 60)])
ax.legend(loc="lower left", fontsize=9, ncol=2)
fig.savefig(config.FIGURES / "s0_voyage_map.png", dpi=200)
print("saved")
