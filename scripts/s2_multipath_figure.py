"""Figure: low-elevation code multipath vs ERA5 wave height, moored vs under way."""
import matplotlib.pyplot as plt
import pandas as pd

from shipgnss import config
from shipgnss.viz.style import PALETTE, apply_style

apply_style()
days = pd.read_csv(config.TABLES / "s2_multipath_days.csv", dtype={"day": str})
conf = pd.read_csv(config.TABLES / "s2_multipath_confound_20251004.csv")
c = conf[conf.el == "5-15"].set_index("state")

pts = [("Trieste, moored (Oct 4)", c.loc["moored", "swh_m"], c.loc["moored", "mp1_rms"], "moored"),
       ("Gulf of Trieste, under way (Oct 4)", c.loc["underway", "swh_m"], c.loc["underway", "mp1_rms"], "underway")]
for _, r in days.iterrows():
    if r.day == "20250926":
        pts.append(("Trieste, moored (Sep 26)", r.swh_m, r.mp1_rms_5_15, "moored"))
    elif r.day != "20260114":
        pts.append((f"{r.label}, under way", r.swh_m, r.mp1_rms_5_15, "underway"))
    else:
        pts.append(("Ross Sea, in ice (35 % moving)", r.swh_m, r.mp1_rms_5_15, "ice"))

style = {"moored": dict(color=PALETTE["series"][1], marker="s"),
         "underway": dict(color=PALETTE["series"][0], marker="o"),
         "ice": dict(color=PALETTE["series"][2], marker="D")}
fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
uw = sorted([p for p in pts if p[3] == "underway"], key=lambda p: p[1])
ax.plot([p[1] for p in uw], [p[2] for p in uw], color=PALETTE["series"][0], lw=1.5, zorder=1)
seen = set()
for name, x, y, kind in pts:
    lab = {"moored": "Moored", "underway": "Under way (~12 kn)", "ice": "In sea ice"}[kind]
    ax.scatter(x, y, s=80, edgecolors=PALETTE["surface"], linewidths=1.5, zorder=3,
               label=None if kind in seen else lab, **style[kind])
    seen.add(kind)
    off = (7, -14) if "Sep 26" in name else (7, 4)
    ax.annotate(name, (x, y), xytext=off, textcoords="offset points", fontsize=9, color=PALETTE["ink2"])
ax.set_xlabel("ERA5 significant wave height along the track (m)")
ax.set_ylabel("L1 code multipath RMS, 5-15° elevation (m)")
ax.set_title("Calm water mirrors, rough water scatters: low-elevation multipath vs sea state", loc="left")
ax.set_ylim(0, 2.6)
ax.set_xlim(0, 3.2)
ax.legend(loc="upper right")
fig.savefig(config.FIGURES / "s2_multipath_vs_seastate.png", dpi=200)
print("saved")
