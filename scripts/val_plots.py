"""Sanity plots: data/figures/val_*.png"""
import glob, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shipgnss.validation import tide, landgnss

os.makedirs("data/figures", exist_ok=True)
# --- tide
th = tide.load_trieste_hourly("2025-09-24", "2025-10-06")
fig, ax = plt.subplots(2, 1, figsize=(10, 6))
ax[0].plot(th.utc, th.h_tgzero_m, label="Trieste Molo Sartorio (hourly, CNR-ISMAR)", color="k")
for code, lab in [("VE19", "Venice (ISPRA, 1 min)"), ("baka", "Bakar (1 min)")]:
    d = tide.load_ioc(glob.glob(f"data/raw/tide/ioc_{code}_2025-09-25*.json")[0])
    ax[0].plot(d.utc, d.level_m - d.level_m[(d.utc >= "2025-09-26") & (d.utc < "2025-09-27")].mean() + th.h_tgzero_m[(th.utc >= "2025-09-26") & (th.utc < "2025-09-27")].mean(), lw=.6, label=lab + ", mean-aligned")
ax[0].axvspan(pd.Timestamp("2025-09-26 08:36"), pd.Timestamp("2025-10-04"), color="C1", alpha=.1)
ax[0].set_ylabel("sea level [m above TG zero]"); ax[0].legend(fontsize=7); ax[0].set_title("Tide, 2025-09-24..10-06 (UTC); shading = ship at berth")
s = th[(th.utc >= "2025-09-25") & (th.utc < "2025-09-28")]
ax[1].plot(s.utc, s.h_tgzero_m, "ko-", ms=3); ax[1].set_ylabel("m"); ax[1].set_title("Trieste, Sep 25-27 (hourly)")
plt.tight_layout(); plt.savefig("data/figures/val_tide.png", dpi=130); plt.close()
# --- ERA5
fig, ax = plt.subplots(2, 1, figsize=(10, 6))
e = pd.read_csv("data/raw/era5/era5_C1_trieste_berth.csv", parse_dates=["utc"])
ax[0].plot(e.utc, e.tcwv, label="ERA5 tcwv at berth cell (zsfc %.0f m)" % e.zsfc.mean() if "zsfc" in e else "ERA5 tcwv at berth")
rs = pd.read_csv("data/raw/radiosonde/pwv_udine_rivolto.csv", parse_dates=["launch_utc"])
ax[0].plot(rs.launch_utc, rs.pwv_mm, "r^", label="Udine/Rivolto radiosonde PWV")
ax[0].set_ylabel("PWV [mm]"); ax[0].legend(fontsize=8); ax[0].set_title("Trieste berth: ERA5 tcwv vs radiosonde")
ax[1].plot(e.utc, e.swh, label="swh [m]"); ax[1].plot(e.utc, e.mwp, label="mean wave period [s]"); ax[1].legend(); ax[1].set_title("ERA5 waves (nearest ocean cell)")
plt.tight_layout(); plt.savefig("data/figures/val_era5.png", dpi=130); plt.close()
# --- ZTD
z = landgnss.load_epn_tro(sorted(glob.glob("data/raw/landgnss/tropo/EUR0OPSFIN_*_07D.TRO")), sites={"BSVZ", "PORE", "MEDI", "GRAZ", "RIVO", "VEN1"})
fig, ax = plt.subplots(figsize=(10, 4))
for s, g in z.groupby("site"):
    ax.plot(g.utc, g.ztd_mm, label=s, lw=1)
ax.set_ylabel("ZTD [mm] (at station height)"); ax.legend(fontsize=7, ncol=3); ax.set_title("EPN combined final ZTD near Trieste")
plt.tight_layout(); plt.savefig("data/figures/val_ztd.png", dpi=130); plt.close()
print("ok")
