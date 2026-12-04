"""Sea-surface height from the ship (Roggenbuck & Reinking 2019 approach), validated by the tide gauge.

    h_water(t) = h_ARP(t) [PPP, ellipsoidal] + PCO_up(band) - RH(t) [GNSS-IR, water cluster]
    H_water    = h_water - N_EGM96                       (orthometric)
Compared with the CNR-ISMAR Trieste gauge expressed in the IGM national levelling datum
(h_IGM = h_gauge_zero - 1.662 m). The mean difference is a datum tie (EGM96 geoid vs IGM 1942 datum
+ mean dynamic topography), not an error of either; the scatter and the tidal correlation are the test.
Both GNSS inputs come from the same receiver: the tide gauge is the only accuracy reference here.
"""
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shipgnss import config
from shipgnss.core.geoid import undulation
from shipgnss.timeutil import utc_from_gpst
from shipgnss.validation.tide import load_trieste_hourly
from shipgnss.viz.style import PALETTE, apply_style

PCO_UP = {"1": 0.0547, "5": 0.0579}
DAYS = ["20250926", "20250927"]

arcs = pd.read_csv(config.TABLES / "s3_tide_test_arcs.csv", dtype={"day": str, "band": str})
w = arcs[arcs.qc_far.astype(bool) & arcs.az.between(98, 138) & arcs.day.isin(DAYS)].copy()
w = w[np.abs(w.rh_far - np.median(w.rh_far)) < 1.5]
tide = load_trieste_hourly("2025-09-25", "2025-10-06")

rows = []
for day in DAYS:
    r = pickle.load(open(config.CACHE / "ppp" / f"ship_{day}_5s.pkl", "rb"))
    tr = r.traj
    t, h = np.asarray(tr.gpst), np.asarray(tr.h)
    ok = t >= t[0] + 2 * 3600          # PPP convergence
    t, h = t[ok], h[ok]
    lat, lon = float(np.median(np.asarray(tr.lat)[ok])), float(np.median(np.asarray(tr.lon)[ok]))
    n_geoid = float(undulation(lat, lon)[0])
    g = w[(w.day == day) & (w.t_mid >= t[0]) & (w.t_mid <= t[-1])]
    # PPP height averaged over each arc's span (arc ~5-20 min)
    for _, a in g.iterrows():
        m = (t >= a.t_start) & (t <= a.t_end)
        if m.sum() < 10:
            continue
        h_arp = float(np.mean(h[m]))
        h_ws = h_arp + PCO_UP[a.band] - a.rh_far
        rows.append(dict(day=day, t_mid=a.t_mid, band=a.band, rh=a.rh_far, h_arp=h_arp, h_water_ell=h_ws,
                         H_water=h_ws - n_geoid, N=n_geoid,
                         tide_igm=float(np.interp(a.t_mid, tide.gpst, tide.h_igm_m))))
d = pd.DataFrame(rows)
d["diff"] = d.H_water - d.tide_igm
d.to_csv(config.TABLES / "s3_ssh_validation.csv", index=False)
r_corr = np.corrcoef(d.H_water, d.tide_igm)[0, 1]
# robust stats
med = np.median(d["diff"])
mad = 1.4826 * np.median(np.abs(d["diff"] - med))
summary = dict(n=len(d), mean_diff=float(d["diff"].mean()), median_diff=float(med), std=float(d["diff"].std()),
               robust_std=float(mad), corr_with_tide=float(r_corr), tide_range=float(np.ptp(d.tide_igm)),
               geoid_N=float(d.N.mean()), h_arp_minus_rh=float(np.median(d.h_arp - d.rh)))
pd.DataFrame([summary]).to_csv(config.TABLES / "s3_ssh_summary.csv", index=False)
print(pd.Series(summary).round(3).to_string())

apply_style()
fig, ax = plt.subplots(figsize=(10, 4.4), layout="constrained")
tt = pd.to_datetime([utc_from_gpst(x) for x in tide.gpst])
sel = (tide.gpst >= d.t_mid.min() - 3600) & (tide.gpst <= d.t_mid.max() + 3600)
ax.plot(tt[sel], tide.h_igm_m[sel] + med, color=PALETTE["ink2"], lw=1.8,
        label=f"Tide gauge (IGM datum), shifted by the {med:+.2f} m datum tie")
for band, col, mk in (("1", PALETTE["series"][0], "o"), ("5", PALETTE["series"][1], "^")):
    b = d[d.band == band]
    ax.scatter(pd.to_datetime([utc_from_gpst(x) for x in b.t_mid]), b.H_water, s=30, color=col, marker=mk,
               edgecolors=PALETTE["surface"], linewidths=1, zorder=3,
               label=f"Ship: PPP antenna height − reflector height, {'L1' if band == '1' else 'L5'}")
ax.set_ylabel("Sea-surface height above EGM96 geoid (m)")
ax.set_title(f"Sea level measured from the moored ship vs the Trieste tide gauge "
             f"(robust σ {mad * 100:.0f} cm, r = {r_corr:.2f})", loc="left")
ax.legend(fontsize=9, loc="upper left")
fig.savefig(config.FIGURES / "s3_ssh_validation.png", dpi=200)
