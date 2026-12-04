"""Tide-gauge test at the Trieste berth (instructor feedback: which surface is water; check time + datum).

Physics: the ship floats, so the antenna's height above the WATER does not depend on the tide, while its
height above a FIXED surface (quay, pier, moored structure) rises and falls with the tide.
For every reflection arc in each sector we regress
        RH = a + b * tide(t_mid)
against the independent CNR-ISMAR Trieste Molo Sartorio gauge (hourly, stamped UTC+1, converted to UTC,
then gpst = UTC + 18 s). Water -> b ~ 0; fixed surface -> b ~ +1 (antenna rises with the tide).
Also reported: daily median RH of the water cluster (draught changes while moored, e.g. bunkering), and
the documented antenna height above the design waterline (16.5 m, authors' reply to ESSD referees).
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from shipgnss import config
from shipgnss.analysis.gnssir import GnssIrConfig, GnssIrProcessor
from shipgnss.core.orbits import BroadcastOrbit
from shipgnss.io.rinex import load_nav, load_obs
from shipgnss.timeutil import utc_from_gpst
from shipgnss.validation.tide import load_trieste_hourly
from shipgnss.viz.style import BAND_STYLE, PALETTE, apply_style

DAYS = ["20250926", "20250927", "20250928", "20250929", "20250930",
        "20251001", "20251002", "20251003", "20251004"]
DEPARTURE_GPST = None          # set from the Oct 4 track (speed > 0.3 m/s)
SECTORS = {"ESE 98-138": (98, 138), "S-SW 150-240": (150, 240)}
DOC_H_DWL = 16.5               # antenna reference point above design waterline [m] (documented)


def run_day(day, t_stop=None):
    obs = load_obs(day)
    if t_stop is not None:
        obs = obs[obs.gpst < t_stop]
    orb = BroadcastOrbit(load_nav(day))
    x0 = np.asarray(obs.attrs["header"]["approx_xyz"], float)
    p = GnssIrProcessor(GnssIrConfig(refraction="bennett", keep_spectra=False), orb)
    a = p.arcs(p.apply_refraction(p.geometry(obs, x0)))
    a.insert(0, "day", day)
    return a


def main():
    t0 = time.perf_counter()
    from shipgnss.pipeline.track import ship_track
    trk = ship_track("20251004")
    sustained = trk.speed.rolling(120, center=True, min_periods=60).median() > 1.0   # 10 min at 5 s
    t_dep = float(trk.gpst[sustained].iloc[0]) - 600.0
    jobs = [delayed(run_day)(d, t_dep if d == "20251004" else None) for d in DAYS]
    arcs = pd.concat(Parallel(n_jobs=3)(jobs), ignore_index=True)
    print(f"{len(arcs)} arc rows in {time.perf_counter() - t0:.0f} s; departure {utc_from_gpst(t_dep)} UTC")

    tide = load_trieste_hourly("2025-09-25", "2025-10-06")
    arcs["tide_m"] = np.interp(arcs.t_mid, tide.gpst, tide.h_tgzero_m)
    arcs.to_csv(config.TABLES / "s3_tide_test_arcs.csv", index=False)
    q = arcs[arcs.qc_far.astype(bool)].copy()

    rows = []
    for name, (lo, hi) in SECTORS.items():
        for band in ("1", "5", "both"):
            g = q[q.az.between(lo, hi) & ((q.band.astype(str) == band) if band != "both" else True)]
            # robust: drop arcs > 1.5 m from the sector median (other surfaces)
            med = np.median(g.rh_far)
            g = g[np.abs(g.rh_far - med) < 1.5]
            A = np.column_stack([np.ones(len(g)), g.tide_m - g.tide_m.mean()])
            coef, res, *_ = np.linalg.lstsq(A, g.rh_far, rcond=None)
            resid = g.rh_far - A @ coef
            cov = np.linalg.inv(A.T @ A) * np.var(resid, ddof=2)
            rows.append(dict(sector=name, band=band, n=len(g), rh_mean=coef[0], slope=coef[1],
                             slope_sigma=float(np.sqrt(cov[1, 1])), resid_std=float(np.std(resid)),
                             tide_range=float(np.ptp(g.tide_m))))
    reg = pd.DataFrame(rows)
    reg.to_csv(config.TABLES / "s3_tide_regression.csv", index=False)
    print(reg.round(3).to_string())

    # daily water-cluster medians -> draught
    w = q[q.az.between(*SECTORS["ESE 98-138"])]
    w = w[np.abs(w.rh_far - np.median(w.rh_far)) < 1.5]
    daily = w.groupby("day").rh_far.agg(["median", "count", "std"]).reset_index()
    pco_l1 = 0.0547
    daily["arp_above_water"] = daily["median"] - pco_l1
    daily["draught_m"] = 22.9 - daily["arp_above_water"]
    daily.to_csv(config.TABLES / "s3_water_cluster_daily.csv", index=False)
    print(daily.round(3).to_string())

    apply_style()
    fig, axs = plt.subplots(2, 1, figsize=(11, 7), layout="constrained", sharex=True)
    tt = pd.to_datetime([utc_from_gpst(t) for t in tide.gpst])
    axs[0].plot(tt, tide.h_tgzero_m, color=PALETTE["ink2"], lw=1.5)
    axs[0].set_ylabel("Sea level, gauge zero (m)")
    axs[0].set_title("Independent reference: Trieste tide gauge (CNR-ISMAR, 5 km from the berth, hourly)",
                     loc="left")
    for i, (name, (lo, hi)) in enumerate(SECTORS.items()):
        g = q[q.az.between(lo, hi)]
        g = g[np.abs(g.rh_far - np.median(g.rh_far)) < 1.5]
        for band in ("1", "5"):
            b = g[g.band.astype(str) == band]
            st = BAND_STYLE[band]
            axs[1].scatter(pd.to_datetime([utc_from_gpst(t) for t in b.t_mid]), b.rh_far, s=18,
                           color=PALETTE["series"][2 * i + (band == "5")], marker=st["marker"],
                           edgecolors=PALETTE["surface"], linewidths=0.6,
                           label=f"{name}, {st['label']}")
    axs[1].axhline(DOC_H_DWL + pco_l1, color=PALETTE["muted"], ls="--", lw=1.2)
    axs[1].text(tt[5], DOC_H_DWL + pco_l1 - 0.35, "documented antenna height above design waterline (16.5 m)",
                color=PALETTE["ink2"], fontsize=9)
    axs[1].set_ylabel("Reflector height (m)")
    sl = reg[reg.band == "both"].set_index("sector")
    axs[1].set_title("Reflector heights at the berth: slope vs tide  " + "   ".join(
        f"{k}: {sl.loc[k, 'slope']:+.2f} ± {sl.loc[k, 'slope_sigma']:.2f}" for k in sl.index), loc="left")
    axs[1].legend(fontsize=8.5, ncol=2, loc="upper left")
    fig.savefig(config.FIGURES / "s3_tide_test.png", dpi=200)
    print(f"done in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
