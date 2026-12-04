"""Q2: code multipath vs elevation, sea state, and ship frame vs Earth frame.

Test of "ship or sea": reflections off the ship's own structure are fixed relative to the hull, so their
azimuth pattern repeats from day to day in the SHIP frame (azimuth minus course over ground); anything
tied to the outside world repeats in the GEOGRAPHIC frame. We correlate azimuth RMS maps between
underway days with different courses in both frames (elevation-band means removed).
"""
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shipgnss import config
from shipgnss.analysis.multipath import MultipathAnalyzer, azimuth_rms_map, map_correlation
from shipgnss.core.geodesy import ecef2lla
from shipgnss.core.orbits import BroadcastOrbit
from shipgnss.io.rinex import load_nav, load_obs
from shipgnss.pipeline.track import ship_track
from shipgnss.validation.era5 import extract_era5
from shipgnss.viz.style import PALETTE, apply_style

DAYS = {"20250926": "Trieste berth", "20251005": "Adriatic", "20251102": "Eq. Pacific",
        "20251201": "Southern Ocean", "20260114": "Ross Sea"}


def geometry(mp, trk, nav):
    rx = np.column_stack([np.interp(mp.gpst, trk.gpst, trk[c]) for c in ("x", "y", "z")])
    st = BroadcastOrbit(nav, max_age_s=7200).states(mp.sat.to_numpy(), mp.gpst.to_numpy())
    lat, lon, _ = ecef2lla(rx)
    la, lo = np.radians(lat), np.radians(lon)
    d = st.pos - rx
    e = -np.sin(lo) * d[:, 0] + np.cos(lo) * d[:, 1]
    n = -np.sin(la) * np.cos(lo) * d[:, 0] - np.sin(la) * np.sin(lo) * d[:, 1] + np.cos(la) * d[:, 2]
    u = np.cos(la) * np.cos(lo) * d[:, 0] + np.cos(la) * np.sin(lo) * d[:, 1] + np.sin(la) * d[:, 2]
    return np.degrees(np.arctan2(e, n)) % 360, np.degrees(np.arctan2(u, np.hypot(e, n)))


def main():
    apply_style()
    mpa = MultipathAnalyzer()
    per_day, maps, summary = {}, {}, []
    for day, label in DAYS.items():
        obs = load_obs(day, decimate_s=1)
        obs = obs[obs["sys"].astype(str).isin(["G", "E"])]
        mp = mpa.code_minus_carrier(obs)
        trk = ship_track(day)
        az, el = geometry(mp, trk, load_nav(day))
        cog_u = np.unwrap(np.radians(trk.cog_deg.ffill().bfill().fillna(0).to_numpy()))
        cog = np.degrees(np.interp(mp.gpst, trk.gpst, cog_u)) % 360
        moving = np.interp(mp.gpst, trk.gpst, trk.cog_deg.notna().astype(float).to_numpy()) > 0.5
        mp = mpa.add_geometry(mp, az, el, np.where(moving, cog, np.nan))
        mp = mp[mp["el"] >= 5]
        per_day[day] = mpa.by_elevation(mp).assign(day=day)
        maps[day] = {f: azimuth_rms_map(mp, f) for f in ("az", "az_ship") if mp[f].notna().any()}
        hr = trk.iloc[:: 720]  # hourly at 5 s spacing
        era = extract_era5(hr.gpst.to_numpy(), hr.lat.to_numpy(), hr.lon.to_numpy(), variables=("swh", "mwp"))
        low = mp[(mp.el >= 5) & (mp.el < 15)]
        summary.append(dict(day=day, label=label, moving_frac=float(np.mean(moving)),
                            swh_m=float(np.nanmean(era["swh"])), mwp_s=float(np.nanmean(era["mwp"])),
                            cog_mean=float(np.nanmean(trk.cog_deg)), cog_std=float(np.nanstd(trk.cog_deg)),
                            mp1_rms_5_15=float(np.sqrt(np.mean(low.MP1 ** 2))),
                            mp5_rms_5_15=float(np.sqrt(np.mean(low.MP5 ** 2))),
                            mp1_rms_30_90=float(np.sqrt(np.mean(mp[mp.el >= 30].MP1 ** 2))),
                            n=len(mp)))
        print(summary[-1], flush=True)

    summ = pd.DataFrame(summary)
    prof = pd.concat(per_day.values())
    underway = [d for d in DAYS if d != "20250926"]
    corr = []
    for a, b in itertools.combinations(underway, 2):
        for f in ("az", "az_ship"):
            if f in maps[a] and f in maps[b]:
                r, nb = map_correlation(maps[a][f], maps[b][f])
                corr.append(dict(day_a=a, day_b=b, frame="ship" if f == "az_ship" else "geographic",
                                 r=r, bins=nb))
    corr = pd.DataFrame(corr)
    summ.to_csv(config.TABLES / "s2_multipath_days.csv", index=False)
    prof.to_csv(config.TABLES / "s2_multipath_elevation.csv", index=False)
    corr.to_csv(config.TABLES / "s2_multipath_frame_corr.csv", index=False)
    print(summ.round(2).to_string())
    print(corr.round(2).to_string())
    print(corr.groupby("frame")["r"].agg(["mean", "median", "count"]).round(2))

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained", sharey=True)
    for i, (day, label) in enumerate(DAYS.items()):
        p = per_day[day]
        g = p.groupby("ebin", observed=True).apply(
            lambda x: pd.Series({"MP1": np.sqrt(np.average(x.MP1_rms ** 2, weights=x.n)),
                                 "MP5": np.sqrt(np.average(x.MP5_rms ** 2, weights=x.n))}),
            include_groups=False)
        for ax, col in zip(axs, ("MP1", "MP5")):
            ax.plot(g.index.astype(float) + 2.5, g[col], color=PALETTE["series"][i], lw=2, marker="o", ms=4,
                    label=f"{label} (ERA5 wave height {summ.loc[i, 'swh_m']:.1f} m)")
    for ax, t in zip(axs, ("L1 code multipath (MP1)", "L5 code multipath (MP5)")):
        ax.set_title(t, loc="left")
        ax.set_xlabel("Elevation (°)")
    axs[0].set_ylabel("RMS (m)")
    axs[1].legend(fontsize=9)
    fig.savefig(config.FIGURES / "s2_multipath_elevation.png", dpi=200)

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    rng = np.random.default_rng(1)
    for i, f in enumerate(("geographic", "ship")):
        v = corr[corr.frame == f]["r"].to_numpy()
        ax.scatter(np.full(v.size, i) + rng.uniform(-0.08, 0.08, v.size), v, s=50,
                   color=PALETTE["series"][i], edgecolors=PALETTE["surface"], zorder=3)
        ax.hlines(np.nanmean(v), i - 0.25, i + 0.25, color=PALETTE["ink"], lw=2)
    ax.set_xticks([0, 1], ["Geographic frame\n(azimuth from north)", "Ship frame\n(azimuth from course)"])
    ax.set_ylabel("Day-to-day correlation of azimuth pattern")
    ax.set_title("Which frame does the L1 multipath pattern repeat in? (4 underway days)", loc="left",
                 fontsize=11)
    ax.axhline(0, color=PALETTE["axis"], lw=1)
    fig.savefig(config.FIGURES / "s2_multipath_frame_test.png", dpi=200)


if __name__ == "__main__":
    main()
