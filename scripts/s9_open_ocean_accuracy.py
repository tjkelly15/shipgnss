"""S9: how good is the position in mid-ocean, where there is no ground truth?

Two bounds from the 81-day PPP runs (CONSISTENCY: same receiver, so these bound the error, they do not
measure it against truth):
1. forward-only filter (real-time style, final products) against the smoothed solution, 44 underway days;
2. real time with broadcast orbits/clocks only against the post-processed solution, 14 mode-test days.
The absolute anchor is the same filter at the EPN station MEDI: 2.3 cm 3-D after 2 h (S2).
"""
import glob
import pickle

import numpy as np
import pandas as pd

from shipgnss import config
from shipgnss.core.geodesy import ecef_to_enu_offsets

PPP = config.CACHE / "ppp"


def _diff(ref_xyz, test_xyz):
    r0 = np.median(ref_xyz, 0)
    d = ecef_to_enu_offsets(test_xyz, r0) - ecef_to_enu_offsets(ref_xyz, r0)
    return np.hypot(d[:, 0], d[:, 1]), np.abs(d[:, 2])


def main():
    hr = pd.read_csv(config.TABLES / "s4_ws_hourly.csv")
    under = hr.groupby("day").state.agg(lambda s: (s == "underway").mean())
    rows = []
    for f in sorted(glob.glob(str(PPP / "ship_*_5s_ws.pkl"))):
        day = f.split("ship_")[1][:8]
        if under.get(int(day), 0) < 0.8:
            continue
        with open(f, "rb") as fh:
            e = pickle.load(fh).epochs
        e = e[e.gpst >= e.gpst.iloc[0] + 7200].dropna(subset=["x", "x_fwd"])
        h, v = _diff(e[["x", "y", "z"]].to_numpy(), e[["x_fwd", "y_fwd", "z_fwd"]].to_numpy())
        rows.append(("forward vs smoothed (final products)", day, np.median(h), np.quantile(h, .95), np.quantile(v, .95)))
    for f in sorted(glob.glob(str(PPP / "ship_*_5s_ws_rt.pkl"))):
        day = f.split("ship_")[1][:8]
        with open(PPP / f"ship_{day}_5s_ws.pkl", "rb") as fh:
            a = pickle.load(fh).epochs
        with open(f, "rb") as fh:
            b = pickle.load(fh).epochs
        m = a[["gpst", "x", "y", "z"]].merge(b[["gpst", "x_fwd", "y_fwd", "z_fwd"]], on="gpst").dropna()
        m = m[m.gpst >= m.gpst.iloc[0] + 7200]
        h, v = _diff(m[["x", "y", "z"]].to_numpy(), m[["x_fwd", "y_fwd", "z_fwd"]].to_numpy())
        rows.append(("broadcast real time vs post-processed", day, np.median(h), np.quantile(h, .95), np.quantile(v, .95)))
    df = pd.DataFrame(rows, columns=["comparison", "day", "H50_m", "H95_m", "U95_m"])
    df.to_csv(config.TABLES / "s9_open_ocean.csv", index=False)
    for c, g in df.groupby("comparison"):
        ok = g[g.H95_m < 5]
        print(f"{c}: {len(g)} days, {len(g) - len(ok)} failed (H95 > 5 m); typical H50 {ok.H50_m.median():.2f} m,"
              f" H95 {ok.H95_m.median():.2f} m, U95 {ok.U95_m.median():.2f} m")


if __name__ == "__main__":
    main()
