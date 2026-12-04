"""S7: can this GNSS reach docking-grade accuracy in real time? Short-baseline RTK tests.

1. Solver validation (ACCURACY): kinematic RTK between two IGS/EPN stations at Wettzell (WTZR base,
   WTZS rover, tens of metres apart), against the EPN daily SINEX coordinates of both ARPs.
2. Ship at the Trieste berth (26-27 Sep 2025) against EPN BSVZ (Basovizza, ~6 km), 30 s (the base's
   archived rate). Reported: fix rate (continuous filter), instantaneous single-epoch fix rate, time to
   first fix from cold starts every 15 min, fixed-solution scatter, agreement with PPP, and the hourly
   RTK antenna height against the Trieste tide gauge (ACCURACY, independent of the ship's GNSS).

usage: uv run python scripts/s7_rtk_test.py [wettzell|berth|ttff] ...
"""
import sys
import time

import numpy as np
import pandas as pd

from shipgnss import config
from shipgnss.core.antex import Antex
from shipgnss.core.geodesy import ecef2lla, ecef_to_enu_offsets, enu_rotation
from shipgnss.core.precise import PreciseOrbit
from shipgnss.est.rtk import RtkConfig, run_rtk
from shipgnss.io.rinex import load_obs_file
from shipgnss.validation.landgnss import read_snx_xyz

RAW = config.RAW / "landgnss"
CODES = {"G": {"1": "1C", "5": "5Q"}, "E": {"1": "1C", "5": "5Q"}}
SNX = RAW / "snx" / "EUR0OPSRAP_20252690000_01D_01D_SOL.SNX"
OUT = config.TABLES


def arp(xyz, dh):
    lat, lon, _ = ecef2lla(np.asarray(xyz)[None])
    return np.asarray(xyz) + enu_rotation(lat[0], lon[0]).T @ np.array([0.0, 0.0, dh])


def station(site, doy):
    p = min((RAW / "obs").glob(f"{site}00*_2025{doy:03d}0000_01D_30S_MO.crx.gz"))
    return load_obs_file(p, CODES)


def enu_err(df, truth):
    xyz = df[["x", "y", "z"]].to_numpy()
    return ecef_to_enu_offsets(xyz, truth)


def summarize(name, df, err=None):
    n = len(df)
    fix = (df.status == "fix").mean() if n else np.nan
    line = f"{name}: epochs {n}, fixed {100 * fix:.1f}%"
    if err is not None:
        f = (df.status == "fix").to_numpy()
        if f.any():
            e = err[f]
            h = np.hypot(e[:, 0], e[:, 1])
            line += (f"; fixed error H 68% {np.quantile(h, .68) * 100:.1f} cm, 95% {np.quantile(h, .95) * 100:.1f} cm,"
                     f" U RMS {np.sqrt(np.mean(e[:, 2] ** 2)) * 100:.1f} cm, bias E/N/U "
                     f"{e[:, 0].mean() * 100:+.1f}/{e[:, 1].mean() * 100:+.1f}/{e[:, 2].mean() * 100:+.1f} cm")
    print(line, flush=True)
    return line


def wettzell(hours=24):
    orb = PreciseOrbit.from_day("20250926")
    atx = Antex.load()
    snx = read_snx_xyz(SNX, ["WTZR", "WTZS"]).set_index("site")
    base = arp(snx.loc["WTZR", ["x", "y", "z"]].to_numpy(float), 0.0710)
    truth = arp(snx.loc["WTZS", ["x", "y", "z"]].to_numpy(float), 0.0560)
    print("baseline length", round(float(np.linalg.norm(truth - base)), 3), "m")
    rov, bas = station("WTZS", 269), station("WTZR", 269)
    cfg = RtkConfig(rover_antenna="LEIAR25.R3      LEIT", base_antenna="LEIAR25.R3      LEIT", sigma_code=0.5)
    t0 = float(bas.gpst.min())
    x0 = truth + np.array([3.0, -2.0, 4.0])          # metres-level start, as from a code solution
    tic = time.time()
    df = run_rtk(rov, bas, base, orb, cfg, atx, x0=x0, t_start=t0, t_end=t0 + hours * 3600, log_every=240)
    print("runtime", round(time.time() - tic, 1), "s")
    err = enu_err(df, truth)
    lines = [summarize("Wettzell WTZS-WTZR, continuous", df, err)]
    se = run_rtk(rov, bas, base, orb, cfg, atx, x0=x0, t_start=t0, t_end=t0 + min(hours, 6) * 3600,
                 single_epoch=True)
    lines.append(summarize("Wettzell, single-epoch (instantaneous)", se, enu_err(se, truth)))
    df.assign(e=err[:, 0], n=err[:, 1], u=err[:, 2]).to_csv(OUT / "s7_rtk_wettzell.csv", index=False)
    return lines


BERTH_DAYS = (("20250926", 269), ("20250927", 270))


def _berth_inputs(day, doy):
    from shipgnss.core.orbits import BroadcastOrbit
    from shipgnss.io.rinex import load_nav, load_obs
    rov = load_obs(day, decimate_s=1)
    rov = rov[np.abs(rov.gpst - np.round(rov.gpst / 30) * 30) < 0.05]          # base epochs (30 s)
    bas = station("BSVZ", doy)
    snx = read_snx_xyz(RAW / "snx" / "EUR0OPSSNX_20252690000_01D_01D_SOL.SNX", ["BSVZ"]).set_index("site")
    base = snx.loc["BSVZ", ["x", "y", "z"]].to_numpy(float)                   # ARP = marker (ecc. 0)
    orb = BroadcastOrbit(load_nav(day))                                       # real-time orbits on purpose
    import pickle
    ppp = pickle.load(open(config.CACHE / "ppp" / f"ship_{day}_5s.pkl", "rb")).traj
    return rov, bas, base, orb, ppp


CFG_SHIP = {"rover_antenna": "TRSAX4E02       NONE", "base_antenna": "LEIAR20         NONE", "sigma_code": 1.0}


DOY = dict(BERTH_DAYS)


def berth_cont(day):
    """Continuous forward filter over the whole day; also PPP at the same epochs for comparison."""
    atx = Antex.load()
    rov, bas, base, orb, ppp = _berth_inputs(day, DOY[day])
    cfg = RtkConfig(**CFG_SHIP)
    x0 = np.nanmedian(ppp.xyz, 0) + np.array([2.0, -2.0, 3.0])
    tic = time.time()
    df = run_rtk(rov, bas, base, orb, cfg, atx, x0=x0, log_every=240)
    print(day, "continuous runtime", round(time.time() - tic), "s", flush=True)
    df["day"] = day
    t = np.asarray(ppp.gpst)
    k = np.clip(np.searchsorted(t, df.t.to_numpy()), 0, len(t) - 1)
    good = np.abs(t[k] - df.t.to_numpy()) < 1.0
    pxyz = np.asarray(ppp.xyz)[k]
    ref = np.nanmedian(pxyz, 0)
    d = ecef_to_enu_offsets(df[["x", "y", "z"]].to_numpy(), ref) - ecef_to_enu_offsets(pxyz, ref)
    d[~good] = np.nan
    df[["dE_ppp", "dN_ppp", "dU_ppp"]] = d
    df.to_csv(OUT / f"s7_rtk_ship_{day}.csv", index=False)
    summarize(f"Ship {day} vs BSVZ, continuous (broadcast orbits, forward only)", df)


def berth_single(day):
    """Instantaneous (single-epoch) ambiguity resolution at every epoch."""
    atx = Antex.load()
    rov, bas, base, orb, ppp = _berth_inputs(day, DOY[day])
    x0 = np.nanmedian(ppp.xyz, 0) + np.array([2.0, -2.0, 3.0])
    se = run_rtk(rov, bas, base, orb, RtkConfig(**CFG_SHIP), atx, x0=x0, single_epoch=True)
    se["day"] = day
    se.to_csv(OUT / f"s7_rtk_ship_{day}_single.csv", index=False)
    summarize(f"Ship {day}, single-epoch (instantaneous)", se)


def ttff_part(day, k, K, step_min=15, max_min=30):
    """Cold starts every step_min minutes (this process: every K-th start, offset k); first fix stored with
    its position so the report can check it against the continuous solution."""
    k, K = int(k), int(K)
    atx = Antex.load()
    rov, bas, base, orb, ppp = _berth_inputs(day, DOY[day])
    cfg = RtkConfig(**CFG_SHIP)
    lo = max(float(bas.gpst.min()), float(rov.gpst.min())) + 600      # both receivers recording
    hi = min(float(bas.gpst.max()), float(rov.gpst.max())) - max_min * 60
    t0s = np.arange(lo, hi, step_min * 60)[k::K]
    rows = []
    for t0 in t0s:
        x0 = np.nanmedian(ppp.xyz, 0) + np.random.default_rng(int(t0)).normal(0, 2.0, 3)
        df = run_rtk(rov, bas, base, orb, cfg, atx, x0=x0, t_start=t0, t_end=t0 + max_min * 60, stop_at_first_fix=True)
        f = df[df.status == "fix"] if len(df) else df
        if f.empty:
            rows.append((day, t0, np.nan, np.nan, np.nan, np.nan, np.nan))
        else:
            r = f.iloc[0]
            rows.append((day, t0, r.t - t0, r.t, r.x, r.y, r.z))
    pd.DataFrame(rows, columns=["day", "t0", "ttff_s", "t_fix", "x", "y", "z"]).to_csv(
        OUT / f"s7_rtk_ttff_{day}_{k}.csv", index=False)
    print(day, k, "done", len(rows), flush=True)


def merge():
    """Combine the per-day / per-part outputs; check each first fix against the continuous solution."""
    cont = pd.concat([pd.read_csv(OUT / f"s7_rtk_ship_{d}.csv") for d, _ in BERTH_DAYS], ignore_index=True)
    cont.to_csv(OUT / "s7_rtk_ship_berth.csv", index=False)
    parts = sorted(OUT.glob("s7_rtk_ttff_2025*_*.csv"))
    tt = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).sort_values(["day", "t0"])
    ref = cont[cont.status == "fix"].set_index(["day", "t"])
    diff = []
    for _, r in tt.iterrows():
        key = (r.day, r.t_fix)
        if np.isfinite(r.t_fix) and key in ref.index:
            diff.append(float(np.linalg.norm(np.array([r.x, r.y, r.z]) - ref.loc[key, ["x", "y", "z"]].to_numpy(float))))
        else:
            diff.append(np.nan)
    tt["diff_m"] = diff
    tt["correct"] = np.where(np.isfinite(tt.diff_m), tt.diff_m < 0.05, None)
    tt.to_csv(OUT / "s7_rtk_ttff.csv", index=False)
    print("ttff starts", len(tt), "fixed", int(tt.ttff_s.notna().sum()), flush=True)


def report():
    """Summary table s7_rtk_summary.md from the saved runs."""
    from shipgnss.validation.tide import load_trieste_hourly
    L = ["# S7 RTK test: ship at the Trieste berth against EPN BSVZ (~6 km), 30 s, broadcast orbits", ""]
    w = pd.read_csv(OUT / "s7_rtk_wettzell.csv")
    f = w.status == "fix"
    h = np.hypot(w.e[f], w.n[f])
    L += ["## Solver check: WTZS against WTZR (69 m), vs EPN SINEX (ACCURACY)",
          (f"- fixed {100 * f.mean():.1f}% of {len(w)} epochs; horizontal error 68% {np.quantile(h, .68) * 1000:.1f} mm,"
          f" 95% {np.quantile(h, .95) * 1000:.1f} mm; vertical RMS {np.sqrt(np.mean(w.u[f] ** 2)) * 1000:.1f} mm"), ""]
    s = pd.read_csv(OUT / "s7_rtk_ship_berth.csv")
    L += ["## Ship at the berth", "| day | epochs | fixed (whole day) | fixed after first fix |",
          "|---|---|---|---|"]
    for day, g in s.groupby(s.day.astype(str)):
        ff = (g.status == "fix").to_numpy()
        after = ff[int(ff.argmax()):].mean() if ff.any() else np.nan
        L.append(f"| {day} | {len(g)} | {100 * ff.mean():.0f}% | {100 * after:.0f}% |")
    fx = s[s.status == "fix"]
    d = fx[["dE_ppp", "dN_ppp", "dU_ppp"]].dropna()
    dev = d - d.median()
    L += ["", "Fixed RTK against PPP (CONSISTENCY: same antenna, different method and reference):",
          (f"- median offset E/N/U {d.dE_ppp.median() * 100:+.1f}/{d.dN_ppp.median() * 100:+.1f}/{d.dU_ppp.median() * 100:+.1f} cm;"
          f" spread 95%: horizontal {np.quantile(np.hypot(dev.dE_ppp, dev.dN_ppp), .95) * 100:.1f} cm,"
          f" vertical {np.quantile(np.abs(dev.dU_ppp), .95) * 100:.1f} cm")]
    # moored horizontal motion of the antenna, fixed solutions
    xyz = fx[["x", "y", "z"]].to_numpy()
    enu = ecef_to_enu_offsets(xyz, np.median(xyz, 0))
    hh = np.hypot(enu[:, 0] - np.median(enu[:, 0]), enu[:, 1] - np.median(enu[:, 1]))
    L.append(f"- fixed horizontal antenna scatter while moored (real mooring motion included): 68% {np.quantile(hh, .68) * 100:.1f} cm,"
             f" 95% {np.quantile(hh, .95) * 100:.1f} cm")
    # hourly fixed height vs the Trieste tide gauge (ACCURACY)
    _lat, _lon, hgt = ecef2lla(xyz)
    fx = fx.assign(h=hgt)
    tide = load_trieste_hourly("2025-09-25", "2025-09-29")
    rows = []
    for _, r in tide.iterrows():
        m = fx[(fx.t >= r.gpst - 1800) & (fx.t < r.gpst + 1800)]
        if len(m) >= 60:
            rows.append((r.gpst, m.h.mean(), r.h_tgzero_m))
    tg = pd.DataFrame(rows, columns=["gpst", "h", "gauge"])
    dd = (tg.h - tg.h.mean()) - (tg.gauge - tg.gauge.mean())
    L += ["", "## Hourly RTK antenna height against the Trieste tide gauge (ACCURACY; one fitted offset)",
          (f"- {len(tg)} hours; RMS {np.sqrt(np.mean(dd ** 2)) * 100:.1f} cm; r {np.corrcoef(tg.h, tg.gauge)[0, 1]:.3f}"
          " (PPP on the same days: 6 cm)")]
    tg.to_csv(OUT / "s7_rtk_tide.csv", index=False)
    tt = pd.read_csv(OUT / "s7_rtk_ttff.csv")
    m = tt.ttff_s / 60
    L += ["", "## Time to first fix from cold starts every 15 min (position known to ~2 m)",
          (f"- {len(tt)} starts; fixed within 30 min: {100 * m.notna().mean():.0f}%; median {np.nanmedian(m):.1f} min;"
          f" within 1 min {100 * (m <= 1).mean():.0f}%, 5 min {100 * (m <= 5).mean():.0f}%, 10 min {100 * (m <= 10).mean():.0f}%"),
          (f"- first fixes checked against the continuous solution: correct {int((tt.correct == True).sum())},"
          f" wrong (>5 cm) {int((tt.correct == False).sum())}, not checkable {int(tt.correct.isna().sum())}")]
    (OUT / "s7_rtk_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    # tasks as name or name:arg1:arg2, e.g. berth_cont:20250926  ttff_part:20250926:0:4
    for t in sys.argv[1:] or ["wettzell"]:
        name, *args = t.split(":")
        globals()[name](*args)
