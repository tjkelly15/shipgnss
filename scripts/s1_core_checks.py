"""S1 core checks: orbits/clocks, WLS ablation at the berth, Doppler, runtime, underway speed.

Writes data/tables/s1_core_checks.md and data/figures/s1_*.png.
Run: uv run python scripts/s1_core_checks.py [--quick]
  --quick skips the full-rate (2 Hz) runs (runtime + underway use 30 s decimation instead).

Independence rule: comparisons between quantities derived from this ship's own GNSS data
(Doppler vs WLS-derived speed, berth scatter about its own median) are labelled "consistency".
Broadcast-vs-precise orbit/clock differences use an independent reference (IGS/MGEX products).
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shipgnss import config
from shipgnss.core import obsmodel
from shipgnss.core.antex import Antex
from shipgnss.core.geodesy import ecef2lla, enu_rotation
from shipgnss.core.orbits import BroadcastOrbit
from shipgnss.core.precise import PreciseOrbit, orbit_differences
from shipgnss.est.doppler import doppler_velocity
from shipgnss.est.wls import WlsSolver
from shipgnss.io.rinex import load_nav, load_obs

PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SYS_COL = {"G": PAL[0], "E": PAL[1], "C": PAL[2]}
SYS_NAME = {"G": "GPS", "E": "Galileo", "C": "BeiDou"}
TROPO_COL = {"none": PAL[0], "dry": PAL[1], "dry+wet": PAL[2]}
IONO_COL = {"none": PAL[0], "klobuchar": PAL[1], "iono-free": PAL[2]}
BERTH_DAYS = ["20250926", "20250927"]
UNDERWAY_DAYS = ["20251004", "20251005"]
KNOT = 1852.0 / 3600.0

plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.color": "#e3e2dc", "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a8984",
                     "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 8.5,
                     "legend.frameon": False, "lines.linewidth": 1.4, "font.size": 9.5})

MD: list[str] = []
MAX_AGE_S = 2 * 3600     # broadcast ephemeris age limit used for every run here (GPS fit interval +-2 h)


def bcast(nav: pd.DataFrame) -> BroadcastOrbit:
    return BroadcastOrbit(nav, max_age_s=MAX_AGE_S)


def md(s: str = ""):
    MD.append(s)
    print(s, flush=True)


def md_table(df: pd.DataFrame, floatfmt: str = "{:.2f}"):
    cols = list(df.columns)
    md("| " + " | ".join(str(c) for c in cols) + " |")
    md("|" + "|".join("---" for _ in cols) + "|")
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if not np.isfinite(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        md("| " + " | ".join(cells) + " |")
    md()


def utc_hours(t):
    """GPS time of day [h] (daily files are cut in GPS time; UTC = GPS - 18 s)."""
    t = np.asarray(t, float)
    day0 = np.floor(np.median(t) / 86400.0) * 86400.0 if t.size else 0.0
    return (t - day0) / 3600.0


def rms(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x ** 2))) if x.size else np.nan


def bcast_age(bo: BroadcastOrbit, sat, t):
    age = np.full(t.size, np.inf)
    for s in np.unique(sat):
        rows = np.where(sat == s)[0]
        toc = bo._toc.get(s)
        if toc is None:
            continue
        age[rows] = np.min(np.abs(t[rows, None] - toc[None, :]), axis=1)
    return age


# ------------------------------------------------------------------------------- (a) orbits
def check_orbits(day: str, obs: pd.DataFrame, nav: pd.DataFrame, po: PreciseOrbit):
    md(f"## (a) Broadcast vs precise orbits and clocks, {day}")
    bo = bcast(nav)
    tgd = obsmodel.broadcast_group_delays(nav)
    t0, t1 = obs["gpst"].min(), obs["gpst"].max()
    ts = np.arange(np.ceil(t0 / 300) * 300, t1, 300.0)
    sats = [s for s in po.sats if s[0] in "GEC"]
    S, T = np.repeat(sats, ts.size), np.tile(ts, len(sats))
    r = pd.DataFrame(orbit_differences(po, bo, S, T))
    r["sys"] = r["sat"].str[0]
    bo4 = BroadcastOrbit(nav)
    r4 = pd.DataFrame(orbit_differences(po, bo4, S, T))
    r["age_h"] = bcast_age(bo, r["sat"].to_numpy(), r["t"].to_numpy()) / 3600
    # broadcast clocks -> IGS iono-free reference (BeiDou B3I -> B1I/B3I IF with TGD1)
    r["dclk_m"] = obsmodel.broadcast_clock_to_if(r["dclk"].to_numpy(), r["sat"].to_numpy(), tgd) * config.C
    r["dclk_raw_m"] = r["dclk"] * config.C
    for c in ("dclk_m", "dclk_raw_m"):
        r[c + "_c"] = r[c] - r.groupby(["sys", "t"])[c].transform("median")
    fresh = r[r["age_h"] <= 2.0]
    rows = []
    for s in "GEC":
        f = fresh[fresh.sys == s]
        rows.append({"system": SYS_NAME[s], "n sat": f["sat"].nunique(), "n epochs": len(f),
                     "radial RMS [m]": rms(f.dR), "along RMS [m]": rms(f.dA), "cross RMS [m]": rms(f.dC),
                     "3-D RMS [m]": rms(f.d3d), "3-D median [m]": float(np.median(f.d3d)),
                     "3-D 95% [m]": float(np.percentile(f.d3d, 95)),
                     "3-D RMS all ages<=4h [m]": rms(r4.d3d[r4.sat.str[0] == s]),
                     "clock RMS [m]": rms(f.dclk_m_c), "clock STD [m]": float(np.std(f.dclk_m_c)),
                     "clock RMS no TGD conv. [m]": rms(f.dclk_raw_m_c)})
    tab = pd.DataFrame(rows)
    md(f"Precise products: {', '.join(po.products)} (ESA MGNSS final; satellite centre of mass). "
       "Broadcast: dataset nav file (GPS LNAV, Galileo F/NAV, BeiDou D1; GEO excluded), positions refer "
       "to the antenna phase centre, so ~0.5-2.5 m radial differences are expected from the PCO alone.")
    md(f"Sampled every 300 s over the observation span ({utc_hours(np.array([t0]))[0]:.2f}-"
       f"{utc_hours(np.array([t1]))[0]:.2f} h GPS time); statistics over epochs with broadcast ephemeris "
       "age <= 2 h (all WLS/Doppler runs below also use <= 2 h; the '<=4h' column shows the effect "
       "of older records, the BroadcastOrbit default).")
    md("Clock: broadcast minus precise after removing a per-system, per-epoch common offset (median); "
       "BeiDou broadcast clocks (B3I reference) converted to the B1I/B3I iono-free reference with "
       "K*TGD1, K = 2.944. Precise clocks include the -2r.v/c^2 relativistic term (added by PreciseOrbit).")
    md()
    md_table(tab)
    # figure
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    comps = ["radial RMS [m]", "along RMS [m]", "cross RMS [m]", "3-D RMS [m]"]
    x = np.arange(len(comps))
    for k, s in enumerate("GEC"):
        vals = tab.iloc[k][comps].to_numpy(float)
        ax[0].bar(x + (k - 1) * 0.26, vals, 0.24, color=SYS_COL[s], label=SYS_NAME[s])
    ax[0].set_xticks(x, ["radial", "along", "cross", "3-D"])
    ax[0].set_ylabel("RMS difference [m]")
    ax[0].set_title(f"Broadcast - precise orbit, {day} (age <= 2 h)")
    ax[0].legend()
    for s in "GEC":
        f = fresh[fresh.sys == s]
        g = f.groupby("t")["dclk_m_c"].apply(rms)
        ax[1].plot(utc_hours(g.index.to_numpy()), g.to_numpy(), color=SYS_COL[s], label=SYS_NAME[s])
    ax[1].set_xlabel("GPS time of day [h]")
    ax[1].set_ylabel("clock difference RMS over satellites [m]")
    ax[1].set_title("Broadcast - precise clock (per-system offset removed)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(config.FIGURES / "s1_orbit_clock_diff.png")
    plt.close(fig)
    md("Figure: `data/figures/s1_orbit_clock_diff.png`")
    md()
    return tab


# ----------------------------------------------------------------------------- (b) WLS ablation
def scatter_stats(enu: np.ndarray):
    e = enu[np.all(np.isfinite(enu), axis=1)]
    m = e.mean(0)
    hz = np.hypot(e[:, 0] - m[0], e[:, 1] - m[1])
    up = np.abs(e[:, 2] - m[2])
    return m, np.percentile(hz, 68.27), np.percentile(hz, 95), np.percentile(up, 68.27), np.percentile(up, 95), len(e)


def check_ablation(day: str, obs: pd.DataFrame, nav: pd.DataFrame, po: PreciseOrbit | None):
    md(f"## (b) WLS ablation at the Trieste berth, {day} (30 s decimation, G+E+C, broadcast orbits)")
    bo = bcast(nav)
    klob = obsmodel.klobuchar_params_for_day(day)
    runs = {}
    for iono in ("none", "klobuchar", "iono-free"):
        for trop in ("none", "dry", "dry+wet"):
            s = WlsSolver(bo, iono=iono, tropo=trop, klobuchar=klob)
            runs[(iono, trop, "GEC", "broadcast")] = s.solve(obs, decimate_s=30)
    runs[("iono-free", "dry+wet", "GE", "broadcast")] = WlsSolver(
        bo, systems=("G", "E"), iono="iono-free", tropo="dry+wet").solve(obs, decimate_s=30)
    runs[("klobuchar", "dry+wet", "GE", "broadcast")] = WlsSolver(
        bo, systems=("G", "E"), iono="klobuchar", tropo="dry+wet", klobuchar=klob).solve(obs, decimate_s=30)
    if po is not None:
        po.group_delays = obsmodel.broadcast_group_delays(nav, clock_ref="precise")
        for iono in ("klobuchar", "iono-free"):
            for sy in ("GEC", "GE"):
                runs[(iono, "dry+wet", sy, "precise")] = WlsSolver(
                    po, systems=tuple(sy), iono=iono, tropo="dry+wet", klobuchar=klob).solve(obs, decimate_s=30)
    ref_traj = runs[("klobuchar", "dry+wet", "GEC", "broadcast")]
    ref = np.nanmedian(ref_traj.xyz[ref_traj.ok], axis=0)
    rows = []
    enus = {}
    for key, tr in runs.items():
        enu = tr.enu(ref)
        enus[key] = enu
        m, h68, h95, u68, u95, n = scatter_stats(enu)
        rows.append({"iono": key[0], "tropo": key[1], "systems": key[2], "orbit": key[3], "epochs": n,
                     "mean E [m]": m[0], "mean N [m]": m[1], "mean U [m]": m[2],
                     "H 68% [m]": h68, "H 95% [m]": h95, "V 68% [m]": u68, "V 95% [m]": u95,
                     "median n_sat": float(np.nanmedian(tr.n_sat[tr.ok])),
                     "median rms [m]": float(np.nanmedian(tr.rms))})
    tab = pd.DataFrame(rows)
    lat, lon, h = (float(v[0]) for v in ecef2lla(ref[None]))
    md(f"Reference = median position of the klobuchar + dry+wet solution: ECEF "
       f"({ref[0]:.2f}, {ref[1]:.2f}, {ref[2]:.2f}) m = lat {lat:.6f}, lon {lon:.6f}, h_ell {h:.2f} m. "
       "Mean ENU = mean offset of each configuration from that reference; scatter = 68.27 % / 95 % "
       "quantiles of horizontal distance and |vertical| deviation about the configuration's own mean "
       "(consistency statistics: no independent truth). 10 deg mask, sin^2(el) weights.")
    md()
    md_table(tab)
    # vertical shift caused by each tropo option (paired per epoch)
    srows = []
    for iono in ("none", "klobuchar", "iono-free"):
        u = {t: enus[(iono, t, "GEC", "broadcast")][:, 2] for t in ("none", "dry", "dry+wet")}
        srows.append({"iono": iono, "dU dry - none [m]": float(np.nanmean(u["dry"] - u["none"])),
                      "dU dry+wet - dry [m]": float(np.nanmean(u["dry+wet"] - u["dry"])),
                      "dU dry+wet - none [m]": float(np.nanmean(u["dry+wet"] - u["none"]))})
    md("Mean vertical shift caused by each troposphere option (paired epochs, same iono option):")
    md()
    md_table(pd.DataFrame(srows), "{:+.3f}")
    # figure
    utc_hours(ref_traj.gpst)
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.0))
    for trop in ("none", "dry", "dry+wet"):
        tr = runs[("klobuchar", trop, "GEC", "broadcast")]
        ax[0].plot(utc_hours(tr.gpst), enus[("klobuchar", trop, "GEC", "broadcast")][:, 2], ".", ms=1.6,
                   color=TROPO_COL[trop], label=f"tropo {trop}")
    ax[0].set_xlabel("GPS time of day [h]")
    ax[0].set_ylabel("Up offset from berth reference [m]")
    ax[0].set_title(f"WLS Up, Klobuchar iono, by tropo option ({day})")
    ax[0].legend(markerscale=6)
    for iono in ("iono-free", "none", "klobuchar"):
        e = enus[(iono, "dry+wet", "GEC", "broadcast")]
        ax[1].plot(e[:, 0], e[:, 1], ".", ms=1.6, color=IONO_COL[iono], label=f"iono {iono}", alpha=0.7)
    ax[1].set_xlim(-25, 25)
    ax[1].set_ylim(-25, 25)
    ax[1].set_aspect("equal")
    ax[1].set_xlabel("East [m]")
    ax[1].set_ylabel("North [m]")
    ax[1].set_title("Horizontal scatter, dry+wet tropo")
    ax[1].legend(markerscale=6, loc="upper right")
    sub = tab[(tab.systems == "GEC") & (tab.orbit == "broadcast")]
    short = {"none": "none", "klobuchar": "Klob", "iono-free": "IF", "dry": "dry", "dry+wet": "dry+wet"}
    lab = [f"{short[a]}\n{short[b]}" for a, b in zip(sub.iono, sub.tropo)]
    xx = np.arange(len(sub))
    ax[2].bar(xx - 0.2, sub["H 95% [m]"], 0.38, color=PAL[0], label="horizontal 95 %")
    ax[2].bar(xx + 0.2, sub["V 95% [m]"], 0.38, color=PAL[1], label="vertical 95 %")
    ax[2].set_xticks(xx, lab, fontsize=7.5)
    ax[2].set_xlabel("iono / tropo option")
    ax[2].set_ylabel("95 % scatter about own mean [m]")
    ax[2].set_title("Scatter by iono / tropo option")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(config.FIGURES / f"s1_wls_berth_ablation_{day}.png")
    plt.close(fig)
    md(f"Figure: `data/figures/s1_wls_berth_ablation_{day}.png`")
    md()
    return tab, ref


# ------------------------------------------------------------------- (c)+(d) Doppler and runtime
def check_full_rate(day: str, obs: pd.DataFrame, nav: pd.DataFrame, ref: np.ndarray, quick: bool):
    bo = bcast(nav)
    klob = obsmodel.klobuchar_params_for_day(day)
    dec = 30 if quick else None
    solver = WlsSolver(bo, iono="klobuchar", tropo="dry+wet", klobuchar=klob)
    t = time.perf_counter()
    traj = solver.solve(obs, decimate_s=dec)
    t_wls = time.perf_counter() - t
    t = time.perf_counter()
    dv = doppler_velocity(obs, bo, traj, decimate_s=dec)
    t_dop = time.perf_counter() - t
    md(f"## (d) Runtime, {day} ({'30 s' if quick else 'full 2 Hz'})")
    md(f"WLS (G+E+C, klobuchar, dry+wet, broadcast): {traj.gpst.size} epochs, {len(obs)} obs rows, "
       f"{t_wls:.1f} s total (prepare/orbits {solver.timing['prepare_s']:.1f} s, batched Gauss-Newton "
       f"{solver.timing['solve_s']:.1f} s) = {traj.gpst.size / t_wls:.0f} epochs/s; "
       f"valid epochs {traj.ok.sum()}. Doppler velocity: {t_dop:.1f} s.")
    md()
    md(f"## (c) Doppler velocity at the berth, {day} ({'30 s' if quick else '2 Hz'}; truth ~0 m/s)")
    ok = np.isfinite(dv["ve"])
    d = dv[ok]
    rows = [{"axis": a, "mean [m/s]": float(d[c].mean()), "RMS [m/s]": rms(d[c]),
             "95% |v| [m/s]": float(np.percentile(np.abs(d[c]), 95))} for a, c in
            (("East", "ve"), ("North", "vn"), ("Up", "vu"))]
    sp = np.hypot(d.ve, d.vn)
    rows.append({"axis": "horizontal speed", "mean [m/s]": float(sp.mean()), "RMS [m/s]": rms(sp),
                 "95% |v| [m/s]": float(np.percentile(sp, 95))})
    md(f"{ok.sum()} epochs; median satellites {np.median(d.n_sat):.0f}; median post-fit range-rate "
       f"RMS {np.median(d.rms):.3f} m/s; receiver clock drift median {np.median(d.drift):.2f} m/s "
       f"({np.median(d.drift) / config.C * 1e9:.1f} ns/s).")
    md()
    md_table(pd.DataFrame(rows), "{:.4f}")
    # 60 s mean (wave/berth motion vs noise)
    sm = d.set_index(pd.to_timedelta(d.gpst - d.gpst.iloc[0], unit="s"))[["ve", "vn", "vu"]].resample("60s").mean()
    md("RMS of 60 s means (noise averaged; residual berth motion/systematics): "
       + ", ".join(f"{c} {rms(sm[c]):.4f} m/s" for c in ("ve", "vn", "vu")))
    md()
    fig = plt.figure(figsize=(12, 5.6))
    gs = fig.add_gridspec(3, 2, width_ratios=[2.4, 1])
    th = utc_hours(d.gpst.to_numpy())
    tm = utc_hours(d.gpst.iloc[0] + sm.index.total_seconds().to_numpy())
    axh = fig.add_subplot(gs[:, 1])
    for i, (c, lab, col) in enumerate((("ve", "East", PAL[0]), ("vn", "North", PAL[1]), ("vu", "Up", PAL[2]))):
        a = fig.add_subplot(gs[i, 0])
        a.plot(th, d[c], lw=0.3, color="#b9b8b1", label=f"{'2 Hz' if not quick else '30 s'} epochs")
        a.plot(tm, sm[c], lw=1.2, color=col, label="60 s mean")
        a.set_ylim(-0.25, 0.25)
        a.set_ylabel(f"{lab} [m/s]")
        a.legend(ncol=2, loc="upper right")
        if i == 0:
            a.set_title(f"Doppler velocity at the berth, {day} (truth ~0)")
        if i == 2:
            a.set_xlabel("GPS time of day [h]")
        else:
            a.tick_params(labelbottom=False)
        axh.hist(d[c], bins=np.linspace(-0.2, 0.2, 81), histtype="step", color=col, lw=1.4,
                 label=f"{lab} (RMS {rms(d[c]):.3f} m/s)")
    axh.set_xlabel("velocity [m/s]")
    axh.set_ylabel("epochs")
    axh.set_title("Distribution")
    axh.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(config.FIGURES / "s1_doppler_berth.png")
    plt.close(fig)
    md("Figure: `data/figures/s1_doppler_berth.png`")
    md()
    return t_wls, dv


# ------------------------------------------------------------------------------ (e) underway
def check_underway(day: str, quick: bool):
    raw = config.RAW / "laura_bassi" / day / "obs.crx.gz"
    pq = config.CACHE / "laura_bassi" / day / "obs.parquet"
    if not (raw.exists() or pq.exists()):
        md(f"### {day}: obs.crx.gz not available locally - skipped")
        return None
    obs = load_obs(day)
    nav = load_nav(day)
    bo = bcast(nav)
    klob = obsmodel.klobuchar_params_for_day(day)
    dec = 30 if quick else None
    t = time.perf_counter()
    solver = WlsSolver(bo, iono="klobuchar", tropo="dry+wet", klobuchar=klob)
    traj = solver.solve(obs, decimate_s=dec)
    t_wls = time.perf_counter() - t
    dv = doppler_velocity(obs, bo, traj, decimate_s=dec)
    ok = np.isfinite(dv.ve).to_numpy()
    d = dv[ok].reset_index(drop=True)
    sog = np.hypot(d.ve, d.vn).to_numpy()
    # position-derived speed over 10 s (consistency check: same data)
    tt = traj.subset(traj.ok)
    win = 10.0
    tq = d.gpst.to_numpy()
    p_plus = tt.interp(tq + win / 2)
    p_minus = tt.interp(tq - win / 2)
    lat, lon, _ = ecef2lla(np.nan_to_num(tt.interp(tq)))
    R = enu_rotation(lat, lon)
    dp = np.einsum("nij,nj->ni", R, p_plus - p_minus) / win
    sog_pos = np.hypot(dp[:, 0], dp[:, 1])
    moving = sog > 1.0
    diff = sog - sog_pos
    good = np.isfinite(diff)
    md(f"### {day}")
    md(f"WLS epochs {traj.gpst.size} (valid {traj.ok.sum()}), {t_wls:.1f} s; Doppler epochs {ok.sum()}; "
       f"track from ({tt.lat[0]:.4f}, {tt.lon[0]:.4f}) to ({tt.lat[-1]:.4f}, {tt.lon[-1]:.4f}).")
    md()
    stats = {"day": day, "mean SOG [kn]": sog.mean() / KNOT, "median SOG [kn]": np.median(sog) / KNOT,
             "95% SOG [kn]": np.percentile(sog, 95) / KNOT, "max SOG [kn]": sog.max() / KNOT,
             "moving (>1 m/s) [%]": 100 * moving.mean(),
             "median SOG moving [kn]": np.median(sog[moving]) / KNOT if moving.any() else np.nan,
             "vU RMS [m/s]": rms(d.vu),
             "Doppler-WLS(10 s) SOG median diff [m/s]": float(np.median(diff[good])),
             "Doppler-WLS(10 s) SOG RMS diff [m/s]": rms(diff[good])}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [1, 1.6]})
    sc = ax[0].scatter(np.interp(tq, tt.gpst, tt.lon),
                       np.interp(tq, tt.gpst, tt.lat), c=sog / KNOT, s=1.2, cmap="viridis",
                       vmin=0, vmax=max(1, np.percentile(sog / KNOT, 99)))
    fig.colorbar(sc, ax=ax[0], label="Doppler SOG [kn]")
    ax[0].set_xlabel("longitude [deg]")
    ax[0].set_ylabel("latitude [deg]")
    ax[0].set_title(f"WLS track, {day}")
    th = utc_hours(tq)
    ax[1].plot(th, sog / KNOT, lw=0.5, color=PAL[0], label="Doppler SOG")
    ax[1].plot(th, sog_pos / KNOT, lw=0.5, color=PAL[1], label="WLS position difference (10 s)", alpha=0.8)
    ax[1].set_xlabel("GPS time of day [h]")
    ax[1].set_ylabel("speed over ground [kn]")
    ax[1].set_title("Speed over ground (consistency: same receiver data)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(config.FIGURES / f"s1_underway_sog_{day}.png")
    plt.close(fig)
    md(f"Figure: `data/figures/s1_underway_sog_{day}.png`")
    md()
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    t_all = time.perf_counter()
    md("# S1 core checks")
    md()
    md(f"Generated {dt.datetime.now():%Y-%m-%d %H:%M} by `scripts/s1_core_checks.py`"
       f"{' (--quick)' if args.quick else ''}. Receiver u-blox ZED-F9P, antenna TRSAX4E02, 2 Hz; "
       "band 1 = L1C/E1/B1I, band 5 = L5/E5a/B2a.")
    md()
    day = BERTH_DAYS[0]
    obs = load_obs(day)
    nav = load_nav(day)
    po = PreciseOrbit.from_day(day)
    check_orbits(day, obs, nav, po)
    # ANTEX
    atx = Antex.load()
    keys = atx.find_receiver("TRSAX4E02")
    md("## ANTEX (igs20.atx)")
    md(f"{len(atx.sat)} satellite PRNs, {len(atx.rcv)} receiver antenna entries. "
       f"TRSAX4E02 entries: {keys if keys else 'NOT FOUND'}.")
    if keys:
        e = atx.rcv[keys[0]]
        md("TRSAX4E02 PCO (north, east, up) [mm]: " + "; ".join(
            f"{f}: {tuple(np.round(v, 2))}" for f, v in e["pco"].items() if f in ("G01", "G05", "E01", "E05", "C02", "C05")))
    md()
    abl = {}
    for i, bd in enumerate(BERTH_DAYS):
        o = obs if bd == day else load_obs(bd)
        n = nav if bd == day else load_nav(bd)
        abl[bd] = check_ablation(bd, o, n, po if bd == day else None)
    _t_wls, _ = check_full_rate(day, obs, nav, abl[day][1], args.quick)
    del obs
    md("## (e) Underway: WLS + Doppler speed over ground (broadcast, klobuchar, dry+wet)")
    md("The voyage index shows the ship moored in Trieste 2025-09-26 .. early 2025-10-04; "
       "2025-10-04 = departure day, 2025-10-05 = fully underway in the Adriatic.")
    md()
    st = [s for s in (check_underway(d, args.quick) for d in UNDERWAY_DAYS) if s]
    if st:
        md_table(pd.DataFrame(st), "{:.3f}")
    md(f"Total script runtime {time.perf_counter() - t_all:.0f} s.")
    (config.TABLES / "s1_core_checks.md").write_text("\n".join(MD) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
