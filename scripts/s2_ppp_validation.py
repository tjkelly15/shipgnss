"""S2 PPP validation: MEDI land station, ship at the Trieste berth (C1), troposphere ablation, C3 Pacific.

Run:  uv run python scripts/s2_ppp_validation.py [--no-c3]
Outputs: data/tables/s2_ppp.md, data/figures/s2_ppp_*.png; PPP results cached in data/cache/ppp/.

Accuracy vs consistency (README.md independence rule):
* MEDI position vs the EPN daily SINEX and MEDI ZTD vs the EPN hourly product: ACCURACY (independent truth).
* Ship ZTD/PWV vs Udine radiosonde, EPN BSVZ/PORE ZTD and ERA5 tcwv: ACCURACY (independent references, with
  representativeness errors listed per reference).
* Ship position scatter at the berth: CONSISTENCY (noise floor; no independent position truth), except the
  hourly vertical motion vs the Trieste tide gauge (ACCURACY of the vertical motion, offset removed).
* Troposphere ablation (ZWD estimated vs fixed): CONSISTENCY (differences between runs on the same data).
Satellite code biases and GPS L1/L5 inter-frequency clock biases are estimated from *other* geodetic stations
(GRAZ for Europe, GLPS for C3), never from the station or ship being validated.
"""
from __future__ import annotations

import argparse
import datetime as dt
import pickle
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shipgnss import config
from shipgnss.analysis.pwv import pi_factor, pwv_from_zwd, tm_bevis
from shipgnss.core import geoid, tropo
from shipgnss.core.geodesy import ecef2lla, ecef_to_enu_offsets, enu_rotation
from shipgnss.core.precise import PreciseOrbit
from shipgnss.est.ppp import PppConfig, PppFilter, convergence_time, estimate_satellite_biases
from shipgnss.io.rinex import load_obs, load_obs_file
from shipgnss.validation import landgnss
from shipgnss.validation.era5 import extract_era5, height_correct
from shipgnss.validation.tide import load_trieste_hourly

RAW = config.RAW / "landgnss"
CACHE = config.CACHE / "ppp"
CACHE.mkdir(parents=True, exist_ok=True)
FIG = config.FIGURES
TAB = config.TABLES
SNX = RAW / "snx" / "EUR0OPSSNX_20252690000_01D_01D_SOL.SNX"
TRO = [RAW / "tropo" / f"EUR0OPSFIN_{d}_07D.TRO" for d in (2025264, 2025271)]
ASI = RAW / "tropo" / "ASI0EPNFIN_2025269.TRO"
CODES_GEO = {"G": {"1": "1C", "5": "5Q"}, "E": {"1": "1C", "5": "5Q"}}
CODES_L2 = {"G": {"1": "1C", "5": "2W"}}
BERTH_X0 = np.array([4340021.76, 1066748.18, 4535313.59])
CONV_S = 7200.0           # pre-set: statistics "after convergence" use t >= start + 2 h
LOG: list[str] = []


def log(s=""):
    print(s)
    LOG.append(s)


def md(df: pd.DataFrame, fmt: str = ".3") -> str:
    """Minimal markdown table (no tabulate dependency)."""
    def f(v):
        if isinstance(v, (float, np.floating)):
            return "nan" if not np.isfinite(v) else format(float(v), fmt + "f")
        return str(v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(f(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return chr(10).join(lines)


def stats(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return {"n": 0, "bias": np.nan, "rms": np.nan, "std": np.nan}
    return {"n": int(d.size), "bias": float(d.mean()), "rms": float(np.sqrt(np.mean(d ** 2))), "std": float(d.std())}


def arp_from_marker(xyz, dh_up):
    lat, lon, _ = ecef2lla(np.asarray(xyz)[None])
    return np.asarray(xyz) + enu_rotation(lat[0], lon[0]).T @ np.array([0.0, 0.0, dh_up])


def obs_path(site, doy):
    p = sorted(RAW.joinpath("obs").glob(f"{site}00*_R_2025{doy:03d}0000_01D_30S_MO.crx.gz"))
    return p[0] if p else None


# ------------------------------------------------------------------------------- reference biases
REF = {  # site: (antenna, ARP height above marker [m], marker source)
    "GRAZ": ("LEIAR25.R4      LEIT", 1.964, "snx"),
    "GLPS": ("ASH701945B_M    SCIT", 0.0083, "header"),
}


def ref_biases(site, doy, orbit):
    """Satellite code biases + GPS IFCB from a reference station (cached)."""
    f = CACHE / f"bias_{site}_{doy}.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    p = obs_path(site, doy)
    if p is None:
        log(f"  reference {site} DOY {doy}: no RINEX, no satellite corrections")
        return {}, None
    o15 = load_obs_file(p, CODES_GEO)
    o12 = load_obs_file(p, CODES_L2)
    ant, dh, src = REF[site]
    if src == "snx":
        s = landgnss.read_snx_xyz(SNX, [site]).iloc[0]
        mk = np.array([s.x, s.y, s.z])
    else:
        mk = np.asarray(o15.attrs["header"]["approx_xyz"], float)
    b, ifcb, _ = estimate_satellite_biases(o15, o12, orbit, arp_from_marker(mk, dh),
                                           PppConfig.geodetic(rcv_antenna=ant))
    pickle.dump((b, ifcb), open(f, "wb"))
    return b, ifcb


def run_cached(tag, obs_fn, orbit, cfg, x0, mode):
    f = CACHE / f"{tag}.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    t = time.perf_counter()
    res = PppFilter(cfg).run(obs_fn(), orbit, x0=x0, mode=mode)
    res.diagnostics["wall_s"] = time.perf_counter() - t
    res.config = None          # keep the pickle small (bias tables)
    pickle.dump(res, open(f, "wb"))
    return res


def hours(t, t0=None):
    return (np.asarray(t) - (t[0] if t0 is None else t0)) / 3600.0


# ======================================================================================= MEDI
def medi(orb269):
    log("## 1. IGS/EPN station MEDI00ITA, 2025-09-26 (DOY 269), 30 s - ACCURACY")
    snx = landgnss.read_snx_xyz(SNX, ["MEDI"]).iloc[0]
    truth = np.array([snx.x, snx.y, snx.z])        # ARP = marker (eccentricity 0)
    b, ifcb = ref_biases("GRAZ", 269, orb269)
    log(f"Truth: EPN daily combined SINEX (IGS20 frame, epoch 2025-09-26 12:00), XYZ = {truth.round(4)} m, "
        f"sigma {snx.sx * 1e3:.1f}/{snx.sy * 1e3:.1f}/{snx.sz * 1e3:.1f} mm. Observables GPS C1C/L1C+C5Q/L5Q "
        "(L5-capable Block IIF/III only), Galileo C1C/L1C+C5Q/L5Q; antenna LEIAR20 LEIM (igs20.atx PCO+PCV).")
    gz = landgnss.read_snx_xyz(SNX, ["GRAZ"]).iloc[0]
    dist = np.linalg.norm(np.array([gz.x, gz.y, gz.z]) - truth) / 1000
    log(f"Satellite corrections from GRAZ00AUT (Graz, {dist:.0f} km, SINEX-fixed): {len(b)} code biases "
        f"(GPS L5 IF code biases {min(v for k, v in b.items() if k[0] == 'G'):+.1f} .. "
        f"{max(v for k, v in b.items() if k[0] == 'G'):+.1f} m, Galileo within +-0.3 m), "
        f"IFCB series for {ifcb.sat.nunique() if ifcb is not None else 0} GPS satellites.")
    path = obs_path("MEDI", 269)
    out = {}
    for mode in ("static", "kinematic"):
        for variant, kw in (("", {"code_bias": b, "ifcb": ifcb}), ("_nobias", {})):
            cfg = PppConfig.geodetic(**kw)
            res = run_cached(f"medi_{mode}{variant}", lambda: load_obs_file(path, CODES_GEO), orb269, cfg,
                             truth + np.array([3.0, -3.0, 3.0]), mode)
            out[mode + variant] = res
    # position errors
    rows = []
    for key, res in out.items():
        for nm, tr in (("smoothed", res.traj), ("forward", res.traj_fwd)):
            enu = ecef_to_enu_offsets(tr.xyz, truth)
            t = tr.gpst
            after = t >= t[0] + CONV_S
            e3 = np.linalg.norm(enu, axis=1)
            conv = convergence_time(t, e3, 0.10)
            if key.startswith("static"):
                e = enu[-1]
                rows.append((key, nm, "final epoch", e[0], e[1], e[2], np.hypot(e[0], e[1]), abs(e[2]),
                             np.linalg.norm(e), conv))
            else:
                a = enu[after]
                rms = np.sqrt(np.mean(a ** 2, 0))
                rows.append((key, nm, "RMS t>=2h", rms[0], rms[1], rms[2], np.hypot(rms[0], rms[1]), rms[2],
                             np.sqrt(np.mean(np.sum(a ** 2, 1))), conv))
    pos = pd.DataFrame(rows, columns=["run", "pass", "statistic", "E", "N", "U", "H", "|V|", "3D",
                                      "conv_10cm_s"])
    # ZTD vs EPN (combined) and ASI (single AC, GipsyX)
    epn = landgnss.load_epn_tro(TRO, sites=["MEDI"])
    asi = landgnss.load_epn_tro([ASI], sites=["MEDI"])
    zrows = []
    for key, res in out.items():
        ep = res.epochs
        for refname, ref in (("EPN combined", epn), ("ASI GipsyX", asi)):
            r = ref[(ref.gpst >= ep.gpst.min() + CONV_S) & (ref.gpst <= ep.gpst.max())]
            for col, nm in (("ztd", "smoothed"), ("ztd_fwd", "forward")):
                z = np.interp(r.gpst, ep.gpst, ep[col]) * 1000
                s = stats(z - r.ztd_mm.to_numpy())
                zrows.append((key, refname, nm, s["n"], s["bias"], s["rms"], s["std"]))
    ztd = pd.DataFrame(zrows, columns=["run", "reference", "pass", "n", "bias_mm", "rms_mm", "std_mm"])
    st = pos[(pos.run == "static") & (pos["pass"] == "smoothed")].iloc[0]
    kn = pos[(pos.run == "kinematic") & (pos["pass"] == "smoothed")].iloc[0]
    zs = ztd[(ztd.run == "static") & (ztd.reference == "EPN combined") & (ztd["pass"] == "smoothed")].iloc[0]
    zk = ztd[(ztd.run == "kinematic") & (ztd.reference == "EPN combined") & (ztd["pass"] == "smoothed")].iloc[0]
    log("")
    log("Pre-set S2 targets (pass/fail):")
    log("| target | result | status |\n|---|---|---|")
    log(f"| static < 2 cm horizontal | {st.H * 100:.2f} cm | {'PASS' if st.H < 0.02 else 'FAIL'} |")
    log(f"| static < 5 cm vertical | {st['|V|'] * 100:.2f} cm | {'PASS' if st['|V|'] < 0.05 else 'FAIL'} |")
    log(f"| kinematic < 10 cm 3-D RMS after convergence (t >= 2 h, smoothed) | {kn['3D'] * 100:.2f} cm | "
        f"{'PASS' if kn['3D'] < 0.10 else 'FAIL'} |")
    log(f"| ZTD within 1.5 cm RMS of EPN hourly (static) | {zs.rms_mm:.1f} mm (bias {zs.bias_mm:+.1f}, n={zs.n}) | "
        f"{'PASS' if zs.rms_mm < 15 else 'FAIL'} |")
    log(f"| ZTD within 1.5 cm RMS of EPN hourly (kinematic) | {zk.rms_mm:.1f} mm (bias {zk.bias_mm:+.1f}, "
        f"n={zk.n}) | {'PASS' if zk.rms_mm < 15 else 'FAIL'} |")
    log("")
    log("Position errors vs SINEX [m] (`_nobias` = without the GRAZ satellite corrections):")
    log(md(pos, ".4"))
    log("")
    log("ZTD - reference [mm], hourly epochs (hh:30) with t >= 2 h:")
    log(md(ztd, ".1"))
    r = out["static"].residuals
    u = r[r.used_phase]
    log("")
    log("Post-fit residual RMS (static, smoothed): phase " + ", ".join(
        f"{k} {v * 1000:.1f} mm" for k, v in u.groupby(u.sat.str[0]).res_phase.apply(
            lambda v: np.sqrt(np.nanmean(v ** 2))).items()) + "; code " + ", ".join(
        f"{k} {v:.2f} m" for k, v in r[r.used_code].groupby(r.sat.str[0]).res_code.apply(
            lambda v: np.sqrt(np.nanmean(v ** 2))).items()) + ".")
    for k in ("static", "kinematic"):
        dgn = out[k].diagnostics
        log(f"Diagnostics {k}: {dgn['n_epochs']} epochs, {dgn['n_arcs']} arcs, {dgn['n_resets']} filter "
            f"resets, {dgn['n_slips_repaired']} repaired slips, formal 3-D sigma < 10 cm after "
            f"{dgn['conv_formal_10cm_s'] / 60:.0f} min, runtime {dgn.get('wall_s', np.nan):.1f} s "
            f"(prepare {dgn['timing']['prepare_s']:.1f} s, forward {dgn['timing']['forward_s']:.1f} s, "
            f"backward+smoother {dgn['timing']['backward_s']:.1f} s).")
    # figure
    fig, ax = plt.subplots(4, 1, figsize=(10, 11), sharex=True)
    for k, lab in (("static", "static"), ("kinematic", "kinematic")):
        for tr, ls, nm in ((out[k].traj_fwd, ":", "forward"), (out[k].traj, "-", "smoothed")):
            enu = ecef_to_enu_offsets(tr.xyz, truth)
            ax[0].plot(hours(tr.gpst), np.hypot(enu[:, 0], enu[:, 1]) * 100, ls, lw=0.8, label=f"{lab} {nm}")
            ax[1].plot(hours(tr.gpst), enu[:, 2] * 100, ls, lw=0.8, label=f"{lab} {nm}")
    for a, yl in ((ax[0], "horizontal error [cm]"), (ax[1], "vertical error [cm]")):
        a.set_ylim(-20 if a is ax[1] else 0, 20)
        a.set_ylabel(yl)
        a.grid(alpha=0.3)
        a.legend(fontsize=7, ncol=2)
    for k, c in (("static", "C0"), ("kinematic", "C1")):
        ep = out[k].epochs
        ax[2].plot(hours(ep.gpst, out["static"].epochs.gpst[0]), ep.ztd * 1000, c, lw=0.8, label=f"PPP {k}")
        ax[2].fill_between(hours(ep.gpst, out["static"].epochs.gpst[0]), (ep.ztd - ep.zwd_sigma) * 1000,
                           (ep.ztd + ep.zwd_sigma) * 1000, color=c, alpha=0.2)
    t0 = out["static"].epochs.gpst[0]
    e = epn[(epn.gpst >= t0) & (epn.gpst <= t0 + 86400)]
    ax[2].errorbar(hours(e.gpst, t0), e.ztd_mm, e.ztd_sigma_mm, fmt="ko", ms=3, label="EPN combined (truth)")
    ax[2].set_ylabel("ZTD [mm]")
    ax[2].legend(fontsize=7)
    ax[2].grid(alpha=0.3)
    for k, c in (("static", "C0"), ("kinematic", "C1")):
        ep = out[k].epochs
        z = np.interp(e.gpst, ep.gpst, ep.ztd) * 1000
        ax[3].plot(hours(e.gpst, t0), z - e.ztd_mm, "o-", color=c, ms=3, label=f"PPP {k} - EPN")
    ax[3].axhline(0, color="k", lw=0.5)
    ax[3].axvspan(0, 2, color="0.9")
    ax[3].set_ylabel("ZTD difference [mm]")
    ax[3].set_xlabel("hours of 2025-09-26 (GPS time)")
    ax[3].legend(fontsize=7)
    ax[3].grid(alpha=0.3)
    ax[0].set_title("MEDI00ITA PPP (GPS+Galileo L1/L5 IF, ESA final orbits/clocks) vs EPN SINEX and EPN ZTD")
    fig.tight_layout()
    fig.savefig(FIG / "s2_ppp_medi.png", dpi=130)
    plt.close(fig)
    return out


# ======================================================================================= ship berth
def ship_cfg(b, ifcb, **kw):
    base = {"interval_s": 5.0, "code_bias": b, "ifcb": ifcb}
    base.update(kw)
    return PppConfig.ship(**base)


def ship_runs(orbs, biases):
    out = {}
    for day in ("20250926", "20250927"):
        b, ifcb = biases[day]
        out[day] = run_cached(f"ship_{day}_5s", lambda d=day: load_obs(d), orbs[day], ship_cfg(b, ifcb),
                              BERTH_X0, "kinematic")
    return out


def running_mean(t, v, win_s):
    s = pd.Series(v, index=pd.to_datetime(t, unit="s"))
    return s.rolling(f"{int(win_s)}s", center=True, min_periods=1).mean().to_numpy()


def ship_scatter(runs):
    log("")
    log("## 2. Ship at the Trieste berth (C1), kinematic PPP at 5 s (2 Hz decimated)")
    log("Moored ship: position scatter is a CONSISTENCY statistic (motion noise floor; real mooring motion, "
        "tide and draft changes are included). Vertical high-pass = deviation from a centred 1-h running mean "
        "(removes tide/draft); the 1-h mean height is compared with the Trieste tide gauge (ACCURACY of the "
        "vertical motion; mean offset removed: no datum tie). Statistics for t >= start + 2 h, smoothed.")
    rows = []
    tide = load_trieste_hourly("2025-09-25", "2025-09-29")
    tide_rows = []
    for day, res in runs.items():
        for nm, tr in (("smoothed", res.traj), ("forward", res.traj_fwd)):
            t = tr.gpst
            k = t >= t[0] + CONV_S
            ref = np.nanmedian(tr.xyz[k], 0)
            enu = ecef_to_enu_offsets(tr.xyz, ref)
            hz = np.hypot(enu[k, 0] - enu[k, 0].mean(), enu[k, 1] - enu[k, 1].mean())
            hp = enu[:, 2] - running_mean(t, enu[:, 2], 3600)
            rows.append((day, nm, k.sum(), np.std(enu[k, 0]), np.std(enu[k, 1]), np.quantile(hz, 0.68),
                         np.quantile(hz, 0.95), np.std(enu[k, 2]), np.std(hp[k]), np.quantile(np.abs(hp[k]), 0.95)))
            if nm == "smoothed":
                # hourly mean ellipsoidal height vs tide gauge (gauge hourly instantaneous)
                g = tide[(tide.gpst >= t[k][0] + 1800) & (tide.gpst <= t[-1] - 1800)]
                hh = np.array([np.nanmean(tr.h[(t >= tg - 1800) & (t < tg + 1800)]) for tg in g.gpst])
                d = (hh - hh.mean()) - (g.h_tgzero_m.to_numpy() - g.h_tgzero_m.mean())
                tide_rows.append((day, len(g), np.corrcoef(hh, g.h_tgzero_m)[0, 1], np.sqrt(np.mean(d ** 2)),
                                  np.ptp(g.h_tgzero_m), np.ptp(hh)))
    sc = pd.DataFrame(rows, columns=["day", "pass", "n_epochs", "std E [m]", "std N [m]", "H 68% [m]",
                                     "H 95% [m]", "std U [m]", "std U high-pass [m]", "|U| hp 95% [m]"])
    log(md(sc, ".3"))
    td = pd.DataFrame(tide_rows, columns=["day", "n hours", "r", "RMS diff [m]", "gauge range [m]",
                                          "PPP range [m]"])
    log("")
    log("Hourly PPP height (solid tide removed) vs Trieste Molo Sartorio gauge (5.2 km), offsets removed:")
    log(md(td, ".3"))
    for day, res in runs.items():
        dgn = res.diagnostics
        log(f"Diagnostics {day}: {dgn['n_epochs']} epochs, {dgn['n_arcs']} arcs, {dgn['n_slips_repaired']} "
            f"slips repaired (Doppler+GF), {dgn['n_resets']} filter resets, runtime {dgn.get('wall_s', np.nan):.0f} s.")
    # figure
    fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    t0 = runs["20250926"].traj.gpst[0]
    for day, res in runs.items():
        tr = res.traj
        k = tr.gpst >= tr.gpst[0] + CONV_S
        enu = ecef_to_enu_offsets(tr.xyz, np.nanmedian(runs["20250927"].traj.xyz, 0))
        ax[0].plot(hours(tr.gpst, t0), enu[:, 0], lw=0.5, color="C0", label="East" if day.endswith("26") else None)
        ax[0].plot(hours(tr.gpst, t0), enu[:, 1], lw=0.5, color="C1", label="North" if day.endswith("26") else None)
        ax[1].plot(hours(tr.gpst, t0), enu[:, 2], lw=0.5, color="C2", label="PPP up (5 s)" if day.endswith("26") else None)
        ax[1].plot(hours(tr.gpst, t0), running_mean(tr.gpst, enu[:, 2], 3600), color="k", lw=1,
                   label="1-h running mean" if day.endswith("26") else None)
        ax[2].plot(hours(tr.gpst, t0), enu[:, 2] - running_mean(tr.gpst, enu[:, 2], 3600), lw=0.4, color="C2")
        ax[0].axvspan(hours(tr.gpst[:1], t0)[0], hours(tr.gpst[:1], t0)[0] + 2, color="0.9")
    g = tide[(tide.gpst >= t0) & (tide.gpst <= t0 + 40 * 3600)]
    up27 = ecef_to_enu_offsets(runs["20250927"].traj.xyz, np.nanmedian(runs["20250927"].traj.xyz, 0))[:, 2]
    ax[1].plot(hours(g.gpst, t0), g.h_tgzero_m - g.h_tgzero_m.mean() + np.nanmean(up27), "rs", ms=3,
               label="Trieste tide gauge (offset removed)")
    ax[0].set_ylabel("horizontal [m]")
    ax[1].set_ylabel("up [m]")
    ax[2].set_ylabel("up - 1 h mean [m]")
    ax[2].set_xlabel("hours since 2025-09-26 08:36 UTC")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=7, loc="upper right")
    ax[0].set_ylim(-1, 1)
    ax[1].set_ylim(-1.2, 1.2)
    ax[2].set_ylim(-0.6, 0.6)
    ax[0].set_title("R/V Laura Bassi moored in Trieste: kinematic PPP (consistency; tide gauge = accuracy)")
    fig.tight_layout()
    fig.savefig(FIG / "s2_ppp_ship_berth.png", dpi=130)
    plt.close(fig)
    return sc, td


def ship_pwv(runs):
    log("")
    log("## 3. Ship PWV at the berth vs independent references - ACCURACY")
    era = pd.read_csv(config.RAW / "era5" / "era5_C1_trieste_berth.csv")
    out_rows, series = [], {}
    sonde = pd.read_csv(config.RAW / "radiosonde" / "pwv_udine_rivolto.csv")
    epn = landgnss.load_epn_tro(TRO, sites=["BSVZ", "PORE"])
    sites = landgnss.read_sites(TRO[0]).set_index("site")
    allp = []
    for day, res in runs.items():
        ep = res.epochs.copy()
        lat, lon, h = ecef2lla(ep[["x", "y", "z"]].to_numpy())
        H = geoid.orthometric(lat, lon, h)
        # ERA5 surface pressure/temperature moved to the antenna (independent of GNSS)
        sp = np.interp(ep.gpst, era.gpst, era.sp)
        t2 = np.interp(ep.gpst, era.gpst, era.t2m)
        zs = np.interp(ep.gpst, era.gpst, era.zsfc)
        tcwv = np.interp(ep.gpst, era.gpst, era.tcwv)
        _, sp_a = height_correct(tcwv, sp, t2, zs, H)
        ts_a = t2 + 0.0065 * (zs - H)
        zhd = tropo.saastamoinen_zhd(lat, H, sp_a / 100.0)
        zwd = ep.ztd.to_numpy() - zhd
        tm = tm_bevis(ts_a)
        ep["H"], ep["zhd_era5"], ep["zwd_true"], ep["tm"] = H, zhd, zwd, tm
        ep["pwv"] = pwv_from_zwd(zwd, tm)
        ep["pwv_sigma"] = pwv_from_zwd(ep.zwd_sigma, tm)
        ep["day"] = day
        allp.append(ep)
    ep = pd.concat(allp, ignore_index=True)
    t_ok = ep.gpst >= ep.groupby("day").gpst.transform("min") + CONV_S
    ep = ep[t_ok].reset_index(drop=True)
    Hs = float(np.median(ep.H))
    log(f"PWV = Pi(Tm) (ZTD_PPP - ZHD), ZHD = Saastamoinen with ERA5 sp moved from the model orography "
        f"(301 m) to the antenna (H = {Hs:.1f} m above EGM96; hypsometric), Tm = 70.2 + 0.72 Ts (Bevis) with "
        f"ERA5 t2m lapse-rate corrected (-6.5 K/km); a-priori ZHD in the filter (standard atmosphere) "
        f"only shifts the ZWD state. Statistics use t >= start + 2 h of each day (smoothed).")

    def window_mean(t0, t1):
        m = (ep.gpst >= t0) & (ep.gpst < t1)
        return (ep.pwv[m].mean(), ep.ztd[m].mean() * 1000, m.sum()) if m.sum() > 50 else (np.nan, np.nan, 0)

    # (a) radiosonde Udine 72 km: GNSS mean over launch .. launch + 1.5 h (ascent), sonde height-corrected
    rs = sonde[(sonde.gpst_nominal > ep.gpst.min() - 3600) & (sonde.gpst_nominal < ep.gpst.max())]
    rr = []
    for _, s in rs.iterrows():
        g, _, n = window_mean(s.gpst_nominal - 1800, s.gpst_nominal + 5400)
        ref = s.pwv_mm * np.exp(-(Hs - 51.0) / 2000.0)
        rr.append((s.launch_utc, g, s.pwv_mm, ref, g - ref, n))
    rsd = pd.DataFrame(rr, columns=["launch UTC", "GNSS PWV", "sonde PWV (51 m)", "sonde at antenna",
                                    "diff", "n GNSS epochs"]).dropna()
    s = stats(rsd["diff"])
    out_rows.append(("Udine/Rivolto radiosonde 16045 (72 km NW, 51 m)", "PWV [mm]", s["n"], s["bias"], s["rms"],
                     ("sonde 1-2 mm; 72 km land/sea representativeness 2-3 mm; balloon drift; height "
                     "correction (51 m -> antenna, 2 km wet scale height) < 0.5 mm")))
    series["sonde"] = (rs.gpst_nominal.to_numpy() + 1800, rs.pwv_mm.to_numpy() * np.exp(-(Hs - 51) / 2000))
    # (b) EPN ZTD BSVZ / PORE moved to the ship antenna height (landgnss.ztd_to_height, orthometric heights)
    epn_rows = {}
    for site in ("BSVZ", "PORE"):
        e = epn[(epn.site.str[:4] == site) & (epn.gpst >= ep.gpst.min()) & (epn.gpst <= ep.gpst.max())]
        Hst = float(sites.loc[sites.index.str[:4] == site, "h_geoid_m"].iloc[0])
        latst = float(sites.loc[sites.index.str[:4] == site, "lat_deg"].iloc[0])
        zt = landgnss.ztd_to_height(e.ztd_mm.to_numpy(), Hst, Hs, lat_deg=latst)
        gz = np.array([window_mean(t - 1800, t + 1800)[1] for t in e.gpst])
        d = gz - zt
        s = stats(d)
        pif = float(pi_factor(np.median(ep.tm)))
        epn_rows[site] = (e.gpst.to_numpy(), zt)
        dist = f"{'6 km E' if site == 'BSVZ' else '46 km S'}, H {Hst:.0f} m"
        out_rows.append((f"EPN {site} ZTD ({dist}) at ship height", "ZTD [mm]", s["n"], s["bias"], s["rms"],
                         (f"EPN 2-6 mm; height transfer {Hst:.0f} -> {Hs:.0f} m "
                         f"({'~1-2 cm: ZHD by pressure ratio, ZWD with 2 km scale height; wet-profile error 3-8 mm' if site == 'BSVZ' else '< 2 mm'}); "
                         f"horizontal separation; PWV equivalent bias {s['bias'] * pif:+.1f} mm, RMS {s['rms'] * pif:.1f} mm")))
    # (c) ERA5 tcwv (berth cell, Karst orography 301 m) height-corrected to the antenna
    e = era[(era.gpst >= ep.gpst.min() + 1800) & (era.gpst <= ep.gpst.max() - 1800)]
    tc, _ = height_correct(e.tcwv, e.sp, e.t2m, e.zsfc, Hs)
    gp = np.array([window_mean(t - 1800, t + 1800)[0] for t in e.gpst])
    s = stats(gp - tc)
    out_rows.append(("ERA5 tcwv (0.25 deg cell, orography 301 m) height-corrected", "PWV [mm]", s["n"], s["bias"],
                     s["rms"], ("ERA5 1-2 mm; cell mixes sea and Karst: height correction exp(dz/2 km) "
                     "uncertain by ~1-2 mm; hourly sampling; ERA5 sp also used for our ZHD (shared, ~0.4 mm per hPa)")))
    series["era5"] = (e.gpst.to_numpy(), np.asarray(tc))
    tab = pd.DataFrame(out_rows, columns=["reference", "quantity", "n", "bias (PPP - ref)", "RMS", "error budget"])
    log("")
    log(md(tab, ".1"))
    log("")
    log("Radiosonde matches:")
    log(md(rsd, ".1"))
    log(f"PPP PWV formal 1-sigma (from ZWD sigma): median {np.median(ep.pwv_sigma):.2f} mm. "
        f"Mean ZHD(ERA5) {np.mean(ep.zhd_era5) * 1000:.0f} mm vs a-priori ZHD (standard atmosphere) "
        f"{np.mean(ep.zhd_apriori) * 1000:.0f} mm.")
    # figure
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    t0 = ep.gpst.min()
    for i, (_, g) in enumerate(ep.groupby("day")):
        ax[0].plot(hours(g.gpst, t0), g.pwv, lw=0.5, color="C0", label="ship PPP PWV (5 s)" if i == 0 else None)
        ax[0].fill_between(hours(g.gpst, t0), g.pwv - g.pwv_sigma, g.pwv + g.pwv_sigma, color="C0", alpha=0.2)
        ax[1].plot(hours(g.gpst, t0), g.ztd * 1000, lw=0.5, color="C0", label="ship PPP ZTD" if i == 0 else None)
    ax[0].plot(hours(series["era5"][0], t0), series["era5"][1], "g^-", ms=3, lw=0.8, label="ERA5 tcwv (height-corr.)")
    ax[0].plot(hours(series["sonde"][0], t0), series["sonde"][1], "rD", ms=7, label="Udine radiosonde (72 km)")
    ax[0].set_ylabel("PWV [mm]")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    for site, c in (("BSVZ", "m"), ("PORE", "C1")):
        ax[1].plot(hours(epn_rows[site][0], t0), epn_rows[site][1], "o", color=c, ms=3,
                   label=f"EPN {site} at ship height")
    ax[1].set_ylabel("ZTD [mm]")
    ax[1].set_xlabel("hours since 2025-09-26 10:36 UTC (2 h after first epoch)")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    ax[0].set_title("Ship PWV/ZTD at the Trieste berth vs independent references (accuracy)")
    fig.tight_layout()
    fig.savefig(FIG / "s2_ppp_pwv.png", dpi=130)
    plt.close(fig)
    return tab


def ablation(orbs, biases):
    log("")
    log("## 4. PPP-level troposphere ablation at the berth (2025-09-26, 5 s, kinematic) - CONSISTENCY")
    b, ifcb = biases["20250926"]
    runs = {}
    for mode in ("estimate", "fixed_zero", "fixed_model"):
        runs[mode] = run_cached(f"ship_20250926_5s{'' if mode == 'estimate' else '_' + mode}",
                                lambda: load_obs("20250926"), orbs["20250926"], ship_cfg(b, ifcb, tropo=mode),
                                BERTH_X0, "kinematic")
    ref = runs["estimate"]
    t = ref.traj.gpst
    k = t >= t[0] + CONV_S
    r0 = np.nanmedian(ref.traj.xyz[k], 0)
    up = {m: ecef_to_enu_offsets(r.traj.xyz, r0) for m, r in runs.items()}
    rows = []
    zwd_mean = ref.epochs.zwd[k].mean()
    for m, r in runs.items():
        e = up[m]
        d = e[k] - up["estimate"][k]
        hp = e[:, 2] - running_mean(t, e[:, 2], 3600)
        zf = {"estimate": "estimated (RW 2 cm/sqrt(h))", "fixed_zero": "fixed 0",
              "fixed_model": f"fixed Saastamoinen std. atm. ({r.epochs.zwd_model.mean() * 1000:.0f} mm)"}[m]
        rows.append((m, zf, d[:, 2].mean(), d[:, 2].std(), d[:, 0].mean(), d[:, 1].mean(), e[k, 2].std(),
                     np.std(hp[k]), np.sqrt(np.nanmean(r.residuals.res_phase[r.residuals.used_phase] ** 2)) * 1000))
    tab = pd.DataFrame(rows, columns=["run", "ZWD", "mean dU vs estimated [m]", "std dU [m]", "mean dE [m]",
                                      "mean dN [m]", "std U [m]", "std U high-pass [m]", "phase RMS [mm]"])
    log(f"Estimated ZWD mean {zwd_mean * 1000:.0f} mm (t >= 2 h). Expected height shift when a zenith delay "
        f"error dZ is ignored (positive dZ left in the ranges): the height RISES by ~2-4 x dZ for a 10 deg mask.")
    log(md(tab, ".3"))
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for m, c in (("estimate", "C0"), ("fixed_zero", "C3"), ("fixed_model", "C2")):
        ax[0].plot(hours(t), running_mean(t, up[m][:, 2], 600), c, lw=1, label=f"ZWD {m} (10-min mean)")
    ax[0].set_ylabel("up [m]")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    ax[1].plot(hours(ref.epochs.gpst), ref.epochs.zwd * 1000, "C0", label="estimated ZWD")
    ax[1].fill_between(hours(ref.epochs.gpst), (ref.epochs.zwd - ref.epochs.zwd_sigma) * 1000,
                       (ref.epochs.zwd + ref.epochs.zwd_sigma) * 1000, color="C0", alpha=0.25)
    ax[1].plot(hours(ref.epochs.gpst), ref.epochs.zwd_model * 1000, "C2", label="climatological model")
    ax[1].set_ylabel("ZWD [mm]")
    ax[1].set_xlabel("hours since 2025-09-26 08:36 UTC")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    ax[0].set_title("Water vapour's effect on PPP height at the berth (consistency)")
    fig.tight_layout()
    fig.savefig(FIG / "s2_ppp_ablation.png", dpi=130)
    plt.close(fig)
    return tab


def c3(orb):
    log("")
    log("## 5. C3 equatorial Pacific 2025-11-02 (underway), kinematic PPP 5 s, PWV vs ERA5 tcwv along the PPP "
        "track - ACCURACY")
    b, ifcb = ref_biases("GLPS", 306, orb)
    cfg = ship_cfg(b, ifcb, pos_model="white", sigma_pos_white=30.0)
    res = run_cached("ship_20251102_5s", lambda: load_obs("20251102"), orb, cfg, None, "kinematic")
    ep = res.epochs
    k = ep.gpst >= ep.gpst.min() + CONV_S
    ep = ep[k].reset_index(drop=True)
    lat, lon, h = ecef2lla(ep[["x", "y", "z"]].to_numpy())
    H = geoid.orthometric(lat, lon, h)
    hr = np.floor(ep.gpst / 3600) * 3600 + 1800
    g = pd.DataFrame({"hr": hr, "lat": lat, "lon": lon, "H": H, "ztd": ep.ztd, "sig": ep.zwd_sigma}).groupby("hr").mean()
    g = g[g.index.to_series().map(lambda x: ((hr == x).sum()) > 300)]
    f = CACHE / "era5_c3_track.pkl"
    if f.exists():
        e5 = pickle.load(open(f, "rb"))
    else:
        e5 = extract_era5(g.index.to_numpy(), g.lat.to_numpy(), g.lon.to_numpy(), variables=("tcwv", "sp", "t2m", "zsfc"))
        pickle.dump(e5, open(f, "wb"))
    tc, sp_a = height_correct(e5.tcwv.to_numpy(), e5.sp.to_numpy(), e5.t2m.to_numpy(), e5.zsfc.to_numpy(), g.H.to_numpy())
    ts = e5.t2m.to_numpy() + 0.0065 * (e5.zsfc.to_numpy() - g.H.to_numpy())
    zhd = tropo.saastamoinen_zhd(g.lat.to_numpy(), g.H.to_numpy(), sp_a / 100)
    pwv = pwv_from_zwd(g.ztd.to_numpy() - zhd, tm_bevis(ts))
    s = stats(pwv - tc)
    trk = res.traj
    spd = np.linalg.norm(np.diff(trk.xyz, axis=0), axis=1) / np.diff(trk.gpst)
    log(f"Reference satellite corrections from IGS GLPS00ECU (Galapagos, header position): {len(b)} code biases, "
        f"IFCB for {ifcb.sat.nunique() if ifcb is not None else 0} GPS satellites. Position model white noise "
        f"(30 m): heave/waves. Track {lat.min():.2f}..{lat.max():.2f} N, {lon.min():.2f}..{lon.max():.2f} E, "
        f"median speed {np.nanmedian(spd):.1f} m/s.")
    log(f"PWV(PPP) - ERA5 tcwv (hourly, ERA5 bilinear at the hourly-mean PPP position): n = {s['n']}, "
        f"bias {s['bias']:+.1f} mm, RMS {s['rms']:.1f} mm, std {s['std']:.1f} mm; ERA5 range "
        f"{np.nanmin(tc):.1f}-{np.nanmax(tc):.1f} mm. Error budget: ERA5 tcwv 1.5-3 mm in the tropics; Tm (Bevis, "
        f"mid-latitude fit) +-2 %; ERA5 sp for ZHD ~1 hPa (0.4 mm); hourly representativeness at 0.25 deg.")
    dgn = res.diagnostics
    log(f"Diagnostics: {dgn['n_epochs']} epochs, {dgn['n_arcs']} arcs, {dgn['n_slips_repaired']} slips repaired, "
        f"runtime {dgn.get('wall_s', np.nan):.0f} s.")
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    t0 = res.epochs.gpst.min()
    ax[0].plot(hours(ep.gpst, t0), pwv_from_zwd(ep.ztd - np.interp(ep.gpst, g.index, zhd), 270.0), lw=0.4,
               color="C0", alpha=0.6, label="PPP PWV (5 s; Tm 270 K for display)")
    ax[0].plot(hours(g.index.to_numpy(), t0), pwv, "C0o-", ms=3, label="PPP PWV hourly")
    ax[0].plot(hours(g.index.to_numpy(), t0), tc, "g^-", ms=3, label="ERA5 tcwv along PPP track")
    ax[0].set_ylabel("PWV [mm]")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    ax[1].plot(hours(g.index.to_numpy(), t0), pwv - tc, "ko-", ms=3)
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set_ylabel("PPP - ERA5 [mm]")
    ax[1].set_xlabel("hours of 2025-11-02 (GPS time)")
    ax[1].grid(alpha=0.3)
    ax[0].set_title("C3 equatorial Pacific: ship PPP PWV vs ERA5 (accuracy)")
    fig.tight_layout()
    fig.savefig(FIG / "s2_ppp_c3.png", dpi=130)
    plt.close(fig)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-c3", action="store_true")
    a = ap.parse_args()
    t_all = time.perf_counter()
    log("# S2 PPP validation")
    log(f"Generated {dt.datetime.now():%Y-%m-%d %H:%M} by `scripts/s2_ppp_validation.py` (`shipgnss.est.ppp`).")
    log("Float PPP: GPS+Galileo L1/L5 (E1/E5a) iono-free code+phase, ESA0MGNFIN orbits/30 s clocks, igs20.atx "
        "satellite+receiver PCO/PCV, wind-up, solid tide, Shapiro, Saastamoinen+Niell a priori, ZWD random walk "
        "2 cm/sqrt(h), 10 deg mask, sigma/sin(el), forward EKF + backward filter (two-filter smoother). Code "
        "sigma (zenith, IF) 1 m geodetic / 3 m ship; phase 6 mm / 10 mm. Kinematic random walk 1e-4 m^2/s "
        "(berth, MEDI), white noise underway (C3).")
    log("Satellite antenna model: ESA products were generated with ESA23 antenna values; we apply igs20.atx "
        "(GPS IIF have no L5 entry -> L2 values; Galileo values are the published chamber calibrations used by "
        "both). Residual GPS PCO inconsistencies map almost entirely into the satellite clocks (mm-level range).")
    log("")
    orbs = {d: PreciseOrbit.from_day(d) for d in ("20250926", "20250927")}
    medi(orbs["20250926"])
    biases = {"20250926": ref_biases("GRAZ", 269, orbs["20250926"]),
              "20250927": ref_biases("GRAZ", 270, orbs["20250927"])}
    runs = ship_runs(orbs, biases)
    ship_scatter(runs)
    ship_pwv(runs)
    ablation(orbs, biases)
    if not a.no_c3:
        try:
            c3(PreciseOrbit.from_day("20251102"))
        except Exception as ex:          # report, do not hide
            log(f"C3 failed: {type(ex).__name__}: {ex}")
    log("")
    log(f"Total script runtime {time.perf_counter() - t_all:.0f} s (cached PPP runs are reused).")
    (TAB / "s2_ppp.md").write_text("\n".join(LOG) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
