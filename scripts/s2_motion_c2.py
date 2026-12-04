"""S2: ship motion (heave, sway, roll proxy) from TDCP and heave-corrected GNSS-IR underway.

Cases
    C2a 2025-10-04  Trieste berth in the morning, departure in the afternoon, then underway
    C2b 2025-10-05  underway all day in the Adriatic
    C1  2025-09-26  moored all day (near-zero-motion control: noise floor); C1b 2025-09-27 second berth day

Pipeline per day: code WLS track (est.wls, 1 Hz; cached) -> TDCP L1 displacements at 2 Hz
(analysis.motion) -> heave zeta(t) (high-pass 25 s), wave/reflection/slow bands, Welch spectra, COG,
along/cross-track sway, roll/pitch proxy (lever arm L = 17 m, ASSUMED) -> GNSS-IR arcs with ship-frame
azimuth (heading = COG), uncorrected vs heave-corrected far window, uncorrected vs tilt-corrected near
window. Consistency checks (same ship data, not accuracy): integrated Doppler vertical velocity
(est.doppler) vs TDCP, code-WLS heights vs TDCP.

Outputs
    data/tables/s2_motion_summary.csv|md     heave RMS, dominant period, sway, roll proxy, dRH bound
    data/tables/s2_gnssir_c2_arcs.csv        arcs (case, window, uncorrected/_hc/_tc columns)
    data/tables/s2_gnssir_c2_qc.csv|md       QC counts with vs without heave correction
    data/figures/s2_motion_heave.png         heave series, vertical/horizontal spectra, hourly RMS
    data/figures/s2_motion_bands.png         band separation + Doppler/WLS consistency
    data/figures/s2_motion_roll.png          roll proxy distribution and dRH bound
    data/figures/s2_gnssir_c2_heave.png      heave-corrected vs uncorrected GNSS-IR underway

usage: uv run python scripts/s2_motion_c2.py [--no-cache]
"""
from __future__ import annotations

import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shipgnss import config
from shipgnss.analysis.gnssir import (
    BAND_COLORS,
    GnssIrConfig,
    GnssIrProcessor,
    band_cross_check,
    stacked_spectrum,
)
from shipgnss.analysis.motion import MotionConfig, MotionProcessor, bandpass, receiver_track, welch_psd
from shipgnss.core.orbits import BroadcastOrbit
from shipgnss.est.trajectory import Trajectory
from shipgnss.io.rinex import load_nav, load_obs

CASES = {"20250926": "C1", "20250927": "C1b", "20251004": "C2a", "20251005": "C2b"}
CACHE = config.CACHE / "s2_motion"
CACHE.mkdir(parents=True, exist_ok=True)
USE_CACHE = "--no-cache" not in sys.argv
# categorical slots (fixed order): blue, orange, aqua, yellow, then gray for "uncorrected"
COL = {"C1": "#2a78d6", "C1b": "#1baf7a", "C2a": "#eda100", "C2b": "#eb6834"}
GRAY = "#8a8a85"
WINDOWS = {"std 3-15": {"el_min": 3.0, "el_max": 15.0, "min_points": 600, "min_dsine": 0.10},
           "low 3-8": {"el_min": 3.0, "el_max": 8.0, "min_points": 400, "min_dsine": 0.05}}


def cached(name, fn):
    f = CACHE / f"{name}.parquet"
    if USE_CACHE and f.exists():
        return pd.read_parquet(f)
    df = fn()
    df.attrs = {}
    df.to_parquet(f)
    return df


def day_products(day):
    obs = load_obs(day)
    orb = BroadcastOrbit(load_nav(day))
    src = {}

    def _track():
        tr, s = receiver_track(obs, orb, step_s=1.0, day=day)
        src["track"] = s
        return tr.to_frame()

    trf = cached(f"{day}_track", _track)
    tr = Trajectory.from_frame(trf)
    mp = MotionProcessor(orb, MotionConfig())
    d = cached(f"{day}_tdcp", lambda: mp.tdcp(obs, tr))
    m = cached(f"{day}_motion", lambda: mp.motion(d))
    return obs, orb, tr, trf, mp, d, m, src.get("track", "cached")


def departure_time(m: pd.DataFrame, v=1.0, hold_s=600.0):
    """First time after which the TDCP speed stays above v for hold_s (NaN if never, or if the ship is
    already underway in the first 30 min of the file)."""
    t, s = m["gpst"].to_numpy(), m["speed"].to_numpy()
    fast = s > v
    n = int(hold_s * 2)
    run = np.convolve(fast.astype(int), np.ones(n, int), "valid")
    k = np.flatnonzero(run == n)
    if not k.size or t[k[0]] - t[0] < 1800.0:      # never moving, or already underway at file start
        return np.nan
    return float(t[k[0]])


def fmt_md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.3g}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


T_REF = 1443571200.0 + 18.0     # gpst of 2025-10-04 00:00:00 UTC


def hours_since_ref(t):
    """Hours since 2025-10-04 00:00 UTC (no wrap at midnight; the daily files start 23:59:42 UTC)."""
    return (np.asarray(t, float) - T_REF) / 3600.0


def utc_h(t):
    return ((np.asarray(t) - 18) % 86400) / 3600


def main():
    t0 = time.perf_counter()
    prod, summ, t_dep = {}, [], {}
    for day, case in CASES.items():
        obs, orb, tr, trf, mp, d, m, src = day_products(day)
        prod[day] = {"obs": obs, "orb": orb, "tr": tr, "trf": trf, "mp": mp, "d": d, "m": m}
        t_dep[day] = departure_time(m)
        parts = {"all day": m}
        if np.isfinite(t_dep[day]):
            parts = {"berth": m[m.gpst < t_dep[day] - 600], "underway": m[m.gpst > t_dep[day] + 600]}
        for part, g in parts.items():
            s = mp.summary(g, f"{case} {part}")
            s |= {"case": case, "day": day, "part": part, "track_source": src,
                      "tdcp_ok_frac": float(d["ok"].mean()), "tdcp_rows_rejected": d.attrs.get("n_rejected", np.nan)}
            summ.append(s)
        print(f"{day} {case}: motion done ({time.perf_counter() - t0:.0f} s), departure "
              f"{utc_h(t_dep[day]) if np.isfinite(t_dep[day]) else '-'} h UTC")
    summ = pd.DataFrame(summ)
    cols = ["case", "day", "part", "hours", "speed_median_ms", "heave_rms_m", "heave_p99_abs_m",
            "dominant_period_s", "refl_band_rms_m", "sway_cross_rms_m", "sway_along_rms_m", "roll_rms_deg",
            "roll_p99_deg", "pitch_rms_deg", "drh_tilt_rms_m", "drh_tilt_p99_m", "lever_arm_m",
            "tdcp_ok_frac", "track_source"]
    summ = summ[cols]
    summ.to_csv(config.TABLES / "s2_motion_summary.csv", index=False)

    # ------------------------------------------------------------ consistency: Doppler and WLS heights
    cons = []
    try:
        from shipgnss.est.doppler import doppler_velocity
        dsrc = "est.doppler"
    except ImportError:
        doppler_velocity, dsrc = None, "none"
    P = prod["20251005"]
    m5 = P["m"]
    win = (m5.gpst > m5.gpst.iloc[0] + 6 * 3600) & (m5.gpst < m5.gpst.iloc[0] + 8 * 3600)
    mw = m5[win & (m5.seg == m5[win].seg.mode().iat[0])]
    dop = None
    if doppler_velocity is not None:
        sub = P["obs"][P["obs"].gpst.between(mw.gpst.iloc[0], mw.gpst.iloc[-1])]
        dop = doppler_velocity(sub, P["orb"], P["tr"], systems=("G", "E")).sort_values("gpst")
        vu = np.interp(mw.gpst, dop.gpst, dop.vu)
        zd = bandpass(np.cumsum(vu) * 0.5, 2.0, (None, 25.0))
        r = np.corrcoef(zd[240:-240], mw.zeta.to_numpy()[240:-240])[0, 1]
        cons.append({"check": "integrated Doppler vu vs TDCP zeta (C2b, 2 h)", "source": dsrc,
                         "corr": r, "rms_diff_m": float(np.sqrt(np.mean((zd - mw.zeta.to_numpy())[240:-240] ** 2)))})
    trf5 = P["trf"]
    hw = np.interp(mw.gpst, trf5.gpst, trf5.h)
    hw_wave = bandpass(hw - hw.mean(), 2.0, (3.0, 20.0))
    cons.append({"check": "code-WLS height wave band vs TDCP wave band (C2b, 2 h)", "source": "est.wls",
                     "corr": np.corrcoef(hw_wave[240:-240], mw.u_wave.to_numpy()[240:-240])[0, 1],
                     "rms_diff_m": float(np.std(hw_wave[240:-240] - mw.u_wave.to_numpy()[240:-240]))})
    cons = pd.DataFrame(cons)

    # ------------------------------------------------------------ two-peak heave: wave forcing vs roll coupling
    from scipy import signal as _sig
    seg = m5.groupby("seg").size().idxmax()
    ms = m5[m5.seg == seg]
    f, puu = _sig.welch(ms.u_wave.to_numpy(), fs=2.0, nperseg=2048)
    _, coh_uc = _sig.coherence(ms.u_wave.to_numpy(), ms.cross_wave.to_numpy(), fs=2.0, nperseg=2048)
    _, coh_ua = _sig.coherence(ms.u_wave.to_numpy(), ms.along_wave.to_numpy(), fs=2.0, nperseg=2048)
    with np.errstate(divide="ignore"):
        per = 1 / f
    peaks = []
    for name, (lo, hi) in (("short (wind sea)", (3.0, 9.0)), ("long", (10.0, 20.0))):
        mk = (per >= lo) & (per <= hi)
        k = np.flatnonzero(mk)[np.argmax(puu[mk])]
        peaks.append({"peak": name, "period_s": per[k], "psd_m2_per_hz": puu[k],
                      "coherence_heave_cross": coh_uc[k], "coherence_heave_along": coh_ua[k]})
    peaks = pd.DataFrame(peaks)

    # ------------------------------------------------------------ GNSS-IR: uncorrected vs heave-corrected
    arcs_all, procs = [], {}
    runs = [("20251005", "std 3-15"), ("20251005", "low 3-8"), ("20251004", "std 3-15"),
            ("20251004", "low 3-8"), ("20250926", "std 3-15")]
    geos = {}
    for day, wname in runs:
        P = prod[day]
        m = P["m"]
        if day not in geos:
            hd = (m.gpst.to_numpy(), m.heading_used.to_numpy())
            gp = GnssIrProcessor(GnssIrConfig(el_min=2.0, el_max=16.0), P["orb"])
            track = P["tr"] if CASES[day].startswith("C2") else np.asarray(P["obs"].attrs["header"]["approx_xyz"])
            geos[day] = gp.geometry(P["obs"], track, heading=hd)
        split = (t_dep[day],) if np.isfinite(t_dep[day]) else ()
        p = GnssIrProcessor(GnssIrConfig(**WINDOWS[wname], split_times=split), P["orb"])
        a = p.arcs(geos[day], zeta=(m.gpst.to_numpy(), m.zeta.to_numpy()),
                   tilt=(m.gpst.to_numpy(), m.roll_deg.to_numpy(), m.pitch_deg.to_numpy()))
        part = np.where(a.t_mid < t_dep[day], "berth", "underway") if split else (
            "underway" if CASES[day] == "C2b" else "berth")
        a.insert(0, "part", part)
        a.insert(0, "window", wname)
        a.insert(0, "case", CASES[day])
        a.insert(0, "day", day)
        arcs_all.append(a)
        procs[(day, wname)] = p
        print(f"GNSS-IR {day} {wname}: {len(a)} arcs ({time.perf_counter() - t0:.0f} s)")
    arcs = pd.concat(arcs_all, ignore_index=True)
    arcs.to_csv(config.TABLES / "s2_gnssir_c2_arcs.csv", index=False)

    qc = []
    for (case, wname, part), g in arcs.groupby(["case", "window", "part"]):
        for band, gb in g.groupby("band"):
            hc = gb[gb.qc_far_hc]
            un = gb[gb.qc_far]
            qc.append({"case": case, "window": wname, "part": part, "band": band, "n_arcs": len(gb),
                           "zeta_rms_median_m": gb.zeta_rms.median(),
                           "qc_far": len(un), "qc_far_hc": len(hc),
                           "pnr_far_median": gb.pnr_far.median(), "pnr_far_hc_median": gb.pnr_far_hc.median(),
                           "rh_far_median": un.rh_far.median(), "rh_far_hc_median": hc.rh_far_hc.median(),
                           "rh_far_hc_mad": 1.4826 * np.median(np.abs(hc.rh_far_hc - hc.rh_far_hc.median()))
                           if len(hc) else np.nan,
                           "qc_near": int(gb.qc_near.sum()), "qc_near_tc": int(gb.qc_near_tc.sum())})
        for suf, lab in (("", "l1l5_agree"), ("_hc", "l1l5_agree_hc")):
            c = band_cross_check(g, "far", suffix=suf)
            qc[-1][lab] = int((c.d_rh.abs() < 0.5).sum())
            qc[-2][lab] = qc[-1][lab]
            qc[-1][lab + "_of"] = len(c)
            qc[-2][lab + "_of"] = len(c)
    qc = pd.DataFrame(qc)
    qc.to_csv(config.TABLES / "s2_gnssir_c2_qc.csv", index=False)

    # stacked-spectrum peaks (far window) per case/window, uncorrected vs corrected
    stk = []
    for (day, wname), p in procs.items():
        g = arcs[(arcs.day == day) & (arcs.window == wname)]
        for part, gp_ in g.groupby("part"):
            for band in ("1", "5"):
                for key in ("amp", "amp_hc"):
                    rh, s = stacked_spectrum(p, gp_, band, key)
                    w = (rh >= 6) & (rh <= 40)
                    k = np.argmax(s[w])
                    stk.append({"case": CASES[day], "window": wname, "part": part, "band": band, "variant": key,
                                    "n": int((gp_.band == band).sum()), "peak_rh": rh[w][k], "peak_height": s[w][k]})
    stk = pd.DataFrame(stk)
    stk.to_csv(config.TABLES / "s2_gnssir_c2_stacked_peaks.csv", index=False)

    md = ["# S2 ship motion and heave-corrected GNSS-IR", "",
          ("Heave = TDCP (L1, GPS+Galileo, 2 Hz, broadcast orbits) vertical antenna displacement, "
          "wave band 3-20 s. Roll/pitch are PROXIES: wave-band sway / L with L = 17 m assumed "
          "(antenna height above roll centre); dRH = L(1 - cos phi)."), "",
          "## Motion", fmt_md(summ.drop(columns=["track_source"]).round(4)), "",
          f"Track source: {', '.join(sorted(set(summ.track_source)))}.", "",
          "## Consistency checks (same ship data; not accuracy)", fmt_md(cons.round(3)), "",
          "## C2b vertical-motion spectral peaks and coherence with sway (longest segment)",
          fmt_md(peaks.round(3)), "",
          ("## GNSS-IR QC counts: uncorrected vs heave-corrected (far window 6-40 m, PNR >= 3); "
          "near window uncorrected vs tilt-corrected"), fmt_md(qc.round(3)), "",
          "l1l5_agree = same-pass L1/L5 pairs, both passing QC, with |dRH| < 0.5 m (of all QC pairs).", "",
          "## Arc-stacked spectrum peak in 6-40 m", fmt_md(stk.round(3))]
    (config.TABLES / "s2_gnssir_c2_qc.md").write_text("\n".join(md), encoding="utf-8")
    (config.TABLES / "s2_motion_summary.md").write_text("\n".join(md[:11]), encoding="utf-8")

    # ------------------------------------------------------------ figures
    fig_motion(prod, t_dep, summ)
    fig_bands(prod, mw, dop, cons)
    fig_roll(prod, t_dep)
    fig_gnssir(arcs, procs)

    pd.set_option("display.width", 250)
    print(summ.round(4).to_string(index=False))
    print(cons.round(3).to_string(index=False))
    print(peaks.round(3).to_string(index=False))
    print(qc.round(2).to_string(index=False))
    print(stk.round(2).to_string(index=False))
    print(f"runtime {time.perf_counter() - t0:.0f} s")


def _underway(prod, day, t_dep):
    m = prod[day]["m"]
    return m[m.gpst > t_dep[day] + 600] if np.isfinite(t_dep[day]) else m


def fig_motion(prod, t_dep, summ):
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5), constrained_layout=True)
    # (a) 5-minute heave series, C2b vs C1 (same axis, same units)
    for day, lab in (("20251005", "C2b underway"), ("20250926", "C1 berth (control)")):
        m = prod[day]["m"]
        g = m[(m.gpst > m.gpst.iloc[0] + 9 * 3600)].iloc[:600]
        ax[0, 0].plot(g.gpst - g.gpst.iloc[0], g.u_wave, lw=1.2, color=COL[CASES[day]], label=lab)
    ax[0, 0].set_xlabel("time [s] (5-min excerpt, 09 h UTC)")
    ax[0, 0].set_ylabel("vertical antenna motion, 3-20 s band [m]")
    ax[0, 0].set_title("(a) heave from TDCP", fontsize=10)
    ax[0, 0].legend(fontsize=8)
    ax[0, 0].grid(alpha=0.3)
    # (b) vertical PSD
    for day, case in CASES.items():
        m = _underway(prod, day, t_dep) if case.startswith("C2") else prod[day]["m"]
        f, p = welch_psd(bandpass(m.u.to_numpy() - m.u.mean(), 2.0, (None, 600.0)), 2.0, m.seg.to_numpy(), 2048)
        ax[0, 1].loglog(1 / f[1:], p[1:], lw=1.2, color=COL[case],
                        label=f"{case} {'underway' if case.startswith('C2') else 'berth'}")
    for (lo, hi), name in (((3, 20), "wave"), ((30, 120), "reflection\n(multipath artefact)")):
        ax[0, 1].axvspan(lo, hi, color="0.93", zorder=0)
        ax[0, 1].text(np.sqrt(lo * hi), 0.97, name, ha="center", va="top", fontsize=8, color="0.35",
                      transform=ax[0, 1].get_xaxis_transform())
    ax[0, 1].set_xlabel("period [s]")
    ax[0, 1].set_ylabel("PSD of vertical displacement [m$^2$/Hz]")
    ax[0, 1].set_title("(b) vertical motion spectrum (Welch, high-passed 600 s)", fontsize=10)
    ax[0, 1].set_xlim(1, 600)
    ax[0, 1].legend(fontsize=8)
    ax[0, 1].grid(alpha=0.3, which="both")
    # (c) horizontal PSD, C2b, cross vs along
    m = prod["20251005"]["m"]
    for colname, lab, c in (("cross_wave", "cross-track (roll proxy)", COL["C2b"]),
                            ("along_wave", "along-track (pitch proxy)", COL["C1"]),
                            ("u_wave", "vertical (heave)", GRAY)):
        f, p = welch_psd(m[colname].to_numpy(), 2.0, m.seg.to_numpy(), 2048)
        ax[1, 0].loglog(1 / f[1:], p[1:], lw=1.2, color=c, label=lab)
    ax[1, 0].set_xlim(2, 40)
    ax[1, 0].set_ylim(1e-5, None)
    ax[1, 0].set_xlabel("period [s]")
    ax[1, 0].set_ylabel("PSD, 3-20 s band [m$^2$/Hz]")
    ax[1, 0].set_title("(c) C2b underway: horizontal sway vs heave", fontsize=10)
    ax[1, 0].legend(fontsize=8)
    ax[1, 0].grid(alpha=0.3, which="both")
    # (d) hourly heave RMS through departure and underway
    for day in ("20251004", "20251005"):
        m = prod[day]["m"]
        hr = np.floor((m.gpst - 18) / 3600)
        g = m.groupby(hr).u_wave.apply(lambda v: np.sqrt(np.mean(v ** 2)))
        ax[1, 1].plot((g.index * 3600 + 18 - prod["20251004"]["m"].gpst.iloc[0]) / 3600 + 0.5, g.values,
                      "o-", ms=4, lw=1.2, color=COL[CASES[day]], label=f"{CASES[day]} {day}")
    td = (t_dep["20251004"] - prod["20251004"]["m"].gpst.iloc[0]) / 3600
    ax[1, 1].axvline(td, color="0.3", ls="--", lw=1)
    ax[1, 1].text(td, ax[1, 1].get_ylim()[1] * 0.9, " departure", fontsize=8)
    floor = summ.loc[summ.case == "C1", "heave_rms_m"].iat[0]
    ax[1, 1].axhline(floor, color=COL["C1"], lw=1, ls=":")
    ax[1, 1].text(1, floor * 1.3, f"C1 berth noise floor {floor * 1000:.1f} mm", fontsize=8, color="0.3")
    ax[1, 1].set_xlabel("hours since start of 2025-10-04 file")
    ax[1, 1].set_ylabel("hourly heave RMS (3-20 s) [m]")
    ax[1, 1].set_title("(d) heave through departure and the Adriatic passage", fontsize=10)
    ax[1, 1].set_yscale("log")
    ax[1, 1].legend(fontsize=8)
    ax[1, 1].grid(alpha=0.3, which="both")
    fig.suptitle("Antenna motion from time-differenced carrier phase (2 Hz)", fontsize=12)
    fig.savefig(config.FIGURES / "s2_motion_heave.png", dpi=150)
    plt.close(fig)


def fig_bands(prod, mw, dop, cons):
    fig, ax = plt.subplots(4, 1, figsize=(12, 10), constrained_layout=True)
    tt = (mw.gpst - mw.gpst.iloc[0]).to_numpy()
    sl = slice(2400, 3600)            # 10 min inside the 2-h window
    ax[0].plot(tt[sl], mw.u_wave.to_numpy()[sl], color=COL["C2b"], lw=1.2, label="TDCP wave band 3-20 s")
    if dop is not None:
        vu = np.interp(mw.gpst, dop.gpst, dop.vu)
        zd = bandpass(np.cumsum(vu) * 0.5, 2.0, (3.0, 20.0))
        ax[0].plot(tt[sl], zd[sl], color=COL["C1"], lw=1, ls="--", label="integrated Doppler vu (est.doppler)")
    trf = prod["20251005"]["trf"]
    hw = np.interp(mw.gpst, trf.gpst, trf.h)
    ax[0].plot(tt[sl], bandpass(hw - hw.mean(), 2.0, (3.0, 20.0))[sl], color=GRAY, lw=0.8,
               label="code WLS height, 3-20 s (noisy)")
    ax[0].set_ylabel("[m]")
    ax[0].set_title("(a) wave band: TDCP heave with Doppler and code-WLS consistency checks (C2b)", fontsize=10)
    ax[0].set_xlabel("time in 2-h window [s] (10-min excerpt)")
    ax[0].legend(fontsize=8, ncol=3)
    ax[0].grid(alpha=0.3)
    ax[1].plot(tt, mw.u_refl, color=COL["C2b"], lw=1)
    ax[1].set_ylabel("[m]")
    ax[1].set_title("(b) 30-120 s band of TDCP height: carrier multipath of the sea/deck reflections "
                    "(not ship motion)", fontsize=10)
    ax[1].grid(alpha=0.3)
    ax[1].set_xlabel("time in 2-h window [s]")
    for k, day in enumerate(("20251004", "20251005")):
        trf = prod[day]["trf"]
        ok = np.isfinite(trf.h)
        t = trf.gpst[ok].to_numpy()
        h = trf.h[ok].to_numpy()
        hl = bandpass(h - np.median(h), 1.0, (3600.0, None), 2) + np.median(h)
        ax[2].plot(hours_since_ref(t), h, color="0.85", lw=0.3)
        ax[2].plot(hours_since_ref(t), hl, color=COL[CASES[day]], lw=1.5, label=f"{CASES[day]} > 1 h low-pass")
    ax[2].set_ylabel("code-WLS ellipsoidal height [m]")
    ax[2].set_xlabel("UTC hour since 2025-10-04 00h")
    ax[2].set_title("(c) slow band (> 1 h: tide, draft, squat, geoid along track) from code WLS - consistency only",
                    fontsize=10)
    ax[2].set_ylim(np.nanpercentile(prod["20251005"]["trf"].h, 1) - 5,
                   np.nanpercentile(prod["20251005"]["trf"].h, 99) + 5)
    ax[2].legend(fontsize=8)
    ax[2].grid(alpha=0.3)
    m = prod["20251005"]["m"]
    hr = np.floor((m.gpst - 18) / 3600)
    for c, lab, colr in (("u_wave", "wave 3-20 s", COL["C2b"]), ("u_refl", "reflection 30-120 s", COL["C1"])):
        g = m.groupby(hr)[c].apply(lambda v: np.sqrt(np.nanmean(v ** 2)))
        ax[3].plot(hours_since_ref(g.index * 3600 + 18) - 24 + 0.5, g.values * 100, "o-", ms=4, color=colr, label=lab)
    ax[3].set_ylabel("hourly RMS [cm]")
    ax[3].set_xlabel("UTC hour, 2025-10-05")
    ax[3].set_title("(d) band RMS through C2b", fontsize=10)
    ax[3].legend(fontsize=8)
    ax[3].grid(alpha=0.3)
    fig.savefig(config.FIGURES / "s2_motion_bands.png", dpi=150)
    plt.close(fig)


def fig_roll(prod, t_dep):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    bins = np.linspace(-6, 6, 121)
    L = MotionConfig().lever_arm_m
    for day, case in CASES.items():
        m = _underway(prod, day, t_dep) if case.startswith("C2") else prod[day]["m"]
        ax[0].hist(m.roll_deg.dropna(), bins=bins, histtype="step", density=True, lw=1.4, color=COL[case],
                   label=f"{case} rms {np.sqrt(np.nanmean(m.roll_deg ** 2)):.2f} deg")
    ax[0].set_yscale("log")
    ax[0].set_xlabel(f"roll proxy asin(cross-track sway / L), L = {L:g} m (assumed) [deg]")
    ax[0].set_ylabel("density")
    ax[0].set_title("(a) roll proxy distribution (upper bound: sway includes translation)", fontsize=10)
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    phi = np.linspace(0, 6, 200)
    for LL, ls in ((10, ":"), (17, "-"), (25, "--")):
        ax[1].plot(phi, LL * (1 - np.cos(np.radians(phi))) * 100, color="0.3", ls=ls, lw=1.2, label=f"L = {LL} m")
    m = _underway(prod, "20251005", t_dep)
    p99 = np.nanpercentile(np.abs(m.roll_deg), 99)
    rms = np.sqrt(np.nanmean(m.roll_deg ** 2))
    for v, lab in ((rms, "C2b rms"), (p99, "C2b |p99|")):
        ax[1].axvline(v, color=COL["C2b"], lw=1)
        ax[1].text(v, 4, f" {lab}\n {v:.1f} deg", fontsize=8, color="0.2")
    ax[1].set_xlabel("tilt angle phi [deg]")
    ax[1].set_ylabel("dRH = L (1 - cos phi) [cm]")
    ax[1].set_title("(b) second-order tilt effect on reflector height", fontsize=10)
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.savefig(config.FIGURES / "s2_motion_roll.png", dpi=150)
    plt.close(fig)


def fig_gnssir(arcs, procs):
    fig, ax = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    a = arcs[(arcs.case == "C2b") & (arcs.window == "low 3-8")]
    for j, (suf, title) in enumerate((("", "uncorrected"), ("_hc", "heave-corrected"))):
        for band, g in a.groupby("band"):
            ok = g[f"qc_far{suf}"]
            ax[0, j].scatter(g.loc[ok, "az_ship"], g.loc[ok, f"rh_far{suf}"], s=26, color=BAND_COLORS[band],
                             edgecolor="k", lw=0.3, label=f"{'L1' if band == '1' else 'L5'} PNR>=3 (n={ok.sum()})")
            ax[0, j].scatter(g.loc[~ok, "az_ship"], g.loc[~ok, f"rh_far{suf}"], s=10, facecolor="none",
                             edgecolor=BAND_COLORS[band], alpha=0.5)
        ax[0, j].set_xlim(0, 360)
        ax[0, j].set_ylim(5, 40)
        ax[0, j].set_xticks(range(0, 361, 45))
        ax[0, j].set_xlabel("ship-frame azimuth (0 = bow, from COG) [deg]")
        ax[0, j].set_ylabel("far-window RH [m]")
        ax[0, j].set_title(f"({'ab'[j]}) C2b underway, 3-8 deg arcs, {title}", fontsize=10)
        ax[0, j].legend(fontsize=8)
        ax[0, j].grid(alpha=0.3)
    # (c) stacked spectra C2b low window
    p = procs[("20251005", "low 3-8")]
    for band, ls in (("1", "-"), ("5", "--")):
        for key, c in (("amp", GRAY), ("amp_hc", BAND_COLORS[band])):
            rh, s = stacked_spectrum(p, a, band, key)
            ax[0, 2].plot(rh, s, color=c, ls=ls, lw=1.3,
                          label=f"{'L1' if band == '1' else 'L5'} {'corrected' if key == 'amp_hc' else 'uncorrected'}")
    ax[0, 2].set_xlim(6, 40)
    ax[0, 2].set_xlabel("reflector height [m]")
    ax[0, 2].set_ylabel("mean normalised LS amplitude")
    ax[0, 2].set_title("(c) arc-stacked far-window spectra, C2b 3-8 deg", fontsize=10)
    ax[0, 2].legend(fontsize=8)
    ax[0, 2].grid(alpha=0.3)
    # (d) QC counts bar chart
    grp = arcs.groupby(["case", "window", "part"])
    lab, unc, hc = [], [], []
    for (case, w, part), g in grp:
        lab.append(f"{case} {part}\n{w}")
        unc.append(g.qc_far.mean() * 100)
        hc.append(g.qc_far_hc.mean() * 100)
    x = np.arange(len(lab))
    ax[1, 0].bar(x - 0.2, unc, 0.38, color=GRAY, label="uncorrected")
    ax[1, 0].bar(x + 0.2, hc, 0.38, color=COL["C2b"], label="heave-corrected")
    ax[1, 0].set_xticks(x, lab, fontsize=7, rotation=35, ha="right")
    ax[1, 0].set_ylabel("arcs passing far QC (PNR>=3) [%]")
    ax[1, 0].set_title("(d) QC pass rate (PNR alone does not separate noise peaks)", fontsize=10)
    ax[1, 0].legend(fontsize=8)
    ax[1, 0].grid(alpha=0.3, axis="y")
    # (e) L1-L5 agreement for same pass
    for suf, c, name in (("", GRAY, "uncorrected"), ("_hc", COL["C2b"], "heave-corrected")):
        cc = band_cross_check(arcs[(arcs.case == "C2b")], "far", suffix=suf)
        ax[1, 1].hist(cc.d_rh, bins=np.arange(-20, 20.5, 1), histtype="step", lw=1.6, color=c,
                      label=f"{name}: {int((cc.d_rh.abs() < 0.5).sum())}/{len(cc)} within 0.5 m")
    ax[1, 1].set_xlabel("RH(L1) - RH(L5), same pass, both QC [m]")
    ax[1, 1].set_ylabel("pairs")
    ax[1, 1].set_title("(e) L1/L5 consistency of far peaks, C2b (both windows)", fontsize=10)
    ax[1, 1].legend(fontsize=8)
    ax[1, 1].grid(alpha=0.3)
    # (f) near window: uncorrected vs tilt-corrected, berth vs underway
    rows = []
    for (case, part), g in arcs[arcs.window == "std 3-15"].groupby(["case", "part"]):
        rows.append((f"{case} {part}", g.qc_near.mean() * 100, g.qc_near_tc.mean() * 100))
    x = np.arange(len(rows))
    ax[1, 2].bar(x - 0.2, [r[1] for r in rows], 0.38, color=GRAY, label="near window, level frame")
    ax[1, 2].bar(x + 0.2, [r[2] for r in rows], 0.38, color=COL["C1"], label="near window, tilt-corrected")
    ax[1, 2].set_xticks(x, [r[0] for r in rows], fontsize=8)
    ax[1, 2].set_ylabel("arcs with deck peak (2-6 m) passing QC [%]")
    ax[1, 2].set_title("(f) own-deck (2-6 m) reflection: level frame vs tilt-corrected", fontsize=10)
    ax[1, 2].legend(fontsize=8)
    ax[1, 2].grid(alpha=0.3, axis="y")
    fig.suptitle("GNSS-IR on a moving ship: heave-corrected vs uncorrected reflector heights", fontsize=12)
    fig.savefig(config.FIGURES / "s2_gnssir_c2_heave.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
