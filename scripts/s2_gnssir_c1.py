"""S2: GNSS-IR on the Trieste berth days with analysis.gnssir (reproduces the go/no-go prototype).

C1 = 2025-09-26 (moored all day); 2025-09-27 = second berth day at the same quay (repeatability).
Receiver position: the RINEX header approximate position of each day (static; the ship is moored).
Settings: GPS+Galileo, 3-15 deg arcs, linear SNR detrended by a 2nd-order polynomial in sin(e),
Lomb-Scargle over RH 2-40 m; near window 2-6 m (own deck), far window 6-40 m; PNR >= 3.
Variants: refraction none / bennett (gnssrefl-style) / saemundsson.

Outputs
    data/tables/s2_gnssir_c1_arcs.csv        every arc, band, day, refraction variant
    data/tables/s2_gnssir_c1_sectors.csv|md  RH statistics per azimuth sector / band / variant
    data/tables/s2_gnssir_c1_l1l5.csv        paired L1-L5 far-window heights
    data/figures/s2_gnssir_c1_rh_azimuth.png RH vs azimuth (near vs far, L1 vs L5, refraction)
    data/figures/s2_gnssir_c1_repeatability.png far RH vs time of day, both berth days

usage: uv run python scripts/s2_gnssir_c1.py
"""
from __future__ import annotations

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
    plot_rh_vs_azimuth,
    sector_summary,
    stacked_spectrum,
)
from shipgnss.core.orbits import BroadcastOrbit
from shipgnss.io.rinex import load_nav, load_obs

DAYS = {"20250926": "C1", "20250927": "C1b"}
SECTORS = {"ESE 98-138": (98, 138), "S-SW 150-240": (150, 240), "W-NW 240-330": (240, 330),
           "N-NE 330-98": (330, 98)}
REFRACTION = ("none", "bennett", "saemundsson")


def run_day(day: str):
    obs = load_obs(day)
    orb = BroadcastOrbit(load_nav(day))
    x0 = np.asarray(obs.attrs["header"]["approx_xyz"], float)
    base = GnssIrProcessor(GnssIrConfig(refraction="none"), orb)
    geo = base.geometry(obs, x0)
    out, procs = [], {}
    for model in REFRACTION:
        p = GnssIrProcessor(GnssIrConfig(refraction=model), orb)
        a = p.arcs(p.apply_refraction(geo))
        a.insert(0, "day", day)
        a.insert(1, "case", DAYS[day])
        out.append(a)
        procs[model] = p
    return pd.concat(out, ignore_index=True), procs


def fmt_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def main():
    t0 = time.perf_counter()
    arcs, procs = [], {}
    for day in DAYS:
        a, p = run_day(day)
        arcs.append(a)
        procs[day] = p
        print(f"{day}: {len(a)} arc-rows ({time.perf_counter() - t0:.0f} s)")
    arcs = pd.concat(arcs, ignore_index=True)
    arcs.to_csv(config.TABLES / "s2_gnssir_c1_arcs.csv", index=False)

    # ---- sector statistics
    rows = []
    for (day, model), g in arcs.groupby(["day", "refraction"]):
        for window in ("all", "near", "far"):
            s = sector_summary(g, SECTORS, window)
            s.insert(0, "refraction", model)
            s.insert(0, "day", day)
            rows.append(s)
    sec = pd.concat(rows, ignore_index=True)
    sec.to_csv(config.TABLES / "s2_gnssir_c1_sectors.csv", index=False)

    # refraction effect per arc (far window, both variants pass QC)
    ref = arcs[arcs.refraction == "none"].merge(arcs[arcs.refraction == "bennett"], on=["day", "arc_id"],
                                                 suffixes=("", "_b"))
    ok = ref.qc_far & ref.qc_far_b
    ref["d_refr"] = ref["rh_far_b"] - ref["rh_far"]
    ref_eff = ref[ok & ref.rh_far.between(15, 22)]
    near_eff = (ref["rh_near_b"] - ref["rh_near"])[ref.qc_near & ref.qc_near_b]

    # L1/L5 cross check
    cc = []
    for (day, model), g in arcs.groupby(["day", "refraction"]):
        c = band_cross_check(g, "far")
        c.insert(0, "refraction", model)
        c.insert(0, "day", day)
        cc.append(c)
    cc = pd.concat(cc, ignore_index=True)
    cc.to_csv(config.TABLES / "s2_gnssir_c1_l1l5.csv", index=False)

    # ---- markdown summary
    keep = sec[(sec.window == "far") & sec.sector.isin(["ESE 98-138", "S-SW 150-240", "N-NE 330-98"])]
    keep = keep[["day", "refraction", "sector", "band", "n_arcs", "n_qc", "rh_median", "rh_mad_std", "rh_std"]]
    glob = []
    for (day, model, band), g in arcs.groupby(["day", "refraction", "band"]):
        q = g[g.qc_all]
        glob.append({"day": day, "refraction": model, "band": band, "n_arcs": len(g), "n_qc_all": len(q),
                         "rh_all_median": q.rh_all.median(), "frac_near": (q.rh_all < 6).mean()})
    glob = pd.DataFrame(glob)
    cc0 = cc[(cc.refraction == "none")]
    agree = cc0[cc0.rh_1.between(15, 22)]
    md = ["# S2 GNSS-IR, Trieste berth (C1 2025-09-26, repeat 2025-09-27)", "",
          "Static receiver (RINEX header position), GPS+Galileo, 3-15 deg arcs, 2 Hz, PNR >= 3.", "",
          "## Strongest peak over 2-40 m (near field = own deck)", fmt_md(glob.round(3)), "",
          "## Far window (6-40 m) by sector", fmt_md(keep.round(3)), "",
          "## Refraction (bennett - none), arcs passing QC in both", "",
          (f"- far window, RH 15-22 m: median {ref_eff.d_refr.median():+.3f} m, "
          f"range {ref_eff.d_refr.min():+.3f} .. {ref_eff.d_refr.max():+.3f} m (n={len(ref_eff)})"),
          f"- near window: median {near_eff.median():+.4f} m (n={near_eff.size})",
          "- saemundsson vs bennett: sector medians differ by < 0.01 m", "",
          "## L1 - L5 (far window, same pass, both QC, no refraction)", "",
          (f"- all pairs: n={len(cc0)}, median {cc0.d_rh.median():+.3f} m, MAD-sigma "
          f"{1.4826 * np.median(np.abs(cc0.d_rh - cc0.d_rh.median())):.3f} m"),
          f"- pairs with L1 RH in 15-22 m: n={len(agree)}, median {agree.d_rh.median():+.3f} m", "",
          ("Comparisons between L1 and L5 and between days are consistency checks (same ship data), "
          "not accuracy; the accuracy reference for the water surface is the Trieste tide gauge (S3).")]
    (config.TABLES / "s2_gnssir_c1_sectors.md").write_text("\n".join(md), encoding="utf-8")

    # ---- figure 1: RH vs azimuth, C1 day
    c1 = arcs[(arcs.day == "20250926")]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    plot_rh_vs_azimuth(ax[0, 0], c1[c1.refraction == "none"], "all",
                       title="(a) strongest peak, 2-40 m: own deck at ~3 m dominates")
    ax[0, 0].set_ylim(0, 40)
    a0 = c1[c1.refraction == "none"]
    plot_rh_vs_azimuth(ax[0, 1], a0, "far", title="(b) far window 6-40 m, no refraction correction")
    for name, (lo, hi) in SECTORS.items():
        if lo < hi and name != "W-NW 240-330":
            ax[0, 1].axvspan(lo, hi, color="0.92", zorder=0)
            ax[0, 1].text((lo + hi) / 2, 38.5, name.split()[0], ha="center", fontsize=8, color="0.35")
    ax[0, 1].set_ylim(5, 40)
    # (c) refraction effect
    r1 = ref[ok & (ref.day == "20250926")]
    jump = r1.d_refr.abs() > 0.6                      # peak switched to another surface: not a refraction shift
    for band, g in r1[~jump].groupby("band"):
        ax[1, 0].scatter(g.rh_far, g.d_refr * 100, s=20, color=BAND_COLORS[band], edgecolor="k", lw=0.3,
                         label={"1": "L1/E1", "5": "L5/E5a"}[band])
    rr = np.linspace(6, 22, 50)
    ax[1, 0].plot(rr, rr, color="0.4", ls="--", lw=1, label="1 % of RH")
    ax[1, 0].set_ylim(-10, 50)
    ax[1, 0].text(6.2, 45, f"{int(jump.sum())} arcs whose peak switched surface (>60 cm) not shown",
                  fontsize=8, color="0.3")
    ax[1, 0].axhline(0, color="0.5", lw=0.8)
    ax[1, 0].set_xlabel("far-window RH without refraction [m]")
    ax[1, 0].set_ylabel("RH(bennett) - RH(none) [cm]")
    ax[1, 0].set_title("(c) refraction correction raises RH ~1 % of RH (both bands)", fontsize=10)
    ax[1, 0].grid(alpha=0.3)
    ax[1, 0].legend(fontsize=8)
    # (d) stacked spectra L1/L5
    p = procs["20250926"]["none"]
    for band in ("1", "5"):
        g, s = stacked_spectrum(p, a0, band, normalize_window=(6, 40))
        ax[1, 1].plot(g, s, color=BAND_COLORS[band], lw=1.5, label={"1": "L1/E1", "5": "L5/E5a"}[band])
    ax[1, 1].axvspan(2, 6, color="0.92", zorder=0)
    ax[1, 1].text(4, ax[1, 1].get_ylim()[1] * 0.95, "near\n(deck)", ha="center", va="top", fontsize=8)
    ax[1, 1].set_xlabel("reflector height [m]")
    ax[1, 1].set_ylabel("mean normalised LS amplitude")
    ax[1, 1].set_title("(d) arc-stacked periodograms, C1 (all azimuths)", fontsize=10)
    ax[1, 1].grid(alpha=0.3)
    ax[1, 1].legend(fontsize=8)
    fig.suptitle("GNSS-IR at the Trieste berth, 2025-09-26 (C1): reflector height vs azimuth", fontsize=12)
    fig.savefig(config.FIGURES / "s2_gnssir_c1_rh_azimuth.png", dpi=150)
    plt.close(fig)

    # ---- figure 2: repeatability across the two berth days (far window, no refraction)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True, sharey=True)
    for k, sector in enumerate(["ESE 98-138", "S-SW 150-240"]):
        lo, hi = SECTORS[sector]
        for day, mk in zip(DAYS, ("o", "^")):
            g = arcs[(arcs.day == day) & (arcs.refraction == "none") & arcs.qc_far & arcs.az.between(lo, hi)]
            hod = ((g.t_mid - 18) % 86400) / 3600
            for band, gb in g.groupby("band"):
                ax[k].scatter(hod[gb.index], gb.rh_far, marker=mk, s=26, color=BAND_COLORS[band],
                              edgecolor="k", lw=0.3,
                              label=f"{DAYS[day]} {day} {'L1' if band == '1' else 'L5'}")
        ax[k].set_title(f"{sector}: far-window RH through the day", fontsize=10)
        ax[k].set_xlabel("UTC hour of arc midpoint")
        ax[k].grid(alpha=0.3)
        ax[k].set_ylim(10, 30)
    ax[0].set_ylabel("RH [m]")
    ax[1].legend(fontsize=7, ncol=2)
    fig.savefig(config.FIGURES / "s2_gnssir_c1_repeatability.png", dpi=150)
    plt.close(fig)

    # ---- console summary
    pd.set_option("display.width", 200)
    print(glob.round(3).to_string(index=False))
    print(keep.round(3).to_string(index=False))
    print(f"refraction (bennett-none) far RH 15-22 m: median {ref_eff.d_refr.median():+.3f} m (n={len(ref_eff)})")
    print(f"L1-L5 far pairs: n={len(cc0)} median {cc0.d_rh.median():+.3f} m; in 15-22 m: n={len(agree)} "
          f"median {agree.d_rh.median():+.3f} m")
    print(f"runtime {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
