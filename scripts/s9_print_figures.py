"""Print-quality report figures: drawn at their printed size (Times, 8 pt) and saved as vector PDF.

Same data as the earlier figure scripts (s3_world_map, s3_tide_test, s3_ssh_validation, s3_slide_figures,
s4_weather_station, s6_simple_deck), read from data/tables and the cached tracks. Descriptive titles live
in the report captions, not in the figures. Output: data/figures/print/*.pdf

    uv run python scripts/s9_print_figures.py
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

from shipgnss import config
from shipgnss.timeutil import utc_from_gpst
from shipgnss.validation.tide import load_trieste_hourly
from shipgnss.viz.style import PALETTE

sys.path.insert(0, str(config.ROOT / "scripts"))

OUT = config.FIGURES / "print"
OUT.mkdir(parents=True, exist_ok=True)
TAB = config.TABLES
L1, L5, GREEN, GOLD = PALETTE["series"][0], PALETTE["series"][1], PALETTE["series"][2], PALETTE["series"][3]
INK, INK2, MUTED, GRID = "#111111", "#4a4a4a", "#8a8a8a", "#e3e3e3"
RED, BEIGE = "#b3261e", "#d8cfbf"

STYLE = {
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7, "legend.frameon": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "axes.edgecolor": "#555555",
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
}
plt.rcParams.update(STYLE)


def utc(gpst):
    return pd.to_datetime([utc_from_gpst(t) for t in np.atleast_1d(gpst)])


def panel(ax, letter):
    ax.text(-0.02, 1.02, f"({letter})", transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5,
            fontweight="bold")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("saved", OUT / f"{name}.pdf")


# ----------------------------------------------------------------------------------------- 1 map
def world_map():
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import s3_world_map as wm
    d, v = wm.track_points()
    fig = plt.figure(figsize=(4.2, 2.35))
    ax = plt.axes(projection=ccrs.Robinson(central_longitude=-100))
    ax.set_global()
    ax.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor="#eaf0f2", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#d9d6cc", edgecolor="#b8b3a6", lw=0.3, zorder=1)
    ax.gridlines(color=GRID, lw=0.4, xlocs=range(-180, 181, 60), ylocs=range(-60, 61, 30))
    ax.plot(d.lon, d.lat, transform=ccrs.Geodetic(), color=L1, lw=1.0, zorder=3)
    # label offsets (points) chosen so no label sits on the track or runs off the map edge
    labels = [("C1 Trieste", "20250926", (-30, 5)), ("C2 Adriatic", "20251005", (5, -4)),
              ("C3 eq. Pacific", "20251102", (5, -3)), ("C4 Lyttelton", "20251124", (5, 4)),
              ("C5 Southern Ocean", "20251201", (7, -2)), ("C6 Ross Sea", "20251210", (-46, 1))]
    for name, day, off in labels:
        r = v[v.day == day].iloc[0]
        ax.scatter(r.lon, r.lat, transform=ccrs.PlateCarree(), s=12, zorder=5, color=L5,
                   edgecolors="white", linewidths=0.5)
        ax.annotate(name, xy=(r.lon, r.lat), xycoords=ccrs.PlateCarree()._as_mpl_transform(ax), xytext=off,
                    textcoords="offset points", fontsize=6.5, color=INK, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
    save(fig, "fig01_track")


# ----------------------------------------------------------------------------------------- 2 tide test
def tide_test():
    arcs = pd.read_csv(TAB / "s3_tide_test_arcs.csv", dtype={"day": str, "band": str})
    q = arcs[arcs.qc_far.astype(bool)]
    tide = load_trieste_hourly("2025-09-25", "2025-10-06")
    tide = tide[(tide.gpst >= q.t_mid.min() - 3 * 3600) & (tide.gpst <= q.t_mid.max() + 3 * 3600)]
    fig, axs = plt.subplots(2, 1, figsize=(6.5, 3.1), sharex=True, height_ratios=[1, 1.5],
                            layout="constrained")
    axs[0].plot(utc(tide.gpst), tide.h_tgzero_m, color=INK2, lw=0.9)
    axs[0].set_ylabel("Tide gauge (m,\ngauge zero)")
    sectors = {"ESE 98–138°": (98, 138), "S-SW 150–240°": (150, 240)}
    cols = {("ESE 98–138°", "1"): L1, ("ESE 98–138°", "5"): L5,
            ("S-SW 150–240°", "1"): GREEN, ("S-SW 150–240°", "5"): GOLD}
    for name, (lo, hi) in sectors.items():
        g = q[q.az.between(lo, hi)]
        g = g[np.abs(g.rh_far - np.median(g.rh_far)) < 1.5]
        for band, mk in (("1", "o"), ("5", "^")):
            b = g[g.band == band]
            axs[1].scatter(utc(b.t_mid), b.rh_far, s=7, marker=mk, color=cols[(name, band)],
                           edgecolors="white", linewidths=0.3, label=f"{name}, L{band}")
    axs[1].axhline(16.5 + 0.0547, color=MUTED, ls="--", lw=0.8)
    from matplotlib.transforms import blended_transform_factory
    axs[1].text(0.005, 16.5 + 0.0547 - 0.08, "documented antenna height above design waterline (16.5 m)",
                transform=blended_transform_factory(axs[1].transAxes, axs[1].transData), fontsize=6.5,
                color=INK2, va="top")
    axs[1].set_ylim(15.7, 21.3)
    axs[1].set_ylabel("Reflector height (m)")
    axs[1].legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 0.99), handletextpad=0.2, columnspacing=1.2,
                  borderaxespad=0)
    axs[1].xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%d %b"))
    save(fig, "fig02_tide_test")


# ----------------------------------------------------------------------------------------- 3 SSH
def ssh():
    d = pd.read_csv(TAB / "s3_ssh_validation.csv", dtype={"band": str})
    med = float(pd.read_csv(TAB / "s3_ssh_summary.csv").median_diff.iloc[0])
    tide = load_trieste_hourly("2025-09-25", "2025-10-06")
    sel = (tide.gpst >= d.t_mid.min() - 3600) & (tide.gpst <= d.t_mid.max() + 3600)
    fig, ax = plt.subplots(figsize=(4.6, 1.9), layout="constrained")
    ax.plot(utc(tide.gpst[sel]), tide.h_igm_m[sel] + med, color=INK2, lw=0.9,
            label=f"Tide gauge (IGM datum), shifted by the {med:.2f} m datum tie".replace("-0", "−0"))
    for band, col, mk in (("1", L1, "o"), ("5", L5, "^")):
        b = d[d.band == band]
        ax.scatter(utc(b.t_mid), b.H_water, s=12, color=col, marker=mk, edgecolors="white", linewidths=0.4,
                   zorder=3, label=f"Ship: PPP height − reflector height, L{band}")
    ax.set_ylabel("SSH above EGM96 (m)")
    ax.set_ylim(-0.95, 0.85)
    ax.legend(loc="upper left", fontsize=6.5)
    ax.xaxis.set_major_locator(plt.matplotlib.dates.HourLocator(byhour=[0, 6, 12, 18]))
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%d %b\n%H:%M"))
    save(fig, "fig03_ssh")


# ----------------------------------------------------------------------------------------- 4 multipath
def multipath():
    days = pd.read_csv(TAB / "s2_multipath_days.csv", dtype={"day": str})
    conf = pd.read_csv(TAB / "s2_multipath_confound_20251004.csv")
    corr = pd.read_csv(TAB / "s2_multipath_frame_corr.csv")
    c = conf[conf.el == "5-15"].set_index("state")
    moored = [(c.loc["moored", "swh_m"], c.loc["moored", "mp1_rms"])]
    b = days[days.day == "20250926"].iloc[0]
    moored.append((b.swh_m, b.mp1_rms_5_15))
    uw = [(c.loc["underway", "swh_m"], c.loc["underway", "mp1_rms"])]
    uw += [(r.swh_m, r.mp1_rms_5_15) for _, r in days.iterrows() if r.day not in ("20250926", "20260114")]
    uw.sort()
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(6.2, 2.2), width_ratios=[1.6, 1], layout="constrained")
    a0.plot(*zip(*uw), color=L1, lw=1.0, marker="o", ms=4, mec="white", mew=0.5, label="Under way")
    a0.scatter(*zip(*moored), s=22, marker="s", color=L5, edgecolors="white", linewidths=0.5, zorder=3,
               label="Moored, Trieste")
    a0.set_xlabel("ERA5 significant wave height (m)")
    a0.set_ylabel("L1 code multipath,\n5–15° elevation (m RMS)")
    a0.set_ylim(0, 2.7)
    a0.legend(loc="upper right")
    panel(a0, "a")
    for i, f in enumerate(("geographic", "ship")):
        v = corr[corr.frame == f]["r"].to_numpy()
        a1.scatter(np.full(v.size, i) + np.linspace(-0.12, 0.12, v.size), v, s=14,
                   color=(GREEN if f == "ship" else MUTED), edgecolors="white", linewidths=0.4, zorder=3)
        a1.hlines(np.nanmean(v), i - 0.3, i + 0.3, color=INK, lw=1.2)
        a1.text(i + 0.34, np.nanmean(v), f"{np.nanmean(v):+.2f}", ha="left", va="center", fontsize=7.5)
    a1.set_xticks([0, 1], ["Azimuth from\nnorth", "Azimuth from\nship’s course"])
    a1.set_xlim(-0.5, 1.85)
    a1.axhline(0, color=MUTED, lw=0.6)
    a1.set_ylabel("Day-to-day pattern correlation")
    a1.grid(axis="x", visible=False)
    panel(a1, "b")
    save(fig, "fig04_multipath")


# ----------------------------------------------------------------------------------------- 5 PWV series
def pwv_hourly():
    h = pd.read_csv(TAB / "s4_ws_hourly.csv", dtype={"day": str}, parse_dates=["utc"])
    return h[(h["mode"] == "post") & h["valid_pwv"].astype(bool)]


def pwv_series():
    v = pwv_hourly()
    fig, ax = plt.subplots(2, 1, figsize=(6.5, 2.7), sharex=True, height_ratios=[2.6, 1], layout="constrained")
    for _, g in v.groupby("day"):
        ax[0].plot(g["utc"], g["pwv"], ".", ms=1.6, color=L1)
        ax[0].plot(g["utc"], g["tcwv_hc"], "-", lw=0.7, color=L5, zorder=3)
        ax[1].plot(g["utc"], g["pwv"] - g["tcwv_hc"], ".", ms=1.4, color=INK)
    ax[0].plot([], [], ".", ms=4, color=L1, label="Ship GNSS PWV (hourly, after QC)")
    ax[0].plot([], [], "-", color=L5, label="ERA5 water vapor at the antenna")
    ax[0].set_ylabel("PWV (mm)")
    ax[0].legend(loc="upper left", ncol=2)
    ax[1].axhline(0, color=MUTED, lw=0.6)
    ax[1].set_ylim(-12, 12)
    ax[1].set_ylabel("Ship − ERA5\n(mm)")
    ax[1].xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b %Y"))
    save(fig, "fig05_pwv_series")


# ----------------------------------------------------------------------------------------- 6 scatter + event
def pwv_scatter_event():
    import shipgnss.analysis.weather_station as ws
    v = pwv_hourly()
    h30 = pd.read_csv(TAB / "s4_ws_30min.csv", dtype={"day": str}, parse_dates=["utc"])
    ev = open(TAB / "s4_ws_event.txt").read().split()
    day, ti = ev[0], float(ev[1].split("=")[1])
    fig = plt.figure(figsize=(6.5, 2.9), layout="constrained")
    gs = GridSpec(3, 2, figure=fig, width_ratios=[1, 1.25])
    a = fig.add_subplot(gs[:, 0])
    rcol = dict(zip(ws.REGIONS, [L1, L5, GREEN, GOLD, PALETTE["series"][4], PALETTE["series"][6],
                                 PALETTE["series"][7]]))
    for r in ws.REGIONS:
        g = v[v["region"] == r]
        if len(g):
            s = ws.stats(g["pwv"], g["tcwv_hc"])
            a.plot(g["tcwv_hc"], g["pwv"], ".", ms=1.6, color=rcol[r],
                   label=f"{r[0].upper() + r[1:]} (n = {s['n']}, RMS {s['rms']:.1f})")
    mx = np.nanmax([v["pwv"].max(), v["tcwv_hc"].max()]) + 3
    a.plot([0, mx], [0, mx], color=INK, lw=0.6)
    a.set_xlim(0, mx)
    a.set_ylim(0, mx)
    a.set_aspect("equal")
    a.set_xlabel("ERA5 water vapor at the antenna (mm)")
    a.set_ylabel("Ship GNSS PWV (mm)")
    a.legend(loc="upper left", fontsize=5.6, markerscale=3, handletextpad=0.1, borderaxespad=0.2)
    panel(a, "a")
    g = h30[h30["day"] == day]
    ok = g["valid_pwv"].astype(bool)
    b0, b1, b2 = (fig.add_subplot(gs[i, 1]) for i in range(3))
    b0.fill_between(g["utc"][ok], (g["pwv"] - g["pwv_sigma"])[ok], (g["pwv"] + g["pwv_sigma"])[ok],
                    color=L1, alpha=0.2, lw=0)
    b0.plot(g["utc"][ok], g["pwv"][ok], "o-", ms=1.8, lw=0.8, color=L1, label="Ship GNSS PWV (30 min)")
    b0.plot(g["utc"], g["tcwv_hc"], "s-", ms=1.8, lw=0.8, color=L5, label="ERA5 water vapor")
    t0 = pd.Timestamp(utc_from_gpst(ti))
    for ax in (b0, b1, b2):
        ax.axvspan(t0, t0 + pd.Timedelta(hours=6), color="#efefef", lw=0, zorder=0)
    b0.set_ylabel("PWV (mm)")
    b0.set_ylim(10, 66)
    b0.legend(loc="upper right", fontsize=6, ncol=2, borderaxespad=0.1)
    panel(b0, "b")
    b1.plot(g["utc"], g["sp_ant_hpa"], color=INK, lw=0.8)
    b1.set_ylabel("Pressure\n(hPa)")
    b2.plot(g["utc"], g["ts"] - 273.15, color=RED, lw=0.8)
    b2.set_ylabel("Temp. (°C)", color=RED)
    b3 = b2.twinx()
    b3.plot(g["utc"], g["swh"], color=L1, lw=0.8)
    b3.set_ylabel("Wave ht. (m)", color=L1)
    b3.spines["right"].set_visible(True)
    b3.grid(False)
    for ax in (b0, b1):
        ax.tick_params(labelbottom=False)
    b2.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%H:%M"))
    b2.set_xlabel(f"UTC, {t0:%d %b %Y}")
    save(fig, "fig06_pwv_scatter_event")


# ----------------------------------------------------------------------------------------- 7 waves + RTK
def waves_rtk():
    import s6_simple_deck as deck
    plt.rcdefaults()
    plt.rcParams.update(STYLE)
    dd, _ = deck.sea_state_stats()
    st, s, tt = deck.docking_stats()
    fig = plt.figure(figsize=(6.5, 2.8), layout="constrained")
    gs = GridSpec(3, 2, figure=fig, width_ratios=[1, 1.75], height_ratios=[0.42, 0.42, 1.6])
    a = fig.add_subplot(gs[:, 0])
    a.plot([0, 4.3], [0, 4.3], color=INK, lw=0.6)
    a.scatter(dd.era5, dd.gps, s=10, color=L1, edgecolors="white", linewidths=0.4, zorder=3,
              label="PPP height scatter (5 s)")
    tp = config.TABLES / "s10_tdcp_waves.csv"
    if tp.exists():                                   # 2 Hz carrier-phase heave, same days (s10_tdcp_waves.py)
        tw = pd.read_csv(tp)
        a.scatter(tw.era5, tw.tdcp, s=9, facecolors="none", edgecolors=INK, linewidths=0.5, zorder=2,
                  label="2 Hz TDCP heave")
        a.legend(loc="upper left", frameon=False, handletextpad=0.2, borderaxespad=0.2)
    a.set_xlim(0, 4.3)
    a.set_ylim(0, 4.3)
    a.set_aspect("equal")
    a.set_xlabel("ERA5 significant wave height (m)")
    a.set_ylabel("Ship wave height, 4σ (m)")
    panel(a, "a")
    for k, (day, g) in enumerate(s.groupby(s.day.astype(str))):
        ax = fig.add_subplot(gs[k, 1])
        hr = (g.t.to_numpy() - 18) % 86400 / 3600
        fixed = (g.status == "fix").to_numpy()
        # run-length segments keep the vector file small
        edges = np.flatnonzero(np.diff(fixed.astype(int))) + 1
        for seg in np.split(np.arange(len(hr)), edges):
            if len(seg):
                ax.broken_barh([(hr[seg[0]], hr[seg[-1]] - hr[seg[0]] + 30 / 3600)], (0, 1), lw=0,
                               color=RED if fixed[seg[0]] else BEIGE)
        ax.set_xlim(0, 24)
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.grid(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_visible(False)
        ax.set_xticks([0, 6, 12, 18, 24])
        ax.tick_params(labelbottom=(k == 1), length=0)
        ax.text(-0.01, 0.5, f"{int(day[6:])} Sep\n{100 * fixed.mean():.0f}% fixed", transform=ax.transAxes,
                ha="right", va="center", fontsize=7)
        if k == 0:
            panel(ax, "b")
            ax.text(1.0, 1.08, "fixed", color=RED, transform=ax.transAxes, ha="right", fontsize=7)
            ax.text(0.86, 1.08, "not fixed", color="#9a8f7c", transform=ax.transAxes, ha="right", fontsize=7)
        else:
            ax.set_xlabel("Hour of day (UTC)", labelpad=1)
    h = fig.add_subplot(gs[2, 1])
    m = (tt.ttff_s / 60).dropna()
    h.hist(m, bins=np.arange(0, 32.5, 2.5), color=RED, rwidth=0.85)
    n_miss = int(tt.ttff_s.isna().sum())
    h.bar(33.5, n_miss, width=2.1, color=MUTED)
    h.text(33.5, n_miss + 0.8, f"not fixed\nafter 30 min\n({n_miss})", ha="center", va="bottom", fontsize=6.3,
           color=INK2)
    h.axvline(np.median(m), color=INK, lw=0.9, ls=(0, (3, 2)))
    h.text(np.median(m) + 0.5, h.get_ylim()[1] * 0.95, f"median {np.median(m):.0f} min\n(of {len(m)} fixed)",
           fontsize=6.5, va="top")
    h.set_xlim(-0.5, 35.8)
    h.set_ylim(0, h.get_ylim()[1] * 1.25)
    h.set_xticks([0, 5, 10, 15, 20, 25, 30])
    h.set_xlabel(f"Minutes from a restart to first fix ({st['starts']} restarts, one every 15 min)")
    h.set_ylabel("Restarts")
    h.grid(axis="x", visible=False)
    save(fig, "fig07_waves_rtk")


if __name__ == "__main__":
    jobs = {"map": world_map, "tide": tide_test, "ssh": ssh, "mp": multipath, "series": pwv_series,
            "scatter": pwv_scatter_event, "waves": waves_rtk}
    for name in sys.argv[1:] or jobs:
        plt.rcdefaults()
        plt.rcParams.update(STYLE)
        jobs[name]()
