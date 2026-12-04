"""Final-deck figures, v2 (design pass).

Design rules applied here:
- Each figure is drawn at its on-slide size: figsize = display px / 108, saved at 216 dpi, so 1 pt = 1.5 px
  on the 1920x1080 slide and the 14 pt minimum renders at 21 px.
- Palette: black, red and cream. One colour meaning across the deck: INK (black) = independent reference,
  SHIP (red) = the ship's result, SHIP_PALE = the ship's result in a degraded mode, ALT/MUTED (warm grey) =
  a rejected alternative or context.
- Comparisons are drawn (reference lines, 1:1 lines, paired lines), labels sit on the marks, no legends.
- Deck fonts (IBM Plex Sans) inside the figures; figure background is the slide paper colour (no card).

usage: uv run python scripts/s5_deck_figures.py [cover|tide|consistency|vapour ...]
"""
import pickle
import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm

from shipgnss import config
from shipgnss.timeutil import utc_from_gpst
from shipgnss.validation.tide import load_trieste_hourly

OUT = config.FIGURES / "slides" / "v2"
OUT.mkdir(parents=True, exist_ok=True)
for f in (config.ROOT / "assets" / "fonts").glob("*.ttf"):
    fm.fontManager.addfont(str(f))

PAPER, BLACK = "#F3EDE2", "#141414"
INK, INK2, MUTED, GRID = "#141414", "#4D4740", "#9A9083", "#E2DACB"
SHIP, SHIP_PALE, ALT = "#B3261E", "#E3A39B", "#6F665B"
PX = 108  # display px per inch of figure size -> 1.5 px per pt
plt.rcParams.update({
    "font.family": ["IBM Plex Sans", "Segoe UI"], "font.size": 15, "axes.titlesize": 16,
    "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlepad": 12,
    "xtick.labelsize": 14, "ytick.labelsize": 14, "axes.labelsize": 15,
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "axes.edgecolor": "#C4BAAB", "axes.labelcolor": INK2, "xtick.color": "#C4BAAB", "ytick.color": "#C4BAAB",
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.unicode_minus": True,
})
dt = lambda g: pd.to_datetime([utc_from_gpst(x) for x in g])
MINUS = "−"


def fmt(v, nd=2, sign=True):
    s = f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    return s.replace("-", MINUS)


def fig_px(w, h, **kw):
    return plt.subplots(figsize=(w / PX, h / PX), layout="constrained", **kw)


def save(fig, name):
    fig.savefig(OUT / name, dpi=2 * PX)
    plt.close(fig)
    print("saved", OUT / name)


# --------------------------------------------------------------------------------------------- cover
def cover():
    """Voyage map on the navy cover; markers are the documented periods, coloured by what they test."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    sys.path.insert(0, str(config.ROOT / "scripts"))
    from s3_world_map import track_points
    d, v = track_points()
    hr = pd.read_csv(config.TABLES / "s4_ws_hourly.csv")
    ws_days = sorted(hr[(hr["mode"] == "post") & hr.valid_pwv.astype(bool)].day.astype(str).unique())
    W, H = 1180, 640
    fig = plt.figure(figsize=(W / PX, H / PX), facecolor=BLACK)
    ax = fig.add_axes([0, 0, 1, 1], projection=ccrs.Robinson(central_longitude=-100))
    ax.set_global()
    ax.set_facecolor(BLACK)
    ax.spines["geo"].set_visible(False)
    ax.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor="#1E1C1A", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#36312B", edgecolor="none", zorder=1)
    ax.plot(d.lon, d.lat, transform=ccrs.Geodetic(), color="#CFC6B8", lw=2.2, zorder=3, alpha=0.9)
    # 81 weather-station days as bright ticks along the track
    vv = v.set_index("day")
    # one dot per processed day at its median hourly position (all 81, independent of the daily headers)
    w = hr[hr.day.astype(str).isin(ws_days)].groupby(hr.day.astype(str))[["lat", "lon"]].median()
    ax.scatter(w.lon, w.lat, transform=ccrs.PlateCarree(), s=16, color="#F3EDE2", zorder=4, lw=0)
    marks = [("20250926", "Trieste berth and Adriatic, 26 Sep–5 Oct 2025:\ntide gauge, heave, multipath",
              (-16, 6), "right", "bottom"),
             ("20251210", "Ross Sea, Dec 2025 – Feb 2026:\nMario Zucchelli radiosondes", (0.40, 0.05), "left", "center")]
    for day, lab, off, ha, va in marks:
        r = vv.loc[day]
        ax.scatter(r.lon, r.lat, transform=ccrs.PlateCarree(), s=150, color="#D23A2E", zorder=6,
                   edgecolors="#F3EDE2", linewidths=2.5)
        kw = {"textcoords": "offset points"} if max(map(abs, off)) > 1 else {
            "textcoords": "axes fraction", "arrowprops": {"arrowstyle": "-", "color": "#CFC6B8", "lw": 1.2, "shrinkB": 9}}
        ax.annotate(lab, xy=(r.lon, r.lat), xycoords=ccrs.PlateCarree()._as_mpl_transform(ax), xytext=off,
                    fontsize=15, color="#F3EDE2", ha=ha, va=va, zorder=7, **kw)
    ax.text(0.30, 0.66, "Track, 26 Sep 2025 – 29 Apr 2026\n•  days processed for water vapour (81)",
            transform=ax.transAxes, fontsize=14, color="#CFC6B8", va="bottom")
    fig.savefig(OUT / "cover_map.png", dpi=2 * PX, facecolor=BLACK)
    plt.close(fig)
    print("saved cover_map.png", len(w), "ws days on track")


# --------------------------------------------------------------------------------------------- tide
def _hourly_antenna_vs_gauge():
    rows, series = [], []
    tide = load_trieste_hourly("2025-09-25", "2025-09-29")
    for day in ("20250926", "20250927"):
        with open(config.CACHE / "ppp" / f"ship_{day}_5s.pkl", "rb") as fh:
            res = pickle.load(fh)
        tr = res.traj
        t, h = np.asarray(tr.gpst), np.asarray(tr.h)
        k = t >= t[0] + 7200
        g = tide[(tide.gpst >= t[k][0] + 1800) & (tide.gpst <= t[-1] - 1800)]
        hh = np.array([np.nanmean(h[(t >= tg - 1800) & (t < tg + 1800)]) for tg in g.gpst])
        series.append(pd.DataFrame({"gpst": g.gpst.to_numpy(), "ant": hh, "gauge": g.h_tgzero_m.to_numpy(),
                                    "day": day}))
    s = pd.concat(series, ignore_index=True)
    # one offset over both days (no datum tie between antenna ellipsoidal height and gauge zero)
    s["ant_a"] = s.ant - s.ant.mean() + s.gauge.mean()
    d = s.ant_a - s.gauge
    for day, g in s.groupby("day"):
        dd = (g.ant - g.ant.mean()) - (g.gauge - g.gauge.mean())
        rows.append((day, len(g), np.corrcoef(g.ant, g.gauge)[0, 1], float(np.sqrt(np.mean(dd ** 2)))))
    return s, rows, float(np.sqrt(np.mean((d - d.mean()) ** 2)))


def tide():
    """Three steps, each against the Trieste gauge: antenna follows the tide; the reflection does not;
    their difference is sea level."""
    s, rows, rms_all = _hourly_antenna_vs_gauge()
    print("antenna vs gauge per day:", rows, "rms both", rms_all)
    arcs = pd.read_csv(config.TABLES / "s3_tide_test_arcs.csv", dtype={"day": str, "band": str})
    reg = pd.read_csv(config.TABLES / "s3_tide_regression.csv")
    q = arcs[arcs.qc_far.astype(bool) & arcs.az.between(98, 138)]
    q = q[np.abs(q.rh_far - np.median(q.rh_far)) < 1.5]
    tg = load_trieste_hourly("2025-09-25", "2025-10-05 12:00")
    q = q.assign(tide=np.interp(q.t_mid, tg.gpst, tg.h_tgzero_m))
    r = reg[(reg.sector.str.startswith("ESE")) & (reg.band == "both")].iloc[0]
    ssh = pd.read_csv(config.TABLES / "s3_ssh_validation.csv")
    sm = pd.read_csv(config.TABLES / "s3_ssh_summary.csv").iloc[0]

    fig, (a0, a1, a2) = fig_px(1664, 600, ncols=3, width_ratios=[1.45, 1, 1])
    # (1) antenna height vs gauge, both days, one offset
    for day, g in s.groupby("day"):
        t = dt(g.gpst)
        a0.plot(t, g.gauge, color=INK, lw=2.6, zorder=3)
        a0.plot(t, g.ant_a, color=SHIP, lw=0, marker="o", ms=6.5, zorder=4)
    a0.set_title(f"Antenna height follows the gauge\n{rms_all * 100:.0f} cm RMS after one fitted offset, "
                 f"r {min(x[2] for x in rows):.2f}–{max(x[2] for x in rows):.2f}")
    a0.set_ylabel("Height above gauge zero (m)")
    a0.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    a0.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
    g0 = s[s.day == "20250927"]
    g0 = g0.iloc[int(np.argmin(g0.gauge.to_numpy()))]
    a0.annotate("Tide gauge (independent)", xy=(dt([g0.gpst])[0], g0.gauge), xytext=(-30, -26),
                textcoords="offset points", color=INK, fontsize=15, fontweight="semibold", ha="center", va="top")
    g1 = s[s.day == "20250927"]
    g1 = g1.iloc[int(np.argmax(g1.ant_a.to_numpy()))]
    a0.annotate("Ship antenna (PPP),\nhourly, one offset", xy=(dt([g1.gpst])[0], g1.ant_a), xytext=(-150, 14),
                textcoords="offset points", color=SHIP, fontsize=15, fontweight="semibold")
    a0.margins(y=0.25)
    # (2) reflector height vs tide: slope 0 (floats) vs slope +1 (fixed quay)
    x = q.tide.to_numpy()
    y = q.rh_far.to_numpy() - np.median(q.rh_far)
    a1.scatter(x, y, s=22, color=SHIP, alpha=0.55, lw=0, zorder=3)
    xs = np.linspace(x.min(), x.max(), 2)
    a1.plot(xs, 0 * xs + r.slope * (xs - x.mean()), color=SHIP, lw=3, zorder=4)
    a1.plot(xs, (xs - x.mean()), color=ALT, lw=2.4, ls=(0, (6, 4)), zorder=4)
    box = {"boxstyle": "round,pad=0.25", "fc": PAPER, "ec": "none", "alpha": 0.92}
    a1.text(xs[-1], (xs[-1] - x.mean()) + 0.03, "a fixed quay\nwould give +1", color=ALT, fontsize=15,
            ha="right", va="bottom", zorder=6, bbox=box)
    a1.text(xs[-1], -0.86, f"measured {fmt(r.slope)} ± {r.slope_sigma:.2f}\nflat: the reflector is the water",
            color=SHIP, fontsize=15, ha="right", va="top", fontweight="semibold", zorder=6, bbox=box)
    a1.set_xlabel("Tide above gauge zero (m)")
    a1.set_ylabel("Reflector height − median (m)")
    a1.set_ylim(-1.3, 1.0)
    a1.set_title(f"The {np.median(q.rh_far):.1f} m reflection ignores the\ntide (n = {len(q)} arcs, 9 days)")
    # (3) sea level from the ship vs gauge
    off = float(sm.mean_diff)
    a2.scatter(ssh.tide_igm, ssh.H_water - off, s=60, color=SHIP, edgecolors=PAPER, lw=1, zorder=3)
    lim = np.array([min(ssh.tide_igm.min(), (ssh.H_water - off).min()) - 0.1,
                    max(ssh.tide_igm.max(), (ssh.H_water - off).max()) + 0.1])
    a2.plot(lim, lim, color=INK, lw=2.4, zorder=2)
    a2.text(lim[1] - 0.05, lim[1] - 0.2, "1 : 1", color=INK, fontsize=15, ha="right", va="top")
    a2.set_xlim(lim)
    a2.set_ylim(lim)
    a2.set_aspect("equal")
    a2.set_xticks([-0.4, 0, 0.4, 0.8])
    a2.set_yticks([-0.4, 0, 0.4, 0.8])
    a2.set_xlabel("Tide gauge, IGM datum (m)")
    a2.set_ylabel(f"Ship sea level, EGM96 {fmt(-off)} m (m)")
    a2.set_title(f"Sea level from the ship, 26–27 Sep\nstd {sm['std'] * 100:.0f} cm (robust {sm.robust_std * 100:.0f} cm), "
                 f"n = {int(sm.n)}")
    fig.align_titles()
    save(fig, "tide.png")


# --------------------------------------------------------------------------------------------- consistency
def consistency():
    """Ship-only (CONSISTENCY) slide: heave vs tilt first (feedback d), then the two multipath tests."""
    corr = pd.read_csv(config.TABLES / "s2_multipath_frame_corr.csv")
    mot = pd.read_csv(config.TABLES / "s2_motion_summary.csv", dtype={"day": str})
    fig, (a2, a0) = fig_px(1664, 640, ncols=2, width_ratios=[1.35, 1])
    # (1) heave vs tilt effect, log axis, moored heave noise floor as a threshold line
    m = mot.set_index(["case", "part"])
    floor = m.loc[("C1", "all day"), "heave_rms_m"]
    heave = m.loc[("C2b", "all day"), "heave_rms_m"]
    t_rms, t_p99 = m.loc[("C2b", "all day"), "drh_tilt_rms_m"], m.loc[("C2b", "all day"), "drh_tilt_p99_m"]
    a2.axvline(floor, color=MUTED, ls=(0, (4, 3)), lw=1.8, zorder=2)
    a2.text(floor * 1.12, 1.62, f"moored heave noise\nfloor {floor * 1000:.1f} mm", color=INK2, fontsize=14,
            va="bottom", ha="left")
    a2.scatter([heave], [0], s=180, color=SHIP, zorder=4)
    a2.text(heave, -0.14, f"{heave * 100:.0f} cm RMS", ha="center", va="bottom", fontsize=16,
            fontweight="semibold", color=SHIP)
    a2.plot([t_rms, t_p99], [1, 1], color=SHIP, lw=5, alpha=0.35, solid_capstyle="round", zorder=3)
    a2.scatter([t_rms], [1], s=180, color=SHIP, zorder=4)
    a2.text(t_rms, 0.86, f"{t_rms * 1000:.1f} mm RMS", ha="center", va="bottom", fontsize=16,
            fontweight="semibold", color=SHIP, zorder=5,
            bbox={"boxstyle": "round,pad=0.15", "fc": PAPER, "ec": "none"})
    a2.text(t_p99 * 1.15, 1, f"p99 {t_p99 * 100:.1f} cm", ha="left", va="center", fontsize=14, color=INK2)
    a2.set_xscale("log")
    a2.set_xlim(5e-4, 2)
    a2.set_xticks([1e-3, 1e-2, 1e-1, 1], ["1 mm", "1 cm", "10 cm", "1 m"])
    a2.minorticks_off()
    a2.set_ylim(1.75, -0.45)
    a2.set_yticks([0, 1], ["Heave", "Tilt effect on\nreflector height\n(modelled)"])
    a2.grid(axis="y", visible=False)
    a2.tick_params(axis="y", length=0)
    a2.set_xlabel("Size of the effect (log scale)")
    a2.set_title("Adriatic, 5 Oct (waves ~1.5 m): heave\nis ~100× the tilt effect")
    # (2) paired frame test
    piv = corr.pivot_table(index=["day_a", "day_b"], columns="frame", values="r")
    for _, p in piv.iterrows():
        a0.plot([0, 1], [p.geographic, p.ship], color=MUTED, lw=1.6, marker="o", ms=8, zorder=3)
    mg, ms_ = piv.geographic.mean(), piv.ship.mean()
    a0.plot([0, 1], [mg, ms_], color=SHIP, lw=4, marker="o", ms=12, zorder=4)
    a0.text(-0.08, mg, f"mean\n{fmt(mg)}", ha="right", va="center", fontsize=16, color=INK, fontweight="semibold")
    a0.text(1.08, ms_, f"mean\n{fmt(ms_)}", ha="left", va="center", fontsize=16, color=SHIP, fontweight="semibold")
    a0.set_xticks([0, 1], ["relative\nto north", "relative to\nship’s course"])
    a0.set_xlim(-0.65, 1.65)
    a0.axhline(0, color="#C4BAAB", lw=1)
    a0.set_ylabel("Day-to-day pattern correlation")
    a0.set_title(f"Multipath repeats in the\nship’s frame ({len(piv)} day pairs)")
    fig.align_titles()
    save(fig, "consistency.png")


# --------------------------------------------------------------------------------------------- vapour
def _yardstick(ax):
    """Three bars, read top to bottom in 30 s: the reference's own error, the ship against the same sondes,
    and the cost of real time. (The fuller seven-bar comparison is in the report.)"""
    sonde = pd.read_csv(config.TABLES / "s4_ws_radiosondes.csv")
    modes = pd.read_csv(config.TABLES / "s4_ws_modes.csv")
    rms = lambda x: float(np.sqrt(np.mean(np.square(x))))
    away = sonde[~(sonde.region.eq("Mediterranean") & sonde.state.eq("moored"))]   # report: away from berth
    e_away = rms(away.tcwv_era5 - away.pwv_sonde_at_antenna)
    d_away = rms(away.pwv_gnss - away.pwv_sonde_at_antenna)
    rt = float(modes.rms.iloc[2])
    assert d_away - e_away < 1.0, "slide 4 headline 'within 1 mm of ERA5' no longer holds"
    rows = [(f"ERA5 vs {len(away)}\nradiosondes", e_away, INK, f"{e_away:.1f} mm"),
            (f"Ship vs the\nsame {len(away)}", d_away, SHIP, f"{d_away:.1f} mm, under 1 mm more than ERA5"),
            ("Ship in real time\n(vs ERA5, 14 days)", rt, SHIP_PALE, f"{rt:.1f} mm")]
    print("yardstick", [(r[0].replace(chr(10), ' '), round(r[1], 2)) for r in rows])
    for i, (_, v, col, txt) in enumerate(rows):
        ax.barh(i, v, color=col, height=0.58)
        ax.text(v + 0.2, i, txt, va="center", fontsize=17, color=INK, fontweight="semibold")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 15.5)
    ax.set_xticks([0, 3, 6, 9, 12])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Water vapour error, RMS (mm)")
    ax.tick_params(axis="y", length=0, labelsize=16)
    return rows


def vapour(variant="a"):
    hr = pd.read_csv(config.TABLES / "s4_ws_hourly.csv", parse_dates=["utc"])
    post = hr[(hr["mode"] == "post") & hr.valid_pwv.astype(bool)]
    d = post.pwv - post.tcwv_hc
    fig, (a0, a1) = fig_px(1664, 580, ncols=2, width_ratios=[1.15, 1])
    if variant == "a":   # residual vs latitude: the 45N-75S claim as a flat band
        lat = post.lat.to_numpy()
        a0.scatter(lat, d, s=9, color=SHIP, alpha=0.35, lw=0, zorder=2)
        bins = np.arange(-80, 50, 10)
        idx = np.digitize(lat, bins)
        bm = [(bins[i - 1] + 5, np.median(d[idx == i])) for i in np.unique(idx) if (idx == i).sum() > 20]
        a0.plot(*zip(*bm), color=INK, lw=3, marker="o", ms=8, zorder=4)
        a0.axhline(0, color="#C4BAAB", lw=1.2)
        a0.set_xlim(48, -80)
        a0.set_ylim(-15, 15)
        a0.set_xlabel("Latitude (°)")
        a0.set_xticks([40, 20, 0, -20, -40, -60, -75], ["40°N", "20°N", "0°", "20°S", "40°S", "60°S", "75°S"])
        a0.set_ylabel("Ship − ERA5 (mm)")
        print("10-deg medians", [(int(a), round(b, 2)) for a, b in bm])
        box = {"boxstyle": "round,pad=0.2", "fc": PAPER, "ec": "none", "alpha": 0.9}
        a0.annotate("10° median", bm[-3], xytext=(0, 30), textcoords="offset points", color=INK, fontsize=15,
                    fontweight="semibold", ha="center", bbox=box)
        a0.annotate("mostly the Trieste berth", bm[-1], xytext=(40, -70), textcoords="offset points", color=INK2,
                    fontsize=14, bbox=box, arrowprops={"arrowstyle": "-", "color": INK2, "lw": 1.2, "shrinkB": 6})
        a0.set_title(f"Hourly ship − ERA5, {len(d):,} h: median within 2 mm\nof zero except at the Trieste berth")
    else:                # 1:1 scatter: dynamic range of the weather it measured
        a0.scatter(post.tcwv_hc, post.pwv, s=9, color=SHIP, alpha=0.35, lw=0, zorder=2)
        a0.plot([0, 70], [0, 70], color=INK, lw=2.4, zorder=3)
        a0.text(52, 62, "1 : 1", color=INK, fontsize=15, ha="right", va="center")
        a0.set_xlim(0, 80)
        a0.set_ylim(0, 80)
        a0.set_aspect("equal")
        a0.set_xlabel("ERA5 at the ship (mm)")
        a0.set_ylabel("Ship GNSS (mm)")
        a0.set_title(f"Hourly PWV, {len(d):,} h, Mediterranean to Ross Sea")
    a1.set_title("How far off: the ship next to ERA5’s\nown error, and the cost of real time")
    _yardstick(a1)
    fig.align_titles()
    save(fig, f"vapour_{variant}.png")
    print(f"bias {d.mean():.2f} rms {np.sqrt((d ** 2).mean()):.2f}")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["cover", "tide", "consistency", "vapour"]
    for t in todo:
        if t == "vapour":
            vapour("a")
            vapour("b")
        else:
            globals()[t]()
