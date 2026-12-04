"""Final-deck figures, v3: one simple picture per slide for a first-time viewer.

Each figure answers one plain question, with plain labels (weather balloons, not radiosondes), a scale
the viewer can judge the number against (tide range, typical water vapour), and nothing the speaker does
not say out loud. Palette and type come from s5_deck_figures (black reference, red ship, cream paper).

usage: uv run python scripts/s6_simple_deck.py [cover|tide|ship|vapour ...]
"""
import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shipgnss import config

sys.path.insert(0, str(config.ROOT / "scripts"))
import s5_deck_figures as base
from s5_deck_figures import BLACK, INK, INK2, MUTED, PAPER, PX, SHIP, dt, fig_px

OUT = config.FIGURES / "slides" / "v3"
OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=2 * PX)
    plt.close(fig)
    print("saved", OUT / name)


def plain(ax):
    """Strip an axes to what a first-time viewer needs."""
    ax.grid(axis="x", visible=False)
    ax.tick_params(length=0)


def cover():
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from s3_world_map import track_points
    d, v = track_points()
    vv = v.set_index("day")
    W, H = 1664, 700
    fig = plt.figure(figsize=(W / PX, H / PX), facecolor=BLACK)
    ax = fig.add_axes([0, 0, 1, 1], projection=ccrs.Robinson(central_longitude=-100))
    ax.set_global()
    ax.set_facecolor(BLACK)
    ax.spines["geo"].set_visible(False)
    ax.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor="#1E1C1A", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#36312B", edgecolor="none", zorder=1)
    ax.plot(d.lon, d.lat, transform=ccrs.Geodetic(), color="#E0574A", lw=3, zorder=3)
    tr = ccrs.PlateCarree()._as_mpl_transform(ax)
    for day, lab, off, ha in (("20250926", "Trieste, Italy\nstart and end", (-18, 10), "right"),
                              ("20251210", "Ross Sea, Antarctica", (24, 26), "left")):
        r = vv.loc[day]
        ax.scatter(r.lon, r.lat, transform=ccrs.PlateCarree(), s=170, color=PAPER, zorder=6,
                   edgecolors="#E0574A", linewidths=3)
        ax.annotate(lab, xy=(r.lon, r.lat), xycoords=tr, xytext=off, textcoords="offset points", fontsize=18,
                    color=PAPER, ha=ha, va="center", zorder=7, fontweight="semibold")
    fig.savefig(OUT / "cover_map.png", dpi=2 * PX, facecolor=BLACK)
    plt.close(fig)
    print("saved cover_map.png")


def tide():
    """The docked ship rises and falls with the tide; GPS sees it."""
    s, rows, rms_all = base._hourly_antenna_vs_gauge()
    fig, ax = fig_px(1100, 600)
    for _, g in s.groupby("day"):
        t = dt(g.gpst)
        ax.plot(t, g.gauge - s.gauge.mean(), color=INK, lw=3.2, zorder=3)
        ax.plot(t, g.ant_a - s.gauge.mean(), color=SHIP, lw=0, marker="o", ms=8, zorder=4)
    g1 = s[s.day == "20250927"]
    k = int(np.argmax(g1.ant_a.to_numpy()))
    ax.annotate("Ship’s GPS antenna (a)", (dt([g1.gpst.iloc[k]])[0], g1.ant_a.iloc[k] - s.gauge.mean()),
                xytext=(22, 22), textcoords="offset points", color=SHIP, fontsize=20, fontweight="semibold",
                va="center")
    g0 = s[s.day == "20250926"]
    k = int(np.argmin(g0.gauge.to_numpy()))
    ax.annotate("Tide gauge\non the pier", (dt([g0.gpst.iloc[k]])[0], g0.gauge.iloc[k] - s.gauge.mean()),
                xytext=(0, -16), textcoords="offset points", color=INK, fontsize=19, fontweight="semibold",
                ha="center", va="top")
    ax.text(0.02, 0.97, f"RMS difference: {rms_all * 100:.0f} cm", transform=ax.transAxes, fontsize=21,
            fontweight="semibold", color=INK, va="top",
            bbox={"boxstyle": "round,pad=0.35", "fc": PAPER, "ec": INK, "lw": 1.2})
    gap = s[s.day == "20250927"].gpst.iloc[0] - 3 * 3600
    ax.text(dt([gap])[0], -0.72, "gap: new\ndata file", color=INK2, fontsize=15, ha="center", va="bottom")
    ax.set_ylabel("Height (m)", fontsize=18)
    ax.set_ylim(-0.75, 0.75)
    ax.set_yticks([-0.5, 0, 0.5])
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d Sep\n%H:%M"))
    ax.tick_params(labelsize=16)
    plain(ax)
    print("tide rms", rms_all, rows)
    save(fig, "tide.png")


def ship():
    """Do the reflections stay put relative to the compass, or relative to the ship?"""
    corr = pd.read_csv(config.TABLES / "s2_multipath_frame_corr.csv")
    piv = corr.pivot_table(index=["day_a", "day_b"], columns="frame", values="r")
    vals = [piv.geographic.mean(), piv.ship.mean()]
    fig, ax = fig_px(1000, 600)
    ax.bar([0, 1], vals, color=[MUTED, SHIP], width=0.58)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=26, fontweight="semibold",
                color=INK)
    ax.set_xticks([0, 1], ["Measured relative\nto the compass", "Measured relative\nto the ship"], fontsize=18)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.5, 1.0], ["0  no repeat", "0.5", "1  perfect repeat"])
    ax.set_ylabel("Does the pattern repeat day to day?", fontsize=16)
    ax.tick_params(labelsize=16)
    plain(ax)
    print("frame means", vals, len(piv))
    save(fig, "ship.png")


def vapour():
    """Error against weather balloons: the best weather model vs the ship."""
    sonde = pd.read_csv(config.TABLES / "s4_ws_radiosondes.csv")
    away = sonde[~(sonde.region.eq("Mediterranean") & sonde.state.eq("moored"))]
    rms = lambda x: float(np.sqrt(np.mean(np.square(x))))
    e = rms(away.tcwv_era5 - away.pwv_sonde_at_antenna)
    d = rms(away.pwv_gnss - away.pwv_sonde_at_antenna)
    assert d - e < 1.0, "the 'within 1 mm of the weather model' claim no longer holds"
    fig, ax = fig_px(1000, 600)
    ax.bar([0, 1], [e, d], color=[INK, SHIP], width=0.58)
    for i, v in enumerate([e, d]):
        ax.text(i, v + 0.12, f"{v:.1f} mm", ha="center", va="bottom", fontsize=26, fontweight="semibold",
                color=INK)
    ax.set_xticks([0, 1], ["Best global weather\nmodel (ERA5)", "The ship’s GPS"], fontsize=18)
    ax.set_ylim(0, 5)
    ax.set_yticks([0, 2, 4])
    ax.set_ylabel(f"Error against {len(away)} weather balloons\n(mm of water vapour, lower is better)", fontsize=16)
    ax.tick_params(labelsize=16)
    plain(ax)
    print("vapour", e, d, len(away))
    save(fig, "vapour.png")


def sea_state_stats():
    """Daily wave height from the ship's heave (4 x the 1-h scatter of the 5-s GPS height, the usual
    Hs = 4 sigma rule) against ERA5 significant wave height, under way only (moored and in-ice excluded)."""
    hr = pd.read_csv(config.TABLES / "s4_ws_hourly.csv")
    p = hr[(hr["mode"] == "post") & (hr.state == "underway")].dropna(subset=["swh", "h_std"])
    dd = p.groupby("day").agg(era5=("swh", "mean"), gps=("h_std", lambda x: 4 * x.median()), n=("swh", "size"))
    dd = dd[dd.n >= 6]
    e = dd.gps - dd.era5
    st = {"days": len(dd), "hours": len(p), "rms": float(np.sqrt((e ** 2).mean())), "bias": float(e.mean()),
          "r": float(np.corrcoef(dd.gps, dd.era5)[0, 1]), "lo": float(dd.era5.min()), "hi": float(dd.era5.max()),
          "r_hourly": float(np.corrcoef(4 * p.h_std, p.swh)[0, 1]),
          "med_abs_hourly": float((4 * p.h_std - p.swh).abs().median())}
    return dd, st


def sea_state():
    dd, st = sea_state_stats()
    fig, ax = fig_px(760, 640)
    ax.plot([0, 4.3], [0, 4.3], color=INK, lw=2.4, zorder=2)
    ax.text(4.2, 0.2, "black line =\nperfect agreement", color=INK, fontsize=16, ha="right", va="bottom")
    ax.scatter(dd.era5, dd.gps, s=90, color=SHIP, edgecolors=PAPER, lw=1.2, zorder=3)
    ax.set_xlim(0, 4.3)
    ax.set_ylim(0, 4.3)
    ax.set_aspect("equal")
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_xlabel("Wave height from the ERA5 wave model (m)", fontsize=17)
    ax.set_ylabel("Wave height from the ship’s GPS (m)", fontsize=17)
    ax.text(0.12, 4.2, f"one dot = one day under way\n({st['days']} of 81 processed days;\nmedian of hourly values)", color=INK2, fontsize=15, va="top")
    ax.tick_params(labelsize=16)
    plain(ax)
    print("sea state", {k: round(v, 3) for k, v in st.items()})
    dd.to_csv(config.TABLES / "s6_sea_state_daily.csv")
    pd.DataFrame([st]).to_csv(config.TABLES / "s6_sea_state_summary.csv", index=False)
    save(fig, "sea_state.png")


REGIONS = {"Mediterranean": "Mediterranean", "tropical Atlantic/Caribbean": "Tropics",
           "equatorial Pacific": "Tropics", "mid-latitude South Pacific": "Mid-latitude\noceans",
           "return Atlantic": "Mid-latitude\noceans", "Southern Ocean": "Southern Ocean\n+ Antarctica",
           "Ross Sea/Antarctic ice": "Southern Ocean\n+ Antarctica"}


def vapour_regions():
    """Hourly ship error against ERA5 by region (Trieste berth excluded), with the error as a share of the
    water vapour actually there: the same few mm is small in the tropics and large in dry polar air."""
    hr = pd.read_csv(config.TABLES / "s4_ws_hourly.csv")
    p = hr[(hr["mode"] == "post") & hr.valid_pwv.astype(bool)].copy()
    p = p[~((p.region == "Mediterranean") & (p.state == "moored"))]
    p["g"] = p.region.map(REGIONS)
    order = ["Mediterranean", "Tropics", "Mid-latitude\noceans", "Southern Ocean\n+ Antarctica"]
    rms = lambda x: float(np.sqrt(np.mean(np.square(x))))
    rows = [(g, rms(d.pwv - d.tcwv_hc), float(d.tcwv_hc.mean()), len(d)) for g in order
            for d in [p[p.g == g]]]
    fig, ax = fig_px(1060, 640)
    x = np.arange(len(rows))
    ax.bar(x, [r[1] for r in rows], color=SHIP, width=0.56)
    for i, (_, e, m, _n) in enumerate(rows):
        ax.text(i, e + 0.12, f"{e:.1f} mm", ha="center", va="bottom", fontsize=22, fontweight="semibold", color=INK)
        ax.text(i, e + 0.62, f"{100 * e / m:.0f}% of the vapour", ha="center", va="bottom", fontsize=16,
                color=INK2)
    ax.set_xticks(x, [f"{g}\n(typical {m:.0f} mm)" for g, _, m, _ in rows], fontsize=15)
    ax.set_ylim(0, 5.2)
    ax.set_yticks([0, 2, 4])
    ax.set_ylabel("Ship’s error against the weather model,\nevery hour (mm, lower is better)", fontsize=16)
    ax.tick_params(labelsize=15)
    plain(ax)
    print("regions", [(g.replace(chr(10), " "), round(e, 2), round(m, 1), n) for g, e, m, n in rows])
    save(fig, "vapour_regions.png")


BANDS = ["Mediterranean", "Tropics", "Mid-latitudes", "Southern Ocean"]


def _band(row):
    """Latitude bands (the named ERA5 regions mix climates: 'return Atlantic' is mostly tropical)."""
    if row.region == "Mediterranean":
        return BANDS[0]
    a = abs(row.lat)
    return BANDS[1] if a < 23.5 else BANDS[2] if a < 55 else BANDS[3]


def vapour_map_regions():
    """Where the ship measured (map, numbered regions) tied to how well (bars with the same numbers)."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    hr = pd.read_csv(config.TABLES / "s4_ws_hourly.csv")
    p = hr[(hr["mode"] == "post") & hr.valid_pwv.astype(bool)].copy()
    p = p[~((p.region == "Mediterranean") & (p.state == "moored"))]
    p["g"] = p.apply(_band, axis=1)
    rms = lambda x: float(np.sqrt(np.mean(np.square(x))))
    rows = [(g, rms(d.pwv - d.tcwv_hc), float(d.tcwv_hc.mean()), len(d)) for g in BANDS for d in [p[p.g == g]]]
    W, H = 1150, 660
    fig = plt.figure(figsize=(W / PX, H / PX))
    am = fig.add_axes([0.0, 0.47, 1.0, 0.53], projection=ccrs.Robinson(central_longitude=-100))
    am.set_global()
    am.spines["geo"].set_visible(False)
    am.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor="#E9E1D3", zorder=0)
    am.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#D3C8B6", edgecolor="none", zorder=1)
    tones = {BANDS[0]: INK, BANDS[1]: "#E3786E", BANDS[2]: SHIP, BANDS[3]: "#6E120E"}  # map dots = bar colours
    for g in BANDS:
        d = p[p.g == g]
        am.scatter(d.lon, d.lat, transform=ccrs.PlateCarree(), s=14, color=tones[g], lw=0, zorder=3)
    # name each region on the map in its own colour (ties the map to the bars below)
    for g, (lon, lat, ha) in zip(BANDS, [(5, 47, "right"), (-105, 8, "center"), (-150, -32, "center"),
                                         (-110, -64, "center")]):
        am.text(lon, lat, g, transform=ccrs.PlateCarree(), fontsize=16, fontweight="semibold", color=tones[g],
                ha=ha, va="center", zorder=6, bbox={"boxstyle": "round,pad=0.2", "fc": PAPER, "ec": "none",
                                                     "alpha": 0.85})
    ab = fig.add_axes([0.11, 0.10, 0.87, 0.31])
    x = np.arange(len(rows))
    ab.bar(x, [r[1] for r in rows], color=[tones[r[0]] for r in rows], width=0.5)
    for i, (_, e, m, _n) in enumerate(rows):
        ab.text(i, e + 0.15, f"{e:.1f} mm", ha="center", va="bottom", fontsize=18, fontweight="semibold", color=INK)
    ab.set_xticks(x, [g.replace(chr(10), " ") for g, e, m, _ in rows], fontsize=15)
    ab.set_ylim(0, 5.4)
    ab.set_yticks([0, 2, 4])
    ab.set_ylabel("RMS difference from\nERA5, hourly (mm)", fontsize=14)
    ab.tick_params(labelsize=14)
    plain(ab)
    print("bands", [(g.replace(chr(10), " "), round(e, 2), round(m, 1), n) for g, e, m, n in rows])
    pd.DataFrame(rows, columns=["band", "rms_mm", "mean_pwv_mm", "hours"]).to_csv(
        config.TABLES / "s6_vapour_bands.csv", index=False)
    save(fig, "vapour_map_regions.png")


def docking_stats():
    """Numbers for the docking slide from the S7 RTK runs (ship moored at the Trieste berth, base EPN BSVZ)."""
    s = pd.read_csv(config.TABLES / "s7_rtk_ship_berth.csv")
    fx = s[s.status == "fix"]
    d = fx[["dE_ppp", "dN_ppp", "dU_ppp"]].dropna()
    d = d - d.median()
    tt = pd.read_csv(config.TABLES / "s7_rtk_ttff.csv")
    tg = pd.read_csv(config.TABLES / "s7_rtk_tide.csv")
    dd = (tg.h - tg.h.mean()) - (tg.gauge - tg.gauge.mean())
    chk = tt.diff_m.dropna()
    st = {"fix_pct_days": {str(k): float((g.status == "fix").mean() * 100) for k, g in s.groupby(s.day.astype(str))},
          "h95_vs_ppp_cm": float(np.quantile(np.hypot(d.dE_ppp, d.dN_ppp), .95) * 100),
          "tide_rms_cm": float(np.sqrt(np.mean(dd ** 2)) * 100), "tide_hours": len(tg),
          "starts": len(tt), "ttff_med_min": float(np.nanmedian(tt.ttff_s) / 60),
          "ttff_min_min": float(np.nanmin(tt.ttff_s) / 60), "nofix_pct": float(tt.ttff_s.isna().mean() * 100),
          "first_gt10cm_pct": float((chk > 0.10).mean() * 100), "first_checked": len(chk)}
    pd.Series({k: v for k, v in st.items() if not isinstance(v, dict)}).to_csv(config.TABLES / "s7_docking_stats.csv")
    return st, s, tt


def docking():
    """When the RTK solution held a centimeter fix at the pier (two days), and how long a cold start took."""
    st, s, tt = docking_stats()
    print("docking", st)
    fig = plt.figure(figsize=(1060 / PX, 640 / PX))
    fig.text(0.02, 0.95, "When the corrected GPS held a centimeter fix at the pier",
             fontsize=16, fontweight="semibold", color=INK, va="top")
    lx = 0.24
    for col, lab in ((SHIP, "fixed"), ("#D3C8B6", "not fixed"), (None, "blank = no data")):
        if col:
            fig.patches.append(plt.Rectangle((lx, 0.555), 0.018, 0.03, transform=fig.transFigure, color=col))
            fig.text(lx + 0.024, 0.57, lab, fontsize=14, color=INK2, va="center")
            lx += 0.16
        else:
            fig.text(lx, 0.57, lab, fontsize=14, color=INK2, va="center")
    for k, (day, g) in enumerate(s.groupby(s.day.astype(str))):
        a = fig.add_axes([0.24, 0.76 - k * 0.12, 0.74, 0.08])
        utc = (g.t.to_numpy() - 18) % 86400 / 3600                               # GPS -> UTC hour of day
        fixed = (g.status == "fix").to_numpy()
        a.bar(utc, 1, width=30 / 3600, color=np.where(fixed, SHIP, "#D3C8B6"), align="edge", lw=0)
        a.set_xlim(0, 24)
        a.set_ylim(0, 1)
        a.set_yticks([])
        a.set_xticks([0, 6, 12, 18, 24])
        a.set_xticklabels(["0 h UTC", "6", "12", "18", "24 h"] if k == 1 else [], fontsize=13)
        a.tick_params(length=0)
        a.grid(False)
        for sp in a.spines.values():
            sp.set_visible(False)
        fig.text(0.225, 0.80 - k * 0.12, f"{int(day[6:])} Sep  {100 * fixed.mean():.0f}% fixed", ha="right",
                 va="center", fontsize=15, color=INK)
    ah = fig.add_axes([0.24, 0.12, 0.74, 0.30])
    m = (tt.ttff_s / 60).dropna()
    bins = np.arange(0, 32.5, 2.5)
    ah.hist(m, bins=bins, color=SHIP, rwidth=0.85)
    ah.bar(33.5, tt.ttff_s.isna().sum(), width=2.1, color=MUTED)
    n_miss = int(tt.ttff_s.isna().sum())
    ah.text(33.5, n_miss + 1, f"not fixed\nafter 30 min\n({n_miss})", ha="center", va="bottom", fontsize=13,
            color=INK2)
    ah.axvline(np.median(m), color=INK, lw=2, ls=(0, (4, 3)))
    yl = ah.get_ylim()[1] * 0.88
    ah.annotate(f"median {np.median(m):.0f} min\n(of the {len(m)} that fixed)", xy=(np.median(m), yl),
                xytext=(18.2, yl), fontsize=15, color=INK, va="center",
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.5, shrinkA=2, shrinkB=1))
    ah.set_xlim(-0.5, 35.5)
    ah.set_xticks([0, 5, 10, 15, 20, 25, 30], ["0", "5", "10", "15", "20", "25", "30"], fontsize=13)
    ah.set_xlabel("minutes from a restart to first fix", fontsize=14)
    ah.set_ylabel("restarts", fontsize=14)
    ah.tick_params(labelsize=13, length=0)
    ah.grid(axis="x", visible=False)
    fig.text(0.02, 0.50, f"Time to first fix: {st['starts']} restarts, one every 15 min, each followed for up to 30 min", fontsize=16,
             fontweight="semibold", color=INK, va="top")
    save(fig, "docking.png")


if __name__ == "__main__":
    for t in sys.argv[1:] or ["cover", "tide", "ship", "vapour"]:
        globals()[t]()
