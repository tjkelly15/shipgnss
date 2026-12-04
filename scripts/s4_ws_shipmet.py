"""S4 add-on: ZHD from the ship's own barometer (Vaisala WXT536, OGS 1-min record) instead of ERA5 pressure.

The S4 PWV (scripts/s4_weather_station.py) takes ZHD from ERA5 sp, which is also the source of the ERA5 tcwv it
is validated against. Here the hourly PPP ZTD of data/tables/s4_ws_hourly.csv (mode "post", no PPP re-run) is
converted with ZHD = Saastamoinen(ship pressure moved to the antenna height); Tm is kept (ERA5 profile Tm).

  uv run python scripts/s4_ws_shipmet.py download   # OGS lb_history.php, weekly chunks -> data/raw/shipmet/
  uv run python scripts/s4_ws_shipmet.py analyze    # tables + figure

Outputs: data/tables/s4_ws_shipmet.md|csv, data/figures/s4_ws_shipmet.png. Existing s4 outputs untouched.
"""
from __future__ import annotations

import argparse
import sys
import time

import matplotlib

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shipgnss import config
from shipgnss.analysis import weather_station as ws
from shipgnss.analysis.pwv import pi_factor, pwv_from_zwd
from shipgnss.core import tropo
from shipgnss.validation import shipmet as sm
from shipgnss.validation.era5 import height_correct
from shipgnss.viz.style import PALETTE, apply_style

TAB, FIG = config.TABLES, config.FIGURES
START, END = "2025-09-26", "2026-05-01"
RD_G = 287.05 / 9.80665


def stage_download():
    edges = pd.date_range(START, END, freq="7D")
    if edges[-1] < pd.Timestamp(END):
        edges = edges.append(pd.DatetimeIndex([pd.Timestamp(END)]))
    for a, b in itertools.pairwise(edges):
        for k, v in sm.VARS.items():
            t = time.time()
            f = sm.fetch_chunk(v, str(a), str(b))
            print(a.date(), k, f.stat().st_size, f"{time.time() - t:.1f}s", flush=True)


# ------------------------------------------------------------------------------------- helpers
def md_table(df, fmt="{:.2f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r)
                     + " |")
    return "\n".join(lines)


def trieste_mask(d):
    return (ws._gc_km(45.62, 13.79, d["lat"].to_numpy(), d["lon"].to_numpy()) < 5.0) & (d["state"] == "moored")


def groups(d, sea_state=True):
    """Same groupings as s4_ws_summary.md."""
    tri = trieste_mask(d).to_numpy()
    yield "all", np.ones(len(d), bool)
    yield "all except Trieste berth", ~tri
    yield "Trieste berth (moored)", tri
    for r in ws.REGIONS:
        yield r, (d["region"] == r).to_numpy()
    for s_ in ("moored", "underway", "in ice"):
        yield f"state: {s_}", (d["state"] == s_).to_numpy()
    if sea_state:
        for lo, hi in zip([0, 1, 2, 3, 4], [1, 2, 3, 4, 20]):
            yield f"swh {lo}-{hi} m", ((d["swh"] >= lo) & (d["swh"] < hi)).to_numpy()
        hb = [0, 0.1, 0.3, 0.6, 1.0, 10]
        for lo, hi in itertools.pairwise(hb):
            yield f"1-h height scatter {lo}-{hi} m", ((d["h_std"] >= lo) & (d["h_std"] < hi)).to_numpy()


def build(met):
    """Hourly products (mode post) + ship met bin means (+-30 min, same bins as the ZTD) + new ZHD/PWV."""
    h = pd.read_csv(TAB / "s4_ws_hourly.csv", dtype={"day": str})
    h = h[h["mode"] == "post"].reset_index(drop=True)
    b = sm.bin_means(met, h["gpst"].to_numpy(), half_width_s=1800.0, min_count=30)
    for c in ("n_met", "p_hpa", "t_c", "rh", "wind_rel_ms"):
        h[f"ship_{c}" if c != "n_met" else c] = b[c].to_numpy()
    H = h["H"].to_numpy(float)
    z_baro = H + (sm.BARO_HEIGHT_M - sm.ANTENNA_HEIGHT_M)
    t_c = h["ship_t_c"].fillna(h["ts"] - 273.15)          # layer temperature only (0 m move a priori)
    h["p_ship_ant_hpa"] = sm.pressure_to_height(h["ship_p_hpa"], t_c, z_baro, H)
    h["dp_hpa"] = h["p_ship_ant_hpa"] - h["sp_ant_hpa"]
    # ERA5 sp moved to mean sea level (H = 0): for the station-vs-sea-level question
    _, sp0 = height_correct(h["tcwv"], h["sp"], h["t2m"], h["zsfc"], np.zeros(len(h)))
    h["sp_era5_msl_hpa"] = np.asarray(sp0) / 100.0
    h["zhd_ship"] = tropo.saastamoinen_zhd(h["lat"].to_numpy(float), H, h["p_ship_ant_hpa"].to_numpy(float))
    h["zwd_ship"] = h["ztd"] - h["zhd_ship"]
    h["pwv_ship"] = pwv_from_zwd(h["zwd_ship"], h["tm"])
    h["valid_ship"] = h["valid"] & np.isfinite(h["pwv_ship"]) & (h["pwv_ship"] > 0) & (h["pwv_ship"] < 90)
    h["common"] = h["valid_pwv"] & h["valid_ship"]
    return h


def shift_test(met, h, shifts_h):
    """Std of (ship - ERA5) pressure when the ship record is shifted by s hours (ERA5 fixed)."""
    rows = []
    ok = np.isfinite(h["sp_ant_hpa"]).to_numpy()
    for s in shifts_h:
        b = sm.bin_means(met, h["gpst"].to_numpy() + s * 3600.0, half_width_s=1800.0, min_count=30)
        d = b["p_hpa"].to_numpy() - h["sp_ant_hpa"].to_numpy()
        g = np.isfinite(d) & ok
        rows.append({"shift_h": s, "n": int(g.sum()), "bias": float(np.mean(d[g])), "std": float(np.std(d[g]))})
    return pd.DataFrame(rows)


def coverage(met):
    v = ws.voyage_index()
    days = pd.to_datetime(v["day"]).dt.normalize()
    okp = met[np.isfinite(met["p_hpa"])]
    per = okp.groupby(okp["utc"].dt.normalize()).size()
    n = per.reindex(days).fillna(0).astype(int)
    return n, days


# ------------------------------------------------------------------------------------- analysis
def stage_analyze():
    log = []

    def L(s=""):
        print(s)
        log.append(s)

    met = sm.load_shipmet()
    h = build(met)
    n_day, days = coverage(met)
    L("# S4 add-on: ZHD from the ship's own barometer (WXT536) instead of ERA5")
    L(f"Generated {pd.Timestamp.now():%Y-%m-%d %H:%M} by `scripts/s4_ws_shipmet.py`. "
      "Existing S4 tables are unchanged; this replaces only the pressure in ZHD.")
    L("")
    L(f"**Source:** OGS R/V Laura Bassi near-real-time portal {sm.PORTAL} (Plot -> Export), JSON endpoint "
      f"`{sm.URL}?from=<UTC>&to=<UTC>&var=wxt536,press&age=wxt536,age&max_age=150` (no login; the query the portal "
      "itself issues). Variables wxt536 press [hPa], temp [degC], rh [%], rel_wind avg [m/s]; raw weekly chunks in "
      "`data/raw/shipmet/`, loader `shipgnss.validation.shipmet`. Times UTC -> gpst (+18 s).")
    L(f"**Sensor:** {sm.SENSOR}; pressure = {sm.PRESSURE_KIND} pressure (raw `$WIXDR` P field, not reduced to "
      f"sea level). Barometer height NOT published: a priori = antenna height ({sm.BARO_HEIGHT_M} m above design "
      f"waterline, +-{sm.BARO_HEIGHT_SIGMA_M:.0f} m), so p_ant = p_ship (hypsometric move of 0 m); "
      "ZHD = Saastamoinen(lat, H_antenna, p_ant); Tm unchanged (ERA5 profile).")
    n_any = int((n_day > 0).sum())
    n_full = int((n_day >= 1296).sum())
    miss = [f"{d:%Y-%m-%d}" for d, k in zip(days, n_day.to_numpy()) if k == 0]
    L(f"**Coverage:** {len(met)} 1-min rows, {int(np.isfinite(met['p_hpa']).sum())} with valid pressure "
      f"({met['utc'].min():%Y-%m-%d %H:%M} .. {met['utc'].max():%Y-%m-%d %H:%M} UTC). Voyage days with pressure: "
      f"{n_any} of {len(days)} ({n_full} with >= 90 % of minutes); days without: {', '.join(miss) or 'none'}. "
      "Stale rows (telegram age > 150 s; the database repeats the last value, e.g. 2025-09-26 08:10 - 2025-09-29) "
      "are excluded by the endpoint's age filter.")
    post = h
    hp = post[post["n_met"] >= 30]
    L(f"Hourly products (81 days): {len(post)}; with >= 30 ship-pressure minutes in the +-30 min bin: {len(hp)}; "
      f"valid PWV in S4: {int(post['valid_pwv'].sum())}; valid with ship pressure: {int(post['valid_ship'].sum())}; "
      f"common (valid in both): {int(post['common'].sum())}.")

    # ---- 1. pressure check
    L("")
    L("## 1. Ship pressure vs ERA5 sp at the ship [hPa] (ship - ERA5; ERA5 moved hypsometrically to the antenna)")
    c = hp[np.isfinite(hp["sp_ant_hpa"])].copy()
    c["wind_bin"] = pd.cut(c["ship_wind_rel_ms"], [0, 5, 10, 15, 20, 80], right=False)
    rows = []
    for name, m in groups(c, sea_state=False):
        if m.sum():
            s = ws.stats(c["p_ship_ant_hpa"][m], c["sp_ant_hpa"][m])
            rows.append({"group": name, "n": s["n"], "bias": s["bias"], "rms": s["rms"], "std": s["std"],
                         "r": s["r"]})
    oo = (np.abs(c["zsfc"]) < 20) & ~trieste_mask(c)
    s = ws.stats(c["p_ship_ant_hpa"][oo], c["sp_ant_hpa"][oo])
    rows.insert(3, {"group": "open water (ERA5 zsfc < 20 m, no berth)", "n": s["n"], "bias": s["bias"],
                    "rms": s["rms"], "std": s["std"], "r": s["r"]})
    for wb, g in c.groupby("wind_bin", observed=True):
        s = ws.stats(g["p_ship_ant_hpa"], g["sp_ant_hpa"])
        rows.append({"group": f"relative wind {wb.left:.0f}-{wb.right:.0f} m/s", "n": s["n"], "bias": s["bias"],
                     "rms": s["rms"], "std": s["std"], "r": s["r"]})
    pt = pd.DataFrame(rows)
    L(md_table(pt))
    s_msl = ws.stats(c["ship_p_hpa"][oo], c["sp_era5_msl_hpa"][oo])
    tc = c["ship_t_c"].fillna(c["ts"] - 273.15) + 273.15
    dz_all = RD_G * tc * np.log(c["sp_ant_hpa"] / c["ship_p_hpa"])     # barometer above the antenna [m]
    calm = oo & (c["ship_wind_rel_ms"] < 5)
    z_imp = float(np.median(dz_all[oo]))
    z_calm = float(np.median(dz_all[calm]))
    L("")
    L(f"* **Units:** median ship pressure {c['ship_p_hpa'].median():.1f} hPa, ratio to ERA5 "
      f"{np.median(c['ship_p_hpa'] / c['sp_ant_hpa']):.5f}: hPa (not Pa/kPa/inHg). Quantisation 0.1 hPa.")
    st = shift_test(met, c, np.arange(-3.0, 3.01, 0.5))
    k0 = st.loc[st["std"].idxmin()]
    L(f"* **Time zone:** std(ship - ERA5) for the ship record shifted by -3..+3 h: minimum {k0['std']:.2f} hPa at "
      f"{k0['shift_h']:+.1f} h (0 h: {st.loc[st['shift_h'] == 0, 'std'].iloc[0]:.2f}; +-1 h: "
      f"{st.loc[st['shift_h'] == -1, 'std'].iloc[0]:.2f} / {st.loc[st['shift_h'] == 1, 'std'].iloc[0]:.2f}; "
      f"+-2 h: {st.loc[st['shift_h'] == -2, 'std'].iloc[0]:.2f} / {st.loc[st['shift_h'] == 2, 'std'].iloc[0]:.2f}"
      "). The stamps are UTC (no local-time offset).")
    L(f"* **Station vs sea-level pressure:** over open water the ship reads {s_msl['bias']:+.2f} hPa against ERA5 "
      f"reduced to mean sea level (RMS {s_msl['rms']:.2f}) and {pt.iloc[3]['bias']:+.2f} against ERA5 at the "
      f"antenna height (~{c['H'][oo].median():.1f} m). Sea-level-reduced values would be ~0 vs ERA5 MSL, so the "
      "record is station pressure. The residual offset at the antenna height implies (hypsometric, median) a "
      f"barometer {z_imp:+.1f} m above the antenna for all winds and {z_calm:+.1f} m for relative wind < 5 m/s "
      f"(n={int(calm.sum())}), i.e. ~{c['H'][oo].median() + z_calm:.0f} m above sea level: plausible for a mast-top "
      "WXT, but not confirmed (ERA5 sp bias ~0.5-1 hPa maps to 4-8 m).")
    s_w = c[["ship_wind_rel_ms", "dp_hpa"]].dropna()
    cw = np.corrcoef(s_w["ship_wind_rel_ms"], s_w["dp_hpa"])[0, 1] if len(s_w) > 10 else np.nan
    L(f"* **Wind:** corr(relative wind, ship - ERA5) = {cw:+.2f} (n={len(s_w)}); see the relative-wind rows "
      "(a WXT536 has no static-pressure head; 0.5 rho v^2 = 1.4 hPa at 15 m/s).")

    # ---- 2. ZHD accuracy check
    L("")
    L("## 2. ACCURACY check: ZHD from the ship pressure vs ZHD from ERA5 pressure [mm] (ship - ERA5)")
    zr = []
    cc = c[np.isfinite(c["zhd_ship"])]
    pi = pi_factor(cc["tm"])
    for name, m in groups(cc, sea_state=False):
        if m.sum():
            s = ws.stats(cc["zhd_ship"][m] * 1000, cc["zhd"][m] * 1000)
            zr.append({"group": name, "n": s["n"], "bias": s["bias"], "rms": s["rms"], "std": s["std"],
                       "pwv_equiv_bias_mm": -s["bias"] * float(np.mean(pi[m]))})
    L(md_table(pd.DataFrame(zr)))
    L("ZHD = 2.2768 mm/hPa x p / f(lat, H). ERA5 sp itself is uncertain by ~0.5-1 hPa (1-2 mm ZHD), the ship "
      "barometer by +-0.5-1 hPa plus the unknown mount height (+-1.2 hPa); neither is truth. "
      "pwv_equiv = -bias x Pi (a lower ship ZHD raises PWV).")

    # ---- 3. PWV
    L("")
    L("## 3. PWV vs ERA5 tcwv at the antenna [mm] - S4 (ERA5 ZHD) vs ship-barometer ZHD, same hours")
    cm = post[post["common"]]
    rows = []
    for name, m in groups(cm):
        if m.sum():
            so = ws.stats(cm["pwv"][m], cm["tcwv_hc"][m])
            sn = ws.stats(cm["pwv_ship"][m], cm["tcwv_hc"][m])
            rows.append({"group": name, "n": sn["n"], "S4 bias": so["bias"], "S4 rms": so["rms"], "S4 std": so["std"],
                         "ship-p bias": sn["bias"], "ship-p rms": sn["rms"], "ship-p std": sn["std"],
                         "ship-p r": sn["r"], "ship-p slope": sn["slope"]})
    pw = pd.DataFrame(rows)
    L(md_table(pw))
    vs = post[post["valid_ship"]]
    s_all = ws.stats(vs["pwv_ship"], vs["tcwv_hc"])
    s4 = post[post["valid_pwv"]]
    s_old = ws.stats(s4["pwv"], s4["tcwv_hc"])
    L(f"All valid hours (not restricted to common): S4 n={s_old['n']} bias {s_old['bias']:+.2f} RMS "
      f"{s_old['rms']:.2f}; ship pressure n={s_all['n']} bias {s_all['bias']:+.2f} RMS {s_all['rms']:.2f} mm. "
      "The ship-pressure PWV no longer shares the pressure input with the ERA5 reference (Tm still from ERA5).")
    # sensitivity to the barometer height: use the ERA5-implied height instead of the antenna height
    H = cm["H"].to_numpy(float)
    dzb = z_calm
    p2 = sm.pressure_to_height(cm["ship_p_hpa"], cm["ship_t_c"].fillna(cm["ts"] - 273.15), H + dzb, H)
    pw2 = pwv_from_zwd(cm["ztd"] - tropo.saastamoinen_zhd(cm["lat"].to_numpy(float), H, p2), cm["tm"])
    tri = trieste_mask(cm).to_numpy()
    s2a, s2b = ws.stats(pw2, cm["tcwv_hc"]), ws.stats(pw2[tri], cm["tcwv_hc"][tri])
    L(f"Sensitivity: barometer at the calm-wind ERA5-implied height ({dzb:+.1f} m above the antenna) instead of at the "
      f"antenna: all bias {s2a['bias']:+.2f} RMS {s2a['rms']:.2f}; berth bias {s2b['bias']:+.2f} RMS "
      f"{s2b['rms']:.2f} mm (this partly re-ties the ship pressure to ERA5).")
    r0, rb = pw.iloc[0], pw.iloc[2]
    L(f"**Reading:** the ship barometer reads {pt.iloc[0]['bias']:+.2f} hPa against ERA5, so ZHD drops and PWV rises "
      f"by ~{r0['ship-p bias'] - r0['S4 bias']:.2f} mm almost uniformly. The berth bias moves {rb['S4 bias']:+.2f} -> "
      f"{rb['ship-p bias']:+.2f} mm and the all-hours RMS {r0['S4 rms']:.2f} -> {r0['ship-p rms']:.2f} mm, but the "
      f"std is unchanged ({r0['S4 std']:.2f} -> {r0['ship-p std']:.2f}; berth {rb['S4 std']:.2f} -> "
      f"{rb['ship-p std']:.2f}): the RMS gain is a bias shift from the barometer offset (mount height and/or "
      "wind-induced under-pressure), not better tracking. ERA5 pressure therefore does not explain the berth bias: "
      "with either pressure source the ship reads ~3 mm low at the berth (consistent with the ZHD-independent EPN "
      "ZTD comparison in s4_ws_summary.md).")

    # ---- 4. radiosondes
    L("")
    L("## 4. Radiosondes (IGRA2, same matching as s4_ws_summary.md: <= 300 km, hours within +-1.5 h of launch "
      "+ 30 min) - ACCURACY, same hours for both PWV versions")
    so = pd.read_csv(TAB / "s4_ws_radiosondes.csv", parse_dates=["launch_utc"])
    stn = ws.igra2_stations().set_index("id")
    g0 = pd.Timestamp("1980-01-06")
    hv = post[post["common"]]
    out = []
    for r in so.itertuples():
        s_ = stn.loc[r.igra_id]
        hh = hv[ws._gc_km(s_.lat, s_.lon, hv["lat"].to_numpy(), hv["lon"].to_numpy()) <= 300]
        gn = (r.launch_utc - g0).total_seconds() + 18
        w = hh[np.abs(hh["gpst"] - (gn + 1800)) <= 5400]
        if w.empty:
            continue
        ref = r.pwv_sonde * np.exp(-(w["H"].mean() - r.elev_m) / 2000.0)
        out.append({"name": r.name, "dist_km": r.dist_km, "region": r.region, "state": r.state, "n_hours": len(w),
                    "pwv_s4": w["pwv"].mean(), "pwv_ship": w["pwv_ship"].mean(), "sonde": ref,
                    "era5": w["tcwv_hc"].mean()})
    sd = pd.DataFrame(out)
    L(f"Matches with ship pressure: {len(sd)} of {len(so)} (the 2025-09-26 08 UTC - 09-29 WXT outage removes "
      "berth matches).")
    srows = []
    tri_s = sd["region"].eq("Mediterranean") & sd["state"].eq("moored")
    sel = [("all", np.ones(len(sd), bool)), ("Trieste-berth matches", tri_s.to_numpy()),
           ("all other matches", ~tri_s.to_numpy())]
    for lo, hi in ((0, 100), (100, 200), (200, 300)):
        sel.append((f"{lo}-{hi} km", ((sd["dist_km"] >= lo) & (sd["dist_km"] < hi)).to_numpy()))
    for name, m in sel:
        if m.sum():
            a, b, e = (ws.stats(sd[k][m], sd["sonde"][m]) for k in ("pwv_s4", "pwv_ship", "era5"))
            srows.append({"group": name, "n": a["n"], "S4 bias": a["bias"], "S4 rms": a["rms"],
                          "ship-p bias": b["bias"], "ship-p rms": b["rms"], "ERA5 bias": e["bias"],
                          "ERA5 rms": e["rms"]})
    L(md_table(pd.DataFrame(srows)))
    (TAB / "s4_ws_shipmet.md").write_text("\n".join(log) + "\n", encoding="utf-8")
    keep = ["day", "gpst", "utc", "lat", "lon", "H", "region", "state", "speed", "swh", "h_std", "ztd", "valid",
            "n_met", "ship_p_hpa", "ship_t_c", "ship_rh", "ship_wind_rel_ms", "p_ship_ant_hpa", "sp_ant_hpa",
            "sp_era5_msl_hpa", "dp_hpa", "zhd", "zhd_ship", "tm", "pwv", "pwv_ship", "tcwv_hc", "valid_pwv",
            "valid_ship"]
    post[keep].rename(columns={"zhd": "zhd_era5", "pwv": "pwv_s4_era5zhd", "sp_ant_hpa": "sp_era5_ant_hpa",
                               "valid_pwv": "valid_s4"}).to_csv(TAB / "s4_ws_shipmet.csv", index=False)
    figure(c, st, pw, post)


def figure(c, st, pw, post):
    apply_style()
    P = PALETTE
    col = dict(zip(ws.REGIONS, P["series"]))
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    a = ax[0, 0]
    t = pd.to_datetime(c["utc"])
    for r in ws.REGIONS:
        m = c["region"] == r
        if m.any():
            a.plot(t[m], c["dp_hpa"][m], ".", ms=2.5, color=col[r], label=r)
    a.axhline(0, color=P["muted"], lw=1)
    a.set_ylim(-6, 6)
    a.set_ylabel("ship - ERA5 pressure at antenna [hPa]")
    a.set_title("(a) WXT536 pressure vs ERA5 sp (hourly, 81 days)")
    a.legend(fontsize=7, ncol=2, markerscale=3)
    a = ax[0, 1]
    a.plot(st["shift_h"], st["std"], "o-", color=P["series"][0])
    a.set_xlabel("shift applied to the ship record [h]")
    a.set_ylabel("std(ship - ERA5) [hPa]")
    a.set_title("(b) Time-stamp check: minimum at 0 h = UTC")
    a = ax[1, 0]
    keep = pw[pw["group"].isin(["all", "all except Trieste berth", "Trieste berth (moored)", *ws.REGIONS])]
    y = np.arange(len(keep))
    a.barh(y + 0.2, keep["S4 bias"], 0.4, color=P["series"][1], label="S4: ZHD from ERA5 pressure")
    a.barh(y - 0.2, keep["ship-p bias"], 0.4, color=P["series"][0], label="ZHD from ship barometer")
    for yy, (o, n) in enumerate(zip(keep["S4 rms"], keep["ship-p rms"])):
        a.text(0.3, yy, f"RMS {o:.2f} -> {n:.2f}", va="center", fontsize=8, color=P["ink2"])
    a.set_yticks(y, keep["group"], fontsize=8)
    a.invert_yaxis()
    a.axvline(0, color=P["muted"], lw=1)
    a.set_xlim(-5, 3.5)
    a.set_xlabel("PWV - ERA5 tcwv bias [mm] (same hours)")
    a.set_title("(c) PWV bias vs ERA5 by group")
    a.legend(fontsize=8, loc="lower left")
    a = ax[1, 1]
    b = post[post["common"] & trieste_mask(post) & (post["day"] < "20251010")]
    b = b.assign(utc=pd.to_datetime(b["utc"])).set_index("utc")
    b = b.reindex(pd.date_range(b.index.min(), b.index.max(), freq="1h"))     # gaps break the line
    bt = b.index
    a.plot(bt, b["tcwv_hc"], "-", color=P["ink2"], lw=1, label="ERA5 tcwv (antenna)")
    a.plot(bt, b["pwv"], ".", ms=4, color=P["series"][1], label="ship PWV, ERA5 ZHD (S4)")
    a.plot(bt, b["pwv_ship"], ".", ms=4, color=P["series"][0], label="ship PWV, ship-barometer ZHD")
    a.set_ylabel("PWV [mm]")
    a.set_title("(d) Trieste berth 2025-09/10 (hours with ship pressure)")
    a.legend(fontsize=8)
    for lab in a.get_xticklabels():
        lab.set_rotation(30)
        lab.set_horizontalalignment("right")
    fig.tight_layout()
    fig.savefig(FIG / "s4_ws_shipmet.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["download", "analyze"])
    a = ap.parse_args()
    if a.stage == "download":
        stage_download()
    else:
        stage_analyze()


if __name__ == "__main__":
    sys.exit(main())
