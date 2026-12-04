"""S4: the R/V Laura Bassi GNSS receiver as a ship-borne weather station over the whole voyage.

Stages (run in order; every stage caches, so re-running is cheap):
  uv run python scripts/s4_weather_station.py ppp [--jobs 2]   # PPP "post" for every parsed S4 day
  uv run python scripts/s4_weather_station.py rt               # broadcast real-time mode on the mode subset
  uv run python scripts/s4_weather_station.py era5             # ERA5 at the 30-min product points
  uv run python scripts/s4_weather_station.py sondes           # IGRA2 radiosondes within 300 km / +-1.5 h
  uv run python scripts/s4_weather_station.py analyze          # tables + figures
Downloads/parsing: scripts/s4_ws_prefetch.py + scripts/s4_ws_download.py (one request at a time).

Accuracy references (independent of the ship GNSS): ERA5 tcwv height-corrected to the antenna; IGRA2
radiosondes. ERA5 sp/t2m are also used for ZHD/Tm (shared-input caveat stated in the tables).
Outputs: data/tables/s4_ws_*.csv|md, data/figures/s4_ws_*.png.
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shipgnss import config
from shipgnss.analysis import weather_station as ws
from shipgnss.pipeline.track import ship_track

CACHE = ws.CACHE
TAB, FIG = config.TABLES, config.FIGURES
MODE_DAYS = ["20250929", "20251011", "20251020", "20251026", "20251102", "20251110", "20251125", "20251201",
             "20251210", "20260115", "20260214", "20260316", "20260331", "20260415"]
MODES = {"post": ("", "post"), "nrt": ("_fwd", "post"), "rt": ("_fwd", "rt")}


def parsed_days():
    return [d for d in ws.s4_days()
            if (config.CACHE / "laura_bassi" / d / "obs.parquet").exists()
            and (config.CACHE / "laura_bassi" / d / "track_5s.parquet").exists()]


# ------------------------------------------------------------------------------------- PPP stages
def _job(day, mode, fill):
    t = time.time()
    try:
        r = ws.process_day(day, mode, code_bias_fill=fill, log=lambda s: print(s, flush=True))
        return f"OK {mode} {day} {time.time() - t:.0f}s {r.meta.get('ref_station', '')} " \
               f"{r.meta.get('ref_dist_km', np.nan):.0f}km {r.meta.get('pos_model', '')}"
    except Exception as ex:  # noqa: BLE001
        return f"FAIL {mode} {day} {type(ex).__name__}: {ex}\n{traceback.format_exc()}"


def stage_ppp(mode="post", days=None, jobs=2, loop=False):
    from joblib import Parallel, delayed
    done = set()
    while True:
        ok = set(parsed_days())
        todo = [d for d in (days or sorted(ok)) if d in ok and not ws.run_file(d, mode).exists() and d not in done]
        if mode == "rt":
            todo = [d for d in todo if d in MODE_DAYS]
        if todo:
            fill = ws.median_code_biases(ws.s4_days()) if mode == "rt" else None
            for msg in Parallel(n_jobs=jobs, return_as="generator")(delayed(_job)(d, mode, fill) for d in todo):
                print(msg, flush=True)
            done |= set(todo)
        if not loop:
            break
        remaining = [d for d in ws.s4_days() if not ws.run_file(d, mode).exists() and d not in done]
        if not remaining:
            break
        time.sleep(120)


# ------------------------------------------------------------------------------------- products
def products(day, mode, period_s):
    col, src = MODES[mode]
    run = ws.load_run(day, src)
    if run is None:
        return None
    ep = run.epochs
    if "speed" not in ep:
        trk = ship_track(day)
        ep = ep.assign(speed=np.interp(ep["gpst"], trk["gpst"], trk["speed"].fillna(0.0)))
    if col:
        ep = ep.assign(x=ep["x_fwd"], y=ep["y_fwd"], z=ep["z_fwd"])
    qc = ws.epoch_qc(ep, which=col)
    p = ws.bin_products(ep, qc, period_s=period_s)
    p.insert(0, "day", day)
    p.insert(1, "mode", mode)
    return p


def stage_era5(days=None):
    for day in days or [d for d in ws.s4_days() if ws.run_file(d, "post").exists()]:
        f = CACHE / f"era5_{day}.parquet"
        if f.exists():
            continue
        t = time.time()
        p = products(day, "post", 1800.0)
        if p is None or p.empty:
            continue
        try:
            e = ws.era5_at(p["gpst"].to_numpy(), p["lat"].to_numpy(), p["lon"].to_numpy())
        except Exception as ex:  # noqa: BLE001
            print(f"FAIL era5 {day}: {ex}", flush=True)
            continue
        e.to_parquet(f)
        print(f"OK era5 {day} {len(e)} pts {time.time() - t:.0f}s", flush=True)
    stage_tm(days)


def stage_tm(days=None, hours_utc=(3, 9, 15, 21)):
    """Tm from the ERA5 37-level T/q profile at 4 points per day (full-hour product points nearest 03, 09, 15,
    21 UTC). Each profile read pulls a whole 37-level global chunk (~150 MB uncompressed, ~20 s), so all-hour
    profiles are not affordable. The ratio Tm_profile / Tm_Bevis(Ts) is interpolated in time over the day
    (column tm_ratio) and scales Bevis Tm in ``all_products``; the ratios also quantify the Bevis error."""
    for day in days or ws.s4_days():
        f = CACHE / f"era5_{day}.parquet"
        if not f.exists():
            continue
        e = pd.read_parquet(f)
        if "tm_ratio" in e and "tm_prof_pts" in e:
            continue
        t = time.time()
        dmod = ((e["gpst"] - 18) % 3600).to_numpy()
        full = (dmod < 60) | (dmod > 3540)
        sec = ((e["gpst"] - 18) % 86400).to_numpy()
        ks = sorted({int(np.argmin(np.where(full, np.abs(sec - hh * 3600), np.inf))) for hh in hours_utc})
        try:
            tm = ws.era5_tm_profile(e["gpst"].iloc[ks], e["lat"].iloc[ks], e["lon"].iloc[ks],
                                    e["sp"].iloc[ks] / 100.0, threads=2)
        except Exception as ex:  # noqa: BLE001
            print(f"FAIL tm {day}: {ex}", flush=True)
            continue
        tb = 70.2 + 0.72 * e["t2m"].iloc[ks].to_numpy()
        r = tm / tb
        g = np.isfinite(r)
        e["tm_prof_pts"] = np.nan
        e.loc[e.index[ks], "tm_prof_pts"] = tm
        e["tm_ratio"] = np.interp(e["gpst"], e["gpst"].iloc[ks][g], r[g]) if g.any() else np.nan
        e.to_parquet(f)
        print(f"OK tm {day} Tm_prof {np.round(tm, 1)} vs Bevis {np.round(tb, 1)} {time.time() - t:.0f}s", flush=True)


def all_products(period_s=3600.0, modes=("post", "nrt")):
    out = []
    for day in ws.s4_days():
        f = CACHE / f"era5_{day}.parquet"
        if not f.exists():
            continue
        e = pd.read_parquet(f)
        for mode in modes:
            p = products(day, mode, period_s)
            if p is None or p.empty:
                continue
            # ERA5 was extracted at the 30-min "post" bin points: match by time
            m = e.set_index(np.round(e["gpst"] / 1800) * 1800)
            m = m[~m.index.duplicated()]
            key = np.round(p["gpst"] / 1800) * 1800
            met = m.reindex(key).reset_index(drop=True)
            met = met.drop(columns=["gpst", "lat", "lon"])
            if "tm_ratio" in met:
                H = p["H"].to_numpy()
                ts = met["t2m"].to_numpy() + 0.0065 * (met["zsfc"].to_numpy() - H)
                met["tm_prof"] = (70.2 + 0.72 * ts) * met["tm_ratio"].to_numpy()
                met = met.drop(columns=[c for c in ("tm_ratio", "tm_prof_noon", "tm_prof_pts") if c in met])
            q = ws.add_pwv(p.reset_index(drop=True), met)
            out.append(q)
    if not out:
        return pd.DataFrame()
    a = pd.concat(out, ignore_index=True)
    a["region"] = ws.region_of(a["lat"], a["lon"], a["gpst"])
    a["state"] = ws.ship_state(a["speed"], siconc=a.get("siconc"))
    a["utc"] = pd.to_datetime(a["gpst"] - 18, unit="s", origin="1980-01-06")
    return a


# ------------------------------------------------------------------------------------- sondes
def stage_sondes(h=None):
    h = all_products() if h is None else h
    h = h[(h["mode"] == "post") & h["valid_pwv"]]
    cand = ws.sonde_candidates(h, 300.0)
    print(f"{len(cand)} IGRA2 stations within 300 km of the hourly track", flush=True)
    rows = []
    for s in cand.itertuples():
        hh = h[ws._gc_km(s.lat, s.lon, h["lat"].to_numpy(), h["lon"].to_numpy()) <= 300]
        t0, t1 = hh["utc"].min() - pd.Timedelta(hours=3), hh["utc"].max() + pd.Timedelta(hours=3)
        try:
            pw = ws.sonde_pwv(s.id, str(t0), str(t1), log=lambda m: print(m, flush=True))
        except Exception as ex:  # noqa: BLE001
            print(f"  {s.id} failed: {ex}", flush=True)
            continue
        for p in pw.itertuples() if len(pw) else []:
            # sounding QC: enough levels, reaches 400 hPa, no > 200 hPa gap
            if not np.isfinite(p.pwv_mm) or p.n_levels < 8 or p.p_last_hpa > 400 or p.gap_max_hpa > 200:
                continue
            w = hh[np.abs(hh["gpst"] - (p.gpst_nominal + 1800)) <= 5400]
            if w.empty:
                continue
            slat = p.lat if np.isfinite(p.lat) else s.lat
            slon = p.lon if np.isfinite(p.lon) else s.lon
            dist = ws._gc_km(slat, slon, w["lat"].mean(), w["lon"].mean())
            if dist > 300:
                continue
            H = w["H"].mean()
            ref = p.pwv_mm * np.exp(-(H - s.elev_m) / 2000.0)
            rows.append((s.id, s.name, p.launch_utc, dist, s.elev_m, w["region"].iloc[0], w["state"].iloc[0],
                         len(w), w["pwv"].mean(), p.pwv_mm, ref, w["tcwv_hc"].mean()))
        print(f"  {s.id} {s.name}: {sum(r[0] == s.id for r in rows)} matches", flush=True)
    out = pd.DataFrame(rows, columns=["igra_id", "name", "launch_utc", "dist_km", "elev_m", "region", "state",
                                      "n_hours", "pwv_gnss", "pwv_sonde", "pwv_sonde_at_antenna", "tcwv_era5"])
    out.to_csv(TAB / "s4_ws_radiosondes.csv", index=False)
    return out


# ------------------------------------------------------------------------------------- analysis
def fmt_stats(name, s):
    return {"group": name, **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()}}


def md_table(df, fmt="{:.2f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r)
                     + " |")
    return "\n".join(lines)


def stage_analyze():
    log = []

    def L(s=""):
        print(s)
        log.append(s)

    h = all_products(3600.0, modes=("post", "nrt"))
    h30 = all_products(1800.0, modes=("post",))
    rt = all_products(3600.0, modes=("rt",))
    h.to_csv(TAB / "s4_ws_hourly.csv", index=False)
    h30.to_csv(TAB / "s4_ws_30min.csv", index=False)
    post = h[h["mode"] == "post"]
    v = post[post["valid_pwv"]]
    days_done = sorted(post["day"].unique())
    L("# S4 ship-borne GNSS weather station (R/V Laura Bassi, 2025-09-26 .. 2026-04-27)")
    L(f"Generated {pd.Timestamp.now():%Y-%m-%d %H:%M} by `scripts/s4_weather_station.py`.")
    L(f"Days processed: {len(days_done)} (every 3rd voyage day + case days). Hourly products: {len(post)}, "
      f"valid after QC: {len(v)} ({100 * len(v) / max(len(post), 1):.0f} %). PWV range {v['pwv'].min():.1f} - "
      f"{v['pwv'].max():.1f} mm (ERA5 {v['tcwv_hc'].min():.1f} - {v['tcwv_hc'].max():.1f} mm).")
    L("ACCURACY reference: ERA5 tcwv height-corrected to the antenna (independent of the ship GNSS; ERA5 sp/t2m "
      "are also used for ZHD and Tm, ~0.35 mm PWV per hPa). QC: first 2 h of each daily run, ZWD sigma > 15 mm, "
      "|dZTD/dt| of 5-min means > 0.3 mm/s in the bin or the previous hour, >= 50 % valid 5-s epochs, "
      "0 < PWV < 90 mm. Bins are centred on UTC full hours (+-30 min) to match ERA5.")
    # overall / region / state / sea state
    trieste = (ws._gc_km(45.62, 13.79, v["lat"].to_numpy(), v["lon"].to_numpy()) < 5.0) & (v["state"] == "moored")
    rows = [fmt_stats("all", ws.stats(v["pwv"], v["tcwv_hc"])),
            fmt_stats("all except Trieste berth", ws.stats(v["pwv"][~trieste], v["tcwv_hc"][~trieste])),
            fmt_stats("Trieste berth (moored)", ws.stats(v["pwv"][trieste], v["tcwv_hc"][trieste]))]
    for r in ws.REGIONS:
        g = v[v["region"] == r]
        if len(g):
            rows.append(fmt_stats(r, ws.stats(g["pwv"], g["tcwv_hc"])))
    for s_ in ("moored", "underway", "in ice"):
        g = v[v["state"] == s_]
        if len(g):
            rows.append(fmt_stats(f"state: {s_}", ws.stats(g["pwv"], g["tcwv_hc"])))
    bins = [0, 1, 2, 3, 4, 20]
    for lo, hi in zip(bins[:-1], bins[1:]):
        g = v[(v["swh"] >= lo) & (v["swh"] < hi)]
        if len(g):
            rows.append(fmt_stats(f"swh {lo}-{hi} m", ws.stats(g["pwv"], g["tcwv_hc"])))
    hb = [0, 0.1, 0.3, 0.6, 1.0, 10]
    for lo, hi in zip(hb[:-1], hb[1:]):
        g = v[(v["h_std"] >= lo) & (v["h_std"] < hi)]
        if len(g):
            rows.append(fmt_stats(f"1-h height scatter {lo}-{hi} m", ws.stats(g["pwv"], g["tcwv_hc"])))
    reg = pd.DataFrame(rows)
    reg.to_csv(TAB / "s4_ws_stats.csv", index=False)
    L("")
    L("## PWV (PPP post-processed, hourly) - ERA5 tcwv [mm]")
    L(md_table(reg))
    h30v = h30[h30["valid_pwv"] & (np.abs(((h30["gpst"] - 18) % 3600)) < 60)]
    s30 = ws.stats(h30v["pwv"], h30v["tcwv_hc"])
    L(f"30-min products at full hours vs ERA5: n={s30['n']}, bias {s30['bias']:+.2f}, RMS {s30['rms']:.2f} mm "
      f"(30-min availability {100 * h30['valid_pwv'].mean():.0f} %).")
    # relative error vs PWV level
    v2 = v.assign(rel=(v["pwv"] - v["tcwv_hc"]) / v["tcwv_hc"])
    L("")
    L(f"Relative difference median {100 * v2['rel'].median():+.1f} %, robust spread (1.4826 MAD) "
      f"{148.26 * np.median(np.abs(v2['rel'] - v2['rel'].median())):.1f} %.")
    # ZTD vs ERA5-equivalent ZTD (ZHD_ERA5 + tcwv/Pi)
    ztd_e = v["zhd"] + v["tcwv_hc"] / (ws.pi_factor(v["tm"]) * 1000)
    s = ws.stats(v["ztd"] * 1000, ztd_e * 1000)
    L(f"ZTD vs ERA5-equivalent ZTD (ZHD_ERA5 + tcwv/Pi): n={s['n']}, bias {s['bias']:+.1f} mm, RMS {s['rms']:.1f} mm.")
    # sea-state regression
    vv = v[np.isfinite(v["swh"])]
    if len(vv) > 10:
        ad = np.abs(vv["pwv"] - vv["tcwv_hc"])
        cc = np.corrcoef(vv["swh"], ad)[0, 1]
        L(f"Sea state: corr(swh, |PWV - ERA5|) = {cc:.2f} (n={len(vv)}); swh range {vv['swh'].min():.1f}-"
          f"{vv['swh'].max():.1f} m. Ship height scatter about the 1-h mean (heave proxy) vs |diff| below.")
    # ---- Trieste berth: EPN land GNSS ZTD moved to the ship height (independent of ERA5)
    try:
        from shipgnss.validation import landgnss
        tro = sorted((config.RAW / "landgnss" / "tropo").glob("EUR0OPSFIN_*_07D.TRO"))
        epn = landgnss.load_epn_tro(tro, sites=["PORE", "BSVZ"])
        sites = landgnss.read_sites(tro[0]).set_index("site")
        b30 = h30[h30["valid"] & (ws._gc_km(45.613, 13.809, h30["lat"].to_numpy(), h30["lon"].to_numpy()) < 2.0)]
        erow = []
        for site in ("PORE", "BSVZ"):
            e = epn[epn["site"].str[:4] == site]
            srow = sites[sites.index.str[:4] == site].iloc[0]
            m = b30.merge(e[["gpst", "ztd_mm"]].assign(k=np.round((e["gpst"] - 18) / 1800)),
                          left_on=np.round((b30["gpst"] - 18) / 1800), right_on="k")
            zt = landgnss.ztd_to_height(m["ztd_mm"].to_numpy(), srow["h_geoid_m"], m["H"].to_numpy(),
                                        lat_deg=srow["lat_deg"])
            st_ = ws.stats(m["ztd"].to_numpy() * 1000, zt)
            erow.append({"reference": f"EPN {site} ZTD at ship height", **st_,
                         "pwv_equiv_bias_mm": st_["bias"] * 0.155})
        L("")
        L("Trieste berth: PPP ZTD (30-min bins at hh:30) vs EPN land-GNSS ZTD moved to the ship antenna height "
          "(ACCURACY, independent of ERA5; PORE 46 km at 22 m, BSVZ 6 km at 403 m) [mm]:")
        L(md_table(pd.DataFrame(erow)))
    except Exception as ex:  # noqa: BLE001
        L(f"EPN comparison failed: {ex}")
    # ---- Tm: ERA5 profile vs Bevis
    tms = []
    for day in days_done:
        f = CACHE / f"era5_{day}.parquet"
        if f.exists():
            e = pd.read_parquet(f)
            if "tm_prof_pts" in e:
                k = e[np.isfinite(e["tm_prof_pts"])]
                tms.append(k.assign(day=day, tb=70.2 + 0.72 * k["t2m"]))
    if tms:
        tm = pd.concat(tms, ignore_index=True)
        tm["region"] = ws.region_of(tm["lat"], tm["lon"], tm["gpst"])
        tm["d"] = tm["tm_prof_pts"] - tm["tb"]
        t_reg = tm.groupby("region")["d"].agg(["count", "mean", "std"]).reset_index()
        L("")
        L(f"Tm from ERA5 37-level profiles ({len(tm)} points, 4 per day) minus Bevis(ERA5 t2m): mean "
          f"{tm['d'].mean():+.1f} K, std {tm['d'].std():.1f} K (1 K = 0.37 % PWV). PWV uses the profile Tm "
          "(ratio interpolated over each day).")
        L(md_table(t_reg))
        pb = v["pwv_bevis"] - v["pwv"]
        L(f"Effect on PWV (Bevis - profile Tm): mean {pb.mean():+.2f} mm, max |.| {pb.abs().max():.2f} mm.")
    # ---- modes
    L("")
    L("## Operational modes (subset of days) - PWV vs ERA5 [mm], availability, convergence")
    mrows = []
    sub = sorted(set(MODE_DAYS) & set(rt["day"].unique())) if len(rt) else []
    allm = pd.concat([h[h["day"].isin(sub)], rt], ignore_index=True) if len(rt) else h.iloc[:0]
    for mode, lab in (("post", "(a) post-processed: final products + smoother"),
                      ("nrt", "(b) near-real-time: final products, forward filter"),
                      ("rt", "(c) real-time: broadcast orbits/clocks, forward filter")):
        g = allm[allm["mode"] == mode]
        if g.empty:
            continue
        gv = g[g["valid_pwv"]]
        st_ = ws.stats(gv["pwv"], gv["tcwv_hc"])
        conv = []
        for day in sub:
            run = ws.load_run(day, MODES[mode][1])
            if run is None:
                continue
            col = "zwd_sigma" if mode == "post" else "zwd_sigma_fwd"
            conv.append(ws.convergence_to(run.epochs["gpst"], run.epochs[col], 0.01))
        mrows.append({"mode": lab, "days": len(sub), "n": st_["n"], "bias": st_["bias"], "rms": st_["rms"],
                      "std": st_["std"], "r": st_["r"], "availability_%": 100 * len(gv) / max(len(g), 1),
                      "conv_1cm_median_min": np.nanmedian(conv) / 60 if conv else np.nan,
                      "conv_1cm_never_days": int(np.sum(~np.isfinite(conv))) if conv else 0})
    modes = pd.DataFrame(mrows)
    modes.to_csv(TAB / "s4_ws_modes.csv", index=False)
    L(f"Mode days: {', '.join(sub)}")
    L(md_table(modes))
    L("Availability = valid hours / hours with data; convergence = forward-filter ZWD sigma staying <= 1 cm "
      "(for (a) the smoothed sigma). Real-time (c) uses no satellite PCO (broadcast = APC), no IFCB, "
      "multi-day median code biases, and starts a new ambiguity at every broadcast-ephemeris change.")
    # ---- per day table
    pd_rows = []
    for day in days_done:
        run = ws.load_run(day, "post")
        g = post[post["day"] == day]
        gv = g[g["valid_pwv"]]
        st_ = ws.stats(gv["pwv"], gv["tcwv_hc"])
        pd_rows.append({"day": day, "region": g["region"].mode().iloc[0] if len(g) else "",
                        "pos_model": run.meta.get("pos_model", "") if run else "",
                        "ref_station": run.meta.get("ref_station", "") if run else "",
                        "ref_km": run.meta.get("ref_dist_km", np.nan) if run else np.nan,
                        "hours": len(g), "valid": len(gv), "pwv_mean": gv["pwv"].mean(),
                        "era5_mean": gv["tcwv_hc"].mean(), "bias": st_["bias"], "rms": st_["rms"],
                        "swh_mean": g["swh"].mean() if "swh" in g else np.nan,
                        "arcs": run.diagnostics.get("n_arcs") if run else np.nan})
    perday = pd.DataFrame(pd_rows)
    perday.to_csv(TAB / "s4_ws_days.csv", index=False)
    L("")
    L("## Per day (post-processed)")
    L(md_table(perday))
    # ---- sondes
    sf = TAB / "s4_ws_radiosondes.csv"
    if sf.exists():
        so = pd.read_csv(sf)
        if len(so):
            s1 = ws.stats(so["pwv_gnss"], so["pwv_sonde_at_antenna"])
            s2 = ws.stats(so["tcwv_era5"], so["pwv_sonde_at_antenna"])
            L("")
            L("## Radiosondes (IGRA2, <= 300 km, GNSS mean within +-1.5 h of launch + 30 min) - ACCURACY")
            L(f"PPP - sonde: n={s1['n']}, bias {s1['bias']:+.2f} mm, RMS {s1['rms']:.2f} mm, r {s1['r']:.3f}; "
              f"ERA5 - sonde (same matches): bias {s2['bias']:+.2f}, RMS {s2['rms']:.2f} mm.")
            tri = so["region"].eq("Mediterranean") & so["state"].eq("moored")
            for lab, g in (("Trieste-berth matches", so[tri]), ("all other matches", so[~tri])):
                a1 = ws.stats(g["pwv_gnss"], g["pwv_sonde_at_antenna"])
                a2 = ws.stats(g["tcwv_era5"], g["pwv_sonde_at_antenna"])
                L(f"{lab}: n={a1['n']}, PPP bias {a1['bias']:+.2f} RMS {a1['rms']:.2f} mm; ERA5 bias "
                  f"{a2['bias']:+.2f} RMS {a2['rms']:.2f} mm.")
            drows = []
            for lo, hi in ((0, 100), (100, 200), (200, 300)):
                g = so[(so["dist_km"] >= lo) & (so["dist_km"] < hi)]
                if len(g):
                    a1 = ws.stats(g["pwv_gnss"], g["pwv_sonde_at_antenna"])
                    a2 = ws.stats(g["tcwv_era5"], g["pwv_sonde_at_antenna"])
                    drows.append({"distance": f"{lo}-{hi} km", "n": a1["n"], "PPP bias": a1["bias"],
                                  "PPP rms": a1["rms"], "ERA5 bias": a2["bias"], "ERA5 rms": a2["rms"]})
            L("By sonde-ship distance (PPP - sonde and ERA5 - sonde, same matches):")
            L(md_table(pd.DataFrame(drows)))
            by = so.groupby("name").apply(lambda g: pd.Series(ws.stats(g["pwv_gnss"], g["pwv_sonde_at_antenna"])),
                                          include_groups=False).reset_index()
            by = by.merge(so.groupby("name")["dist_km"].median().rename("median_km").reset_index())
            L(md_table(by))
    (TAB / "s4_ws_summary.md").write_text("\n".join(log) + "\n", encoding="utf-8")
    figures(post, v, modes, allm, h30)


# ------------------------------------------------------------------------------------- figures
RCOL = dict(zip(ws.REGIONS, ["C0", "C1", "C2", "C3", "C4", "C9", "C6"]))


def figures(post, v, modes, allm, h30):
    # (i) time series
    fig, ax = plt.subplots(2, 1, figsize=(14, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for day, g in v.groupby("day"):
        ax[0].plot(g["utc"], g["pwv"], ".", ms=2.5, color="C0")
        ax[0].plot(g["utc"], g["tcwv_hc"], "-", lw=0.8, color="C1")
        ax[1].plot(g["utc"], g["pwv"] - g["tcwv_hc"], ".", ms=2, color="k")
    ax[0].plot([], [], ".", color="C0", label="ship GNSS PWV (PPP, hourly, QC passed)")
    ax[0].plot([], [], "-", color="C1", label="ERA5 tcwv at the ship (height-corrected)")
    ax[0].set_ylabel("PWV [mm]")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    ax[1].axhline(0, color="0.5")
    ax[1].set_ylabel("PPP - ERA5 [mm]")
    ax[1].set_ylim(-12, 12)
    ax[1].grid(alpha=0.3)
    ax[1].set_xlabel("UTC")
    ax[0].set_title("R/V Laura Bassi as a weather station: PWV along the voyage (every 3rd day + case days)")
    fig.tight_layout()
    fig.savefig(FIG / "s4_ws_timeseries.png", dpi=130)
    plt.close(fig)
    # (ii) scatter by region
    fig, ax = plt.subplots(figsize=(7.5, 7))
    for r in ws.REGIONS:
        g = v[v["region"] == r]
        if len(g):
            s = ws.stats(g["pwv"], g["tcwv_hc"])
            ax.plot(g["tcwv_hc"], g["pwv"], ".", ms=3, color=RCOL[r],
                    label=f"{r}: n={s['n']}, bias {s['bias']:+.1f}, RMS {s['rms']:.1f}")
    s = ws.stats(v["pwv"], v["tcwv_hc"])
    mx = np.nanmax([v["pwv"].max(), v["tcwv_hc"].max()]) + 3
    ax.plot([0, mx], [0, mx], "k-", lw=0.8)
    ax.set_xlim(0, mx)
    ax.set_ylim(0, mx)
    ax.set_xlabel("ERA5 tcwv at the antenna [mm]")
    ax.set_ylabel("ship GNSS PWV [mm]")
    ax.set_title(f"All: n={s['n']}, bias {s['bias']:+.2f} mm, RMS {s['rms']:.2f} mm, r={s['r']:.3f}")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "s4_ws_scatter.png", dpi=130)
    plt.close(fig)
    # (iii) map
    map_figure(v)
    # (iv) modes
    if len(modes):
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        for mode, c in (("post", "C0"), ("nrt", "C1"), ("rt", "C3")):
            g = allm[(allm["mode"] == mode) & allm["valid_pwv"]]
            if len(g):
                d = g["pwv"] - g["tcwv_hc"]
                ax[0].hist(d, bins=np.arange(-15, 15.5, 0.5), histtype="step", color=c, lw=1.5,
                           label=f"{mode}: bias {d.mean():+.1f}, RMS {np.sqrt(np.mean(d ** 2)):.1f} mm, n={len(d)}")
        ax[0].set_xlabel("PPP PWV - ERA5 tcwv [mm]")
        ax[0].set_ylabel("hours")
        ax[0].legend(fontsize=8)
        ax[0].grid(alpha=0.3)
        x = np.arange(len(modes))
        ax[1].bar(x - 0.2, modes["rms"], 0.4, label="RMS vs ERA5 [mm]")
        ax[1].bar(x + 0.2, modes["availability_%"] / 10, 0.4, label="availability [10 %]")
        ax[1].set_xticks(x, ["(a) post", "(b) near-real-time", "(c) real-time"][:len(modes)])
        ax[1].legend(fontsize=8)
        ax[1].grid(alpha=0.3)
        fig.suptitle("Operational modes for a ship weather station (subset of days, accuracy vs ERA5)")
        fig.tight_layout()
        fig.savefig(FIG / "s4_ws_modes.png", dpi=130)
        plt.close(fig)
    event_figure(h30)


def map_figure(v):
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        fig = plt.figure(figsize=(13, 6.5))
        ax = plt.axes(projection=ccrs.Robinson(central_longitude=-100))
        ax.set_global()
        ax.add_feature(cfeature.LAND, color="0.85")
        ax.coastlines(lw=0.4)
        trk = ws.voyage_index()
        ax.plot(trk["lon"], trk["lat"], "-", color="0.5", lw=0.6, transform=ccrs.Geodetic())
        sc = ax.scatter(v["lon"], v["lat"], c=v["pwv"], s=6, cmap="viridis", vmin=0, vmax=55,
                        transform=ccrs.PlateCarree())
        plt.colorbar(sc, ax=ax, shrink=0.7, label="GNSS PWV [mm]")
    except ImportError:
        fig, ax = plt.subplots(figsize=(13, 6.5))
        lon = (v["lon"] + 280) % 360 - 180      # centre on -100
        sc = ax.scatter(lon, v["lat"], c=v["pwv"], s=6, cmap="viridis", vmin=0, vmax=55)
        ax.set_xlabel("longitude relative to 100 W [deg]")
        ax.set_ylabel("latitude [deg]")
        plt.colorbar(sc, ax=ax, label="GNSS PWV [mm]")
    ax.set_title("Ship GNSS PWV along the voyage (hourly, QC passed)")
    fig.tight_layout()
    fig.savefig(FIG / "s4_ws_map.png", dpi=130)
    plt.close(fig)


def event_figure(h30):
    """Largest 6-h PWV change seen by both PPP and ERA5 (front / moisture event)."""
    v = h30[h30["valid_pwv"]].sort_values("gpst")
    best = None
    for day, g in v.groupby("day"):
        if len(g) < 16:
            continue
        t = g["gpst"].to_numpy()
        for i in range(len(g)):
            j = np.searchsorted(t, t[i] + 6 * 3600)
            if j >= len(g) or t[j] - t[i] > 6.6 * 3600:
                continue
            dp = g["pwv"].iloc[j] - g["pwv"].iloc[i]
            de = g["tcwv_hc"].iloc[j] - g["tcwv_hc"].iloc[i]
            if np.sign(dp) == np.sign(de) and min(abs(dp), abs(de)) > (best[0] if best else 0):
                best = (min(abs(dp), abs(de)), day, t[i], dp, de)
    if best is None:
        return
    _, day, ti, dp, de = best
    g = h30[h30["day"] == day]
    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    ok = g["valid_pwv"]
    ax[0].plot(g["utc"][ok], g["pwv"][ok], "o-", ms=3, label="ship GNSS PWV (30 min)")
    ax[0].fill_between(g["utc"][ok], (g["pwv"] - g["pwv_sigma"])[ok], (g["pwv"] + g["pwv_sigma"])[ok], alpha=0.2)
    ax[0].plot(g["utc"], g["tcwv_hc"], "s-", ms=3, label="ERA5 tcwv")
    ax[0].axvspan(pd.to_datetime(ti - 18, unit="s", origin="1980-01-06"),
                  pd.to_datetime(ti - 18 + 6 * 3600, unit="s", origin="1980-01-06"), color="0.9")
    sf = TAB / "s4_ws_radiosondes.csv"
    if sf.exists():
        so = pd.read_csv(sf, parse_dates=["launch_utc"])
        so = so[(so["launch_utc"] >= g["utc"].min() - pd.Timedelta(hours=2)) &
                (so["launch_utc"] <= g["utc"].max() + pd.Timedelta(hours=2))]
        for i, r in enumerate(so.itertuples()):
            ax[0].plot(r.launch_utc + pd.Timedelta(minutes=30), r.pwv_sonde_at_antenna, "rD", ms=8,
                       label="radiosonde(s) <= 300 km" if i == 0 else None)
            ax[0].annotate(f"{r.name.split('/')[0].title()} {r.dist_km:.0f} km",
                           (r.launch_utc + pd.Timedelta(minutes=30), r.pwv_sonde_at_antenna),
                           textcoords="offset points", xytext=(6, -12), fontsize=7)
    ax[0].set_ylabel("PWV [mm]")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    ax[1].plot(g["utc"], g["sp_ant_hpa"], "k-")
    ax[1].set_ylabel("ERA5 pressure at antenna [hPa]")
    ax[1].grid(alpha=0.3)
    ax[2].plot(g["utc"], g["ts"] - 273.15, "r-", label="ERA5 T (antenna)")
    ax2 = ax[2].twinx()
    ax2.plot(g["utc"], g["swh"], "b-", label="ERA5 swh")
    ax[2].set_ylabel("T [degC]")
    ax2.set_ylabel("swh [m]")
    ax[2].set_xlabel("UTC")
    ax[2].grid(alpha=0.3)
    lat, lon = g["lat"].mean(), ws._circmean(g["lon"])
    ax[0].set_title(f"Moisture event {day} near {lat:.1f} N {lon:.1f} E: 6-h change PPP {dp:+.1f} mm, "
                    f"ERA5 {de:+.1f} mm")
    fig.tight_layout()
    fig.savefig(FIG / "s4_ws_event.png", dpi=130)
    plt.close(fig)
    with open(TAB / "s4_ws_event.txt", "w") as fh:
        fh.write(f"{day} start_gpst={ti} dPWV_ppp={dp:.2f} dTCWV_era5={de:.2f} lat={lat:.2f} lon={lon:.2f}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["ppp", "rt", "era5", "sondes", "analyze"])
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("days", nargs="*")
    a = ap.parse_args()
    if a.stage == "ppp":
        stage_ppp("post", a.days or None, a.jobs, a.loop)
    elif a.stage == "rt":
        stage_ppp("rt", a.days or MODE_DAYS, a.jobs)
    elif a.stage == "era5":
        while True:
            stage_era5(a.days or None)
            left = [d for d in ws.s4_days() if not (CACHE / f"era5_{d}.parquet").exists()]
            if not a.loop or not left:
                break
            time.sleep(300)
        sys.stdout.flush()
        import os
        os._exit(0)        # gcsfs/fsspec threads can block interpreter shutdown
    elif a.stage == "sondes":
        stage_sondes()
    else:
        stage_analyze()


if __name__ == "__main__":
    sys.exit(main())
