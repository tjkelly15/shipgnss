"""Ship-borne GNSS weather station: per-day PPP troposphere, QC, hourly PWV/ZTD products, validation helpers.

Pipeline per day (``process_day``):
  1. ship track (``pipeline.track.ship_track``: code WLS + Doppler, 5 s) -> ship state per epoch (moored /
     underway by speed) -> PPP position model: random walk (moored/slow days) or white noise (underway).
  2. reference-station satellite corrections (``reference_corrections``): the nearest IGS multi-GNSS station
     with open daily 30 s RINEX 3 on the BKG mirror and GPS L1/L2W/L5 + Galileo E1/E5a tracking (never the
     ship): satellite IF(L1/L5) code biases and the GPS L1/L5 inter-frequency clock bias (IFCB) series
     (``est.ppp.estimate_satellite_biases``). Missing satellites are filled from a multi-day median.
  3. kinematic float PPP (``est.ppp.PppFilter``) at 5 s from the 2 Hz data; operational modes:
       "post" = ESA final orbits/clocks + smoother (post-processed),
       "nrt"  = the forward filter of the same run (no smoother; latency = product latency),
       "rt"   = forward filter with BROADCAST orbits/clocks (``core.orbits.BroadcastOrbit``), no satellite
                PCO (broadcast ephemerides refer to the antenna phase centre), no IFCB, multi-day median
                code biases (quasi-static, as would be known a priori).
  4. QC (``epoch_qc``, after Shoji et al. 2017): convergence (first 2 h of each run), ZWD formal sigma
     > ``sig_max_m``, ZTD rate |dZTD/dt| > ``rate_max_mm_s`` (a bin is rejected if a rate violation occurs in
     the bin or the hour before it), and on the hourly product PWV <= 0 or >= 90 mm.
  5. hourly (centred on the full hour, +-30 min; matching ERA5 instantaneous fields) and 30-min (+-15 min)
     products (``bin_products``): ZTD, ZWD sigma, position (lat, lon, h, H), ship state, epoch counts.
  6. meteorology at the hourly points from ERA5 (``era5_at``): sp and t2m moved from the model orography to the
     antenna (hypsometric / -6.5 K/km), ZHD Saastamoinen, Tm from the ERA5 37-level T/q profile at the nearest
     cell/hour (``era5_tm_profile``; Bevis 70.2 + 0.72 Ts as fallback and for comparison),
     PWV = Pi(Tm) (ZTD - ZHD) (``add_pwv``). ERA5 tcwv height-corrected to the antenna is the ACCURACY reference (independent of the
     ship GNSS); the shared ERA5 pressure enters PWV at ~0.35 mm per hPa (documented; a ship barometer would
     remove that dependence).

Times gpst, positions ECEF/WGS84, heights: h ellipsoidal, H orthometric (EGM96, ``core.geoid``).
"""
from __future__ import annotations

import gzip
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .. import config
from ..core import geoid, tropo
from ..core.geodesy import ecef2lla, enu_rotation
from .pwv import pi_factor, pwv_from_zwd, tm_bevis

CASE_DAYS = ("20250926", "20250927", "20250928", "20250929", "20250930", "20251001", "20251002", "20251003",
             "20251004", "20251005", "20251102", "20251124", "20251201", "20251210", "20260114")
CACHE = config.CACHE / "ppp"
REF_RAW = config.RAW / "landgnss" / "obs"
BKG_IGS = "https://igs.bkg.bund.de/root_ftp/IGS/obs/{y}/{doy:03d}/"
_UA = {"User-Agent": "shipgnss-research/0.1 (python-requests)"}
# ZWD random walk for the weather-station runs: 6 mm/sqrt(h) (~0.1 mm/sqrt(s), Shoji et al. 2017). Chosen on
# 3 test days before the voyage run (rough Southern Ocean, equatorial Pacific, Trieste berth): RMS vs ERA5
# 2.9/3.9/5.9 mm at 2 cm/sqrt(h) -> 2.6/3.1/5.0 mm at 6 mm/sqrt(h), correlation equal or better.
Q_ZWD_WS = 0.006 ** 2 / 3600.0
REGIONS = ("Mediterranean", "tropical Atlantic/Caribbean", "equatorial Pacific", "mid-latitude South Pacific",
           "Southern Ocean", "Ross Sea/Antarctic ice", "return Atlantic")


def _pload(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _pdump(obj, path):
    with open(path, "wb") as fh:
        pickle.dump(obj, fh)


def voyage_index() -> pd.DataFrame:
    return pd.read_csv(config.TABLES / "voyage_index.csv", dtype={"day": str})


def s4_days() -> list[str]:
    """Every 3rd voyage day (from the first) plus the S0 case days, sorted."""
    v = voyage_index()
    return sorted(set(v["day"].iloc[::3]) | set(CASE_DAYS))


def day_gpst0(day: str) -> float:
    return (pd.Timestamp(day) - pd.Timestamp("1980-01-06")).total_seconds()


# ------------------------------------------------------------------------------- classification
def region_of(lat, lon, gpst) -> np.ndarray:
    """Voyage region label per point (route-specific boxes; see module REGIONS)."""
    lat, lon, gpst = (np.atleast_1d(np.asarray(v, float)) for v in (lat, lon, gpst))
    lon = (lon + 180) % 360 - 180
    t_return = day_gpst0("20260320")
    out = np.full(lat.size, "", dtype=object)
    med = (lon > -6.5) & (lon < 37) & (lat > 30) & (lat < 47)
    ice = lat <= -65.0
    so = (lat <= -45.0) & ~ice
    atl = (lon > -80) & (lon < -5) & ~med & (lat > -45)
    ret = atl & (gpst >= t_return)
    trop_atl = atl & ~ret
    pac = ~(med | ice | so | atl)
    out[med] = "Mediterranean"
    out[ice] = "Ross Sea/Antarctic ice"
    out[so] = "Southern Ocean"
    out[ret] = "return Atlantic"
    out[trop_atl] = "tropical Atlantic/Caribbean"
    out[pac & (lat > -15)] = "equatorial Pacific"
    out[pac & (lat <= -15)] = "mid-latitude South Pacific"
    return out


def ship_state(speed_ms, lat=None, siconc=None, moored_ms: float = 0.5) -> np.ndarray:
    """'moored' (speed < moored_ms), 'in ice' (underway with ERA5 sea-ice cover > 0.15), else 'underway'."""
    sp = np.atleast_1d(np.asarray(speed_ms, float))
    out = np.where(sp < moored_ms, "moored", "underway").astype(object)
    if siconc is not None:
        ic = np.nan_to_num(np.atleast_1d(np.asarray(siconc, float)), nan=0.0) > 0.15
        out[(out == "underway") & ic] = "in ice"
    return out


# ------------------------------------------------------------------------------- reference stations
def igs_stations() -> pd.DataFrame:
    """IGS network list (network.igs.org public API, saved in data/raw/igs/igs_stations.json)."""
    p = config.RAW / "igs" / "igs_stations.json"
    if not p.exists():
        r = requests.get("https://network.igs.org/api/public/stations/?format=json&length=2000&start=0",
                         timeout=120, headers=_UA)
        r.raise_for_status()
        pd.DataFrame(r.json()["data"]).to_json(p)
    d = pd.read_json(p)
    d = d[d["satellite_system"].astype(str).str.contains("GAL")]
    good_rx = d["receiver_type"].astype(str).str.contains("SEPT|TRIMBLE ALLOY|TRIMBLE NETR9|JAVAD|LEICA GR|"
                                                         "TRIMBLE ALLOY|CHC|STONEX", regex=True)
    d = d[good_rx].copy()
    d["lat"] = d["llh"].map(lambda v: v[0])
    d["lon"] = d["llh"].map(lambda v: v[1])
    return d.reset_index(drop=True)


def _gc_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(np.asarray(lon2) - lon1)
    c = np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl)
    return 6371.0 * np.arccos(np.clip(c, -1, 1))


_LISTING: dict = {}


def _bkg_listing(day: str) -> str:
    d = pd.Timestamp(day)
    url = BKG_IGS.format(y=d.year, doy=d.dayofyear)
    if url not in _LISTING:
        try:
            r = requests.get(url, timeout=60, headers=_UA)
            _LISTING[url] = r.text if r.status_code == 200 else ""
        except requests.RequestException:
            _LISTING[url] = ""
    return _LISTING[url]


def _ref_codes(header_types: dict):
    """Band codes for a reference station: GPS 1C + 5Q/5X (+2W), Galileo 1C/1X + 5Q/5X, or None."""
    def pick(sys, cands):
        t = header_types.get(sys, [])
        for c in cands:
            if "C" + c in t and "L" + c in t:
                return c
        return None
    g1, g5, g2 = pick("G", ["1C"]), pick("G", ["5Q", "5X", "5I"]), pick("G", ["2W"])
    e1, e5 = pick("E", ["1C", "1X"]), pick("E", ["5Q", "5X", "5I"])
    if not (g1 and g5 and g2 and e1 and e5):
        return None
    return {"G": {"1": g1, "5": g5}, "E": {"1": e1, "5": e5}}, {"G": {"1": g1, "5": g2}}


def _header_types(path: Path) -> dict:
    import hatanaka
    raw = hatanaka.decompress(path.read_bytes())
    head = raw[:raw.find(b"END OF HEADER")].decode("ascii", "replace")
    types, cur = {}, None
    for ln in head.splitlines():
        if ln[60:].strip() == "SYS / # / OBS TYPES":
            if ln[0] != " ":
                cur = ln[0]
                types[cur] = []
            types[cur] += ln[7:58].split()
    return types


def reference_corrections(day: str, lat: float, lon: float, orbit, max_tries: int = 6, log=print):
    """Satellite code biases + GPS IFCB from the nearest suitable IGS station (cached per day).

    Returns dict(bias={sat: m}, ifcb=DataFrame|None, station=str, dist_km=float)."""
    from ..est.ppp import PppConfig, estimate_satellite_biases
    from ..io.rinex import load_obs_file
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"ref_{day}.pkl"
    if f.exists():
        return _pload(f)
    st = igs_stations()
    st["dist_km"] = _gc_km(lat, lon, st["lat"].to_numpy(), st["lon"].to_numpy())
    st = st.sort_values("dist_km")
    html = _bkg_listing(day)
    d = pd.Timestamp(day)
    tag = f"{d.year}{d.dayofyear:03d}0000_01D_30S_MO.crx.gz"
    out = {"bias": {}, "ifcb": None, "station": "", "dist_km": np.nan}
    tries = 0
    for _, s in st.iterrows():
        if tries >= max_tries:
            break
        name = f"{s['name']}_R_{tag}"
        if name not in html:
            continue
        tries += 1
        path = REF_RAW / name
        try:
            if not path.exists():
                r = requests.get(BKG_IGS.format(y=d.year, doy=d.dayofyear) + name, timeout=180, headers=_UA)
                if r.status_code != 200:
                    continue
                path.write_bytes(r.content)
            codes = _ref_codes(_header_types(path))
            if codes is None:
                log(f"  ref {s['name']}: missing L5/L2W/E5a codes")
                continue
            o15 = load_obs_file(path, codes[0])
            o12 = load_obs_file(path, codes[1])
            xyz = np.asarray(s["xyz"], float)
            une = np.asarray(s.get("antenna_marker_une") or [0, 0, 0], float)
            la, lo, _ = ecef2lla(xyz[None])
            arp = xyz + enu_rotation(la[0], lo[0]).T @ np.array([une[2], une[1], une[0]])
            ant = f"{s['antenna_type']!s:<16}{s.get('radome_type') or 'NONE'!s:<4}"
            from ..core.antex import Antex
            if ant not in Antex.load().rcv:
                ant = f"{s['antenna_type']!s:<16}NONE"
            b, ifcb, _ = estimate_satellite_biases(o15, o12, orbit, arp, PppConfig.geodetic(rcv_antenna=ant))
            out = {"bias": b, "ifcb": ifcb, "station": str(s["name"]), "dist_km": float(s["dist_km"])}
            break
        except Exception as ex:  # noqa: BLE001 - try the next station
            log(f"  ref {s['name']} failed: {type(ex).__name__}: {ex}")
            continue
    _pdump(out, f)
    return out


def median_code_biases(days) -> dict:
    """Multi-day median of the reference-station code biases (fills satellites a day's station missed)."""
    rows = []
    for day in days:
        f = CACHE / f"ref_{day}.pkl"
        if f.exists():
            r = _pload(f)
            rows += [(k, v) for k, v in r["bias"].items()]
    if not rows:
        return {}
    s = pd.DataFrame(rows, columns=["sat", "b"]).groupby("sat")["b"].median()
    return s.to_dict()


# ------------------------------------------------------------------------------- PPP per day
@dataclass
class DayRun:
    day: str
    mode: str
    epochs: pd.DataFrame
    diagnostics: dict
    meta: dict


def ppp_config_for(track: pd.DataFrame, moored_ms: float = 0.5, frac_underway: float = 0.02, **kw):
    """Random walk (1e-4 m^2/s) for days moored all day, else white noise (30 m) with the prediction moved by the
    a-priori code/Doppler track (a random walk cannot follow a ship that sails part of the day: 2025-10-29
    Panama Canal and 2025-11-25 Lyttelton departure diverged with the earlier 20 % rule)."""
    from ..est.ppp import PppConfig
    # 10-min running median of the Doppler speed (single-epoch Doppler noise at the berth reaches 0.5 m/s)
    sp = track["speed"].rolling(120, center=True, min_periods=20).median().to_numpy(float)
    und = np.nanmean(sp > moored_ms) if np.isfinite(sp).any() else 0.0
    model = "white" if und > frac_underway else "random_walk"
    kw.setdefault("q_zwd", Q_ZWD_WS)
    cfg = PppConfig.ship(interval_s=5.0, pos_model=model, sigma_pos_white=30.0, predict_apriori=True, **kw)
    return cfg, {"pos_model": model, "frac_underway": float(und)}


def run_file(day: str, mode: str) -> Path:
    """S4 runs: ship_<day>_5s_ws.pkl ("post") / ship_<day>_5s_ws_rt.pkl ("rt"). The S2/S3 ship_<day>_5s.pkl files
    (ZWD random walk 2 cm/sqrt(h), berth-only) are left untouched."""
    return CACHE / (f"ship_{day}_5s_ws.pkl" if mode == "post" else f"ship_{day}_5s_ws_{mode}.pkl")


def load_run(day: str, mode: str = "post") -> DayRun | None:
    """Cached day run; accepts S2 PppResult pickles too. mode "nrt" reads the forward pass of "post"."""
    f = run_file(day, "post" if mode == "nrt" else mode)
    if not f.exists():
        return None
    r = _pload(f)
    if isinstance(r, DayRun):
        return r
    return DayRun(day, mode, r.epochs, r.diagnostics, {"source": "S2 PppResult"})


def process_day(day: str, mode: str = "post", code_bias_fill: dict | None = None, log=print) -> DayRun:
    """Run (or load) the PPP of one day for mode "post" (precise + smoother) or "rt" (broadcast, forward)."""
    from ..core.orbits import BroadcastOrbit
    from ..core.precise import PreciseOrbit
    from ..est.ppp import PppFilter
    from ..est.trajectory import Trajectory
    from ..io.rinex import load_nav, load_obs
    from ..pipeline.track import ship_track
    CACHE.mkdir(parents=True, exist_ok=True)
    f = run_file(day, mode)
    if f.exists():
        return load_run(day, mode)
    t0 = time.perf_counter()
    trk = ship_track(day)
    g = np.isfinite(trk["x"].to_numpy())
    lat0, lon0 = float(np.nanmedian(trk["lat"][g])), float(np.nanmedian(trk["lon"][g]))
    orb_p = PreciseOrbit.from_day(day)
    ref = reference_corrections(day, lat0, lon0, orb_p, log=log)
    bias = dict(code_bias_fill or {})
    bias.update(ref["bias"])
    kw = {"code_bias": bias}
    if mode == "post":
        kw["ifcb"] = ref["ifcb"]
        orb = orb_p
    elif mode == "rt":
        orb = BroadcastOrbit(load_nav(day), max_age_s=2 * 3600)
        kw.update(sat_pco=False, pcv=False, smoother=False, ifcb=None)
        if code_bias_fill:
            kw["code_bias"] = dict(code_bias_fill)
    else:
        raise ValueError(mode)
    cfg, meta = ppp_config_for(trk, **kw)
    x0 = Trajectory(trk["gpst"].to_numpy()[g], trk[["x", "y", "z"]].to_numpy()[g])
    obs = load_obs(day)
    if mode == "rt":
        obs = blank_ephemeris_switches(obs, orb)
        meta["ephemeris_switch_reset"] = True
    res = PppFilter(cfg).run(obs, orb, x0=x0, mode="kinematic")
    del obs
    ep = res.epochs
    # ship speed per PPP epoch from the Doppler track
    ep["speed"] = np.interp(ep["gpst"], trk["gpst"], trk["speed"].fillna(0.0))
    meta.update(ref_station=ref["station"], ref_dist_km=ref["dist_km"], n_code_bias=len(bias),
                n_ifcb_sats=0 if ref["ifcb"] is None else int(ref["ifcb"]["sat"].nunique()),
                wall_s=time.perf_counter() - t0)
    run = DayRun(day, mode, ep, res.diagnostics, meta)
    _pdump(run, f)
    return run


def blank_ephemeris_switches(obs: pd.DataFrame, orb, blank_s: float = 3.1, systems: str = "GE") -> pd.DataFrame:
    """Real-time mode: when the broadcast record used for a satellite changes (GPS ~2 h, Galileo F/NAV ~10 min),
    the orbit/clock steps by cm-dm. Blank that satellite's phase for ``blank_s`` (> the slip-repair window) so the
    PPP starts a new ambiguity arc instead of absorbing the step into ZWD/position. On one test day (2025-11-02)
    this reduced the real-time PWV RMS vs ERA5 from 21.6 to 9.6 mm."""
    o = obs.copy()
    t = o["gpst"].to_numpy(float)
    sat = o["sat"].astype(str).to_numpy()
    L1, L5 = o["L1"].to_numpy(float).copy(), o["L5"].to_numpy(float).copy()
    for s_ in np.unique(sat):
        if s_[0] not in systems:
            continue
        m = np.flatnonzero(sat == s_)
        k = orb._select(s_, t[m])
        if k is None:
            continue
        for i in np.flatnonzero(np.diff(k) != 0) + 1:
            mm = m[(t[m] >= t[m[i]]) & (t[m] < t[m[i]] + blank_s)]
            L1[mm] = np.nan
            L5[mm] = np.nan
    o["L1"], o["L5"] = L1, L5
    return o


# ------------------------------------------------------------------------------- QC + products
def epoch_qc(ep: pd.DataFrame, which: str = "", conv_s: float = 7200.0, sig_max_m: float = 0.015,
             rate_max_mm_s: float = 0.3, rate_window_s: float = 300.0) -> pd.DataFrame:
    """Per-epoch QC flags. which = "" (smoothed) or "_fwd" (forward filter).

    ZTD-rate test (after Shoji et al. 2017, adapted): ZTD block means over ``rate_window_s`` are differenced;
    a change faster than ``rate_max_mm_s`` (default 0.3 mm/s = 9 cm per 5 min, far above atmospheric ZTD
    tendencies of < 0.02 mm/s even in fronts) flags the epochs of the later block as a jump (ambiguity
    re-convergence, filter reset). Shoji's 0.1 mm/s on 1-s ZTD matched their 0.1 mm/sqrt(s) random walk; our
    5-s, 2 cm/sqrt(h) ZTD has 0.1-0.2 mm/s epoch-to-epoch noise, so the test is applied to 5-min means.
    Columns: gpst, ztd [m], zwd_sigma [m], ok_conv, ok_sigma, rate_bad, ok."""
    t = ep["gpst"].to_numpy(float)
    z = ep[f"ztd{which}"].to_numpy(float)
    s = ep[f"zwd_sigma{which}"].to_numpy(float)
    ok_conv = t >= t[0] + conv_s if t.size else np.zeros(0, bool)
    ok_sig = np.isfinite(s) & (s <= sig_max_m) & np.isfinite(z)
    rate_bad = np.zeros(t.size, bool)
    if t.size > 1:
        blk = np.floor(t / rate_window_s)
        m = pd.DataFrame({"b": blk, "z": z, "t": t}).groupby("b").agg(z=("z", "mean"), t=("t", "mean"))
        if len(m) > 1:
            r = np.abs(np.diff(m["z"].to_numpy())) * 1000.0 / np.diff(m["t"].to_numpy())
            gap = np.diff(m.index.to_numpy()) <= 1.0
            bad_blocks = m.index.to_numpy()[1:][gap & (r > rate_max_mm_s)]
            rate_bad = np.isin(blk, bad_blocks)
    return pd.DataFrame({"gpst": t, "ztd": z, "zwd_sigma": s, "ok_conv": ok_conv, "ok_sigma": ok_sig,
                         "rate_bad": rate_bad, "ok": ok_conv & ok_sig & ~rate_bad})


def bin_products(ep: pd.DataFrame, qc: pd.DataFrame, period_s: float = 3600.0, min_frac: float = 0.5,
                 nominal_dt: float = 5.0, rate_lookback_s: float = 3600.0) -> pd.DataFrame:
    """Bin means centred on UTC multiples of period_s (bin = centre +- period/2; centre gpst = UTC + 18 s).

    A bin is valid if >= min_frac of its nominal epochs pass the QC and no ZTD-rate violation occurred in
    the bin or in the rate_lookback_s before it. Returns [gpst, n, n_ok, valid, ztd, ztd_sigma, ztd_std,
    lat, lon, h, H, speed, h_std] (h_std = scatter of the 5-s antenna height in the bin: heave + noise proxy)."""
    t = qc["gpst"].to_numpy(float)
    if t.size == 0:
        return pd.DataFrame()
    ls = 18.0                                                    # centre bins on UTC full hours (GPS-UTC)
    c = np.floor((t - ls + period_s / 2) / period_s) * period_s + ls    # half-open [c - p/2, c + p/2)
    xyz = ep[["x", "y", "z"]].to_numpy(float)
    lat, lon, h = ecef2lla(xyz)
    df = pd.DataFrame({"c": c, "t": t, "ok": qc["ok"].to_numpy(), "ok_conv": qc["ok_conv"].to_numpy(),
                       "rate_bad": qc["rate_bad"].to_numpy(), "ztd": qc["ztd"].to_numpy(),
                       "sig": qc["zwd_sigma"].to_numpy(), "lat": lat, "lon": lon, "h": h,
                       "speed": ep["speed"].to_numpy(float) if "speed" in ep else np.nan})
    rows = []
    bad_t = t[df["rate_bad"].to_numpy()]
    for cc, g in df.groupby("c"):
        n_nom = period_s / nominal_dt
        gok = g[g["ok"]]
        lo = cc - period_s / 2 - rate_lookback_s
        rate_hit = bool(np.any((bad_t >= lo) & (bad_t < cc + period_s / 2)))
        valid = (len(gok) >= min_frac * n_nom) and not rate_hit and bool(g["ok_conv"].all())
        src = gok if len(gok) else g
        rows.append((cc, len(g), len(gok), valid, src["ztd"].mean(), src["sig"].mean(), src["ztd"].std(),
                     src["lat"].mean(), _circmean(src["lon"]), src["h"].mean(), src["speed"].median(),
                     src["h"].std()))
    out = pd.DataFrame(rows, columns=["gpst", "n", "n_ok", "valid", "ztd", "ztd_sigma", "ztd_std", "lat", "lon",
                                      "h", "speed", "h_std"])
    out["H"] = geoid.orthometric(out["lat"].to_numpy(), out["lon"].to_numpy(), out["h"].to_numpy())
    return out


def _circmean(lon):
    a = np.radians(np.asarray(lon, float))
    return float(np.degrees(np.arctan2(np.nanmean(np.sin(a)), np.nanmean(np.cos(a)))))


def add_pwv(prod: pd.DataFrame, met: pd.DataFrame, pwv_max: float = 90.0) -> pd.DataFrame:
    """PWV from binned ZTD with ERA5 meteorology at the same points (met columns sp [Pa], t2m [K], zsfc [m],
    tcwv [mm], optional swh, siconc). Adds zhd, zwd, ts, tm, pwv, pwv_sigma, tcwv_hc (ERA5 tcwv height-corrected
    to the antenna, the accuracy reference), and the final QC flag ``valid_pwv``."""
    from ..validation.era5 import height_correct
    p = prod.copy()
    H = p["H"].to_numpy(float)
    for c in met.columns:
        if c not in ("gpst", "lat", "lon"):
            p[c] = met[c].to_numpy()
    tc_hc, sp_a = height_correct(p["tcwv"], p["sp"], p["t2m"], p["zsfc"], H)
    ts = p["t2m"].to_numpy(float) + 0.0065 * (p["zsfc"].to_numpy(float) - H)
    p["sp_ant_hpa"] = np.asarray(sp_a, float) / 100.0
    p["zhd"] = tropo.saastamoinen_zhd(p["lat"].to_numpy(float), H, p["sp_ant_hpa"].to_numpy())
    p["zwd"] = p["ztd"] - p["zhd"]
    p["ts"] = ts
    p["tm_bevis"] = tm_bevis(ts)
    if "tm_prof" in p and np.isfinite(p["tm_prof"]).any():
        p["tm"] = np.where(np.isfinite(p["tm_prof"]), p["tm_prof"], p["tm_bevis"])
    else:
        p["tm"] = p["tm_bevis"]
    p["pwv"] = pwv_from_zwd(p["zwd"], p["tm"])
    p["pwv_bevis"] = pwv_from_zwd(p["zwd"], p["tm_bevis"])
    p["pwv_sigma"] = p["ztd_sigma"] * pi_factor(p["tm"]) * 1000.0
    p["tcwv_hc"] = np.asarray(tc_hc, float)
    p["valid_pwv"] = p["valid"] & (p["pwv"] > 0) & (p["pwv"] < pwv_max)
    return p


def era5_at(gpst, lat, lon, variables=("tcwv", "sp", "t2m", "swh", "siconc")) -> pd.DataFrame:
    """ERA5 at points + model orography (fetched once at the first time: time-invariant)."""
    from ..validation.era5 import extract_era5
    df = extract_era5(gpst, lat, lon, variables=variables)
    z = extract_era5(np.full(np.size(gpst), np.atleast_1d(gpst)[0]), lat, lon, variables=("zsfc",))
    df["zsfc"] = z["zsfc"].to_numpy()
    return df


def era5_tm_profile(gpst, lat, lon, p_surf_hpa=None, threads: int = 8) -> np.ndarray:
    """Weighted mean temperature Tm [K] from the ERA5 37-level temperature + specific-humidity profile at the
    nearest grid cell and nearest hour: Tm = int(e/p) dp / int(e/(T p)) dp (hydrostatic), integrated from the
    surface pressure (default: lowest level) to 1 hPa; e = q p / (0.622 + 0.378 q)."""
    from concurrent.futures import ThreadPoolExecutor

    from ..timeutil import gpst_to_utc_datetime64
    from ..validation.era5 import _open
    ds = _open()
    times = ds.time.values
    lev = ds.level.values.astype(float)
    gp = np.atleast_1d(np.asarray(gpst, float))
    la = np.atleast_1d(np.asarray(lat, float))
    lo = np.atleast_1d(np.asarray(lon, float))
    ps = np.full(gp.size, np.inf) if p_surf_hpa is None else np.atleast_1d(np.asarray(p_surf_hpa, float))
    tu = gpst_to_utc_datetime64(gp).astype("datetime64[h]") + (
        (gpst_to_utc_datetime64(gp) - gpst_to_utc_datetime64(gp).astype("datetime64[h]")) >= np.timedelta64(30, "m"))
    ti = np.searchsorted(times, tu.astype(times.dtype))
    ii = np.clip(np.round((90.0 - la) / 0.25).astype(int), 0, 720)
    jj = np.round(np.mod(lo, 360.0) / 0.25).astype(int) % 1440

    def one(k):
        try:
            T = np.asarray(ds["temperature"].isel(time=int(ti[k]), latitude=int(ii[k]), longitude=int(jj[k])).values,
                           float)
            q = np.asarray(ds["specific_humidity"].isel(time=int(ti[k]), latitude=int(ii[k]),
                                                        longitude=int(jj[k])).values, float)
        except Exception:  # noqa: BLE001
            return np.nan
        m = (lev <= ps[k]) & np.isfinite(T) & np.isfinite(q)
        if m.sum() < 5:
            return np.nan
        pl, Tl, ql = lev[m], T[m], q[m]
        e = ql * pl / (0.622 + 0.378 * ql)
        o = np.argsort(pl)
        num = np.trapezoid((e / pl)[o], pl[o])
        den = np.trapezoid((e / (Tl * pl))[o], pl[o])
        return float(num / den)
    with ThreadPoolExecutor(threads) as ex:
        return np.array(list(ex.map(one, range(gp.size))))


def stats(a, b) -> dict:
    """Agreement statistics of a (test) against b (reference): n, bias, rms, std, r, slope."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if a.size < 2:
        return {"n": int(a.size), "bias": np.nan, "rms": np.nan, "std": np.nan, "r": np.nan, "slope": np.nan}
    d = a - b
    return {"n": int(a.size), "bias": float(d.mean()), "rms": float(np.sqrt(np.mean(d ** 2))),
            "std": float(d.std(ddof=1)), "r": float(np.corrcoef(a, b)[0, 1]),
            "slope": float(np.polyfit(b, a, 1)[0])}


def convergence_to(t, sigma, thr: float = 0.01) -> float:
    """Seconds from the first epoch until sigma stays <= thr (NaN if never)."""
    t, s = np.asarray(t, float), np.asarray(sigma, float)
    good = np.isfinite(s) & (s <= thr)
    if not good.any() or not good[-1]:
        return float("nan")
    bad = np.nonzero(~good)[0]
    k = bad[-1] + 1 if bad.size else 0
    return float(t[k] - t[0])


# ------------------------------------------------------------------------------- radiosondes
IGRA_URL = "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/access/data-por/{id}-data.txt.zip"


def igra2_stations(min_last_year: int = 2025) -> pd.DataFrame:
    p = config.RAW / "radiosonde" / "igra2-station-list.txt"
    rows = []
    with open(p, encoding="ascii", errors="replace") as fh:
        lines = fh.readlines()
    for ln in lines:
        try:
            rows.append((ln[0:11], float(ln[12:20]), float(ln[21:30]), float(ln[31:37]), ln[41:71].strip(),
                         int(ln[72:76]), int(ln[77:81])))
        except ValueError:
            continue
    d = pd.DataFrame(rows, columns=["id", "lat", "lon", "elev_m", "name", "first", "last"])
    return d[d["last"] >= min_last_year].reset_index(drop=True)


def sonde_candidates(prod: pd.DataFrame, max_km: float = 300.0) -> pd.DataFrame:
    """IGRA2 stations within max_km of any hourly product point. Returns stations with min distance."""
    st = igra2_stations()
    la, lo = prod["lat"].to_numpy(), prod["lon"].to_numpy()
    dmin = np.array([np.nanmin(_gc_km(r.lat, r.lon, la, lo)) for r in st.itertuples()])
    st["dmin_km"] = dmin
    return st[st["dmin_km"] <= max_km].sort_values("dmin_km")


def sonde_pwv(station_id: str, start: str, end: str, log=print) -> pd.DataFrame:
    """PWV per sounding (surface -> 300 hPa) for an IGRA2 station between UTC dates (downloads data-por)."""
    from ..validation.radiosonde import load_igra2, pwv_table
    raw = config.RAW / "radiosonde"
    txt, zp = raw / f"{station_id}-data.txt", raw / f"{station_id}-data.txt.zip"
    if not txt.exists() and not zp.exists():
        r = requests.get(IGRA_URL.format(id=station_id), timeout=600, headers=_UA)
        if r.status_code != 200:
            log(f"  IGRA2 {station_id}: HTTP {r.status_code}")
            return pd.DataFrame()
        zp.write_bytes(r.content)
    path = str(txt if txt.exists() else zp)
    prof = load_igra2(path, start, end)
    if prof.empty:
        return pd.DataFrame()
    return pwv_table(prof)


def _open_text(path: Path) -> str:
    raw = Path(path).read_bytes()
    return (gzip.decompress(raw) if str(path).endswith(".gz") else raw).decode("ascii", "replace")


__all__ = [n for n in dir() if not n.startswith("_") and n not in ("annotations", "re")]
