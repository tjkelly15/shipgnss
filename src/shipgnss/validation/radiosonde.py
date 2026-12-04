"""IGRA2 radiosonde loader and precipitable-water-vapour (PWV) integration.

Source: NOAA NCEI IGRA2 (no login), https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/
(``access/data-por/<ID>-data.txt.zip``, text format ``doc/igra2-data-format.txt``). Nearest launch sites to the
Trieste berth: ITM00016045 Udine/Rivolto (46.0 N 13.05 E, ~72 km NW; successor of Campoformido 16044, WMO 16045 since 2016),
SIM00014015 Ljubljana (~74 km NE, 299 m asl), ITM00016144 S. Pietro Capofiume (~200 km SW).
Time standard: nominal launch time UTC (header HOUR; RELTIME = actual release time hhmm UTC if known) -> ``gpst``.
Units after loading: p_hpa hPa, gph_m m (geopotential height AMSL, i.e. orthometric-ish), t_c deg C, rh_pct %, dpdp_c deg C,
wdir deg, wspd_ms m/s. PWV in mm (kg m-2). Datum of heights: AMSL geopotential, NOT ellipsoidal.
Errors: humidity (Vaisala RS41) ~ +-2-4 %RH (a few % PWV, dry/cold bias at low T, solar dry bias in daytime for older
sondes), radiosonde drifts horizontally (tens of km), sampling time ~1-1.5 h after nominal time.
"""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd

from shipgnss.timeutil import GPS_EPOCH, LEAP_SECONDS

G = 9.80665


def _gpst(t: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    return np.asarray(pd.DatetimeIndex(t) - pd.Timestamp(GPS_EPOCH)).astype("timedelta64[ms]").astype(float) / 1000.0 + LEAP_SECONDS


def load_igra2(path: str, start: str, end: str) -> pd.DataFrame:
    """Parse IGRA2 data (.txt or .zip) keeping soundings with nominal time in [start, end] (UTC).

    Returns long DataFrame: [launch_utc, gpst_nominal, lat, lon, p_hpa, gph_m, t_c, rh_pct, dpdp_c, wdir, wspd_ms]
    (missing = NaN)."""
    t0, t1 = pd.Timestamp(start), pd.Timestamp(end)
    if path.endswith(".zip"):
        z = zipfile.ZipFile(path)
        fh = io.TextIOWrapper(z.open(z.namelist()[0]), encoding="ascii")
    else:
        fh = open(path, encoding="ascii")
    rows, keep, hdr = [], False, None
    with fh:
        for ln in fh:
            if ln[0] == "#":
                y, mo, d, h = int(ln[13:17]), int(ln[18:20]), int(ln[21:23]), int(ln[24:26])
                keep = False
                if h == 99:
                    continue
                t = pd.Timestamp(y, mo, d, h)
                if t0 <= t <= t1:
                    keep = True
                    lat = int(ln[55:62]) / 1e4 if ln[55:62].strip() not in ("", "-999999") else np.nan
                    lon = int(ln[63:71]) / 1e4 if ln[63:71].strip() not in ("", "-9999999") else np.nan
                    hdr = (t, lat, lon)
            elif keep:
                def f(a, b, s=1.0):
                    v = int(ln[a:b])
                    return np.nan if v in (-9999, -8888, -9999.0) else v / s
                rows.append((hdr[0], hdr[1], hdr[2], f(9, 15, 100.0), f(16, 21), f(22, 27, 10.0), f(28, 33, 10.0),
                             f(34, 39, 10.0), f(40, 45), f(46, 51, 10.0)))
    df = pd.DataFrame(rows, columns=["launch_utc", "lat", "lon", "p_hpa", "gph_m", "t_c", "rh_pct", "dpdp_c",
                                     "wdir", "wspd_ms"])
    df.insert(1, "gpst_nominal", _gpst(df["launch_utc"]))
    # many GTS-derived soundings carry only dew-point depression: derive RH (water) when RH is missing
    rh_dp = 100.0 * _es_water_hpa(df.t_c - df.dpdp_c) / _es_water_hpa(df.t_c)
    df["rh_pct"] = df.rh_pct.fillna(rh_dp.clip(0, 100))
    return df


def _es_water_hpa(t_c):
    """Saturation vapour pressure over water (Magnus-Tetens, Alduchov & Eskridge 1996), hPa."""
    return 6.1094 * np.exp(17.625 * t_c / (t_c + 243.04))


def pwv_mm(profile: pd.DataFrame, p_top_hpa: float = 300.0) -> dict:
    """PWV (mm) = 1/(g rho_w) * integral q dp, q from T, RH (water, 0 %RH assumed above last valid RH).

    ``profile`` = one sounding (p_hpa, t_c, rh_pct). Integrates from the lowest level to ``p_top_hpa``
    (trapezoid in p; q is negligible above 300 hPa, <1 % of total) using only levels with valid p,T,RH.
    Returns {pwv_mm, p_sfc_hpa, p_last_hpa, n_levels, gap_max_hpa}."""
    d = profile.dropna(subset=["p_hpa", "t_c", "rh_pct"]).sort_values("p_hpa", ascending=False)
    d = d[d.p_hpa >= p_top_hpa]
    if len(d) < 5:
        return dict(pwv_mm=np.nan, p_sfc_hpa=np.nan, p_last_hpa=np.nan, n_levels=len(d), gap_max_hpa=np.nan)
    e = d.rh_pct.to_numpy() / 100.0 * _es_water_hpa(d.t_c.to_numpy())
    p = d.p_hpa.to_numpy()
    q = 0.622 * e / (p - 0.378 * e)  # kg/kg
    pwv = np.trapezoid(q, -p * 100.0) / G  # kg m-2 == mm
    return dict(pwv_mm=float(pwv), p_sfc_hpa=float(p[0]), p_last_hpa=float(p[-1]), n_levels=len(p),
                gap_max_hpa=float(np.max(-np.diff(p))))


def pwv_table(df: pd.DataFrame) -> pd.DataFrame:
    """PWV per sounding from ``load_igra2`` output: [launch_utc, gpst_nominal, lat, lon, pwv_mm, p_sfc_hpa, ...]."""
    out = []
    for (t, g), s in df.groupby(["launch_utc", "gpst_nominal"]):
        r = pwv_mm(s); r.update(launch_utc=t, gpst_nominal=g, lat=s.lat.iloc[0], lon=s.lon.iloc[0])
        out.append(r)
    return pd.DataFrame(out)[["launch_utc", "gpst_nominal", "lat", "lon", "pwv_mm", "p_sfc_hpa", "p_last_hpa",
                              "n_levels", "gap_max_hpa"]]
