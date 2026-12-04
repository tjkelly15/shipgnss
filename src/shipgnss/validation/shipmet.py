"""R/V Laura Bassi on-board weather station (Vaisala WXT536), 1-min record published by OGS (no login).

Source: OGS near-real-time portal https://laurabassi.ogs.it (``lb_plot.html`` -> "Export"), served by the public
JSON endpoint ``https://laurabassi.ogs.it/lb_history.php?from=<UTC>&to=<UTC>&var=<path>&age=<path>&max_age=<s>``
(the same query the portal's plot/CSV export issues; no account). Variables (``lb_config.json``):
``wxt536,press`` [hPa], ``wxt536,temp`` [degC], ``wxt536,rh`` [%], ``wxt536,rel_wind,avg_ms`` [m/s, relative to
the ship]. Each row carries the ship position (OGS single-frequency L1 GPS, ``best_gps``) and a UTC time stamp.
``age``/``max_age`` drop rows whose WXT telegram is older than ``max_age`` s (the database keeps writing the last
value when the sensor stops: 2025-09-26 08:10 - 2025-09-29 is such a frozen stretch, age up to 2.6e5 s).

Conventions (checked in ``scripts/s4_ws_shipmet.py``):
* Time: UTC (the portal export labels the column ``UTC_TIME``; the live ``json/lb_data.json`` stamp matches the
  server's HTTP Date to ~10 s). Rows are written every ~60 s at hh:mm:07-12. Converted here to ``gpst`` = UTC + 18 s.
* Pressure: the WXT536 NMEA ``$WIXDR ... P,<value>,H,0`` field, i.e. the barometer reading in hPa (``H`` = hPa)
  at the sensor (station pressure, QFE-like). The WXT536 has no sea-level (QNH) reduction setting, and no
  reduction is applied by the portal (the live JSON ``press`` equals the raw XDR value). Treated as STATION
  pressure at ``BARO_HEIGHT_M``.
* Sensor height: NOT published (no OGS/ESSD metadata seen for the WXT mount). A-priori value: the GNSS antenna
  height, ``BARO_HEIGHT_M`` = 16.5 m above the design waterline (antenna height from the ESSD AC1 reply), with
  +-10 m uncertainty (+-1.2 hPa, +-2.8 mm ZHD, +-0.45 mm PWV). The ERA5-implied height is reported as a check.
* Known errors: WXT536 barometer accuracy +-0.5 hPa (0-30 degC), +-1 hPa (-52..60 degC) (Vaisala spec);
  no static-pressure head, so wind/ship-motion dynamic pressure (0.5 rho v^2 = 1.4 hPa at 15 m/s relative wind)
  and exhaust/superstructure flow can bias it; values are quantised to 0.1 hPa.
"""
from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from shipgnss import config
from shipgnss.timeutil import GPS_EPOCH, LEAP_SECONDS

URL = "https://laurabassi.ogs.it/lb_history.php"
PORTAL = "https://laurabassi.ogs.it/lb_plot.html"
RAW = config.RAW / "shipmet"
VARS = {"p_hpa": "wxt536,press", "t_c": "wxt536,temp", "rh": "wxt536,rh", "wind_rel_ms": "wxt536,rel_wind,avg_ms"}
AGE_PATH, MAX_AGE_S = "wxt536,age", 150
SENSOR = "Vaisala WXT536 (OGS R/V Laura Bassi)"
PRESSURE_KIND = "station"          # station pressure at the sensor, not reduced to sea level
BARO_HEIGHT_M = 16.5               # a priori: = antenna height above design waterline (WXT mount not published)
BARO_HEIGHT_SIGMA_M = 10.0
ANTENNA_HEIGHT_M = 16.5            # ARP above design waterline (ESSD AC1 reply to R1.5)
_UA = {"User-Agent": "shipgnss-research/0.1 (python-requests)"}


def _gpst(utc) -> np.ndarray:
    d = pd.DatetimeIndex(utc) - pd.Timestamp(GPS_EPOCH)
    return np.asarray(d.total_seconds(), float) + LEAP_SECONDS


def chunk_path(var: str, start: str, end: str) -> Path:
    tag = var.replace(",", "_")
    return RAW / f"lb_{tag}_{pd.Timestamp(start):%Y%m%dT%H%M}_{pd.Timestamp(end):%Y%m%dT%H%M}.json.gz"


def fetch_chunk(var: str, start: str, end: str, timeout: float = 300.0, retries: int = 3) -> Path:
    """Download one variable between UTC ``start`` and ``end`` (raw JSON, gzipped) unless cached."""
    import requests
    RAW.mkdir(parents=True, exist_ok=True)
    f = chunk_path(var, start, end)
    if f.exists():
        return f
    params = {"from": f"{pd.Timestamp(start):%Y-%m-%d %H:%M:%S}", "to": f"{pd.Timestamp(end):%Y-%m-%d %H:%M:%S}",
              "var": var, "age": AGE_PATH, "max_age": str(MAX_AGE_S)}
    for k in range(retries):
        try:
            r = requests.get(URL, params=params, timeout=timeout, headers=_UA)
            r.raise_for_status()
            json.loads(r.text)                       # must parse
            f.write_bytes(gzip.compress(r.content))
            return f
        except Exception:
            if k == retries - 1:
                raise
            time.sleep(10 * (k + 1))
    return f


def parse_records(obj: dict, name: str) -> pd.DataFrame:
    """lb_history.php JSON -> DataFrame [utc, lat, lon, <name>] (floats; unparsable values -> NaN)."""
    r = obj.get("result") or []
    if not r:
        return pd.DataFrame(columns=["utc", "lat", "lon", name])
    d = pd.DataFrame(r)
    out = pd.DataFrame({"utc": pd.to_datetime(d["time"], format="%Y-%m-%d %H:%M:%S"),
                        "lat": pd.to_numeric(d["lat"], errors="coerce"),
                        "lon": pd.to_numeric(d["lon"], errors="coerce"),
                        name: pd.to_numeric(d["val"], errors="coerce")})
    return out


def load_shipmet(files: dict | None = None, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """1-min WXT536 record. ``files`` maps column name -> list of raw chunk files (default: all in RAW).

    Returns columns utc, gpst, lat, lon, p_hpa, t_c, rh, wind_rel_ms (missing variables NaN), sorted, one row
    per time stamp. Plausibility limits (as the OGS portal): p 900-1100 hPa, T -40..50 degC, RH 0-100 %."""
    if files is None:
        files = {k: sorted(RAW.glob(f"lb_{v.replace(',', '_')}_*.json.gz")) for k, v in VARS.items()}
    frames = []
    for name, fl in files.items():
        parts = [parse_records(json.loads(gzip.decompress(Path(f).read_bytes())), name) for f in fl]
        parts = [p for p in parts if len(p)]
        if not parts:
            continue
        d = pd.concat(parts, ignore_index=True).drop_duplicates("utc").set_index("utc")
        frames.append(d)
    if not frames:
        return pd.DataFrame(columns=["utc", "gpst", "lat", "lon", *VARS])
    base = frames[0][["lat", "lon"]]
    for d in frames[1:]:
        base = base.combine_first(d[["lat", "lon"]])
    out = base.copy()
    for d in frames:
        name = next(c for c in d.columns if c not in ("lat", "lon"))
        out[name] = d[name]
    out = out.sort_index()
    for c in VARS:
        if c not in out:
            out[c] = np.nan
    lim = {"p_hpa": (900, 1100), "t_c": (-40, 50), "rh": (0, 100), "wind_rel_ms": (0, 80)}
    for c, (lo, hi) in lim.items():
        out.loc[(out[c] < lo) | (out[c] > hi), c] = np.nan
    out = out.reset_index().rename(columns={"index": "utc"})
    if start is not None:
        out = out[out["utc"] >= pd.Timestamp(start)]
    if end is not None:
        out = out[out["utc"] < pd.Timestamp(end)]
    out.insert(1, "gpst", _gpst(out["utc"]))
    return out.reset_index(drop=True)


def pressure_to_height(p_hpa, t_c, z_from, z_to, lapse: float = 0.0065):
    """Hypsometric move of a pressure from height z_from to z_to [m] with the layer-mean temperature
    T = t + 273.15 - lapse * dz / 2 (t measured at z_from). Returns hPa."""
    dz = np.asarray(z_to, float) - np.asarray(z_from, float)
    tm = np.asarray(t_c, float) + 273.15 - lapse * dz / 2.0
    return np.asarray(p_hpa, float) * np.exp(-9.80665 * dz / (287.05 * tm))


def bin_means(met: pd.DataFrame, centres_gpst, half_width_s: float = 1800.0, min_count: int = 1,
              cols=("p_hpa", "t_c", "rh", "wind_rel_ms")) -> pd.DataFrame:
    """Means of the 1-min record in [c - w, c + w) around each centre (gpst). Adds n_met (rows with pressure)."""
    c = np.asarray(centres_gpst, float)
    t = met["gpst"].to_numpy(float)
    o = np.argsort(t)
    t = t[o]
    lo = np.searchsorted(t, c - half_width_s, side="left")
    hi = np.searchsorted(t, c + half_width_s, side="left")
    out = {"gpst": c}
    pv = met["p_hpa"].to_numpy(float)[o]
    okp = np.isfinite(pv)
    cs_n = np.concatenate([[0], np.cumsum(okp)])
    out["n_met"] = cs_n[hi] - cs_n[lo]
    for col in cols:
        v = met[col].to_numpy(float)[o]
        ok = np.isfinite(v)
        cs = np.concatenate([[0.0], np.cumsum(np.where(ok, v, 0.0))])
        cn = np.concatenate([[0], np.cumsum(ok)])
        n = cn[hi] - cn[lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[col] = np.where(n >= min_count, (cs[hi] - cs[lo]) / np.maximum(n, 1), np.nan)
    return pd.DataFrame(out)


__all__ = [
    "ANTENNA_HEIGHT_M",
    "BARO_HEIGHT_M",
    "BARO_HEIGHT_SIGMA_M",
    "PORTAL",
    "PRESSURE_KIND",
    "SENSOR",
    "URL",
    "VARS",
    "bin_means",
    "chunk_path",
    "fetch_chunk",
    "load_shipmet",
    "parse_records",
    "pressure_to_height",
]
