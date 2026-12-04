"""Land-GNSS references: EPN combined troposphere product (ZTD/IWV) and EPN daily SINEX station coordinates.

Sources (no login): BKG EUREF data centre https://igs.bkg.bund.de/root_ftp/EUREF/products/<GPSweek>/
  * ``EUR0OPSFIN_<yyyyddd>0000_07D_01H_TRO.TRO`` weekly FINAL combined troposphere (EPN analysis-centre combination,
    1 h sampling, epochs at hh:30). Columns TROTOT (total zenith delay, mm), STDDEV (mm), IWV (mm, from VMF met data),
    WMTEMP (weighted-mean temperature, K).
  * ``EUR0OPSSNX_<yyyyddd>0000_01D_01D_SOL.SNX`` daily final combined coordinates (ECEF m, ETRF2000/IGb20-aligned,
    epoch = mid-day).
Time standard: epochs are day-of-year + second-of-day in GPS-aligned UTC (difference 18 s is negligible vs 1 h sampling);
converted to ``gpst`` assuming GPS time labelling (the TRO header carries no time-system flag).
Datum/height: ZTD is the total zenith delay AT THE ANTENNA HEIGHT of the station (ellipsoidal height in SITE/ID).
Move to another height with ``ztd_to_height``. Errors: formal STDDEV ~2-6 mm ZTD (~0.4-1 mm IWV); EPN ZTD agree with
radiosonde/ERA5 at ~5-10 mm RMS (1-1.5 mm IWV).
"""
from __future__ import annotations

import gzip
import io
import re

import numpy as np
import pandas as pd

from shipgnss.timeutil import GPS_EPOCH, LEAP_SECONDS


def _open(path):
    return io.TextIOWrapper(gzip.open(path, "rb")) if str(path).endswith(".gz") else open(path)


def read_sites(path) -> pd.DataFrame:
    """SITE/ID block -> [site, domes, name, lon_deg, lat_deg, h_ell_m, h_geoid_m] (APPROX coordinates, EGM96 geoid)."""
    rows, on = [], False
    with _open(path) as fh:
        for ln in fh:
            if ln.startswith("+SITE/ID"): on = True; continue
            if ln.startswith("-SITE/ID"): break
            if on and not ln.startswith("*"):
                p = ln.split()
                lon, lat, h, hg = (float(x) for x in p[-4:])
                rows.append((p[0], p[2], " ".join(p[4:-4]), lon - 360 if lon > 180 else lon, lat, h, hg))
    return pd.DataFrame(rows, columns=["site", "domes", "name", "lon_deg", "lat_deg", "h_ell_m", "h_geoid_m"])


def load_epn_tro(paths, sites=None) -> pd.DataFrame:
    """Read EPN TRO file(s) -> DataFrame [gpst, site, ztd_mm, ztd_sigma_mm, iwv_mm, tm_k] (gpst epoch hh:30)."""
    out = []
    for path in np.atleast_1d(paths):
        on = False
        with _open(path) as fh:
            for ln in fh:
                if ln.startswith("+TROP/SOLUTION"): on = True; continue
                if ln.startswith("-TROP/SOLUTION"): break
                if not on or ln.startswith("*"): continue
                p = ln.split()
                if sites is not None and p[0][:4] not in sites and p[0] not in sites: continue
                y, d, s = (int(x) for x in p[1].split(":"))
                out.append((p[0], y, d, s, float(p[2]), float(p[3]), float(p[4]), float(p[6])))
    df = pd.DataFrame(out, columns=["site", "y", "doy", "sod", "ztd_mm", "ztd_sigma_mm", "iwv_mm", "tm_k"])
    t = pd.to_datetime(df.y.astype(str), format="%Y") + pd.to_timedelta(df.doy - 1, unit="D") + pd.to_timedelta(df.sod, unit="s")
    df.insert(0, "utc", t)
    df.insert(0, "gpst", (t - pd.Timestamp(GPS_EPOCH)).dt.total_seconds() + LEAP_SECONDS)
    return df.drop(columns=["y", "doy", "sod"]).sort_values(["site", "gpst"]).reset_index(drop=True)


def read_snx_xyz(path, sites) -> pd.DataFrame:
    """First SOLUTION/ESTIMATE block of a SINEX -> [site, x, y, z, sx, sy, sz] (m)."""
    want = {s[:4] for s in sites}
    vals, on = {}, False
    with _open(path) as fh:
        for ln in fh:
            if ln.startswith("+SOLUTION/ESTIMATE"): on = True; continue
            if ln.startswith("-SOLUTION/ESTIMATE"): break
            if on and not ln.startswith("*"):
                p = ln.split()
                if p[1] in ("STAX", "STAY", "STAZ") and p[2] in want:
                    vals.setdefault(p[2], {})[p[1][-1].lower()] = (float(p[8]), float(p[9]))
    rows = [(s, *(v[k][0] for k in "xyz"), *(v[k][1] for k in "xyz")) for s, v in vals.items() if len(v) == 3]
    return pd.DataFrame(rows, columns=["site", "x", "y", "z", "sx", "sy", "sz"])


def ztd_to_height(ztd_mm, h_from_m, h_to_m, p_hpa=None, lat_deg=45.0, wet_scale_m=2000.0):
    """Move a ZTD between heights (both ORTHOMETRIC, metres above the geoid).

    ZHD at h_from from Saastamoinen with pressure p_hpa (or the standard atmosphere), ZWD = ZTD - ZHD;
    ZHD scales with pressure (standard-atmosphere ratio), ZWD with an exponential wet scale height (~2 km).
    Returns ZTD (mm) at h_to_m. Fixes the earlier dry-only scaling (REVIEW_S1 #4)."""
    from ..core.tropo import saastamoinen_zhd

    h0, h1 = np.asarray(h_from_m, float), np.asarray(h_to_m, float)
    std = lambda h: 1013.25 * (1 - 2.2557e-5 * np.clip(h, -400, 9000)) ** 5.2568  # noqa: E731
    p0 = std(h0) if p_hpa is None else np.asarray(p_hpa, float)
    p1 = p0 * std(h1) / std(h0)
    zhd0 = saastamoinen_zhd(lat_deg, h0, p0) * 1000.0
    zhd1 = saastamoinen_zhd(lat_deg, h1, p1) * 1000.0
    zwd0 = np.asarray(ztd_mm, float) - zhd0
    return zhd1 + zwd0 * np.exp(-(h1 - h0) / wet_scale_m)
