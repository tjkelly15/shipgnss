"""ERA5 reanalysis at arbitrary (time, lat, lon) points via the public ARCO-ERA5 Zarr store (no login).

Source: gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3 (Google Public Datasets,
anonymous read). ERA5 = ECMWF/Copernicus C3S, hourly, 0.25 deg grid (wave variables are native 0.5 deg
interpolated to the 0.25 deg grid; ocean-only, NaN over land).
Time standard: UTC (store) -> converted to ``gpst`` (UTC + 18 s). Values are instantaneous at the full hour.

Units: tcwv kg m-2 (= mm PWV), sp Pa, t2m K, swh m, mwp s, pp1d s (peak period), zsfc m (ERA5 model orography).
CAUTION: near steep coasts (Trieste: Karst plateau) the 0.25 deg model surface is far above the sea (zsfc ~ 250 m at the
berth), so sp and tcwv refer to that height. Use ``height_correct`` to move them to the antenna height.
Heights/datum: no height variables here (sp/t2m refer to the ERA5 model surface, not the ship antenna).
Interpolation: bilinear in space (NaN-aware: wave fields fall back to the nearest valid ocean cell weights),
linear in time. Errors: tcwv ~1-2 mm RMS vs GNSS/radiosonde at mid-latitudes (larger in the tropics);
swh bias ~ +-0.2-0.3 m (underestimates extremes), see README.md.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from shipgnss.timeutil import GPS_EPOCH, LEAP_SECONDS

STORE = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
VARS = {
    "tcwv": "total_column_water_vapour",
    "sp": "surface_pressure",
    "t2m": "2m_temperature",
    "swh": "significant_height_of_combined_wind_waves_and_swell",
    "mwp": "mean_wave_period",
    "pp1d": "peak_wave_period",
    "siconc": "sea_ice_cover",  # fraction 0-1 (NaN over land)
    "zsfc": "geopotential_at_surface",  # m2 s-2 -> divided by g below: model orography height (m)
}
_ds = None
WAVE = ("swh", "mwp", "pp1d")
NN = 6  # cells searched for nearest ocean cell when the point lies on a land-masked wave cell


def _nearest_valid(f, off, ii, jj):
    """Nearest finite cell within +-NN cells (wave fields are NaN over land / narrow bays)."""
    offs = sorted(((di, dj) for di in range(-NN, NN + 1) for dj in range(-NN, NN + 1)), key=lambda d: d[0] ** 2 + d[1] ** 2)
    out = np.full(len(ii), np.nan)
    for di, dj in offs:
        a = np.clip(ii - off + di, 0, f.shape[0] - 1)
        v = f[a, (jj + dj) % 1440]
        m = np.isnan(out) & np.isfinite(v)
        out[m] = v[m]
        if not np.isnan(out).any():
            break
    return out


def _open():
    global _ds
    if _ds is None:
        import xarray as xr
        _ds = xr.open_zarr(STORE, chunks=None, storage_options={"token": "anon"})
    return _ds


def _gpst_to_ns(gpst):
    return (np.asarray(gpst, float) - LEAP_SECONDS)


def extract_era5(gpst, lat, lon, variables=("tcwv", "sp", "t2m", "swh", "mwp", "pp1d", "zsfc")) -> pd.DataFrame:
    """ERA5 variables at points. ``gpst`` (s), ``lat``/``lon`` deg (scalars or equal-length arrays; lon any range).

    Returns DataFrame [gpst, lat, lon, <variables>] (units in module docstring)."""
    gpst, lat, lon = np.broadcast_arrays(np.atleast_1d(np.asarray(gpst, float)),
                                         np.atleast_1d(np.asarray(lat, float)),
                                         np.atleast_1d(np.asarray(lon, float)))
    ds = _open()
    epoch = np.datetime64(GPS_EPOCH, "s")
    t_utc = epoch + np.round(gpst - LEAP_SECONDS).astype("int64").astype("timedelta64[s]")
    hours = t_utc.astype("datetime64[h]")
    h0 = hours
    frac = (t_utc - h0).astype("timedelta64[s]").astype(float) / 3600.0
    lon360 = np.mod(lon, 360.0)
    # grid indices (lat descending 90..-90, lon 0..359.75)
    fi = (90.0 - lat) / 0.25
    i0 = np.clip(np.floor(fi).astype(int), 0, 719); wi = fi - i0
    fj = lon360 / 0.25
    j0 = np.floor(fj).astype(int); wj = fj - j0
    j1 = (j0 + 1) % 1440
    j0 = j0 % 1440
    out = {v: np.full(gpst.shape, np.nan) for v in variables}
    uh = np.unique(np.concatenate([h0, h0 + np.timedelta64(1, "h")]))
    tidx = {h: k for k, h in enumerate(uh)}
    for v in variables:
        da = ds[VARS[v]]
        # one fetch per unique hour (chunk = one global field); cache arrays of only needed cells
        cell = {}
        times = ds.time.values

        def fetch(h):
            ti = int(np.searchsorted(times, h))
            sel = (h0 == h) | (h0 + np.timedelta64(1, "h") == h)
            lo = max(int(i0[sel].min()) - NN, 0)
            hi = min(int(i0[sel].max()) + 2 + NN, 721)
            return h, (np.asarray(da.isel(time=ti, latitude=slice(lo, hi)).values), lo)
        with ThreadPoolExecutor(8) as ex:
            cell = dict(ex.map(fetch, uh))
        def samp(h, sel):
            f, off = cell[h]
            a, b = i0[sel] - off, np.minimum(i0[sel] + 1, 720) - off
            w_i, w_j = wi[sel], wj[sel]
            vals = np.stack([f[a, j0[sel]], f[a, j1[sel]], f[b, j0[sel]], f[b, j1[sel]]])
            ws = np.stack([(1 - w_i) * (1 - w_j), (1 - w_i) * w_j, w_i * (1 - w_j), w_i * w_j])
            ok = np.isfinite(vals)
            num = np.where(ok, vals * ws, 0).sum(0); den = np.where(ok, ws, 0).sum(0)
            r = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
            bad = np.where(~np.isfinite(r))[0]
            if bad.size and v in WAVE:
                r[bad] = _nearest_valid(f, off, i0[sel][bad], np.rint(fj[sel][bad]).astype(int) % 1440)
            return r
        res = np.full(gpst.shape, np.nan)
        for h in np.unique(h0):
            sel = h0 == h
            va = samp(h, sel)
            vb = samp(h + np.timedelta64(1, "h"), sel)
            res[sel] = (1 - frac[sel]) * va + frac[sel] * vb
        out[v] = res
    if "zsfc" in out:
        out["zsfc"] = out["zsfc"] / 9.80665
    df = pd.DataFrame({"gpst": gpst, "lat": lat, "lon": lon, **out})
    return df


def extract_era5_box_hourly(start_utc, end_utc, lat, lon, **kw) -> pd.DataFrame:
    """Hourly series at a fixed point between two UTC timestamps (inclusive)."""
    t = pd.date_range(start_utc, end_utc, freq="1h")
    gpst = (t - pd.Timestamp(GPS_EPOCH)).total_seconds().to_numpy() + LEAP_SECONDS
    df = extract_era5(gpst, np.full(len(t), lat), np.full(len(t), lon), **kw)
    df.insert(0, "utc", t)
    return df


def height_correct(tcwv, sp, t2m, zsfc, z_target, h_wv=2000.0):
    """Move ERA5 surface values from model orography ``zsfc`` to ``z_target`` (m AMSL).

    sp: hypsometric with mean layer T = t2m - 0.0065*dz/2 (hPa-level accuracy ~1 hPa for |dz|<500 m).
    tcwv: exp-scaled water-vapour column, scale height ``h_wv`` (m) - approximate (+-1-2 mm), prefer radiosonde/GNSS."""
    dz = np.asarray(z_target, float) - np.asarray(zsfc, float)
    tm = np.asarray(t2m, float) - 0.0065 * dz / 2.0
    sp_new = np.asarray(sp, float) * np.exp(-9.80665 * dz / (287.05 * tm))
    tcwv_new = np.asarray(tcwv, float) * np.exp(-dz / h_wv)
    return tcwv_new, sp_new
