"""Tropospheric delay models (all vectorized; angles in degrees, heights ellipsoidal metres).

Models
------
* ``gpt_pressure_temperature`` - NOT the full GPT/GPT2w grid model. A latitude/season-agnostic
  standard atmosphere (as used by RTKLIB's ``tropmodel``):
      P = 1013.25 (1 - 2.2557e-5 h)^5.2568  [hPa]
      T = 15 - 6.5e-3 h + 273.15            [K]
      e = RH * 6.108 exp((17.15 T - 4684)/(T - 38.45))  [hPa],  RH = 0.5 default
  with h clipped to >= 0 (sea level for ship antennas with h ~ 0-60 m). Expect pressure errors of
  ~10-20 hPa (ZHD 2-5 cm) and wet-delay errors of decimetres: it is a baseline, not a reference.
* ``saastamoinen_zhd`` - Saastamoinen (1972) / Davis et al. (1985) zenith hydrostatic delay
      ZHD = 0.0022768 P / (1 - 0.00266 cos 2phi - 0.00028 h_km)  [m]
* ``zwd_standard`` - Saastamoinen zenith wet delay  ZWD = 0.002277 (1255/T + 0.05) e  [m]
* ``niell_mapping`` - Niell (1996) hydrostatic (with height correction) and wet mapping functions,
  coefficient tables from Niell, J. Geophys. Res. 101(B2), 3227-3246, Table 3/4.
"""
from __future__ import annotations

import numpy as np

# Niell (1996) tables at latitudes 15, 30, 45, 60, 75 deg
_LATS = np.array([15.0, 30.0, 45.0, 60.0, 75.0])
_DRY_AVG = np.array([
    [1.2769934e-3, 2.9153695e-3, 62.610505e-3],
    [1.2683230e-3, 2.9152299e-3, 62.837393e-3],
    [1.2465397e-3, 2.9288445e-3, 63.721774e-3],
    [1.2196049e-3, 2.9022565e-3, 63.824265e-3],
    [1.2045996e-3, 2.9024912e-3, 64.258455e-3]])
_DRY_AMP = np.array([
    [0.0, 0.0, 0.0],
    [1.2709626e-5, 2.1414979e-5, 9.0128400e-5],
    [2.6523662e-5, 3.0160779e-5, 4.3497037e-5],
    [3.4000452e-5, 7.2562722e-5, 84.795348e-5],
    [4.1202191e-5, 11.723375e-5, 170.37206e-5]])
_WET = np.array([
    [5.8021897e-4, 1.4275268e-3, 4.3472961e-2],
    [5.6794847e-4, 1.5138625e-3, 4.6729510e-2],
    [5.8118019e-4, 1.4572752e-3, 4.3908931e-2],
    [5.9727542e-4, 1.5007428e-3, 4.4626982e-2],
    [6.1641693e-4, 1.7599082e-3, 5.4736038e-2]])
_HT = (2.53e-5, 5.49e-3, 1.14e-3)


def _marini(sin_e, a, b, c):
    """Continued-fraction mapping normalised to 1 at zenith (Herring 1992 form)."""
    return (1 + a / (1 + b / (1 + c))) / (sin_e + a / (sin_e + b / (sin_e + c)))


def _interp_lat(table, alat):
    return np.stack([np.interp(alat, _LATS, table[:, k]) for k in range(3)], axis=0)


def niell_mapping(el_deg, lat_deg, h_m, doy):
    """Niell (1996) mapping functions. Returns (m_dry, m_wet), broadcast over the inputs.

    el_deg: elevation; lat_deg: geodetic latitude; h_m: ellipsoidal height [m] (the published
    correction uses height above sea level; the ~45 m geoid difference is negligible: <1e-4 at 5 deg);
    doy: day of year (fractional ok). Southern hemisphere: phase shifted by half a year.
    """
    el = np.radians(np.asarray(el_deg, float))
    lat = np.asarray(lat_deg, float)
    h = np.asarray(h_m, float)
    doy = np.asarray(doy, float)
    sin_e = np.sin(el)
    alat = np.abs(lat)
    doy_adj = np.where(lat < 0, doy + 365.25 / 2, doy)
    cosd = np.cos(2 * np.pi * (doy_adj - 28.0) / 365.25)
    avg = _interp_lat(_DRY_AVG, alat)
    amp = _interp_lat(_DRY_AMP, alat)
    a, b, c = avg - amp * cosd
    m_dry = _marini(sin_e, a, b, c)
    dm = (1.0 / sin_e - _marini(sin_e, *_HT)) * (h / 1000.0)
    m_dry = m_dry + dm
    aw, bw, cw = _interp_lat(_WET, alat)
    m_wet = _marini(sin_e, aw, bw, cw)
    return m_dry, m_wet


def gpt_pressure_temperature(lat_deg, lon_deg, h_m, doy=None, rh: float = 0.5):
    """Standard-atmosphere meteo at the antenna: returns (P [hPa], T [K], e [hPa]).

    lat/lon/doy are accepted for API compatibility with GPT-type models but unused (documented
    simplification, see module docstring).
    """
    # h_m is ellipsoidal (package convention); the standard atmosphere needs height above sea level
    # (REVIEW_S1 #5: using h_ell made ZHD ~12 mm too small at Trieste, N = 45 m). With lon_deg=None the
    # caller has no position, and h_m is used as given.
    h = np.asarray(h_m, float)
    if lon_deg is not None:
        try:
            from .geoid import orthometric
            h = orthometric(lat_deg, lon_deg, h)
        except Exception:  # offline: fall back to ellipsoidal height (bias ~ N/8 km * ZHD)
            pass
    h = np.clip(h, -400.0, 9000.0)
    p = 1013.25 * (1 - 2.2557e-5 * h) ** 5.2568
    t = 15.0 - 6.5e-3 * h + 273.15
    e = rh * 6.108 * np.exp((17.15 * t - 4684.0) / (t - 38.45))
    return p, t, e


def saastamoinen_zhd(lat_deg, h_m, p_hpa):
    """Zenith hydrostatic delay [m] (Saastamoinen/Davis)."""
    lat = np.radians(np.asarray(lat_deg, float))
    hk = np.asarray(h_m, float) / 1000.0
    return 0.0022768 * np.asarray(p_hpa, float) / (1 - 0.00266 * np.cos(2 * lat) - 0.00028 * hk)


def zwd_standard(lat_deg, h_m, t_k=None, e_hpa=None, rh: float = 0.5, lon_deg=None):
    """Saastamoinen zenith wet delay [m]; meteo from the standard atmosphere if not given."""
    if t_k is None or e_hpa is None:
        _, t0, e0 = gpt_pressure_temperature(lat_deg, lon_deg, h_m, rh=rh)
        t_k = t0 if t_k is None else t_k
        e_hpa = e0 if e_hpa is None else e_hpa
    t_k = np.asarray(t_k, float)
    return 0.002277 * (1255.0 / t_k + 0.05) * np.asarray(e_hpa, float)


def slant_delay(el_deg, lat_deg, h_m, doy, mode: str = "dry+wet", lon_deg=None):
    """Total slant tropospheric delay [m] for mode in {"none", "dry", "dry+wet"} with the
    standard atmosphere + Saastamoinen + Niell. Returns (delay, zhd, zwd, m_dry, m_wet)."""
    el = np.asarray(el_deg, float)
    if mode == "none":
        z = np.zeros_like(el)
        return z, z, z, z, z
    p, t, e = gpt_pressure_temperature(lat_deg, lon_deg, h_m, doy)
    zhd = saastamoinen_zhd(lat_deg, h_m, p)
    md, mw = niell_mapping(np.clip(el, 1.0, 90.0), lat_deg, h_m, doy)
    if mode == "dry":
        zwd = np.zeros_like(zhd)
    elif mode == "dry+wet":
        zwd = zwd_standard(lat_deg, h_m, t, e)
    else:
        raise ValueError(f"unknown tropo mode {mode!r}")
    return zhd * md + zwd * mw, zhd, zwd, md, mw
