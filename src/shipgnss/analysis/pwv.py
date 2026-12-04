"""Zenith wet delay -> precipitable water vapour (Bevis et al. 1992, 1994).

    PWV = Π · ZWD,   Π = 1e6 / (ρw · Rv · (k3/Tm + k2'))
with ρw = 1000 kg m^-3, Rv = 461.5 J kg^-1 K^-1, k2' = 22.1 K hPa^-1, k3 = 3.739e5 K^2 hPa^-1
(converted to SI below). Tm (weighted mean temperature) from Bevis: Tm = 70.2 + 0.72 Ts [K], or supplied
from a profile (radiosonde / ERA5). Π ≈ 0.15–0.16; errors in Tm of ±5 K change PWV by ~±2 %.
"""
from __future__ import annotations

import numpy as np

RHO_W = 1000.0
R_V = 461.5
K2P = 22.1e-2        # K/Pa  (22.1 K/hPa)
K3 = 3.739e3         # K^2/Pa (3.739e5 K^2/hPa)


def tm_bevis(ts_kelvin):
    return 70.2 + 0.72 * np.asarray(ts_kelvin, float)


def pi_factor(tm_kelvin):
    tm = np.asarray(tm_kelvin, float)
    return 1e6 / (RHO_W * R_V * (K3 / tm + K2P))   # refractivity constants carry 1e-6


def pwv_from_zwd(zwd_m, tm_kelvin):
    """ZWD [m] -> PWV [mm]."""
    return np.asarray(zwd_m, float) * pi_factor(tm_kelvin) * 1000.0


def tm_from_profile(p_hpa, t_k, e_hpa):
    """Weighted mean temperature from a profile: Tm = ∫(e/T)dz / ∫(e/T²)dz, integrated in pressure
    via hydrostatics (dz ∝ -dp/(ρg) ∝ -T dp / p)."""
    p, t, e = (np.asarray(v, float) for v in (p_hpa, t_k, e_hpa))
    o = np.argsort(p)[::-1]
    p, t, e = p[o], t[o], e[o]
    w = t / p                                   # dz ∝ (T/p) dp
    num = -np.trapezoid(e / t * w, p)
    den = -np.trapezoid(e / t ** 2 * w, p)
    return num / den
