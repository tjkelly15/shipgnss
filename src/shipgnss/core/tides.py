"""Solid Earth tide (simplified IERS 2010 step 1) and low-precision Moon position.

``solid_tide(xyz, gpst)`` returns the station displacement [m, ECEF] caused by the degree-2 body tide
of the Sun and the Moon (IERS Conventions 2010, eq. 7.5, in-phase part with the latitude-dependent
nominal Love/Shida numbers h2 = 0.6078 - 0.0006 (3 sin^2 phi - 1)/2, l2 = 0.0847 + 0.0002 (...)/2).
Not modelled: degree-3 terms (< 2 mm), the out-of-phase / frequency-dependent step-2 corrections
(K1 band, up to ~13 mm radial at mid latitudes, mostly diurnal), pole tide (< 1 cm, slow), ocean
and atmospheric loading. The permanent tide is NOT removed, so positions corrected with this
displacement are in the "conventional tide free" system used by IGS/EPN SINEX coordinates.

Sun: ``antex.sun_position_ecef`` (~0.01 deg). Moon: Montenbruck & Gill (2000) Sect. 3.3.2 series
(~few arcmin, ~0.1 % in distance) rotated with GMST (no precession/nutation/polar motion): the
displacement error from these approximations is < 1 mm.
"""
from __future__ import annotations

import numpy as np

from .antex import sun_position_ecef

GM_RATIO_MOON = 0.0123000371        # GM_moon / GM_earth
GM_RATIO_SUN = 332946.0482          # GM_sun / GM_earth
R_EARTH = 6378136.6


def moon_position_ecef(gpst) -> np.ndarray:
    """Low-precision geocentric Moon position (N,3) [m] in ECEF."""
    t = np.atleast_1d(np.asarray(gpst, float))
    jd_utc = 2444244.5 + (t - 18.0) / 86400.0
    n = jd_utc - 2451545.0
    T = (n + 69.184 / 86400.0) / 36525.0                           # TT centuries (approx.)
    d2r = np.pi / 180.0
    L0 = 218.31617 + 481267.88088 * T - 1.3972 * T
    lm = (134.96292 + 477198.86753 * T) * d2r
    ls = (357.52543 + 35999.04944 * T) * d2r
    F = (93.27283 + 483202.01873 * T) * d2r
    D = (297.85027 + 445267.11135 * T) * d2r
    lam = L0 + (22640 * np.sin(lm) + 769 * np.sin(2 * lm) - 4586 * np.sin(lm - 2 * D)
                + 2370 * np.sin(2 * D) - 668 * np.sin(ls) - 412 * np.sin(2 * F)
                - 212 * np.sin(2 * lm - 2 * D) - 206 * np.sin(lm + ls - 2 * D)
                + 192 * np.sin(lm + 2 * D) - 165 * np.sin(ls - 2 * D) + 148 * np.sin(lm - ls)
                - 125 * np.sin(D) - 110 * np.sin(lm + ls) - 55 * np.sin(2 * F - 2 * D)) / 3600.0
    beta = (18520 * np.sin(F + (lam - L0) * d2r + (412 * np.sin(2 * F) + 541 * np.sin(ls)) / 3600 * d2r)
            - 526 * np.sin(F - 2 * D) + 44 * np.sin(lm + F - 2 * D) - 31 * np.sin(-lm + F - 2 * D)
            - 25 * np.sin(-2 * lm + F) - 23 * np.sin(ls + F - 2 * D) + 21 * np.sin(-lm + F)
            + 11 * np.sin(-ls + F - 2 * D)) / 3600.0
    r = (385000.0 - 20905 * np.cos(lm) - 3699 * np.cos(2 * D - lm) - 2956 * np.cos(2 * D)
         - 570 * np.cos(2 * lm) + 246 * np.cos(2 * lm - 2 * D) - 205 * np.cos(ls - 2 * D)
         - 171 * np.cos(lm + 2 * D) - 152 * np.cos(lm + ls - 2 * D)) * 1000.0
    lam, beta = lam * d2r, beta * d2r
    ecl = np.stack([r * np.cos(beta) * np.cos(lam), r * np.cos(beta) * np.sin(lam), r * np.sin(beta)], 1)
    eps = 23.43929111 * d2r
    ce, se = np.cos(eps), np.sin(eps)
    eq = np.stack([ecl[:, 0], ce * ecl[:, 1] - se * ecl[:, 2], se * ecl[:, 1] + ce * ecl[:, 2]], 1)
    gmst = np.radians((280.46061837 + 360.98564736629 * n) % 360)
    c, s = np.cos(gmst), np.sin(gmst)
    return np.stack([c * eq[:, 0] + s * eq[:, 1], -s * eq[:, 0] + c * eq[:, 1], eq[:, 2]], 1)


def solid_tide(xyz, gpst) -> np.ndarray:
    """Degree-2 solid Earth tide displacement (N,3) [m, ECEF] at station(s) xyz (3,) or (N,3)."""
    t = np.atleast_1d(np.asarray(gpst, float))
    x = np.broadcast_to(np.asarray(xyz, float), (t.size, 3))
    rn = np.linalg.norm(x, axis=1)
    rhat = x / rn[:, None]
    sinphi = rhat[:, 2]
    p2 = (3 * sinphi ** 2 - 1) / 2
    h2 = 0.6078 - 0.0006 * p2
    l2 = 0.0847 + 0.0002 * p2
    out = np.zeros((t.size, 3))
    for body, ratio in ((sun_position_ecef(t), GM_RATIO_SUN), (moon_position_ecef(t), GM_RATIO_MOON)):
        rj = np.linalg.norm(body, axis=1)
        bhat = body / rj[:, None]
        sc = np.einsum("ij,ij->i", bhat, rhat)
        k = ratio * R_EARTH ** 4 / rj ** 3
        out += k[:, None] * (h2[:, None] * rhat * (1.5 * sc ** 2 - 0.5)[:, None]
                             + 3 * l2[:, None] * sc[:, None] * (bhat - sc[:, None] * rhat))
    return out
