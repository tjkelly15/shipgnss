"""Coordinate conversions (WGS84), all vectorized over rows."""
from __future__ import annotations

import numpy as np

from ..config import WGS84_A, WGS84_E2


def ecef2lla(xyz: np.ndarray):
    """(N,3) ECEF [m] -> (lat_deg, lon_deg, h_ell_m), each (N,)."""
    xyz = np.atleast_2d(np.asarray(xyz, dtype=float))
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1 - WGS84_E2))
    h = np.zeros_like(p)
    for _ in range(8):
        n = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)
        h = p / np.cos(lat) - n
        lat = np.arctan2(z, p * (1 - WGS84_E2 * n / (n + h)))
    return np.degrees(lat), np.degrees(lon), h


def lla2ecef(lat_deg, lon_deg, h):
    lat, lon = np.radians(np.asarray(lat_deg, float)), np.radians(np.asarray(lon_deg, float))
    h = np.asarray(h, float)
    n = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(lat) ** 2)
    return np.stack([(n + h) * np.cos(lat) * np.cos(lon),
                     (n + h) * np.cos(lat) * np.sin(lon),
                     (n * (1 - WGS84_E2) + h) * np.sin(lat)], axis=-1)


def enu_rotation(lat_deg, lon_deg) -> np.ndarray:
    """Rotation ECEF->ENU. Scalar inputs -> (3,3); arrays of N -> (N,3,3)."""
    la, lo = np.radians(np.asarray(lat_deg, float)), np.radians(np.asarray(lon_deg, float))
    sla, cla, slo, clo = np.sin(la), np.cos(la), np.sin(lo), np.cos(lo)
    z = np.zeros_like(la)
    r = np.stack([np.stack([-slo, clo, z], -1),
                  np.stack([-sla * clo, -sla * slo, cla], -1),
                  np.stack([cla * clo, cla * slo, sla], -1)], -2)
    return r


def azel(rx_ecef: np.ndarray, sat_ecef: np.ndarray):
    """Azimuth and elevation [deg] of satellites seen from receiver(s).

    rx_ecef: (3,) or (N,3); sat_ecef: (N,3). Returns az (N,), el (N,).
    """
    rx = np.atleast_2d(rx_ecef)
    sat = np.atleast_2d(sat_ecef)
    lat, lon, _ = ecef2lla(rx)
    rot = enu_rotation(lat, lon)               # (M,3,3)
    d = sat - rx
    enu = np.einsum("nij,nj->ni", np.broadcast_to(rot, (d.shape[0], 3, 3)), d)
    el = np.degrees(np.arctan2(enu[:, 2], np.hypot(enu[:, 0], enu[:, 1])))
    az = np.degrees(np.arctan2(enu[:, 0], enu[:, 1])) % 360.0
    return az, el


def ecef_to_enu_offsets(xyz: np.ndarray, ref: np.ndarray) -> np.ndarray:
    lat, lon, _ = ecef2lla(ref[None, :])
    return (np.atleast_2d(xyz) - ref) @ enu_rotation(lat[0], lon[0]).T
