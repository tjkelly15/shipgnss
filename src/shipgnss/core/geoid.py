"""Geoid undulation N (EGM96) so that orthometric height H = h_ellipsoidal - N.

Uses PROJ's EGM96 grid (fetched once from the PROJ CDN and cached by pyproj). Needed wherever a model
expects height above sea level (standard atmosphere, ZTD height reduction, tide-gauge ties).
Trieste berth: N = 45.46 m.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pyproj
from pyproj import Transformer


@lru_cache(maxsize=1)
def _transformer() -> Transformer:
    pyproj.network.set_network_enabled(True)
    return Transformer.from_crs("EPSG:4979", "EPSG:4326+5773", always_xy=True)


def undulation(lat_deg, lon_deg) -> np.ndarray:
    lat = np.atleast_1d(np.asarray(lat_deg, float))
    lon = np.atleast_1d(np.asarray(lon_deg, float))
    _, _, h_orth = _transformer().transform(lon, lat, np.zeros_like(lat))
    n = -np.asarray(h_orth, float)
    if np.any(~np.isfinite(n)):
        raise RuntimeError("EGM96 grid unavailable (PROJ network disabled?)")
    return n


def orthometric(lat_deg, lon_deg, h_ell) -> np.ndarray:
    return np.asarray(h_ell, float) - undulation(lat_deg, lon_deg)
