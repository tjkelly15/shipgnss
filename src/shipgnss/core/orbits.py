"""Satellite states from broadcast ephemerides (IS-GPS-200 / Galileo OS-SIS-ICD / BeiDou ICD).

Interface shared with PreciseOrbit (core/precise.py):
    states(sat: array[str], t: array[gpst float]) -> SatStates(pos (N,3) m ECEF at signal time t,
                                                                clk (N,) s, valid (N,) bool)
All arrays are aligned to the inputs. Rows without a usable ephemeris have valid=False and NaNs.
Positions are in the ECEF frame *at time t* (callers apply the Sagnac/Earth-rotation correction
for the signal travel time themselves, see core/obsmodel.py).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import config

OMEGA_E_BDS = 7.2921150e-5   # CGCS2000 Earth rotation rate [rad/s] (BDS-SIS-ICD)
BDS_GEO = {f"C{p:02d}" for p in (1, 2, 3, 4, 5, 59, 60, 61, 62, 63)}


@dataclass
class SatStates:
    pos: np.ndarray
    clk: np.ndarray
    valid: np.ndarray
    vel: np.ndarray | None = None


def _wrap(dt):
    return (dt + 302400.0) % 604800.0 - 302400.0


class BroadcastOrbit:
    """Vectorized broadcast-ephemeris propagator for GPS, Galileo and BeiDou MEO/IGSO."""

    def __init__(self, nav: pd.DataFrame, max_age_s: float = 2 * 3600):
        nav = nav[nav["health"].fillna(0) == 0]
        nav = nav[~nav["sat"].isin(BDS_GEO)]
        # Galileo: the file mixes I/NAV (clock ref. E1/E5b) and F/NAV (clock ref. E1/E5a) records with
        # the same toc; mixing them makes the clock jump by ~BGD differences. Keep F/NAV (data-source
        # bit 1, matching our E1/E5a bands and the IGS/MGEX clock reference) where a satellite has it.
        gal = nav["sys"] == "E"
        fnav = gal & ((nav["f22"].fillna(0).astype(int) & 2) > 0)
        has_f = set(nav.loc[fnav, "sat"])
        nav = nav[~gal | fnav | ~nav["sat"].isin(has_f)]
        self.nav = nav.reset_index(drop=True)
        self.max_age_s = max_age_s
        self._by_sat = {s: g for s, g in self.nav.groupby("sat")}
        # toe as gpst for record selection: toc (gpst) is the reliable absolute epoch
        self._toc = {s: g["toc"].to_numpy() for s, g in self._by_sat.items()}

    def _select(self, sat: str, t: np.ndarray) -> np.ndarray | None:
        toc = self._toc.get(sat)
        if toc is None:
            return None
        if sat[0] in "EC":
            # Galileo/BeiDou records are valid from issue onward: never propagate backwards
            past = np.where(toc[None, :] <= t[:, None] + 60.0, toc[None, :], -np.inf)
            k = np.argmax(past, axis=1)
            ok = np.isfinite(past[np.arange(t.size), k]) & (t - toc[k] <= self.max_age_s)
        else:
            k = np.argmin(np.abs(t[:, None] - toc[None, :]), axis=1)
            ok = np.abs(t - toc[k]) <= self.max_age_s
        return np.where(ok, k, -1)

    def states(self, sat, t, with_velocity: bool = False) -> SatStates:
        sat = np.asarray(sat).astype(str)
        t = np.asarray(t, dtype=float)
        n = t.size
        pos = np.full((n, 3), np.nan)
        vel = np.full((n, 3), np.nan) if with_velocity else None
        clk = np.full(n, np.nan)
        for s in np.unique(sat):
            rows = np.where(sat == s)[0]
            k = self._select(s, t[rows])
            if k is None:
                continue
            good = k >= 0
            rows, k = rows[good], k[good]
            if rows.size == 0:
                continue
            p, c = self._propagate(self._by_sat[s].iloc[k], t[rows], s[0])
            pos[rows], clk[rows] = p, c
            if with_velocity:
                p2, _ = self._propagate(self._by_sat[s].iloc[k], t[rows] + 0.5, s[0])
                p1, _ = self._propagate(self._by_sat[s].iloc[k], t[rows] - 0.5, s[0])
                vel[rows] = p2 - p1
        return SatStates(pos, clk, np.isfinite(clk), vel)

    @staticmethod
    def _propagate(e: pd.DataFrame, t: np.ndarray, sysc: str):
        mu = config.MU[sysc]
        g = {c: e[c].to_numpy() for c in e.columns if c not in ("sat", "sys")}
        # system time of week: BeiDou ephemerides are in BDT (= GPST - 14 s)
        t_sys = t - 14.0 if sysc == "C" else t
        sow = t_sys % 604800.0
        a = g["sqrta"] ** 2
        tk = _wrap(sow - g["toe"])
        n = np.sqrt(mu / a ** 3) + g["dn"]
        m = g["m0"] + n * tk
        ecc = g["e"]
        ea = m.copy()
        for _ in range(12):
            ea = ea - (ea - ecc * np.sin(ea) - m) / (1 - ecc * np.cos(ea))
        nu = np.arctan2(np.sqrt(1 - ecc ** 2) * np.sin(ea), np.cos(ea) - ecc)
        phi = nu + g["omega"]
        s2, c2 = np.sin(2 * phi), np.cos(2 * phi)
        u = phi + g["cus"] * s2 + g["cuc"] * c2
        r = a * (1 - ecc * np.cos(ea)) + g["crs"] * s2 + g["crc"] * c2
        inc = g["i0"] + g["cis"] * s2 + g["cic"] * c2 + g["idot"] * tk
        xp, yp = r * np.cos(u), r * np.sin(u)
        # BeiDou ICD uses the CGCS2000 rate 7.2921150e-5 rad/s; with the WGS84 value the -w*toe term
        # rotates BeiDou orbits by ~0.7 urad about z (~20 m along/cross, ~3 m east in BeiDou-only SPP)
        we = OMEGA_E_BDS if sysc == "C" else config.OMEGA_E
        om = g["omega0"] + (g["omegadot"] - we) * tk - we * g["toe"]
        pos = np.stack([xp * np.cos(om) - yp * np.cos(inc) * np.sin(om),
                        xp * np.sin(om) + yp * np.cos(inc) * np.cos(om),
                        yp * np.sin(inc)], axis=1)
        dtc = _wrap(t - g["toc"])
        clk = (g["af0"] + g["af1"] * dtc + g["af2"] * dtc ** 2
               + config.F_REL * ecc * g["sqrta"] * np.sin(ea))
        return pos, clk
