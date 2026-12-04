"""IGS ANTEX (igs20.atx) reader: satellite and receiver antenna phase-centre offsets (PCO).

Download: https://files.igs.org/pub/station/general/igs20.atx (open, no login) -> data/raw/igs/igs20.atx.
Parsed cache: data/cache/igs/igs20_atx.pkl.

* Satellite entries: TYPE / SERIAL NO with the PRN ("G01") in columns 21-40, a validity interval
  (VALID FROM / VALID UNTIL, GPS time) and per-frequency NORTH / EAST / UP values that, for satellites,
  are the PCO in the satellite body frame (x, y, z) [mm]. Frequency codes: G01 G02 G05, E01 E05 E06
  E07 E08, C01 C02 C05 C06 C07 C08 (RINEX 3 band numbers; BeiDou B1I = C02, B2a = C05).
* Receiver entries: antenna type + radome (columns 1-20), blank serial; NORTH/EAST/UP [mm] in the
  local frame (ARP -> mean phase centre). PCV (NOAZI/azimuth-dependent grids) are parsed as NOAZI only.

Band mapping used by this package: band "1" -> {G: G01, E: E01, C: C02}; band "5" -> {G: G05, E: E05,
C: C05}. Satellite PCOs are mm in the body frame (z towards Earth). ``sat_pco_ecef`` rotates them to
ECEF with the nominal yaw-steering attitude (Sun from a low-precision ephemeris; no eclipse-season
yaw manoeuvre models).
"""
from __future__ import annotations

import datetime as dt
import pickle
from pathlib import Path

import numpy as np
import requests

from .. import config
from ..timeutil import gpst_from_datetime

ATX_URL = "https://files.igs.org/pub/station/general/igs20.atx"
ATX_PATH = config.RAW / "igs" / "igs20.atx"
ATX_CACHE = config.CACHE / "igs" / "igs20_atx.pkl"
BAND_FREQ = {"1": {"G": "G01", "E": "E01", "C": "C02"}, "5": {"G": "G05", "E": "E05", "C": "C05"}}


def download_atx(url: str = ATX_URL, path: Path = ATX_PATH) -> Path:
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, timeout=(10, 600), headers={"User-Agent": "shipgnss-research/0.1"})
    r.raise_for_status()
    tmp = path.with_suffix(".part")
    tmp.write_bytes(r.content)
    tmp.replace(path)
    return path


def _t(ln: str) -> float:
    p = ln[:43].split()
    y, mo, d, h, mi = (int(v) for v in p[:5])
    sec = float(p[5]) if len(p) > 5 else 0.0
    return gpst_from_datetime(dt.datetime(y, mo, d, h, mi)) + sec


def parse_atx(path: Path) -> dict:
    """-> {"sat": {prn: [dict(type, svn, valid_from, valid_until, pco={freq: (3,) mm})]},
            "rcv": {"TYPE RADOME": dict(pco={freq: (3,) mm}, noazi={freq: (zen, pcv)})}}"""
    sats: dict = {}
    rcv: dict = {}
    cur = None
    freq = None
    with open(path, encoding="ascii", errors="replace") as fh:
        for ln in fh:
            label = ln[60:].strip()
            if label == "START OF ANTENNA":
                cur = {"pco": {}, "noazi": {}, "valid_from": -np.inf, "valid_until": np.inf}
            elif cur is None:
                continue
            elif label == "TYPE / SERIAL NO":
                cur["type"] = ln[0:20].rstrip()
                cur["serial"] = ln[20:40].strip()
                cur["svn"] = ln[40:50].strip()
            elif label == "ZEN1 / ZEN2 / DZEN":
                z1, z2, dz = (float(v) for v in ln[2:20].split())
                cur["zen"] = np.arange(z1, z2 + dz / 2, dz)
            elif label == "VALID FROM":
                cur["valid_from"] = _t(ln)
            elif label == "VALID UNTIL":
                cur["valid_until"] = _t(ln)
            elif label == "START OF FREQUENCY":
                freq = ln[3:6].strip()
            elif label == "NORTH / EAST / UP" and freq:
                cur["pco"][freq] = np.array([float(v) for v in ln[:30].split()])
            elif ln[3:8] == "NOAZI" and freq:
                cur["noazi"][freq] = np.array([float(v) for v in ln[8:].split()])
            elif label == "END OF FREQUENCY":
                freq = None
            elif label == "END OF ANTENNA":
                s = cur.get("serial", "")
                if len(s) == 3 and s[0] in "GRECJIS" and s[1:].isdigit():
                    sats.setdefault(s, []).append(cur)
                else:
                    rcv[cur.get("type", "")] = cur
                cur = None
    return {"sat": sats, "rcv": rcv}


class Antex:
    def __init__(self, data: dict):
        self.sat = data["sat"]
        self.rcv = data["rcv"]

    @classmethod
    def load(cls, path: Path | None = None, download: bool = True) -> Antex:
        if path is None and ATX_CACHE.exists():
            with open(ATX_CACHE, "rb") as fh:
                return cls(pickle.load(fh))
        if path is None:
            path = download_atx() if download else ATX_PATH
        data = parse_atx(path)
        ATX_CACHE.parent.mkdir(parents=True, exist_ok=True)
        with open(ATX_CACHE, "wb") as fh:
            pickle.dump(data, fh)
        return cls(data)

    def sat_entry(self, prn: str, gpst: float) -> dict | None:
        for e in self.sat.get(prn, []):
            if e["valid_from"] <= gpst < e["valid_until"]:
                return e
        return None

    def sat_pco(self, prn: str, gpst: float, band: str = "1") -> np.ndarray | None:
        """Satellite PCO (body frame x, y, z) [m] for band "1"/"5" (or an ANTEX freq code)."""
        e = self.sat_entry(prn, gpst)
        if e is None:
            return None
        f = BAND_FREQ.get(band, {}).get(prn[0], band)
        v = e["pco"].get(f)
        return None if v is None else v / 1000.0

    def sat_pco_if(self, prn: str, gpst: float) -> np.ndarray | None:
        """Iono-free (bands 1/5) satellite PCO [m] in the body frame."""
        p1, p5 = self.sat_pco(prn, gpst, "1"), self.sat_pco(prn, gpst, "5")
        if p1 is None or p5 is None:
            return None
        f1, f5 = config.FREQ[prn[0]]["1"], config.FREQ[prn[0]]["5"]
        return (f1 ** 2 * p1 - f5 ** 2 * p5) / (f1 ** 2 - f5 ** 2)

    def find_receiver(self, ant_type: str) -> list[str]:
        """Receiver antenna keys (TYPE + radome) starting with ant_type, e.g. 'TRSAX4E02'."""
        return [k for k in self.rcv if k.split()[0:1] == [ant_type] or k.startswith(ant_type)]

    def receiver_pco(self, key: str, band: str = "1", sys: str = "G") -> np.ndarray | None:
        """Receiver PCO (north, east, up) [m]."""
        e = self.rcv.get(key)
        if e is None:
            return None
        v = e["pco"].get(BAND_FREQ[band][sys])
        return None if v is None else v / 1000.0


# ----------------------------------------------------------------------------- attitude helpers
def sun_position_ecef(gpst) -> np.ndarray:
    """Low-precision Sun position (ECEF, m; ~0.01 deg), Astronomical Almanac formulas + GMST rotation."""
    t = np.atleast_1d(np.asarray(gpst, float))
    jd = 2444244.5 + (t - 18.0) / 86400.0           # UTC approx (GPS - 18 s)
    n = jd - 2451545.0
    L = np.radians((280.460 + 0.9856474 * n) % 360)
    g = np.radians((357.528 + 0.9856003 * n) % 360)
    lam = L + np.radians(1.915) * np.sin(g) + np.radians(0.020) * np.sin(2 * g)
    eps = np.radians(23.439 - 4e-7 * n)
    r = (1.00014 - 0.01671 * np.cos(g) - 0.00014 * np.cos(2 * g)) * 1.495978707e11
    eci = np.stack([r * np.cos(lam), r * np.cos(eps) * np.sin(lam), r * np.sin(eps) * np.sin(lam)], 1)
    gmst = np.radians((280.46061837 + 360.98564736629 * n) % 360)
    c, s = np.cos(gmst), np.sin(gmst)
    return np.stack([c * eci[:, 0] + s * eci[:, 1], -s * eci[:, 0] + c * eci[:, 1], eci[:, 2]], 1)


def sat_pco_ecef(pco_body: np.ndarray, sat_pos: np.ndarray, gpst) -> np.ndarray:
    """Rotate body-frame PCOs (N,3) [m] to ECEF with nominal yaw steering:
    z = -r/|r| (to Earth), y = z x sun / |.|, x = y x z. Add to the CoM position for the APC."""
    sun = np.broadcast_to(sun_position_ecef(gpst), sat_pos.shape)
    ez = -sat_pos / np.linalg.norm(sat_pos, axis=1)[:, None]
    es = sun - sat_pos
    ey = np.cross(ez, es)
    ey /= np.linalg.norm(ey, axis=1)[:, None]
    ex = np.cross(ey, ez)
    pb = np.atleast_2d(pco_body)
    return pb[:, 0:1] * ex + pb[:, 1:2] * ey + pb[:, 2:3] * ez
