"""Precise (IGS/MGEX) satellite orbits and clocks: download, parse, interpolate.

``PreciseOrbit.from_day("20250926")`` fetches long-name multi-GNSS SP3 orbits and RINEX clock files
for the day and its +-1 day neighbours into ``data/raw/igs/`` from open mirrors (no login):
    1. IGN   https://igs.ign.fr/pub/igs/products/mgex/<week>/
    2. BKG   https://igs.bkg.bund.de/root_ftp/IGS/products/mgex/<week>/  (and .../products/<week>/)
    3. ESA   http://navigation-office.esa.int/products/gnss-products/<week>/
CDDIS is not used (needs Earthdata login). Product preference (first available wins, the same product
is used for all three days): COD0MGXFIN, GFZ0MGXRAP, WUM0MGXFIN, ESA0MGNFIN, GRG0MGXFIN, then the
rapid versions. Parsed arrays are cached as .npz in ``data/cache/igs/``.

Conventions
-----------
* SP3 positions km -> m, clocks us -> s; positions refer to the satellite **centre of mass** (apply the
  satellite PCO from ``core.antex`` for phase/code centre). Frame: IGS20 (~ WGS84 at cm level).
* Time: SP3/CLK epochs are GPS time (checked from the SP3 %c record) -> gpst floats.
* ``states(sat, t)`` follows the ``SatStates`` contract of ``core.orbits``: positions from 11-point
  Lagrange interpolation per satellite on the SP3 grid (valid only if all 11 nodes exist and are
  equally spaced, i.e. no gap); clocks linearly interpolated from the CLK file (30 s or 5 min), valid
  only between two consecutive records (no gap); outside the data -> valid=False, NaN.
* IGS clocks exclude the periodic relativistic term; ``states(..., relativity=True)`` (default) adds
  dt_rel = -2 r.v / c^2 so that the returned ``clk`` is directly comparable to BroadcastOrbit's.
  The clocks refer to the system's iono-free reference signals (GPS L1/L2 P, Galileo E1/E5a,
  BeiDou B1I/B3I).
"""
from __future__ import annotations

import datetime as dt
import gzip
import re
from pathlib import Path

import numpy as np
import requests

from .. import config
from ..timeutil import gpst_from_datetime
from .obsmodel import relativistic_clock
from .orbits import SatStates

RAW_IGS = config.RAW / "igs"
CACHE_IGS = config.CACHE / "igs"

MIRRORS = [
    "https://igs.ign.fr/pub/igs/products/mgex/{week}/",
    "https://igs.bkg.bund.de/root_ftp/IGS/products/mgex/{week}/",
    "https://igs.bkg.bund.de/root_ftp/IGS/products/{week}/",
    "http://navigation-office.esa.int/products/gnss-products/{week}/",
]
PRODUCTS = ["COD0MGXFIN", "GFZ0MGXRAP", "WUM0MGXFIN", "ESA0MGNFIN", "GRG0MGXFIN",
            "COD0MGXRAP", "WUM0MGXRAP", "ESA0MGNRAP"]
_UA = {"User-Agent": "shipgnss-research/0.1 (python-requests)"}


def _date(day) -> dt.date:
    if isinstance(day, dt.date):
        return day
    return dt.datetime.strptime(str(day), "%Y%m%d").date()


def gps_week(d: dt.date) -> int:
    return (d - dt.date(1980, 1, 6)).days // 7


_LISTINGS: dict = {}


def _listing(url: str, timeout=(8, 30)) -> str | None:
    """Directory listing HTML (memoised per process; None if the mirror is unreachable)."""
    if url not in _LISTINGS:
        _LISTINGS[url] = _fetch_listing(url, timeout)
    return _LISTINGS[url]


def _fetch_listing(url: str, timeout) -> str | None:
    try:
        r = requests.get(url, timeout=timeout, headers=_UA)
        if r.status_code == 200 and "<" in r.text[:2000]:
            return r.text
    except requests.RequestException:
        return None
    return None


def find_product_files(d: dt.date, products=PRODUCTS, mirrors=MIRRORS, log=None):
    """Return (product, {"orb": url, "clk": url}) for the first product/mirror having both files."""
    yd = f"{d.year}{d.timetuple().tm_yday:03d}"
    week = gps_week(d)
    listings = {}
    for m in mirrors:
        url = m.format(week=week)
        listings[url] = _listing(url)
        if log is not None:
            log.append(f"{url}: {'ok' if listings[url] else 'unavailable'}")
    for prod in products:
        for url, html in listings.items():
            if not html:
                continue
            orb = re.findall(rf"{prod}_{yd}0000_01D_\d\d[MS]_ORB\.SP3\.gz", html)
            clk = re.findall(rf"{prod}_{yd}0000_01D_\d\d[MS]_CLK\.CLK\.gz", html)
            if orb and clk:
                clk = sorted(set(clk), key=lambda s: int(s.split("_")[3][:2]) * (1 if s.split("_")[3][2] == "S"
                                                                                    else 60))
                return prod, {"orb": url + min(orb), "clk": url + clk[0]}
    return None, None


def download(url: str, dest_dir: Path = RAW_IGS) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = dest_dir / url.rsplit("/", 1)[1]
    if out.exists() and out.stat().st_size > 0:
        return out
    r = requests.get(url, timeout=(10, 300), headers=_UA)
    r.raise_for_status()
    tmp = out.with_suffix(out.suffix + ".part")
    tmp.write_bytes(r.content)
    tmp.replace(out)
    return out


def _sampling_s(name: str) -> float:
    """Sampling interval [s] from a long product name field like '30S' / '05M' (inf if unparsable)."""
    try:
        f = name.split("_")[3]
        return int(f[:2]) * {"S": 1, "M": 60, "H": 3600, "D": 86400}[f[2]]
    except (IndexError, KeyError, ValueError):
        return float("inf")


def local_product_files(d: dt.date, products=PRODUCTS, raw_dir: Path = RAW_IGS):
    """Already-downloaded (product, orb_path, clk_path) for a date, if any."""
    yd = f"{d.year}{d.timetuple().tm_yday:03d}"
    for prod in products:
        orb = sorted(raw_dir.glob(f"{prod}_{yd}0000_01D_*_ORB.SP3.gz"))
        clk = sorted(raw_dir.glob(f"{prod}_{yd}0000_01D_*_CLK.CLK.gz"),
                     key=lambda q: _sampling_s(q.name))      # finest clock sampling first (30S < 05M)
        if orb and clk:
            return prod, orb[0], clk[0]
    return None


# --------------------------------------------------------------------------------------- parsing
def _open_text(path: Path) -> str:
    raw = Path(path).read_bytes()
    if str(path).endswith(".gz"):
        raw = gzip.decompress(raw)
    return raw.decode("ascii", errors="replace")


def read_sp3(path: Path) -> dict:
    """SP3-c/d -> {"t": (K,) gpst, "sats": [..], "pos": (K,S,3) m, "clk": (K,S) s} (NaN = missing)."""
    txt = _open_text(path)
    lines = txt.splitlines()
    tsys = "GPS"
    for ln in lines[:40]:
        if ln.startswith("%c") and ln[9:12].strip():
            tsys = ln[9:12].strip()
            break
    if tsys not in ("GPS", "CCC"):
        raise ValueError(f"{path}: SP3 time system {tsys} not handled")
    epochs, recs = [], []
    k = -1
    for ln in lines:
        c0 = ln[:1]
        if c0 == "*":
            y, mo, d, h, mi = (int(ln[3:7]), int(ln[8:10]), int(ln[11:13]), int(ln[14:16]), int(ln[17:19]))
            sec = float(ln[20:31])
            epochs.append(gpst_from_datetime(dt.datetime(y, mo, d, h, mi)) + sec)
            k += 1
        elif c0 == "P" and k >= 0:
            recs.append((k, ln[1:4].replace(" ", "0"), ln[4:18], ln[18:32], ln[32:46], ln[46:60]))
    sats = sorted({r[1] for r in recs})
    si = {s: i for i, s in enumerate(sats)}
    pos = np.full((len(epochs), len(sats), 3), np.nan)
    clk = np.full((len(epochs), len(sats)), np.nan)
    for kk, s, x, y, z, c in recs:
        xyz = (float(x), float(y), float(z))
        if xyz != (0.0, 0.0, 0.0):
            pos[kk, si[s]] = xyz
        cs = c.strip()
        if cs:
            cv = float(cs)
            if abs(cv) < 999999.0:
                clk[kk, si[s]] = cv
    return {"t": np.array(epochs), "sats": sats, "pos": pos * 1000.0, "clk": clk * 1e-6}


def read_clk(path: Path) -> dict:
    """RINEX clock file -> {"sat": {sat: (t (K,), clk (K,) s)}} from 'AS' records (GPS time)."""
    txt = _open_text(path)
    head_end = txt.find("END OF HEADER")
    body = txt[head_end:]
    tsys_m = re.search(r"^(.{3})\s+TIME SYSTEM ID", txt[:head_end], re.MULTILINE)
    if tsys_m and tsys_m.group(1).strip() not in ("GPS", ""):
        raise ValueError(f"{path}: clock time system {tsys_m.group(1)} not handled")
    sats, ts, vs = [], [], []
    for ln in body.splitlines():
        if ln.startswith("AS "):
            p = ln.split()
            # AS G01 2025 09 26 00 00  0.000000  2   value sigma
            sats.append(p[1])
            ts.append((int(p[2]), int(p[3]), int(p[4]), int(p[5]), int(p[6]), float(p[7])))
            vs.append(float(p[9]))
    if not sats:
        return {"sat": {}}
    arr = np.array(ts)
    # vectorized datetime -> gpst
    ukey, inv = np.unique(arr[:, :3], axis=0, return_inverse=True)
    days = np.array([dt.date(int(a), int(b), int(c)).toordinal() for a, b, c in ukey])
    day_gpst = (days - dt.date(1980, 1, 6).toordinal()) * 86400.0
    t = day_gpst[inv.ravel()] + arr[:, 3] * 3600 + arr[:, 4] * 60 + arr[:, 5]
    sats = np.array(sats)
    v = np.array(vs)
    out = {}
    order = np.lexsort((t, sats))
    sats, t, v = sats[order], t[order], v[order]
    us, start = np.unique(sats, return_index=True)
    bounds = list(start) + [sats.size]
    for i, s in enumerate(us):
        tt, vv = t[bounds[i]:bounds[i + 1]], v[bounds[i]:bounds[i + 1]]
        tt, idx = np.unique(tt, return_index=True)
        out[str(s)] = (tt, vv[idx])
    return {"sat": out}


# ---------------------------------------------------------------------------------------- orbit
class PreciseOrbit:
    """Interpolated precise orbits/clocks. Same ``states`` contract as ``BroadcastOrbit``."""

    def __init__(self, sp3: dict, clk: dict | None = None, products: list | None = None,
                 n_lagrange: int = 11, max_clk_gap_factor: float = 1.5):
        self.t = sp3["t"]
        self.sats = list(sp3["sats"])
        self.pos = sp3["pos"]
        self.sp3clk = sp3["clk"]
        self.dt = float(np.median(np.diff(self.t)))
        self.n = n_lagrange
        self.clk = clk["sat"] if clk else {}
        self.products = products or []
        self.max_clk_gap_factor = max_clk_gap_factor
        self._si = {s: i for i, s in enumerate(self.sats)}
        self.group_delays = None     # may be set from broadcast nav (TGD) by the user
        # uniform grid check
        if not np.allclose(np.diff(self.t), self.dt, atol=1e-3):
            raise ValueError("SP3 epochs are not uniformly spaced after merging")

    # ---------------------------------------------------------------- construction from files
    @classmethod
    def from_files(cls, sp3_paths, clk_paths=(), **kw) -> PreciseOrbit:
        sp3s = [read_sp3(p) for p in sp3_paths]
        clks = [read_clk(p) for p in clk_paths]
        return cls(_merge_sp3(sp3s), _merge_clk(clks) if clks else None,
                   [Path(p).name for p in list(sp3_paths) + list(clk_paths)], **kw)

    @classmethod
    def from_day(cls, day, neighbours: bool = True, products=PRODUCTS, mirrors=MIRRORS,
                 offline_ok: bool = True, **kw) -> PreciseOrbit:
        """Download (if needed) and load products for the date and its +-1 day neighbours."""
        d0 = _date(day)
        dates = [d0 + dt.timedelta(days=k) for k in ((-1, 0, 1) if neighbours else (0,))]
        CACHE_IGS.mkdir(parents=True, exist_ok=True)
        # choose one product for all days: the first that the central day has
        loc = local_product_files(d0, products)
        if loc is not None:
            prods = [loc[0]] + [p for p in products if p != loc[0]]
        else:
            log: list = []
            prod, urls = find_product_files(d0, products, mirrors, log)
            if prod is None:
                raise RuntimeError("no open mirror has multi-GNSS products for "
                                   f"{d0}: " + "; ".join(log))
            download(urls["orb"]); download(urls["clk"])
            prods = [prod] + [p for p in products if p != prod]
        sp3_paths, clk_paths = [], []
        for d in dates:
            got = None
            for p in prods[:1]:
                got = local_product_files(d, [p])
                if got is None:
                    pr, urls = find_product_files(d, [p], mirrors)
                    if pr is not None:
                        download(urls["orb"]); download(urls["clk"])
                        got = local_product_files(d, [p])
            if got is None:
                if d == d0 or not offline_ok:
                    raise RuntimeError(f"products {prods[0]} not found for {d}")
                continue           # missing neighbour: interpolation edges degrade (valid=False)
            sp3_paths.append(got[1]); clk_paths.append(got[2])
        tag = "_".join(Path(p).name[:21] for p in sp3_paths)
        tag += "_clk" + "_".join(Path(p).name.split("_")[1][:7] + Path(p).name.split("_")[3] for p in clk_paths)
        cache = CACHE_IGS / f"{tag}.npz"
        if cache.exists():
            z = np.load(cache, allow_pickle=True)
            sp3 = {"t": z["t"], "sats": list(z["sats"]), "pos": z["pos"], "clk": z["sp3clk"]}
            clk = {"sat": z["clk"].item()}
        else:
            sp3 = _merge_sp3([read_sp3(p) for p in sp3_paths])
            clk = _merge_clk([read_clk(p) for p in clk_paths])
            np.savez(cache, t=sp3["t"], sats=np.array(sp3["sats"]), pos=sp3["pos"], sp3clk=sp3["clk"],
                     clk=np.array(clk["sat"], dtype=object))
        return cls(sp3, clk, [Path(p).name for p in sp3_paths + clk_paths], **kw)

    # ------------------------------------------------------------------------------ interpolation
    def _lagrange(self, si: int, t: np.ndarray):
        n, half = self.n, self.n // 2
        u = (t - self.t[0]) / self.dt
        j0 = np.floor(u).astype(int) - (half - 1) if n % 2 == 0 else np.round(u).astype(int) - half
        K = self.t.size
        inside = (u >= 0) & (u <= K - 1)
        j0 = np.clip(j0, 0, K - n)
        idx = j0[:, None] + np.arange(n)[None, :]                       # (N,n)
        nodes = self.pos[idx, si]                                         # (N,n,3)
        ok = inside & np.all(np.isfinite(nodes[..., 0]), axis=1)
        # interpolation point well inside the window (not extrapolating at the edges)
        s = u - j0
        ok &= (s >= half - 1) & (s <= half + 1)
        w = np.ones((t.size, n))
        for j in range(n):
            for k in range(n):
                if k != j:
                    w[:, j] *= (s - k) / (j - k)
        p = np.einsum("nj,njk->nk", w, np.nan_to_num(nodes))
        p[~ok] = np.nan
        return p, ok

    def _clock(self, sat: str, t: np.ndarray, si: int | None):
        rec = self.clk.get(sat)
        if rec is not None and rec[0].size >= 2:
            tc, vc = rec
            dtc = float(np.median(np.diff(tc)))
        elif si is not None:          # fall back to SP3 clocks
            tc, vc = self.t, self.sp3clk[:, si]
            good = np.isfinite(vc)
            tc, vc = tc[good], vc[good]
            dtc = self.dt
            if tc.size < 2:
                return np.full(t.size, np.nan)
        else:
            return np.full(t.size, np.nan)
        i = np.searchsorted(tc, t, side="right") - 1
        i = np.clip(i, 0, tc.size - 2)
        t0, t1 = tc[i], tc[i + 1]
        ok = (t >= tc[0]) & (t <= tc[-1]) & ((t1 - t0) <= self.max_clk_gap_factor * dtc)
        a = (t - t0) / (t1 - t0)
        c = vc[i] + a * (vc[i + 1] - vc[i])
        return np.where(ok, c, np.nan)

    def states(self, sat, t, with_velocity: bool = False, relativity: bool = True) -> SatStates:
        sat = np.asarray(sat).astype(str)
        t = np.asarray(t, dtype=float)
        n = t.size
        pos = np.full((n, 3), np.nan)
        clk = np.full(n, np.nan)
        need_vel = with_velocity or relativity
        vel = np.full((n, 3), np.nan) if need_vel else None
        for s in np.unique(sat):
            rows = np.where(sat == s)[0]
            si = self._si.get(s)
            if si is None:
                continue
            tr = t[rows]
            p, ok = self._lagrange(si, tr)
            pos[rows] = p
            c = self._clock(s, tr, si)
            if need_vel:
                pp, _ = self._lagrange(si, tr + 0.5)
                pm, _ = self._lagrange(si, tr - 0.5)
                vel[rows] = pp - pm
            if relativity:
                c = c + relativistic_clock(p, vel[rows])
            clk[rows] = np.where(ok, c, np.nan)
        valid = np.isfinite(clk) & np.all(np.isfinite(pos), axis=1)
        return SatStates(pos, clk, valid, vel if with_velocity else None)

    @property
    def systems_present(self) -> dict:
        out: dict = {}
        for s in self.sats:
            out.setdefault(s[0], []).append(s)
        return out


def _merge_sp3(parts: list[dict]) -> dict:
    sats = sorted(set().union(*[p["sats"] for p in parts]))
    t = np.unique(np.concatenate([p["t"] for p in parts]))
    si = {s: i for i, s in enumerate(sats)}
    pos = np.full((t.size, len(sats), 3), np.nan)
    clk = np.full((t.size, len(sats)), np.nan)
    for p in parts:
        ti = np.searchsorted(t, p["t"])
        cols = [si[s] for s in p["sats"]]
        for j, c in enumerate(cols):
            fill = np.isfinite(p["pos"][:, j, 0])
            pos[ti[fill], c] = p["pos"][fill, j]
            fc = np.isfinite(p["clk"][:, j])
            clk[ti[fc], c] = p["clk"][fc, j]
    return {"t": t, "sats": sats, "pos": pos, "clk": clk}


def _merge_clk(parts: list[dict]) -> dict:
    out: dict = {}
    for p in parts:
        for s, (t, v) in p["sat"].items():
            if s in out:
                t0, v0 = out[s]
                tt = np.concatenate([t0, t]); vv = np.concatenate([v0, v])
                tt, idx = np.unique(tt, return_index=True)
                out[s] = (tt, vv[idx])
            else:
                out[s] = (t, v)
    return {"sat": out}


def orbit_differences(o_ref, o_test, sats, t) -> dict:
    """Position (radial/along/cross, from o_ref velocity) and clock differences test - ref.
    Returns dict of arrays aligned to the (sat, t) inputs: dR, dA, dC, d3d [m], dclk [s], sat, t."""
    sats = np.asarray(sats).astype(str)
    t = np.asarray(t, float)
    a = o_ref.states(sats, t, with_velocity=True)
    b = o_test.states(sats, t)
    ok = a.valid & b.valid
    d = b.pos - a.pos
    r = a.pos / np.linalg.norm(a.pos, axis=1)[:, None]
    # inertial-ish velocity for the along-track axis (ECEF velocity + Earth rotation)
    v = a.vel + np.cross(np.array([0, 0, config.OMEGA_E]), a.pos)
    cr = np.cross(r, v)
    cr /= np.linalg.norm(cr, axis=1)[:, None]
    al = np.cross(cr, r)
    return {"sat": sats[ok], "t": t[ok], "dR": np.einsum("ij,ij->i", d, r)[ok],
            "dA": np.einsum("ij,ij->i", d, al)[ok], "dC": np.einsum("ij,ij->i", d, cr)[ok],
            "d3d": np.linalg.norm(d, axis=1)[ok], "dclk": (b.clk - a.clk)[ok]}
