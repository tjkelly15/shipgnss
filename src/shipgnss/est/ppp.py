"""Float Precise Point Positioning (PPP): extended Kalman filter + two-filter smoother.

Observables (per satellite, epoch; all metres)
----------------------------------------------
Dual-frequency iono-free (IF) code and carrier phase on bands "1"/"5" (GPS L1C/L5, Galileo E1/E5a;
GPS L2 can be substituted with ``PppConfig.band5_freq={"G": 1227.60e6}`` for geodetic receivers):
    IF = a X1 - b X5,  a = f1^2/(f1^2-f5^2), b = f5^2/(f1^2-f5^2)   (L1/L5: a = 2.261, b = 1.261)
    P_IF = rho + c dtr_s + m_w ZWD [+ m_g (G_N cos az + G_E sin az)] + T_corr + e_P
    L_IF = rho + c dtr_s + m_w ZWD [+ ...]                         + T_corr + lambda_wu phi_wu + N + e_L
* rho = |r_sat,APC(t_tx) rotated by Earth rotation (Sagnac) - (x + d_tide + d_PCO,rcv)|; t_tx from the
  pseudorange (``obsmodel.transmit_states``); satellite positions/clocks from ``core.precise.PreciseOrbit``
  (ESA0MGNFIN; the periodic relativistic clock term -2 r.v/c^2 is added there).
* T_corr = -c dts + ZHD m_d + Shapiro + satellite PCV(nadir) + receiver PCV(zenith):
  ZHD a priori = Saastamoinen with standard-atmosphere pressure at the antenna height
  (``core.tropo``), Niell (1996) hydrostatic/wet mapping functions; Shapiro (2 GM/c^2) ln((rs+rr+rho)/(rs+rr-rho)).
* Satellite PCO: igs20.atx IF combination of the band PCOs (GPS IIF have no G05 entry -> G02 used;
  ESA0MGNFIN were computed with ESA's own "ESA23" antenna model; the IGS20 and ESA23 satellite PCOs
  agree for Galileo (both use the published chamber values) and differ by at most a few cm for GPS
  z-offsets, which maps almost entirely into the satellite clock (< ~3 mm range effect at 14 deg
  nadir)), rotated with the nominal yaw-steering attitude (``antex.sat_pco_ecef``; no eclipse yaw
  manoeuvres). Satellite NOAZI PCVs (nadir) and receiver NOAZI PCVs (zenith) from igs20.atx.
* Receiver PCO: igs20.atx IF combination (TRSAX4E02: L1 up 54.7 mm, L5 up 57.9 mm -> IF up 50.7 mm),
  so the estimated position is the antenna reference point (ARP).
* Phase wind-up (Wu et al. 1993), receiver dipole along local north/west (a ship's heading change
  rotates the antenna: a common-mode term absorbed by the receiver clock), IF wavelength c/(f1+f5).
* Solid Earth tide: ``core.tides.solid_tide`` (degree 2, Sun + Moon, IERS 2010 step 1; documented
  simplifications there). Positions are "conventional tide free" (as IGS/EPN SINEX). In kinematic mode the
  estimated track is the ship position with the solid tide removed (what a tide gauge on land shares).
  Not modelled: ocean/atmospheric loading (mm-cm), pole tide, second-order ionosphere, satellite
  code biases (C1C vs P1, L5/E5a code biases; dm level - code is given low weight), GPS IIF L1/L5
  inter-frequency clock bias (cm-level periodic phase error vs the L1/L2 clock reference).

States: position (3; static: constant; kinematic: random walk or white noise), receiver clock (white
noise; reference = GPS), Galileo inter-system bias (random walk), ZWD (random walk), optionally N/E
tropospheric gradients (random walk, Chen & Herring mapping) and one float IF ambiguity per continuous
phase arc. Cycle slips: LLI bit 0, half-cycle flag (LLI bit 1: phase not used, next valid epoch starts a
new arc), data gaps, geometry-free phase jumps, Melbourne-Wubbena jumps (running mean, persistence check);
in the filter a phase post-fit outlier resets that arc's ambiguity (forward pass). Outliers: iterative
post-fit residual test (largest normalised residual > k sigma removed, re-solve).

Smoother: two-filter (forward filtered x backward predicted on the alive state set at each epoch,
x_s = x_f + P_f (P_f + P_b)^-1 (x_b - x_f)); the backward pass reuses the forward arcs (incl. its resets)
and only excludes outliers. Measurement noise: sigma(el) = sigma_zenith / sin(el).

Time = gpst, ECEF metres, as in README.md.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

from .. import config
from ..config import C
from ..core import antex as antex_mod
from ..core import obsmodel, tropo
from ..core.geodesy import azel, ecef2lla, enu_rotation
from ..core.tides import solid_tide
from .trajectory import Trajectory

GM_EARTH = 3.986004418e14


@dataclass
class PppConfig:
    systems: tuple = ("G", "E")
    interval_s: float | None = 30.0       # processing interval (None: every epoch in obs)
    elev_mask: float = 10.0
    sigma_code: float = 3.0               # IF code sigma at zenith [m]
    sigma_phase: float = 0.010            # IF phase sigma at zenith [m]
    # position process model
    pos_model: str = "random_walk"        # "random_walk" | "white" (kinematic only)
    q_pos_h: float = 1e-4                 # random-walk PSD horizontal [m^2/s]
    q_pos_v: float = 1e-4                 # random-walk PSD vertical [m^2/s]
    sigma_pos_white: float = 30.0         # white-noise position sigma [m]
    predict_apriori: bool = False         # white model: shift the prediction by the a-priori track increment
    sigma_pos0: float = 10.0
    sigma_clk: float = 100.0              # white-noise clock prior (centred on code median) [m]
    sigma_isb0: float = 100.0
    q_isb: float = 1e-7                   # [m^2/s]
    # troposphere
    tropo: str = "estimate"               # "estimate" | "fixed_zero" | "fixed_model"
    zwd0: str | float = "model"           # a priori ZWD: "model" (Saastamoinen std. atm.) or metres
    sigma_zwd0: float = 0.15
    q_zwd: float = 0.02 ** 2 / 3600.0     # random walk 2 cm/sqrt(h)  [m^2/s]
    gradients: bool = False
    sigma_grad0: float = 0.005
    q_grad: float = 0.0005 ** 2 / 3600.0
    # ambiguities / slips
    sigma_amb0: float = 20.0
    max_gap_s: float | None = None        # default 2.5 x interval (>= 10 s)
    gf_thr_m: float = 0.05
    gf_rate_m_s: float = 0.0005           # threshold grows with dt (ionosphere)
    mw_k: float = 5.0
    mw_floor_m: float = 1.0
    min_arc_s: float = 300.0
    repair_slips: bool = True             # Doppler + geometry-free cycle-slip repair at the input rate
    repair_max_dt: float = 2.0            # [s]
    repair_frac: float = 0.15             # [cycles] (+0.05 cycles per second of gap)
    # outliers
    cmc_k: float = 5.0                    # code-minus-carrier screen (per arc, robust) [sigma]
    cmc_floor_m: float = 5.0              # ... minimum threshold [m]
    k_pre: float = 5.0                    # clock-free code innovation pre-screen [sigma]
    code_without_phase: bool = False      # use code of satellites with no usable phase arc
    k_code: float = 4.0
    k_phase: float = 4.0
    max_iter: int = 12
    # corrections
    sat_pco: bool = True
    rcv_pco: bool = True
    pcv: bool = True
    windup: bool = True
    solid_tide: bool = True
    shapiro: bool = True
    rcv_antenna: str = "TRSAX4E02       NONE"
    band5_freq: dict = field(default_factory=dict)    # {"G": 1227.60e6} to use L2 in the "5" columns
    # satellite biases from a reference station (``estimate_satellite_biases``):
    code_bias: dict = field(default_factory=dict)    # {sat: m} added to the modelled IF code
    ifcb: pd.DataFrame | None = None                 # [gpst, sat, ifcb_m] added to the modelled IF phase
    smoother: bool = True
    verbose: bool = False

    @classmethod
    def ship(cls, **kw) -> PppConfig:
        return cls(**kw)

    @classmethod
    def geodetic(cls, **kw) -> PppConfig:
        base = {"sigma_code": 1.0, "sigma_phase": 0.006, "rcv_antenna": "LEIAR20         LEIM", "mw_floor_m": 0.75}
        base.update(kw)
        return cls(**base)


@dataclass
class PppResult:
    traj: Trajectory                  # smoothed (or forward when smoother=False)
    traj_fwd: Trajectory
    epochs: pd.DataFrame              # per-epoch states/sigmas (forward + smoothed)
    residuals: pd.DataFrame           # per row: forward and smoothed code/phase residuals
    ambiguities: pd.DataFrame         # per arc
    diagnostics: dict
    config: PppConfig

    @property
    def zwd(self) -> np.ndarray:
        return self.epochs["zwd"].to_numpy()

    @property
    def zwd_sigma(self) -> np.ndarray:
        return self.epochs["zwd_sigma"].to_numpy()

    @property
    def ztd(self) -> np.ndarray:
        return self.epochs["ztd"].to_numpy()


# ------------------------------------------------------------------------------------------- helpers
def _freqs(sys_arr, cfg: PppConfig):
    f1 = np.array([config.FREQ[s]["1"] for s in sys_arr])
    f5 = np.array([cfg.band5_freq.get(s, config.FREQ[s]["5"]) for s in sys_arr])
    return f1, f5


def _antex_code(sys: str, band: str, cfg: PppConfig) -> str:
    if band == "5" and sys in cfg.band5_freq and abs(cfg.band5_freq[sys] - 1227.60e6) < 1e3:
        return f"{sys}02"
    return antex_mod.BAND_FREQ[band][sys]


def _sat_pco_pcv(atx, sat: str, t: float, cfg: PppConfig):
    """IF body-frame PCO [m] and (nadir grid, IF PCV [m]) for a satellite (None if not in ANTEX)."""
    e = atx.sat_entry(sat, t)
    if e is None:
        return None, None
    s = sat[0]
    f1, f5 = _freqs([s], cfg)
    a = f1[0] ** 2 / (f1[0] ** 2 - f5[0] ** 2)
    b = a - 1.0
    c1, c5 = _antex_code(s, "1", cfg), _antex_code(s, "5", cfg)
    fall = {"G05": ["G02", "G01"], "G02": ["G01"], "E05": ["E01"], "G01": [], "E01": []}

    def get(d, code):
        for k in [code] + fall.get(code, []):
            if k in d:
                return d[k]
        return None
    p1, p5 = get(e["pco"], c1), get(e["pco"], c5)
    if p1 is None or p5 is None:
        return None, None
    pco = (a * p1 - b * p5) / 1000.0
    pcv = None
    v1, v5 = get(e["noazi"], c1), get(e["noazi"], c5)
    if v1 is not None and v5 is not None and "zen" in e and len(v1) == len(e["zen"]) == len(v5):
        pcv = (np.asarray(e["zen"], float), (a * v1 - b * v5) / 1000.0)
    return pco, pcv


def _rcv_pco_pcv(atx, key: str, sys: str, cfg: PppConfig):
    """Receiver IF PCO as ENU [m] and (zenith grid, IF PCV [m])."""
    e = atx.rcv.get(key)
    if e is None:
        raise KeyError(f"receiver antenna {key!r} not in ANTEX; candidates: "
                       f"{atx.find_receiver(key.split()[0])}")
    f1, f5 = _freqs([sys], cfg)
    a = f1[0] ** 2 / (f1[0] ** 2 - f5[0] ** 2)
    b = a - 1.0
    c1, c5 = _antex_code(sys, "1", cfg), _antex_code(sys, "5", cfg)
    def get(dd, code):
        # fall back to the GPS calibration of the same band, then L2, then L1 (uncalibrated L5)
        for k in (code, f"G{code[1:]}", "G02", "G01"):
            if k in dd:
                return np.asarray(dd[k], float)
        return None
    p1, p5 = get(e["pco"], c1), get(e["pco"], c5)
    neu = (a * p1 - b * p5) / 1000.0
    enu = np.array([neu[1], neu[0], neu[2]])
    pcv = None
    v1, v5 = get(e["noazi"], c1), get(e["noazi"], c5)
    if v1 is not None and v5 is not None and "zen" in e:
        z = np.asarray(e["zen"], float)
        n = min(len(z), len(v1), len(v5))
        pcv = (z[:n], (a * np.asarray(v1[:n]) - b * np.asarray(v5[:n])) / 1000.0)
    return enu, pcv


def windup_cycles(sat_pos, rx_pos, gpst):
    """Raw (fractional, unwrapped later) phase wind-up [cycles], RTKLIB/Kouba formulation, vectorized."""
    sun = antex_mod.sun_position_ecef(gpst)
    sun = np.broadcast_to(sun, sat_pos.shape)
    ez = -sat_pos / np.linalg.norm(sat_pos, axis=1)[:, None]
    es = sun - sat_pos
    ey = np.cross(ez, es)
    ey /= np.linalg.norm(ey, axis=1)[:, None]
    ex = np.cross(ey, ez)
    lat, lon, _ = ecef2lla(rx_pos)
    R = enu_rotation(lat, lon)                       # (N,3,3) rows: E, N, U in ECEF
    exr = R[:, 1, :]                                 # north
    eyr = -R[:, 0, :]                                # west
    ek = rx_pos - sat_pos
    ek /= np.linalg.norm(ek, axis=1)[:, None]
    eks = np.cross(ek, ey)
    ekr = np.cross(ek, eyr)
    ds = ex - ek * np.einsum("ij,ij->i", ek, ex)[:, None] - eks
    dr = exr - ek * np.einsum("ij,ij->i", ek, exr)[:, None] + ekr
    cosp = np.einsum("ij,ij->i", ds, dr) / np.linalg.norm(ds, axis=1) / np.linalg.norm(dr, axis=1)
    ph = np.arccos(np.clip(cosp, -1, 1)) / (2 * np.pi)
    drs = np.cross(ds, dr)
    return np.where(np.einsum("ij,ij->i", ek, drs) < 0, -ph, ph)


def _unwrap_by_group(v, grp):
    """Unwrap cycle values (period 1) within contiguous groups (rows sorted by group)."""
    out = v.copy()
    if v.size < 2:
        return out
    d = np.diff(v)
    d -= np.round(d)
    same = grp[1:] == grp[:-1]
    d = np.where(same, d, 0.0)
    c = np.concatenate([[0.0], np.cumsum(d)])
    # reset cumulative sum at group starts
    starts = np.concatenate([[True], ~same])
    base = np.maximum.accumulate(np.where(starts, np.arange(v.size), 0))
    return v[base] + (c - c[base])


def _decimate(t, interval):
    r = np.mod(t, interval)
    return np.minimum(r, interval - r) < 0.26


# ------------------------------------------------------------------------------------------- filter
class PppFilter:
    def __init__(self, config_: PppConfig | None = None, **kw):
        self.cfg = replace(config_ or PppConfig(), **kw) if kw else (config_ or PppConfig())
        self.timing: dict = {}

    # ===================================================================== preprocessing
    def prepare(self, obs: pd.DataFrame, orbit, x0=None) -> dict:
        cfg = self.cfg
        tt = time.perf_counter()
        sysv = obs["sys"].astype(str).to_numpy()
        o = obs.loc[np.isin(sysv, cfg.systems)]
        t = o["gpst"].to_numpy(float)
        sat = o["sat"].astype(str).to_numpy()
        sysv = sat.astype("<U1")
        C1, C5 = o["C1"].to_numpy(float), o["C5"].to_numpy(float)
        L1, L5 = o["L1"].to_numpy(float), o["L5"].to_numpy(float)
        lli1 = o["LLI1"].to_numpy(int) if "LLI1" in o else np.zeros(t.size, int)
        lli5 = o["LLI5"].to_numpy(int) if "LLI5" in o else np.zeros(t.size, int)
        f1, f5 = _freqs(sysv, cfg)
        a = f1 ** 2 / (f1 ** 2 - f5 ** 2)
        b = a - 1.0
        lam1, lam5 = C / f1, C / f5
        code_ok = np.isfinite(C1) & np.isfinite(C5) & (np.abs(C1 - C5) < 150.0) & (C1 > 1.5e7) & (C1 < 5e7)
        # LLI bit 1 = half-cycle ambiguity unresolved (bit 2, Galileo BOC tracking, is ignored)
        phase_ok = code_ok & np.isfinite(L1) & np.isfinite(L5) & ((lli1 & 2) == 0) & ((lli5 & 2) == 0)
        P = a * C1 - b * C5
        slip_flag = ((lli1 & 1) | (lli5 & 1)) > 0
        D1 = o["D1"].to_numpy(float) if "D1" in o else np.full(t.size, np.nan)
        D5 = o["D5"].to_numpy(float) if "D5" in o else np.full(t.size, np.nan)
        # continuity labels at the full input rate, with Doppler + geometry-free cycle-slip repair
        hr, L1, L5, n_rep = self._hr_labels(t, sat, L1, L5, D1, D5, lam1, lam5, slip_flag, phase_ok)
        self.n_repaired = n_rep
        L1m, L5m = L1 * lam1, L5 * lam5
        Lif = a * L1m - b * L5m
        gf = L1m - L5m
        mw = (f1 * L1m - f5 * L5m) / (f1 - f5) - (f1 * C1 + f5 * C5) / (f1 + f5)
        sel = code_ok.copy()
        if cfg.interval_s:
            sel &= _decimate(t, cfg.interval_s)
        t, sat, sysv, P, Lif, gf, mw, phase_ok, hr, C1 = (v[sel] for v in (
            t, sat, sysv, P, Lif, gf, mw, phase_ok, hr, C1))
        a, b, f1, f5 = a[sel], b[sel], f1[sel], f5[sel]
        phase_ok &= hr >= 0
        slip_flag = np.zeros(t.size, bool)
        # satellite states at transmit time
        st, _ = obsmodel.transmit_states(orbit, sat, t, C1)
        ok = st.valid & np.all(np.isfinite(st.pos), axis=1) & np.isfinite(st.clk)
        rows = {k: v[ok] for k, v in {"t": t, "sat": sat, "sys": sysv, "P": P, "L": Lif, "gf": gf, "mw": mw, "lli": slip_flag,
                                           "phase_ok": phase_ok, "hr": hr, "a": a, "b": b, "f1": f1, "f5": f5}.items()}
        spos, sclk = st.pos[ok], st.clk[ok]
        self.timing["orbit_s"] = time.perf_counter() - tt
        # a priori receiver positions per epoch
        ue, e_of = np.unique(rows["t"], return_inverse=True)
        rx_e = self._apriori(x0, ue, obs, orbit)
        rx = rx_e[e_of]
        # Sagnac / light time
        ps = spos
        for _ in range(2):
            tau = np.linalg.norm(ps - rx, axis=1) / C
            ps = obsmodel.sagnac_rotate(spos, tau)
        atx = antex_mod.Antex.load() if (cfg.sat_pco or cfg.rcv_pco or cfg.pcv) else None
        usats = np.unique(rows["sat"])
        tmid = float(np.median(ue))
        pco_b = np.zeros((rows["t"].size, 3))
        sat_pcv = {}
        has_atx = np.ones(rows["t"].size, bool)
        if atx is not None:
            for s in usats:
                m = rows["sat"] == s
                pco, pcv = _sat_pco_pcv(atx, s, tmid, cfg)
                if pco is None:
                    has_atx[m] = False
                    continue
                pco_b[m] = pco
                if pcv is not None:
                    sat_pcv[s] = pcv
        if cfg.sat_pco:
            apc = ps + antex_mod.sat_pco_ecef(pco_b, ps, rows["t"])
        else:
            apc = ps
        if cfg.sat_pco:
            keep2 = has_atx
        else:
            keep2 = np.ones(rows["t"].size, bool)
        az, el = azel(rx, apc)
        keep2 &= el >= cfg.elev_mask
        for k in list(rows):
            rows[k] = rows[k][keep2]
        apc, rx, az, el, sclk, pco_b = apc[keep2], rx[keep2], az[keep2], el[keep2], sclk[keep2], pco_b[keep2]
        ps = ps[keep2]
        n = rows["t"].size
        lat, lon, h = ecef2lla(rx)
        t0 = pd.Timestamp("1980-01-06") + pd.to_timedelta(tmid, unit="s")
        doy = t0.day_of_year + (t0.hour + t0.minute / 60) / 24.0
        p_hpa, _t_k, _e_hpa = tropo.gpt_pressure_temperature(lat, lon, h, doy)
        zhd = tropo.saastamoinen_zhd(lat, h, p_hpa)
        md, mwet = tropo.niell_mapping(el, lat, h, doy)
        sin_e, tan_e = np.sin(np.radians(el)), np.tan(np.radians(el))
        mg = 1.0 / (sin_e * tan_e + 0.0032)
        corr = -C * sclk + zhd * md
        rho0 = np.linalg.norm(apc - rx, axis=1)
        if cfg.shapiro:
            rs, rr = np.linalg.norm(apc, axis=1), np.linalg.norm(rx, axis=1)
            corr += 2 * GM_EARTH / C ** 2 * np.log((rs + rr + rho0) / (rs + rr - rho0))
        # PCVs
        pcv_s = np.zeros(n)
        pcv_r = np.zeros(n)
        if cfg.pcv and atx is not None:
            ez = -apc / np.linalg.norm(apc, axis=1)[:, None]
            los = (rx - apc) / rho0[:, None]
            nad = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", ez, los), -1, 1)))
            for s, (zg, v) in sat_pcv.items():
                m = rows["sat"] == s
                pcv_s[m] = np.interp(nad[m], zg, v)
        rcv_enu = {s: np.zeros(3) for s in cfg.systems}
        if atx is not None and (cfg.rcv_pco or cfg.pcv) and cfg.rcv_antenna:
            for s in cfg.systems:
                enu, pcv = _rcv_pco_pcv(atx, cfg.rcv_antenna, s, cfg)
                if cfg.rcv_pco:
                    rcv_enu[s] = enu
                if cfg.pcv and pcv is not None:
                    m = rows["sys"] == s
                    pcv_r[m] = np.interp(90.0 - el[m], pcv[0], pcv[1])
        corr += pcv_s + pcv_r
        corr_code_extra = np.zeros(n)
        if cfg.code_bias:
            corr_code_extra = pd.Series(rows["sat"]).map(cfg.code_bias).fillna(0.0).to_numpy(float)
        ifcb_rows = np.zeros(n)
        if cfg.ifcb is not None and len(cfg.ifcb):
            ifcb_rows = _interp_ifcb(cfg.ifcb, rows["sat"], rows["t"])
        # receiver PCO: project on line of sight (system-specific IF PCO), range -= e . pco
        lat_e, lon_e, h_e = ecef2lla(rx_e)
        R_e = enu_rotation(lat_e, lon_e)                        # (ne,3,3)
        u = (apc - rx) / rho0[:, None]
        if cfg.rcv_pco:
            for s in cfg.systems:
                m = rows["sys"] == s
                pco_ecef = np.einsum("nji,j->ni", R_e[np.searchsorted(ue, rows["t"][m])], rcv_enu[s])
                corr[m] -= np.einsum("ij,ij->i", u[m], pco_ecef)
        # phase wind-up (cycles -> unwrap per satellite pass later)
        wu = windup_cycles(ps, rx, rows["t"]) if cfg.windup else np.zeros(n)
        # solid tide per epoch
        disp_e = solid_tide(rx_e, ue) if cfg.solid_tide else np.zeros((ue.size, 3))
        # sort rows by (sat, t) for slip detection
        slots_names = np.unique(rows["sat"])
        slot = np.searchsorted(slots_names, rows["sat"])
        order = np.lexsort((rows["t"], slot))
        R = {k: v[order] for k, v in rows.items()}
        R.update(slot=slot[order], apc=apc[order], az=az[order], el=el[order], corr=corr[order],
                 corr_code_extra=corr_code_extra[order], ifcb=ifcb_rows[order],
                 md=md[order], mwet=mwet[order], mg=mg[order], wu=wu[order])
        arc = self._arcs(R)
        R["arc"] = arc
        R["phase_ok"] = arc >= 0
        R["code_ok"] = self._cmc_screen(R)
        if not cfg.code_without_phase:
            R["code_ok"] &= arc >= 0
        lam_wu = C / (R["f1"] + R["f5"])
        wu_unw = _unwrap_by_group(R["wu"], np.where(arc >= 0, arc, -1 - R["slot"]))
        R["corr_phase"] = R["corr"] + (wu_unw * lam_wu if cfg.windup else 0.0) + R["ifcb"]
        R["corr"] = R["corr"] + R["corr_code_extra"]
        # back to (epoch, slot) order
        R["epoch"] = np.searchsorted(ue, R["t"])
        o2 = np.lexsort((R["slot"], R["epoch"]))
        R = {k: v[o2] for k, v in R.items()}
        sin_el = np.sin(np.radians(R["el"]))
        R["sig_P"] = cfg.sigma_code / sin_el
        R["sig_L"] = cfg.sigma_phase / sin_el
        R["isE"] = (R["sys"] == "E").astype(float)
        ep_lo = np.searchsorted(R["epoch"], np.arange(ue.size), "left")
        ep_hi = np.searchsorted(R["epoch"], np.arange(ue.size), "right")
        zhd_e = tropo.saastamoinen_zhd(lat_e, h_e, tropo.gpt_pressure_temperature(lat_e, lon_e, h_e, doy)[0])
        zwd_mod_e = tropo.zwd_standard(lat_e, h_e, *tropo.gpt_pressure_temperature(lat_e, lon_e, h_e, doy)[1:])
        self.timing["prepare_s"] = time.perf_counter() - tt
        return {"rows": R, "ue": ue, "ep_lo": ep_lo, "ep_hi": ep_hi, "rx_e": rx_e, "disp_e": disp_e, "R_e": R_e,
                    "zhd_e": zhd_e, "zwd_mod_e": zwd_mod_e, "slots": slots_names, "doy": doy, "lat_e": lat_e, "lon_e": lon_e,
                    "h_e": h_e}

    def _apriori(self, x0, ue, obs, orbit):
        if isinstance(x0, Trajectory):
            p = x0.interp(ue, max_gap_s=None)
            good = np.all(np.isfinite(p), axis=1)
            if not good.any():
                raise ValueError("a priori trajectory does not cover the observations")
            for k in range(3):
                p[:, k] = np.interp(ue, ue[good], p[good, k])
            return p
        if x0 is not None:
            return np.broadcast_to(np.asarray(x0, float), (ue.size, 3)).copy()
        from .wls import WlsSolver
        ws = WlsSolver(orbit, systems=self.cfg.systems, iono="iono-free", tropo="dry+wet", group_delays={})
        tr = ws.solve(obs[obs["gpst"].isin(ue)] if len(ue) < 200000 else obs, epochs=None)
        self._wls = tr
        if self._mode == "static":
            return np.broadcast_to(np.nanmedian(tr.xyz[tr.ok], axis=0), (ue.size, 3)).copy()
        xyz = tr.xyz.copy()
        g = tr.ok
        # robust smoothing of the code solution (it only feeds geometry-level corrections)
        s = pd.DataFrame(xyz[g], index=tr.gpst[g]).rolling(21, center=True, min_periods=1).median()
        out = np.empty((ue.size, 3))
        for k in range(3):
            out[:, k] = np.interp(ue, s.index.to_numpy(), s[k].to_numpy())
        return out

    def _cmc_screen(self, R) -> np.ndarray:
        """Code outlier screen: IF code-minus-carrier (= ambiguity + code noise/multipath, no ionosphere)
        against its running median (15 epochs) within each arc; robust per-arc sigma (MAD)."""
        cfg = self.cfg
        ok = np.ones(R["t"].size, bool)
        m = R["arc"] >= 0
        if not m.any():
            return ok
        df = pd.DataFrame({"arc": R["arc"][m], "cmc": (R["P"] - R["L"])[m]})
        med = df.groupby("arc")["cmc"].transform(lambda v: v.rolling(15, center=True, min_periods=1).median())
        r = df["cmc"] - med
        mad = r.abs().groupby(df["arc"]).transform("median") * 1.4826
        bad = r.abs() > np.maximum(cfg.cmc_k * mad, cfg.cmc_floor_m)
        ok[np.nonzero(m)[0][bad.to_numpy()]] = False
        return ok

    def _hr_labels(self, t, sat, L1, L5, D1, D5, lam1, lam5, lli, pok):
        """Continuity labels per row at the input rate (-1 where phase unusable) and repaired phases.

        Between consecutive usable phase rows of a satellite a break is *suspected* at LLI bit 0, after
        skipped rows (missing or half-cycle-flagged phase) or at a geometry-free jump
        |dGF| > gf_thr + gf_rate dt; a gap > max_gap is always a new arc. A suspected break with
        dt <= repair_max_dt is repaired when the Doppler-predicted phase change gives near-integer jumps
        on both bands, k_b = round(dL_b + (D_b,i + D_b,j)/2 dt) with |frac| < repair_frac, and the
        corrected geometry-free jump |dGF - (lam1 k1 - lam5 k5)| < gf_thr; k_b are removed from all later
        phases of the satellite. Unrepaired suspects start a new arc. Decimated epochs inherit the labels.
        Returns (labels, L1, L5, n_repaired)."""
        cfg = self.cfg
        n = t.size
        out = np.full(n, -1, np.int64)
        L1, L5 = L1.copy(), L5.copy()
        if n == 0:
            return out, L1, L5, 0
        order = np.lexsort((t, sat))
        pos = np.flatnonzero(pok[order])
        idx = order[pos]
        m = idx.size
        if m == 0:
            return out, L1, L5, 0
        ts, ss = t[idx], sat[idx]
        ut = np.unique(t)
        native = float(np.median(np.diff(ut))) if ut.size > 1 else 1.0
        max_gap = cfg.max_gap_s or max(2.5 * native, 10.0)
        same = ss[1:] == ss[:-1]
        dt = ts[1:] - ts[:-1]
        l1, l5 = L1[idx], L5[idx]
        gf = l1 * lam1[idx] - l5 * lam5[idx]
        dgf = gf[1:] - gf[:-1]
        skipped = np.diff(pos) > 1
        thr = cfg.gf_thr_m + cfg.gf_rate_m_s * dt
        suspect = same & (dt <= max_gap) & ((np.abs(dgf) > thr) | lli[idx][1:] | skipped)
        hard = ~same | (dt > max_gap)
        d1, d5 = D1[idx], D5[idx]
        r1 = (l1[1:] - l1[:-1]) + 0.5 * (d1[1:] + d1[:-1]) * dt
        r5 = (l5[1:] - l5[:-1]) + 0.5 * (d5[1:] + d5[:-1]) * dt
        k1, k5 = np.round(r1), np.round(r5)
        fr = cfg.repair_frac + 0.05 * dt
        with np.errstate(invalid="ignore"):
            rep = (suspect & (dt <= cfg.repair_max_dt) & np.isfinite(r1) & np.isfinite(r5)
                   & (np.abs(r1 - k1) < fr) & (np.abs(r5 - k5) < fr)
                   & (np.abs(dgf - (lam1[idx][1:] * k1 - lam5[idx][1:] * k5)) < cfg.gf_thr_m))
        if not cfg.repair_slips:
            rep[:] = False
        new = np.ones(m, bool)
        new[1:] = hard | (suspect & ~rep)
        # cumulative integer corrections within each satellite (reset at satellite start)
        for arr, k in ((L1, k1), (L5, k5)):
            c = np.zeros(m)
            c[1:] = np.where(rep, k, 0.0)
            cs = np.cumsum(c)
            start = np.concatenate([[True], ~same])
            base = np.maximum.accumulate(np.where(start, np.arange(m), 0))
            arr[idx] -= cs - cs[base]
        out[idx] = np.cumsum(new) - 1
        return out, L1, L5, int(rep.sum())

    def _arcs(self, R) -> np.ndarray:
        """Arc id per row (rows sorted by slot, t); -1 = phase not usable."""
        cfg = self.cfg
        n = R["t"].size
        pok = R["phase_ok"].copy()
        t, slot, _gf, mw = R["t"], R["slot"], R["gf"], R["mw"]
        max_gap = cfg.max_gap_s or max(2.5 * (cfg.interval_s or 1.0), 10.0)
        new = np.ones(n, bool)
        if n > 1:
            same = slot[1:] == slot[:-1]
            dt = t[1:] - t[:-1]
            hr = R["hr"]
            cont = same & pok[:-1] & (dt <= max(max_gap, 3.0 * (cfg.interval_s or 1.0))) & (hr[1:] == hr[:-1])
            new[1:] = ~cont
        new |= R["lli"]
        # Melbourne-Wubbena: running mean within preliminary arcs, persistence check
        pre = np.cumsum(new | ~pok)
        mwl = mw.tolist()
        newl = new.tolist()
        pokl = pok.tolist()
        prel = pre.tolist()
        k_mw, floor = cfg.mw_k, cfg.mw_floor_m
        i = 0
        nmean = 0
        mean = 0.0
        m2 = 0.0
        cur = -1
        while i < n:
            if not pokl[i]:
                i += 1
                cur = -1
                continue
            if newl[i] or prel[i] != cur:
                cur = prel[i]
                nmean, mean, m2 = 1, mwl[i], 0.0
                i += 1
                continue
            x = mwl[i]
            if nmean >= 3:
                sd = (m2 / (nmean - 1)) ** 0.5
                thr = max(k_mw * sd, floor)
                if abs(x - mean) > thr:
                    nxt = i + 1
                    persist = (nxt < n and pokl[nxt] and prel[nxt] == cur and not newl[nxt]
                               and abs(mwl[nxt] - mean) > thr and abs(mwl[nxt] - x) < thr)
                    if persist:
                        newl[i] = True
                        nmean, mean, m2 = 1, x, 0.0
                        i += 1
                        continue
                    i += 1           # isolated MW outlier (code): skip in the mean
                    continue
            nmean += 1
            d = x - mean
            mean += d / nmean
            m2 += d * (x - mean)
            i += 1
        new = np.array(newl, bool) | ~pok
        arc = np.cumsum(new) - 1
        arc = np.where(pok, arc, -1)
        # minimum arc duration
        if n:
            df = pd.DataFrame({"arc": arc, "t": t})[pok]
            g = df.groupby("arc")["t"]
            dur = (g.max() - g.min())
            short = dur.index[dur.to_numpy() < cfg.min_arc_s - 1e-6].to_numpy()
            arc = np.where(np.isin(arc, short), -1, arc)
        # renumber
        ua, inv = np.unique(arc, return_inverse=True)
        base = 1 if (ua.size and ua[0] == -1) else 0
        arc = np.where(arc >= 0, inv - base, -1)
        return arc

    # ====================================================================== main entry
    def run(self, obs: pd.DataFrame, orbit, x0=None, mode: str = "kinematic") -> PppResult:
        if mode not in ("kinematic", "static"):
            raise ValueError("mode must be 'kinematic' or 'static'")
        self._mode = mode
        t_start = time.perf_counter()
        d = self.prepare(obs, orbit, x0)
        R = d["rows"]
        ne = d["ue"].size
        n_arc = int(R["arc"].max()) + 1 if R["arc"].size else 0
        # arc spans in epochs
        arcmap = np.full((ne, d["slots"].size), -1, np.int32)
        if n_arc:
            dfa = pd.DataFrame({"arc": R["arc"], "ep": R["epoch"], "slot": R["slot"]})[R["arc"] >= 0]
            g = dfa.groupby("arc").agg(e0=("ep", "min"), e1=("ep", "max"), slot=("slot", "first"))
            for a_, (e0, e1, sl) in zip(g.index.to_numpy(), g.to_numpy()):
                arcmap[e0:e1 + 1, sl] = a_
        tt = time.perf_counter()
        fwd = self._pass(d, arcmap, forward=True, n_arc=n_arc)
        self.timing["forward_s"] = time.perf_counter() - tt
        tt = time.perf_counter()
        bwd = None
        if self.cfg.smoother:
            bwd = self._pass(d, fwd["arcmap"], forward=False, n_arc=fwd["n_arc"], fwd_store=fwd["store"],
                             fwd_rowarc=fwd["row_arc"])
        self.timing["backward_s"] = time.perf_counter() - tt
        self.timing["total_s"] = time.perf_counter() - t_start
        return self._result(d, fwd, bwd, mode)

    # ====================================================================== one filter pass
    def _pass(self, d, arcmap, forward: bool, n_arc: int, fwd_store=None, fwd_rowarc=None):
        cfg = self.cfg
        R = d["rows"]
        ue, lo, hi = d["ue"], d["ep_lo"], d["ep_hi"]
        ne, ns = ue.size, d["slots"].size
        nc = 8 if cfg.gradients else 6
        nx = nc + ns
        x = np.zeros(nx)
        P = np.zeros((nx, nx))
        x[0:3] = d["rx_e"][0 if forward else -1]
        P[0:3, 0:3] = np.eye(3) * cfg.sigma_pos0 ** 2
        P[4, 4] = cfg.sigma_isb0 ** 2
        z0 = d["zwd_mod_e"][0] if cfg.zwd0 == "model" else float(cfg.zwd0)
        if cfg.tropo == "estimate":
            x[5], P[5, 5] = z0, cfg.sigma_zwd0 ** 2
        elif cfg.tropo == "fixed_model":
            x[5] = z0
        elif cfg.tropo == "fixed_zero":
            x[5] = 0.0
        else:
            raise ValueError(cfg.tropo)
        if cfg.gradients:
            P[6, 6] = P[7, 7] = cfg.sigma_grad0 ** 2
        cur_arc = np.full(ns, -1, np.int64)
        arcmap = arcmap.copy()
        isb_init = False
        nrow = R["t"].size
        use_P = np.zeros(nrow, bool)
        use_L = np.zeros(nrow, bool)
        res_P = np.full(nrow, np.nan)
        res_L = np.full(nrow, np.nan)
        row_arc = R["arc"].copy() if fwd_rowarc is None else fwd_rowarc.copy()
        out_x = np.full((ne, nc), np.nan)
        out_sd = np.full((ne, nc), np.nan)
        out_cov_pos = np.full((ne, 3, 3), np.nan)
        out_ns = np.zeros(ne, int)
        out_rmsL = np.full(ne, np.nan)
        sm_x = np.full((ne, nc), np.nan) if fwd_store is not None else None
        sm_sd = np.full((ne, nc), np.nan) if fwd_store is not None else None
        sm_cov_pos = np.full((ne, 3, 3), np.nan) if fwd_store is not None else None
        sm_resP = np.full(nrow, np.nan)
        sm_resL = np.full(nrow, np.nan)
        amb_fwd = {}
        amb_sm = {}
        store = [None] * ne if forward else None
        n_reset = 0
        n_rej_P = 0
        n_rej_L = 0
        rng = range(ne) if forward else range(ne - 1, -1, -1)
        t_prev = None
        e_prev = None
        for e in rng:
            r0, r1 = lo[e], hi[e]
            te = ue[e]
            dt = 0.0 if t_prev is None else abs(te - t_prev)
            t_prev = te
            # ---------------- prediction
            if dt > 0:
                if self._mode == "kinematic":
                    if cfg.pos_model == "white":
                        if cfg.predict_apriori and e_prev is not None:
                            # move the prediction with the a-priori (code/Doppler) track: a ship at 7 m/s
                            # moves 35 m per 5 s, comparable to the white-noise sigma
                            x[0:3] += d["rx_e"][e] - d["rx_e"][e_prev]
                        P[0:3, :] = 0.0
                        P[:, 0:3] = 0.0
                        P[0:3, 0:3] = np.eye(3) * cfg.sigma_pos_white ** 2
                    else:
                        Rm = d["R_e"][e]
                        Q = Rm.T @ np.diag([cfg.q_pos_h, cfg.q_pos_h, cfg.q_pos_v]) @ Rm
                        P[0:3, 0:3] += Q * dt
                P[4, 4] += cfg.q_isb * dt
                if cfg.tropo == "estimate":
                    P[5, 5] += cfg.q_zwd * dt
                if cfg.gradients:
                    P[6, 6] += cfg.q_grad * dt
                    P[7, 7] += cfg.q_grad * dt
            e_prev = e
            alive = np.nonzero(arcmap[e] >= 0)[0]
            if r1 <= r0:
                if forward:
                    store[e] = None
                continue
            sl = R["slot"][r0:r1]
            isE = R["isE"][r0:r1]
            disp = d["disp_e"][e]
            # geometry with predicted position
            dpos = R["apc"][r0:r1] - (x[0:3] + disp)
            rho = np.linalg.norm(dpos, axis=1)
            u = dpos / rho[:, None]
            trop = R["mwet"][r0:r1] * x[5]
            if cfg.gradients:
                azr = np.radians(R["az"][r0:r1])
                mgn = R["mg"][r0:r1] * np.cos(azr)
                mge = R["mg"][r0:r1] * np.sin(azr)
                trop = trop + mgn * x[6] + mge * x[7]
            base = rho + trop + isE * x[4]
            yP = R["P"][r0:r1] - R["corr"][r0:r1] - base
            if not isb_init and isE.any() and (isE == 0).any():
                x[4] = np.median(yP[isE == 1]) - np.median(yP[isE == 0])
                isb_init = True
                yP = yP - isE * x[4]
                base = base + isE * x[4]
            # gross code screen (clock-free: about the epoch median), then the clock prior
            okP = R["code_ok"][r0:r1].copy()
            if okP.sum() >= 4:
                vc = yP - np.median(yP[okP])
                vpos = np.einsum("ij,jk,ik->i", u, P[0:3, 0:3], u) + isE * P[4, 4]
                bad = np.abs(vc) > cfg.k_pre * np.sqrt(R["sig_P"][r0:r1] ** 2 + vpos + 4.0)
                if bad.sum() < okP.sum() - 3:
                    okP &= ~bad
            if not okP.any():
                okP = np.ones(r1 - r0, bool)
            # clock: white noise, prior centred on the code median
            ck = np.median(yP[okP])
            x[3] = ck
            P[3, :] = 0.0
            P[:, 3] = 0.0
            P[3, 3] = cfg.sigma_clk ** 2
            # ambiguities: new arcs
            arcs_here = arcmap[e]
            newa = alive[cur_arc[alive] != arcs_here[alive]]
            rows_slot = np.full(ns, -1)
            rows_slot[sl] = np.arange(r1 - r0)
            for j in newa:
                ri = rows_slot[j]
                k = nc + j
                P[k, :] = 0.0
                P[:, k] = 0.0
                P[k, k] = cfg.sigma_amb0 ** 2
                if ri >= 0:
                    x[k] = R["L"][r0 + ri] - R["P"][r0 + ri] + R["corr"][r0 + ri] - R["corr_phase"][r0 + ri]
                cur_arc[j] = arcs_here[j]
            idx = np.concatenate([np.arange(nc), nc + alive])
            loc = np.full(nx, -1)
            loc[idx] = np.arange(idx.size)
            na = idx.size
            xa = x[idx].copy()
            Pa = P[np.ix_(idx, idx)].copy()
            # backward pass: combine predicted with forward filtered (two-filter smoother)
            if fwd_store is not None and fwd_store[e] is not None:
                fidx, fx, fP = fwd_store[e]
                if fidx.size == idx.size and np.array_equal(fidx, idx):
                    S = fP + Pa
                    try:
                        cf = cho_factor(S)
                        K = cho_solve(cf, fP).T            # fP S^-1  (S, fP symmetric)
                    except np.linalg.LinAlgError:
                        K = fP @ np.linalg.pinv(S)
                    xs = fx + K @ (xa - fx)
                    Ps = fP - K @ fP
                    sm_x[e] = xs[:nc]
                    sm_sd[e] = np.sqrt(np.clip(np.diag(Ps)[:nc], 0, None))
                    sm_cov_pos[e] = Ps[0:3, 0:3]
                    # smoothed residuals
                    dps = R["apc"][r0:r1] - (xs[0:3] + disp)
                    rh = np.linalg.norm(dps, axis=1)
                    tr_ = R["mwet"][r0:r1] * xs[5]
                    if cfg.gradients:
                        tr_ = tr_ + mgn * xs[6] + mge * xs[7]
                    mod = rh + tr_ + xs[3] + isE * xs[4]
                    sm_resP[r0:r1] = R["P"][r0:r1] - R["corr"][r0:r1] - mod
                    la = loc[nc + sl]
                    amb = np.where(la >= 0, xs[np.clip(la, 0, None)], np.nan)
                    sm_resL[r0:r1] = R["L"][r0:r1] - R["corr_phase"][r0:r1] - mod - amb
                    for jj, a_ in zip(alive, arcs_here[alive]):
                        q = loc[nc + jj]
                        amb_sm[int(a_)] = (xs[q], np.sqrt(max(Ps[q, q], 0.0)))
            # ---------------- measurement update with outlier loop
            phase_rows = (row_arc[r0:r1] >= 0) & (loc[nc + sl] >= 0)
            okL = phase_rows.copy()
            yL_base = R["L"][r0:r1] - R["corr_phase"][r0:r1]
            yP_base = R["P"][r0:r1] - R["corr"][r0:r1]
            # design rows (local index)
            m = r1 - r0
            Hc = np.zeros((m, na))
            Hc[:, 0:3] = -u
            Hc[:, 3] = 1.0
            Hc[:, 4] = isE
            Hc[:, 5] = R["mwet"][r0:r1] if cfg.tropo == "estimate" else 0.0
            if cfg.gradients:
                Hc[:, 6] = mgn
                Hc[:, 7] = mge
            HL = Hc.copy()
            HL[np.arange(m)[phase_rows], loc[nc + sl[phase_rows]]] = 1.0
            sP, sL = R["sig_P"][r0:r1], R["sig_L"][r0:r1]
            accepted = False
            for _ in range(cfg.max_iter):
                hP = base + xa[3]
                la = loc[nc + sl]
                amb = np.where(okL, xa[np.clip(la, 0, None)], 0.0)
                vP = yP_base - hP
                vL = yL_base - hP - amb
                ip = np.nonzero(okP)[0]
                il = np.nonzero(okL)[0]
                H = np.vstack([Hc[ip], HL[il]])
                y = np.concatenate([vP[ip], vL[il]])
                rv = np.concatenate([sP[ip], sL[il]]) ** 2
                if y.size == 0:
                    break
                PHt = Pa @ H.T
                S = H @ PHt
                S[np.diag_indices_from(S)] += rv
                try:
                    cf = cho_factor(S)
                    K = cho_solve(cf, PHt.T).T
                except np.linalg.LinAlgError:
                    K = PHt @ np.linalg.pinv(S)
                dx = K @ y
                post = y - H @ dx
                nrm = np.abs(post) / np.sqrt(rv)
                npn = ip.size
                thr = np.concatenate([np.full(npn, cfg.k_code), np.full(il.size, cfg.k_phase)])
                ratio = nrm / thr
                w = int(np.argmax(ratio))
                if ratio[w] > 1.0 and y.size > 5:
                    if w < npn:
                        okP[ip[w]] = False
                        n_rej_P += 1
                    else:
                        ri = il[w - npn]
                        j = sl[ri]
                        q = loc[nc + j]
                        if forward:
                            # treat as an undetected slip: reset the ambiguity (new arc from here)
                            Pa[q, :] = 0.0
                            Pa[:, q] = 0.0
                            Pa[q, q] = cfg.sigma_amb0 ** 2
                            xa[q] = vL[ri] + amb[ri] - vP[ri] if okP[ri] else vL[ri] + amb[ri]
                            n_arc_new = n_arc
                            n_arc += 1
                            old = arcmap[e, j]
                            seg = arcmap[e:, j]
                            endk = np.argmax(seg != old) if np.any(seg != old) else seg.size
                            arcmap[e:e + endk, j] = n_arc_new
                            cur_arc[j] = n_arc_new
                            # relabel this slot's future rows of the old arc
                            mrow = (R["slot"][r0:] == j) & (row_arc[r0:] == old)
                            row_arc[r0:][mrow] = n_arc_new
                            n_reset += 1
                            if self.cfg.verbose:
                                print(f"reset {d['slots'][j]} at {te:.0f}")
                            # one reset per satellite per epoch; keep the obs (re-initialised)
                        else:
                            okL[ri] = False
                            n_rej_L += 1
                    continue
                IKH = np.eye(na) - K @ H
                Pa = IKH @ Pa @ IKH.T + (K * rv) @ K.T
                xa = xa + dx
                accepted = True
                break
            if not accepted:
                # epoch failed (too few obs): keep predicted state
                pass
            x[idx] = xa
            P[np.ix_(idx, idx)] = Pa
            use_P[r0:r1] = okP
            use_L[r0:r1] = okL
            # forward residuals with the updated state
            dps = R["apc"][r0:r1] - (xa[0:3] + disp)
            rh = np.linalg.norm(dps, axis=1)
            tr_ = R["mwet"][r0:r1] * xa[5]
            if cfg.gradients:
                tr_ = tr_ + mgn * xa[6] + mge * xa[7]
            mod = rh + tr_ + xa[3] + isE * xa[4]
            la = loc[nc + sl]
            res_P[r0:r1] = yP_base - mod
            res_L[r0:r1] = np.where(la >= 0, yL_base - mod - xa[np.clip(la, 0, None)], np.nan)
            out_x[e] = xa[:nc]
            out_sd[e] = np.sqrt(np.clip(np.diag(Pa)[:nc], 0, None))
            out_cov_pos[e] = Pa[0:3, 0:3]
            out_ns[e] = int(np.unique(sl[okP | okL]).size)
            if okL.any():
                out_rmsL[e] = float(np.sqrt(np.mean(res_L[r0:r1][okL] ** 2)))
            if forward:
                store[e] = (idx, xa.copy(), Pa.copy())
                for jj, a_ in zip(alive, arcmap[e][alive]):
                    q = loc[nc + jj]
                    amb_fwd[int(a_)] = (xa[q], np.sqrt(max(Pa[q, q], 0.0)))
        return {"x": out_x, "sd": out_sd, "cov_pos": out_cov_pos, "n_sat": out_ns, "rmsL": out_rmsL, "use_P": use_P,
                    "use_L": use_L, "res_P": res_P, "res_L": res_L, "store": store, "arcmap": arcmap, "n_arc": n_arc,
                    "row_arc": row_arc, "amb": amb_fwd, "amb_sm": amb_sm, "sm_x": sm_x, "sm_sd": sm_sd,
                    "sm_cov_pos": sm_cov_pos, "sm_resP": sm_resP, "sm_resL": sm_resL,
                    "n_reset": n_reset, "n_rej_P": n_rej_P, "n_rej_L": n_rej_L}

    # ====================================================================== result assembly
    def _result(self, d, fwd, bwd, mode) -> PppResult:
        cfg = self.cfg
        ue = d["ue"]
        R = d["rows"]

        def traj_from(xs, sds, covs, nsat, rms):
            tr = Trajectory(ue, xs[:, 0:3], nsat, rms, xs[:, 3], {"E": xs[:, 4]})
            Rm = d["R_e"]
            cov_enu = np.einsum("nij,njk,nlk->nil", Rm, covs, Rm)
            tr.extra.update(sig_e=np.sqrt(cov_enu[:, 0, 0]), sig_n=np.sqrt(cov_enu[:, 1, 1]),
                            sig_u=np.sqrt(cov_enu[:, 2, 2]), zwd=xs[:, 5], zwd_sigma=sds[:, 5],
                            ztd=d["zhd_e"] + xs[:, 5], zhd_apriori=d["zhd_e"])
            return tr

        tf = traj_from(fwd["x"], fwd["sd"], fwd["cov_pos"], fwd["n_sat"], fwd["rmsL"])
        if bwd is not None:
            sx, ssd, scov = bwd["sm_x"], bwd["sm_sd"], bwd["sm_cov_pos"]
            # epochs without a smoothed value fall back to forward
            miss = ~np.isfinite(sx[:, 0])
            sx[miss], ssd[miss], scov[miss] = fwd["x"][miss], fwd["sd"][miss], fwd["cov_pos"][miss]
            ts = traj_from(sx, ssd, scov, fwd["n_sat"], fwd["rmsL"])
        else:
            ts = tf
        ep = pd.DataFrame({"gpst": ue, "n_sat": fwd["n_sat"], "rms_phase_fwd": fwd["rmsL"],
                           "zhd_apriori": d["zhd_e"], "zwd_model": d["zwd_mod_e"]})
        for name, tr in (("fwd", tf), ("", ts)):
            sfx = f"_{name}" if name else ""
            ep[f"x{sfx}"], ep[f"y{sfx}"], ep[f"z{sfx}"] = tr.xyz.T
            ep[f"h{sfx}"] = tr.h
            for k in ("sig_e", "sig_n", "sig_u", "zwd", "zwd_sigma", "ztd"):
                ep[f"{k}{sfx}"] = tr.extra[k]
            ep[f"clock{sfx}"] = tr.clock
            ep[f"isb_E{sfx}"] = tr.isb["E"]
        res = pd.DataFrame({"gpst": R["t"], "sat": d["slots"][R["slot"]], "el": R["el"], "az": R["az"],
                            "arc": fwd["row_arc"], "res_code_fwd": fwd["res_P"], "res_phase_fwd": fwd["res_L"],
                            "used_code": fwd["use_P"], "used_phase": fwd["use_L"]})
        if bwd is not None:
            res["res_code"] = bwd["sm_resP"]
            res["res_phase"] = bwd["sm_resL"]
            res["used_code_bwd"] = bwd["use_P"]
            res["used_phase_bwd"] = bwd["use_L"]
        # ambiguity table
        rows = []
        ra = fwd["row_arc"]
        if (ra >= 0).any():
            g = pd.DataFrame({"arc": ra, "t": R["t"], "sat": d["slots"][R["slot"]]})[ra >= 0].groupby("arc")
            info = g.agg(sat=("sat", "first"), t0=("t", "min"), t1=("t", "max"), n=("t", "size"))
            for a_, r in info.iterrows():
                v, s = fwd["amb"].get(int(a_), (np.nan, np.nan))
                vs, ss = (bwd["amb_sm"].get(int(a_), (np.nan, np.nan)) if bwd is not None else (np.nan, np.nan))
                rows.append((int(a_), r.sat, r.t0, r.t1, int(r.n), v, s, vs, ss))
        amb = pd.DataFrame(rows, columns=["arc", "sat", "t0", "t1", "n", "amb_fwd_m", "sigma_fwd_m",
                                          "amb_smoothed_m", "sigma_smoothed_m"])
        sig3 = np.sqrt(tf.extra["sig_e"] ** 2 + tf.extra["sig_n"] ** 2 + tf.extra["sig_u"] ** 2)
        diag = {"n_epochs": int(ue.size), "n_rows": int(R["t"].size), "n_arcs": int(amb.shape[0]),
                    "n_slips_repaired": int(getattr(self, "n_repaired", 0)),
                    "n_resets": fwd["n_reset"], "n_rej_code": fwd["n_rej_P"], "n_rej_phase_bwd": (bwd or {}).get("n_rej_L", 0),
                    "conv_formal_10cm_s": _conv_time(ue, sig3, 0.10), "conv_formal_5cm_s": _conv_time(ue, sig3, 0.05),
                    "timing": dict(self.timing), "mode": mode}
        return PppResult(ts, tf, ep, res, amb, diag, cfg)


def _interp_ifcb(tab: pd.DataFrame, sat, t, max_dt: float = 90.0) -> np.ndarray:
    """IFCB correction per row from a reference table (linear in time, 0 where not covered)."""
    out = np.zeros(t.size)
    for s, g in tab.groupby("sat"):
        m = sat == s
        if not m.any():
            continue
        tt, vv = g["gpst"].to_numpy(float), g["ifcb_m"].to_numpy(float)
        o = np.argsort(tt)
        tt, vv = tt[o], vv[o]
        i = np.clip(np.searchsorted(tt, t[m]), 1, tt.size - 1)
        ok = (np.abs(tt[i] - t[m]) <= max_dt) | (np.abs(tt[i - 1] - t[m]) <= max_dt)
        ok &= (tt[i] - tt[i - 1]) <= 2 * max_dt
        out[m] = np.where(ok, np.interp(t[m], tt, vv), 0.0)
    return out


def estimate_satellite_biases(obs15: pd.DataFrame, obs12: pd.DataFrame | None, orbit, xyz_arp, cfg: PppConfig,
                              min_el: float = 15.0):
    """Satellite-specific corrections from a geodetic reference station with known coordinates.

    1. Code biases: static PPP (L1/L5 IF) at the known ARP (position prior 1 mm); the per-satellite mean of
       the smoothed code residuals (elevation > min_el) minus the per-system median is the satellite's
       IF(L1C/L5) code bias relative to the clock product's reference (GPS C1W/C2W, Galileo C1C/C5Q) -
       dominated by GPS L5 inter-signal biases (several m in IF). Returned as {sat: m} (add to model).
    2. GPS L1/L5 inter-frequency clock bias variation (IFCB, Block IIF/III; the clocks refer to L1/L2):
       d = [L_IF(L1,L2) - model_12] - [L_IF(L1,L5) - model_15] per row (geometry, clock, troposphere and
       ionosphere cancel; satellite/receiver PCO/PCV and wind-up differences are modelled), minus its arc
       mean and the epoch median over satellites. Returned as DataFrame [gpst, sat, ifcb_m]
       (sign: add to the modelled L1/L5 phase). Galileo E1/E5a is the clock reference pair: no IFCB.
    The reference station is a different receiver/site: the corrections are satellite properties.
    """
    xyz_arp = np.asarray(xyz_arp, float)
    c15 = replace(cfg, sigma_pos0=0.001, code_bias={}, ifcb=None)
    f = PppFilter(c15)
    res = f.run(obs15, orbit, x0=xyz_arp, mode="static")
    r = res.residuals
    u = r[r["used_code"] & (r["el"] > min_el) & np.isfinite(r["res_code"])]
    mb = u.groupby("sat")["res_code"].mean()
    out_b = {}
    for sysl in "GE":
        v = mb[mb.index.str[0] == sysl]
        if len(v):
            out_b.update((v - v.median()).to_dict())
    ifcb = pd.DataFrame(columns=["gpst", "sat", "ifcb_m"])
    if obs12 is not None:
        c12 = replace(c15, systems=("G",), band5_freq={"G": 1227.60e6})
        f15 = PppFilter(replace(c15, systems=("G",)))
        f12 = PppFilter(c12)
        f15._mode = f12._mode = "static"
        d15 = f15.prepare(obs15[obs15["sys"].astype(str) == "G"], orbit, x0=xyz_arp)
        d12 = f12.prepare(obs12, orbit, x0=xyz_arp)

        def oc(d):
            R = d["rows"]
            rx = xyz_arp + d["disp_e"][R["epoch"]]
            rho = np.linalg.norm(R["apc"] - rx, axis=1)
            return pd.DataFrame({"gpst": R["t"], "sat": d["slots"][R["slot"]], "arc": R["arc"],
                                 "oc": R["L"] - R["corr_phase"] - rho})[R["arc"] >= 0]
        a, b = oc(d15), oc(d12)
        m = a.merge(b, on=["gpst", "sat"], suffixes=("15", "12"))
        m["d"] = m["oc12"] - m["oc15"]
        m["key"] = m["arc15"].astype(str) + "_" + m["arc12"].astype(str)
        m["d"] -= m.groupby("key")["d"].transform("mean")
        m["d"] -= m.groupby("gpst")["d"].transform("median")
        # arcs shorter than 30 min carry little information
        dur = m.groupby("key")["gpst"].transform(lambda v: v.max() - v.min())
        m = m[dur >= 1800.0]
        ifcb = m[["gpst", "sat"]].assign(ifcb_m=-m["d"].to_numpy()).reset_index(drop=True)
    return out_b, ifcb, res


def _conv_time(t, err, thr):
    """Time from the first epoch after which err stays below thr (NaN if never)."""
    good = np.isfinite(err) & (err < thr)
    if not good.any() or not good[-1]:
        return float("nan")
    bad = np.nonzero(~good)[0]
    k = bad[-1] + 1 if bad.size else 0
    return float(t[k] - t[0])


def convergence_time(t, err, thr):
    """Public: seconds from start until err (e.g. 3-D error vs truth) stays below thr."""
    return _conv_time(np.asarray(t, float), np.asarray(err, float), thr)
