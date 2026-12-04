"""Observation-model building blocks: light time, Sagnac, iono-free combinations, Klobuchar,
broadcast group delays and the satellite relativistic clock term.

Clock conventions (important when mixing products)
--------------------------------------------------
* ``BroadcastOrbit.states().clk`` already contains the periodic relativistic term
  dt_rel = F e sqrt(A) sin(E) (IS-GPS-200 20.3.3.3.3.1).
* IGS/MGEX precise clocks (SP3/CLK) do **not** contain the periodic relativistic term (IGS
  convention; the secular part is absorbed in the clock). It must be added by the user as
  dt_rel = -2 (r . v) / c^2. ``PreciseOrbit.states(..., relativity=True)`` (default) adds it so that
  both orbit classes return the same quantity: the satellite clock offset to apply to the code,
  referenced to the system's dual-frequency iono-free combination (GPS L1/L2 P, Galileo E1/E5a,
  BeiDou B1I/B3I).
* Single-frequency users subtract the broadcast group delay: GPS L1 -> dt - TGD; Galileo E1 ->
  dt - BGD(E5a/E1); BeiDou B1I -> dt - TGD1 (see ``broadcast_group_delays``).
"""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from ..config import OMEGA_E, C


# ------------------------------------------------------------------------------------- geometry
def sagnac_rotate(pos: np.ndarray, tau) -> np.ndarray:
    """Rotate ECEF satellite positions at transmit time into the ECEF frame at reception time.

    pos (N,3) [m]; tau (N,) or scalar signal travel time [s]. Rotation by -OMEGA_E * tau about z.
    """
    pos = np.atleast_2d(pos)
    th = OMEGA_E * np.asarray(tau, float)
    c, s = np.cos(th), np.sin(th)
    return np.stack([c * pos[:, 0] + s * pos[:, 1],
                     -s * pos[:, 0] + c * pos[:, 1],
                     pos[:, 2]], axis=1)


def relativistic_clock(pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
    """Periodic relativistic satellite clock correction [s]: -2 r.v / c^2 (add to the clock)."""
    return -2.0 * np.einsum("ij,ij->i", pos, vel) / C ** 2


def transmit_states(orbit, sat, t_rx, pr, with_velocity: bool = False):
    """Satellite states at transmit time from the pseudorange: t_tx = t_rx - pr/c - dt_sat.

    pr already contains the receiver clock, so this needs no receiver position. The satellite clock
    is evaluated at t_rx - pr/c and the position at t_tx (second states call, exact).
    Returns (SatStates at t_tx, t_tx).
    """
    t0 = np.asarray(t_rx, float) - np.asarray(pr, float) / C
    st0 = orbit.states(sat, t0)
    t_tx = t0 - np.nan_to_num(st0.clk)
    st = orbit.states(sat, t_tx, with_velocity=with_velocity)
    return st, t_tx


def geometric_range(orbit, sat, t_rx, rx_xyz, n_iter: int = 3, with_velocity: bool = False):
    """Light-time iterated geometric range from receiver position(s) at reception time t_rx.

    Returns (rho (N,), sat_pos_rotated (N,3), SatStates at transmit time, tau).
    Uses the geometric light-time solution (no pseudorange needed); satellite clock ignored for the
    transmit epoch here (callers using pseudoranges should prefer ``transmit_states``).
    """
    t_rx = np.asarray(t_rx, float)
    rx = np.broadcast_to(np.asarray(rx_xyz, float), (t_rx.size, 3))
    tau = np.full(t_rx.size, 0.075)
    st = None
    for _ in range(n_iter):
        st = orbit.states(sat, t_rx - tau, with_velocity=with_velocity)
        ps = sagnac_rotate(st.pos, tau)
        rho = np.linalg.norm(ps - rx, axis=1)
        tau = rho / C
    ps = sagnac_rotate(st.pos, tau)
    rho = np.linalg.norm(ps - rx, axis=1)
    return rho, ps, st, tau


# -------------------------------------------------------------------------- frequency combinations
def _f12(sys):
    sys = np.asarray(sys).astype(str)
    f1 = np.array([config.FREQ[s]["1"] for s in "GEC"])
    f5 = np.array([config.FREQ[s]["5"] for s in "GEC"])
    idx = np.searchsorted(np.array(list("CEG")), sys)       # C=0, E=1, G=2
    order = np.array([2, 1, 0])                               # map to G,E,C rows
    k = order[idx]
    return f1[k], f5[k]


def iono_free(x1, x5, sys) -> np.ndarray:
    """Iono-free combination of band-1/band-5 observables in metres (code or phase*lambda).

    IF = (f1^2 x1 - f5^2 x5) / (f1^2 - f5^2). sys: per-row system letters or a single letter.
    """
    f1, f5 = _f12(np.broadcast_to(np.asarray(sys), np.shape(x1)))
    g1, g5 = f1 ** 2, f5 ** 2
    return (g1 * np.asarray(x1, float) - g5 * np.asarray(x5, float)) / (g1 - g5)


def iono_free_phase(l1_cyc, l5_cyc, sys) -> np.ndarray:
    """Iono-free carrier phase in metres from phases in cycles."""
    f1, f5 = _f12(np.broadcast_to(np.asarray(sys), np.shape(l1_cyc)))
    return iono_free(np.asarray(l1_cyc) * C / f1, np.asarray(l5_cyc) * C / f5, sys)


def geometry_free(x1, x5) -> np.ndarray:
    return np.asarray(x1, float) - np.asarray(x5, float)


def iono_scale(sys, band: str = "1") -> np.ndarray:
    """(f_L1GPS / f)^2 factor for scaling an L1-GPS ionospheric delay to a band."""
    sys = np.asarray(sys).astype(str)
    fb = np.array([config.FREQ[s][band] for s in "GEC"])
    k = np.array([2, 1, 0])[np.searchsorted(np.array(list("CEG")), sys)]
    return (config.FREQ["G"]["1"] / fb[k]) ** 2


# ------------------------------------------------------------------------------------- nav header
def read_nav_header(path: Path) -> dict:
    """Parse ionospheric/time-system corrections from a RINEX 3 nav header.

    Returns {"GPSA": (4,), "GPSB": (4,), "GAL": (3,), "BDSA": ..., "BDSB": ..., "time_corr": {...}}
    (missing keys omitted).
    """
    path = Path(path)
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    out: dict = {"time_corr": {}}
    for ln in raw.decode("ascii", errors="replace").splitlines():
        label = ln[60:].strip()
        if label == "IONOSPHERIC CORR":
            key = ln[0:4].strip()
            vals = [float(ln[5 + 12 * k:17 + 12 * k].replace("D", "E").strip() or 0) for k in range(4)]
            out[key] = np.array(vals[:3] if key == "GAL" else vals)
        elif label == "TIME SYSTEM CORR":
            out["time_corr"][ln[0:4].strip()] = ln[5:60].split()
        elif "END OF HEADER" in ln:
            break
    return out


def klobuchar_params_for_day(day: str):
    """(alpha, beta) GPS Klobuchar coefficients from the dataset's daily nav header, or None."""
    h = read_nav_header(config.RAW / "laura_bassi" / day / "nav.rnx.gz")
    if "GPSA" in h and "GPSB" in h:
        return h["GPSA"], h["GPSB"]
    return None


def klobuchar(gpst, lat_deg, lon_deg, az_deg, el_deg, alpha, beta) -> np.ndarray:
    """GPS broadcast (Klobuchar, IS-GPS-200 20.3.3.5.2.5) L1 ionospheric delay [m], vectorized.

    Scale to other frequencies with ``iono_scale``. Applied to Galileo/BeiDou too (documented
    approximation; BeiDou's own BDSA/BDSB model differs slightly).
    """
    alpha, beta = np.asarray(alpha, float), np.asarray(beta, float)
    phi_u = np.asarray(lat_deg, float) / 180.0
    lam_u = np.asarray(lon_deg, float) / 180.0
    a = np.radians(np.asarray(az_deg, float))
    e = np.asarray(el_deg, float) / 180.0                    # semicircles
    psi = 0.0137 / (e + 0.11) - 0.022
    phi_i = np.clip(phi_u + psi * np.cos(a), -0.416, 0.416)
    lam_i = lam_u + psi * np.sin(a) / np.cos(phi_i * np.pi)
    phi_m = phi_i + 0.064 * np.cos((lam_i - 1.617) * np.pi)
    t = (43200.0 * lam_i + np.asarray(gpst, float)) % 86400.0
    f = 1.0 + 16.0 * (0.53 - e) ** 3
    amp = np.clip(alpha[0] + phi_m * (alpha[1] + phi_m * (alpha[2] + phi_m * alpha[3])), 0, None)
    per = np.clip(beta[0] + phi_m * (beta[1] + phi_m * (beta[2] + phi_m * beta[3])), 72000.0, None)
    x = 2 * np.pi * (t - 50400.0) / per
    small = np.abs(x) < 1.57
    di = np.where(small, 5e-9 + amp * (1 - x ** 2 / 2 + x ** 4 / 24), 5e-9)
    return C * f * di


# -------------------------------------------------------------------------- broadcast group delay
F_B3I = 1268.52e6
K_B1B3 = config.FREQ["C"]["1"] ** 2 / (config.FREQ["C"]["1"] ** 2 - F_B3I ** 2)   # 2.944


def broadcast_group_delays(nav: pd.DataFrame, clock_ref: str = "broadcast") -> dict:
    """Per-satellite band-1 group delay [s] from broadcast nav (median over the file), such that the
    single-frequency band-1 satellite clock = clk - delay.

    clock_ref="broadcast" (clk from BroadcastOrbit): GPS TGD; Galileo BGD(E5a/E1) from F/NAV records
    (falls back to all records); BeiDou TGD1 (broadcast BeiDou clocks refer to B3I).
    clock_ref="precise" (clk from IGS/MGEX products, iono-free references L1/L2, E1/E5a, B1I/B3I):
    GPS and Galileo identical (TGD/BGD are defined w.r.t. the same iono-free pair); BeiDou
    -(K-1) TGD1 with K = f_B1I^2/(f_B1I^2 - f_B3I^2), because dt_IF = dt_B3 - K TGD1 and
    dt_B1I = dt_B3 - TGD1.
    GPS L1C/A vs L1P (P1-C1 DCB, few dm) is not included.
    """
    out = {}
    for s, g in nav.groupby("sat"):
        if s[0] == "E":
            f = g[(g["f22"].fillna(0).astype(int) & 2) > 0]
            g = f if len(f) else g
        v = g["tgd"].to_numpy(float)
        v = v[np.isfinite(v)]
        if v.size:
            val = float(np.median(v))
            if clock_ref == "precise" and s[0] == "C":
                val = -(K_B1B3 - 1.0) * val
            out[s] = val
    return out


def broadcast_clock_to_if(clk, sat, tgd_bcast: dict) -> np.ndarray:
    """Convert BroadcastOrbit clocks to the IGS iono-free clock reference (only BeiDou changes:
    dt_IF(B1I/B3I) = dt_B3I - K TGD1). For broadcast-vs-precise clock comparisons."""
    sat = np.asarray(sat).astype(str)
    tg = pd.Series(sat).map(tgd_bcast).fillna(0.0).to_numpy(float)
    return np.asarray(clk, float) - np.where(np.char.startswith(sat, "C"), K_B1B3 * tg, 0.0)
