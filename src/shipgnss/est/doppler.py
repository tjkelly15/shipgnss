"""Epoch-wise receiver velocity and clock drift from band-1 Doppler (D1, Hz).

Observation: range rate  rr = -lambda_1 * D1  [m/s]  (approaching satellite -> positive Doppler).
Model per satellite:  rr = u . (v_sat - v_rx) + d - c dt_sat_dot + sagnac_rate + e
  u = unit vector receiver -> satellite (ECEF, transmit-time satellite position), d = clock drift [m/s]
  (one common drift: all signals come from one oscillator), sagnac_rate = OMEGA_E/c (vy_s x_r - vx_s y_r).
Satellite velocity and clock drift come from the orbit by central differences (+-0.5 s), so the same
code works with BroadcastOrbit and PreciseOrbit. Receiver position comes from a Trajectory
(e.g. the WLS solution), interpolated to each epoch.
Unknowns (v_rx ECEF, d) are solved by batched weighted LS with sin^2(el) weights, elevation mask and
leave-one-out outlier rejection; velocity is reported in local ENU [m/s].
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..config import OMEGA_E, C
from ..core.geodesy import ecef2lla, enu_rotation
from .trajectory import Trajectory
from .wls import azel_batch, pack_epochs, select_epochs


def doppler_velocity(obs: pd.DataFrame, orbit, traj: Trajectory, systems=("G", "E", "C"),
                     elev_mask: float = 10.0, sigma0: float = 0.05, k_sigma: float = 4.0,
                     floor: float = 0.3, max_reject: int = 4, epochs=None, decimate_s=None,
                     chunk: int = 20000) -> pd.DataFrame:
    """Returns DataFrame [gpst, ve, vn, vu, drift, n_sat, rms, vx, vy, vz] (m/s; drift in m/s)."""
    obs = select_epochs(obs, epochs, decimate_s)
    sysv = obs["sys"].astype(str).to_numpy()
    d1 = obs["D1"].to_numpy(float)
    c1 = obs["C1"].to_numpy(float)
    keep = np.isin(sysv, systems) & np.isfinite(d1) & np.isfinite(c1) & (c1 > 1.5e7) & (c1 < 5e7)
    t = obs["gpst"].to_numpy(float)[keep]
    sat = obs["sat"].astype(str).to_numpy()[keep]
    sysv, d1, c1 = sysv[keep], d1[keep], c1[keep]
    xr = traj.interp(t)
    ok = np.all(np.isfinite(xr), axis=1)
    t, sat, sysv, d1, c1, xr = t[ok], sat[ok], sysv[ok], d1[ok], c1[ok], xr[ok]
    order = np.argsort(t, kind="stable")
    t, sat, sysv, d1, c1, xr = t[order], sat[order], sysv[order], d1[order], c1[order], xr[order]
    cols = ["gpst", "ve", "vn", "vu", "drift", "n_sat", "rms", "vx", "vy", "vz"]
    if t.size == 0:
        return pd.DataFrame({c: np.zeros(0) for c in cols})
    lam = C / pd.Series(sysv).map({s: config.FREQ[s]["1"] for s in "GEC"}).to_numpy(float)
    rr = -lam * d1
    # satellite states at transmit time +- 0.5 s in a single call
    t_tx = t - c1 / C
    n = t.size
    st = orbit.states(np.concatenate([sat, sat]), np.concatenate([t_tx - 0.5, t_tx + 0.5]))
    p0, p1 = st.pos[:n], st.pos[n:]
    pos, vel = 0.5 * (p0 + p1), p1 - p0
    cdrift = st.clk[n:] - st.clk[:n]
    good = st.valid[:n] & st.valid[n:] & np.isfinite(cdrift)
    t, sat, rr, xr, pos, vel, cdrift = t[good], sat[good], rr[good], xr[good], pos[good], vel[good], \
        cdrift[good]
    # Earth rotation handled as in RTKLIB resdop: un-rotated geometry + additive Sagnac range-rate term
    # (the receiver-velocity part of that term, ~1e-5 m/s, is neglected).
    los = pos - xr
    u = los / np.linalg.norm(los, axis=1)[:, None]
    sag = OMEGA_E / C * (vel[:, 0] * xr[:, 1] - vel[:, 1] * xr[:, 0])   # d/dt of w/c (xs*yr - ys*xr)
    y = rr - (1.0 - rr / C) * np.einsum("ij,ij->i", u, vel) + C * cdrift - sag   # (1 - rho_dot/c): dt_tx/dt_rx     # = -u.v_rx + d
    ue, e_of, slot, m = pack_epochs(t)
    ne = ue.size
    V = np.full((ne, 3), np.nan)
    D = np.full(ne, np.nan)
    NS = np.zeros(ne, int)
    RMS = np.full(ne, np.nan)
    XR = np.full((ne, 3), np.nan)
    for c0 in range(0, ne, chunk):
        c1_ = min(ne, c0 + chunk)
        rows = np.where((e_of >= c0) & (e_of < c1_))[0]
        ee, ss = e_of[rows] - c0, slot[rows]
        E = c1_ - c0
        Y = np.zeros((E, m)); U = np.zeros((E, m, 3)); SP = np.zeros((E, m, 3)); VAL = np.zeros((E, m), bool)
        Y[ee, ss] = y[rows]; U[ee, ss] = u[rows]; SP[ee, ss] = pos[rows]; VAL[ee, ss] = True
        x_ep = np.zeros((E, 3))
        x_ep[ee] = xr[rows]
        XR[c0:c1_] = x_ep
        _, el, *_ = azel_batch(x_ep, SP)
        use = VAL & (el >= elev_mask)
        w = np.sin(np.radians(np.clip(el, 1, 90))) ** 2 / sigma0 ** 2
        H = np.concatenate([-U, np.ones((E, m, 1))], axis=2)
        rej = np.zeros((E, m), bool)
        for rnd in range(max_reject + 1):
            uu = use & ~rej
            ww = np.where(uu, w, 0.0)
            Hw = H * ww[..., None]
            N = np.matmul(Hw.transpose(0, 2, 1), H)
            b = np.einsum("emi,em->ei", Hw, Y)
            nu = uu.sum(1)
            solv = nu >= 5
            N[~solv] = np.eye(4)
            b[~solv] = 0
            sol = np.linalg.solve(N, b[..., None])[..., 0]
            v = np.where(uu, Y - np.einsum("emi,ei->em", H, sol), 0.0)
            if rnd == max_reject:
                break
            vn = v * np.sqrt(ww) * sigma0
            vn2 = vn ** 2
            k = np.argmax(vn2, axis=1)
            vk2 = vn2[np.arange(E), k]
            dof = nu - 4
            s_loo = np.sqrt(np.clip(vn2.sum(1) - vk2, 0, None) / np.clip(dof - 1, 1, None))
            bad = (dof >= 2) & (np.sqrt(vk2) > np.maximum(k_sigma * s_loo, floor))
            if not bad.any():
                break
            rej[np.where(bad)[0], k[bad]] = True
        sol[~solv] = np.nan
        V[c0:c1_], D[c0:c1_] = sol[:, :3], sol[:, 3]
        NS[c0:c1_] = np.where(solv, nu, 0)
        RMS[c0:c1_] = np.where(solv & (nu > 4), np.sqrt((v ** 2).sum(1) / np.clip(nu, 1, None)), np.nan)
    lat, lon, _ = ecef2lla(np.nan_to_num(XR))
    R = enu_rotation(lat, lon)
    venu = np.einsum("eij,ej->ei", R, V)
    return pd.DataFrame({"gpst": ue, "ve": venu[:, 0], "vn": venu[:, 1], "vu": venu[:, 2], "drift": D,
                         "n_sat": NS, "rms": RMS, "vx": V[:, 0], "vy": V[:, 1], "vz": V[:, 2]})
