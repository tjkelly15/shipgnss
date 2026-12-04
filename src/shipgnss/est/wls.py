"""Epoch-wise multi-GNSS weighted-least-squares code solution (single point positioning).

Model per satellite i of system s at epoch k (all metres):
    P_i = |R(tau) r_sat,i(t_tx) - x_k| + b_{k,s} - c dt_sat,i + T_i + I_i + e_i
* one receiver clock per system b_{k,s}; reported as ``clock`` = b_ref (reference = first system of
  ``systems``, normally GPS) and ``isb[s] = b_s - b_ref`` (inter-system bias incl. system-time offsets
  and receiver hardware delays).
* t_tx = t_rx - P/c - dt_sat (``obsmodel.transmit_states``); Earth rotation applied with tau = rho/c.
* single-frequency (iono "none"/"klobuchar"): band-1 code (L1C/E1/B1I) with the broadcast group
  delays (GPS TGD, Galileo BGD E5a/E1, BeiDou TGD1) applied to the satellite clock when available.
  "iono-free": (f1^2 C1 - f5^2 C5)/(f1^2 - f5^2) on rows having both codes (no TGD; residual
  L1C/L5-vs-L1/L2 clock-reference biases of a few dm per GPS satellite remain unmodelled).
* tropo "none" | "dry" (Saastamoinen ZHD from a standard atmosphere x Niell dry) | "dry+wet"
  (+ Saastamoinen ZWD from the standard-atmosphere humidity x Niell wet). See ``core.tropo``.
* weighting "sin2el" (sigma^2 = sigma0^2 / sin^2 el) or "equal".
* Gauss-Newton, batched over all epochs of a chunk at once (padded (epoch, slot) arrays, batched
  normal equations). The first iterations use Cauchy IRLS weights about the epoch median residual
  (robust start from the header approximate position), then residuals > gross_m from the epoch median
  are dropped, then iterative outlier rejection: per epoch, the largest externally studentised
  residual (exact leave-one-out, using the redundancy numbers) is removed if it exceeds
  max(k_sigma * deleted sigma, floor_m), and the epoch is re-solved.
* Group delays for precise products: set ``orbit.group_delays =
  obsmodel.broadcast_group_delays(nav, clock_ref="precise")``. BeiDou single-frequency with ESA
  precise clocks still shows ~3 m per-satellite clock-datum inconsistencies (see s1 checks): prefer
  G+E with precise products until satellite code biases (OSB) are applied.
* Iono-free BeiDou B1I/B2a: the B2a group delay is not in the D1/D2 nav message, so per-satellite
  biases of several metres remain with broadcast clocks; GPS L1C/L5 IF lacks the CNAV ISCs (dm).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .. import config
from ..config import C
from ..core import obsmodel, tropo
from ..core.geodesy import ecef2lla, enu_rotation
from ..timeutil import utc_from_gpst
from .trajectory import Trajectory

TROPO_MODES = ("none", "dry", "dry+wet")
IONO_MODES = ("none", "klobuchar", "iono-free")


def select_epochs(obs: pd.DataFrame, epochs=None, decimate_s: float | None = None) -> pd.DataFrame:
    """Rows of obs at the given epochs (gpst, matched to 1 ms) and/or within 0.25 s of multiples of
    decimate_s (the receiver's stamps drift by a few ms around the nominal second)."""
    t = obs["gpst"].to_numpy()
    keep = np.ones(t.size, bool)
    if decimate_s:
        r = np.mod(t, decimate_s)
        keep &= np.minimum(r, decimate_s - r) < 0.25
    if epochs is not None:
        keep &= np.isin(np.round(t, 3), np.round(np.asarray(epochs, float), 3))
    return obs[keep] if not keep.all() else obs


def pack_epochs(t: np.ndarray):
    """For rows sorted by t: (unique epochs, epoch index per row, slot per row, max slots)."""
    ue, start, counts = np.unique(t, return_index=True, return_counts=True)
    e_of = np.repeat(np.arange(ue.size), counts)
    slot = np.arange(t.size) - start[e_of]
    return ue, e_of, slot, int(counts.max()) if counts.size else 0


def azel_batch(x: np.ndarray, sp: np.ndarray):
    """x (E,3) receiver ECEF, sp (E,M,3) satellite ECEF -> az, el [deg] (E,M), lat, lon, h (E,)."""
    lat, lon, h = ecef2lla(x)
    rot = enu_rotation(lat, lon)                     # (E,3,3)
    enu = np.einsum("eij,emj->emi", rot, sp - x[:, None, :])
    el = np.degrees(np.arctan2(enu[..., 2], np.hypot(enu[..., 0], enu[..., 1])))
    az = np.degrees(np.arctan2(enu[..., 0], enu[..., 1])) % 360.0
    return az, el, lat, lon, h


def _doy(gpst0: float) -> float:
    return float(utc_from_gpst(gpst0).timetuple().tm_yday)


class WlsSolver:
    def __init__(self, orbit, systems=("G", "E", "C"), iono: str = "klobuchar", tropo: str = "dry+wet",
                 elev_mask: float = 10.0, weighting: str = "sin2el", klobuchar=None,
                 group_delays="auto", sigma0: float = 1.0, k_sigma: float = 4.0, floor_m: float = 3.0,
                 max_reject: int = 4, n_iter: int = 6, x0=None, cn0_min: float | None = None,
                 gross_m: float = 300.0, chunk: int = 20000, verbose: bool = False):
        if tropo not in TROPO_MODES:
            raise ValueError(f"tropo must be one of {TROPO_MODES}")
        if iono not in IONO_MODES:
            raise ValueError(f"iono must be one of {IONO_MODES}")
        if iono == "klobuchar" and klobuchar is None:
            raise ValueError("iono='klobuchar' needs klobuchar=(alpha, beta); "
                             "see obsmodel.klobuchar_params_for_day(day)")
        self.orbit = orbit
        self.systems = tuple(systems)
        self.iono, self.tropo = iono, tropo
        self.elev_mask, self.weighting = elev_mask, weighting
        self.klob = klobuchar
        if isinstance(group_delays, str) and group_delays == "auto":
            nav = getattr(orbit, "nav", None)
            group_delays = obsmodel.broadcast_group_delays(nav) if nav is not None else \
                getattr(orbit, "group_delays", None)
        self.tgd = group_delays or {}
        self.sigma0, self.k_sigma, self.floor_m = sigma0, k_sigma, floor_m
        self.max_reject, self.n_iter, self.gross_m = max_reject, n_iter, gross_m
        self.x0 = None if x0 is None else np.asarray(x0, float)
        self.cn0_min = cn0_min
        self.chunk = chunk
        self.verbose = verbose
        self.timing: dict = {}

    # ------------------------------------------------------------------ preparation (vectorized)
    def prepare(self, obs: pd.DataFrame, epochs=None, decimate_s=None) -> dict:
        tt = time.perf_counter()
        obs = select_epochs(obs, epochs, decimate_s)
        sysv = obs["sys"].astype(str).to_numpy()
        keep = np.isin(sysv, self.systems)
        c1 = obs["C1"].to_numpy(float)
        if self.iono == "iono-free":
            c5 = obs["C5"].to_numpy(float)
            both = np.isfinite(c1) & np.isfinite(c5) & (np.abs(c1 - c5) < 150.0)
            pr = np.where(both, obsmodel.iono_free(c1, c5, np.where(keep, sysv, "G")), np.nan)
        else:
            pr = c1
        keep &= np.isfinite(pr) & (pr > 1.5e7) & (pr < 5.0e7)
        if self.cn0_min is not None:
            keep &= obs["S1"].to_numpy(float) >= self.cn0_min
        t = obs["gpst"].to_numpy(float)[keep]
        sat = obs["sat"].astype(str).to_numpy()[keep]
        sysv, pr = sysv[keep], pr[keep]
        order = np.argsort(t, kind="stable")
        t, sat, sysv, pr = t[order], sat[order], sysv[order], pr[order]
        st, _ = obsmodel.transmit_states(self.orbit, sat, t, pr)
        dts = st.clk.copy()
        if self.iono != "iono-free" and self.tgd:
            dts -= pd.Series(sat).map(self.tgd).fillna(0.0).to_numpy(float)
        ok = st.valid & np.all(np.isfinite(st.pos), axis=1) & np.isfinite(dts)
        t, sat, sysv, pr, pos, dts = t[ok], sat[ok], sysv[ok], pr[ok], st.pos[ok], dts[ok]
        self.timing["prepare_s"] = time.perf_counter() - tt
        sys_idx = pd.Series(sysv).map({s: k for k, s in enumerate(self.systems)}).to_numpy(int)
        x0 = self.x0
        if x0 is None:
            hdr = obs.attrs.get("header", {}) if hasattr(obs, "attrs") else {}
            ax = hdr.get("approx_xyz") if isinstance(hdr, dict) else None
            x0 = np.asarray(ax, float) if ax is not None and np.size(ax) == 3 else np.array(
                [config.WGS84_A, 0.0, 0.0])
        return {"t": t, "sat": sat, "sys": sysv, "sys_idx": sys_idx, "pr": pr, "pos": pos, "dts": dts,
                "x0": x0}

    # ----------------------------------------------------------------------------- main entry
    def solve(self, obs: pd.DataFrame, epochs=None, decimate_s: float | None = None,
              return_residuals: bool = False):
        t_start = time.perf_counter()
        d = self.prepare(obs, epochs, decimate_s)
        ue, e_of, slot, m = pack_epochs(d["t"])
        ne, ns = ue.size, len(self.systems)
        X = np.full((ne, 3), np.nan)
        CLK = np.full((ne, ns), np.nan)
        NS = np.zeros(ne, int)
        RMS = np.full(ne, np.nan)
        PDOP = np.full(ne, np.nan)
        res_rows = np.full(d["t"].size, np.nan)
        used_rows = np.zeros(d["t"].size, bool)
        el_rows = np.full(d["t"].size, np.nan)
        doy = _doy(ue[0]) if ne else 1.0
        x_prev = d["x0"]
        tt = time.perf_counter()
        for c0 in range(0, ne, self.chunk):
            c1 = min(ne, c0 + self.chunk)
            rows = np.where((e_of >= c0) & (e_of < c1))[0]
            ee, ss = e_of[rows] - c0, slot[rows]
            E = c1 - c0
            PR = np.zeros((E, m)); SP = np.zeros((E, m, 3)); DTS = np.zeros((E, m))
            SI = np.zeros((E, m), int); VAL = np.zeros((E, m), bool)
            PR[ee, ss] = d["pr"][rows]; SP[ee, ss] = d["pos"][rows]; DTS[ee, ss] = d["dts"][rows]
            SI[ee, ss] = d["sys_idx"][rows]; VAL[ee, ss] = True
            out = self._solve_chunk(PR, SP, DTS, SI, VAL, ue[c0:c1], x_prev, doy)
            X[c0:c1], CLK[c0:c1], NS[c0:c1], RMS[c0:c1], PDOP[c0:c1] = out[:5]
            v, use, el = out[5:]
            res_rows[rows] = v[ee, ss]; used_rows[rows] = use[ee, ss]; el_rows[rows] = el[ee, ss]
            good = np.isfinite(X[c0:c1, 0])
            if good.any():
                x_prev = X[c0:c1][good][-1]
        self.timing["solve_s"] = time.perf_counter() - tt
        self.timing["total_s"] = time.perf_counter() - t_start
        self.timing["n_epochs"] = ne
        ref = 0
        clock = CLK[:, ref]
        isb = {s: CLK[:, k] - clock for k, s in enumerate(self.systems) if k != ref}
        traj = Trajectory(ue, X, NS, RMS, clock, isb, extra={"pdop": PDOP})
        traj.extra.update({f"clk_{s}": CLK[:, k] for k, s in enumerate(self.systems)})
        if return_residuals:
            res = pd.DataFrame({"gpst": d["t"], "sat": d["sat"], "sys": d["sys"], "res": res_rows,
                                "used": used_rows, "el": el_rows})
            return traj, res
        return traj

    # ----------------------------------------------------------------------- batched Gauss-Newton
    def _solve_chunk(self, PR, SP, DTS, SI, VAL, T, x0, doy):
        E, M = PR.shape
        ns = len(self.systems)
        npar = 3 + ns
        onehot = np.zeros((E, M, ns))
        np.put_along_axis(onehot, SI[..., None], 1.0, axis=2)
        onehot *= VAL[..., None]
        x = np.tile(np.asarray(x0, float), (E, 1))
        clk = np.zeros((E, ns))
        rej = np.zeros((E, M), bool)
        el = np.full((E, M), 90.0)
        corr = np.zeros((E, M))
        w_el = np.ones((E, M))
        mask = VAL.copy()
        geom_ready = False
        x_geom = np.full((E, 3), np.inf)
        dx_norm = np.full(E, np.inf)

        def epoch_median(v, use):
            return np.nanmedian(np.where(use, v, np.nan), axis=1)

        def gn_step(update_geom: bool, robust: bool = False):
            nonlocal el, corr, w_el, mask, geom_ready, x_geom
            dvec = SP - x[:, None, :]
            rho0 = np.linalg.norm(dvec, axis=2)
            sp = obsmodel.sagnac_rotate(SP.reshape(-1, 3), (rho0 / C).ravel()).reshape(E, M, 3)
            rho1 = np.linalg.norm(sp - x[:, None, :], axis=2)       # second light-time pass
            sp = obsmodel.sagnac_rotate(SP.reshape(-1, 3), (rho1 / C).ravel()).reshape(E, M, 3)
            dvec = sp - x[:, None, :]
            rho = np.linalg.norm(dvec, axis=2)
            rho = np.where(VAL, rho, 1.0)
            # elevation-dependent terms are recomputed only while some epoch still moves > 1 m
            if update_geom and (not geom_ready or np.nanmax(np.linalg.norm(x - x_geom, axis=1)) > 1.0):
                x_geom = x.copy()
                az, el, lat, lon, h = azel_batch(x, sp)
                corr = np.zeros((E, M))
                if self.tropo != "none":
                    sd = tropo.slant_delay(el, lat[:, None], h[:, None], doy, self.tropo, lon_deg=lon[:, None])[0]
                    corr += np.where(np.isfinite(sd), sd, 0.0)
                if self.iono == "klobuchar":
                    a, b = self.klob
                    sys_lut = np.array(self.systems)
                    scale = obsmodel.iono_scale(sys_lut, "1")[SI]
                    corr += scale * obsmodel.klobuchar(T[:, None], lat[:, None], lon[:, None], az,
                                                       np.clip(el, 0.0, 90.0), a, b)
                mask = VAL & (el >= self.elev_mask)
                if self.weighting == "sin2el":
                    w_el = np.sin(np.radians(np.clip(el, 1.0, 90.0))) ** 2
                else:
                    w_el = np.ones((E, M))
                geom_ready = True
            model = rho + np.take_along_axis(clk, SI, axis=1) - C * DTS + corr
            v = np.where(VAL, PR - model, 0.0)
            use = mask & ~rej
            w = np.where(use, w_el, 0.0) / self.sigma0 ** 2
            if robust:   # Cauchy IRLS weights around the epoch median (protects the first iterations)
                with np.errstate(all="ignore"):
                    vm = v - epoch_median(v, use)[:, None]
                    sc = np.fmax(1.4826 * epoch_median(np.abs(vm), use), 5.0)
                wr = 1.0 / (1.0 + (vm / (2.5 * np.nan_to_num(sc, nan=5.0)[:, None])) ** 2)
                w = w * np.where(np.isfinite(wr), wr, 0.0)
            H = np.concatenate([-dvec / rho[..., None], onehot], axis=2)
            Hw = H * w[..., None]
            N = np.matmul(Hw.transpose(0, 2, 1), H)
            b = np.einsum("emi,em->ei", Hw, v)
            diag = np.einsum("eii->ei", N)
            empty = diag < 1e-12
            N[:, np.arange(npar), np.arange(npar)] += np.where(empty, 1.0, 0.0)
            nu = use.sum(1)
            nsys = (np.einsum("em,ems->es", use.astype(float), onehot) > 0).sum(1)
            solvable = nu >= 3 + nsys
            N[~solvable] = np.eye(npar)
            b[~solvable] = 0.0
            dx = np.linalg.solve(N, b[..., None])[..., 0]
            gn_step.N = N
            return dx, v, use, w, H, nu, nsys, solvable

        for it in range(self.n_iter + 2):
            dx, *_ = gn_step(update_geom=it >= 2, robust=True)
            x += dx[:, :3]
            clk += dx[:, 3:]
        # gross-error screen around the epoch median, then plain (non-robust) iterations
        for _ in range(1):
            _, v, use, *_ = gn_step(update_geom=True)
            with np.errstate(all="ignore"):
                rej |= use & (np.abs(v - epoch_median(v, use)[:, None]) > self.gross_m)
            for _ in range(3):
                dx, *_ = gn_step(update_geom=True)
                x += dx[:, :3]
                clk += dx[:, 3:]
            dx_norm = np.linalg.norm(dx[:, :3], axis=1)
        # outlier rejection rounds
        for _ in range(self.max_reject):
            dx, v, use, w, H, nu, nsys, solvable = gn_step(update_geom=True)
            # externally studentised residuals (exact leave-one-out): t_i = sqrt(w_i) v_i / sqrt(r_i),
            # r_i = 1 - h_ii redundancy; deleted SSR = SSR - t_k^2  (all in metres at zenith weight)
            Ninv = np.linalg.inv(gn_step.N)
            hii = (np.matmul(H, Ninv) * H).sum(2) * w
            r = np.clip(1.0 - hii, 1e-6, None)
            vn = v * np.sqrt(w) * self.sigma0
            dof = nu - 3 - nsys
            ssr = np.where(use, vn ** 2, 0.0).sum(1)
            t2 = np.where(use, vn ** 2 / r, 0.0)
            k = np.argmax(t2, axis=1)
            tk2 = t2[np.arange(E), k]
            s_del = np.sqrt(np.clip(ssr - tk2, 0, None) / np.clip(dof - 1, 1, None))
            bad = (dof >= 2) & (np.sqrt(tk2) > np.maximum(self.k_sigma * s_del, self.floor_m))
            if not bad.any():
                break
            rej[np.where(bad)[0], k[bad]] = True
            for _ in range(2):
                dx, *_ = gn_step(update_geom=True)
                x += dx[:, :3]
                clk += dx[:, 3:]
            dx_norm = np.linalg.norm(dx[:, :3], axis=1)
        dx, v, use, w, H, nu, nsys, solvable = gn_step(update_geom=True)
        dof = nu - 3 - nsys
        rms = np.sqrt(np.where(use, v ** 2, 0).sum(1) / np.clip(nu, 1, None))
        # PDOP from the unweighted geometry
        Hu = H * use[..., None]
        Nu = np.matmul(Hu.transpose(0, 2, 1), Hu)
        Nu[:, np.arange(3 + len(self.systems)), np.arange(3 + len(self.systems))] += np.where(
            np.einsum("eii->ei", Nu) < 1e-12, 1.0, 0.0)
        Nu[~solvable] = np.eye(Nu.shape[1])
        try:
            Q = np.linalg.inv(Nu)
            pdop = np.sqrt(np.clip(Q[:, 0, 0] + Q[:, 1, 1] + Q[:, 2, 2], 0, None))
        except np.linalg.LinAlgError:
            pdop = np.full(E, np.nan)
        good = solvable & (dx_norm < 0.5) & np.all(np.isfinite(x), axis=1)
        x[~good] = np.nan
        clk_out = np.where(np.einsum("em,ems->es", use.astype(float), onehot) > 0, clk, np.nan)
        clk_out[~good] = np.nan
        rms[~good] = np.nan
        pdop[~good] = np.nan
        v_out = np.where(VAL & good[:, None], v, np.nan)
        return x, clk_out, np.where(good, nu, 0), np.where(dof > 0, rms, np.nan), pdop, v_out, use, el
