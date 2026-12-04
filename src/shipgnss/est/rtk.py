"""Short-baseline kinematic RTK: double-differenced (DD) code and carrier phase, integer ambiguity fixing.

Model, per system (GPS, Galileo) and band (1 = L1/E1, 5 = L5/E5a), reference satellite = highest elevation:

    DD(lambda*Phi) = DD(rho) + DD(T) + DD(PCO/PCV) + lambda * DD(N) + e_phi
    DD(P)          = DD(rho) + DD(T) + DD(PCO/PCV)                  + e_P

rho is the light-time and Sagnac corrected range from satellite states at transmit time (taken from each
receiver's own pseudorange, so receiver clock offsets and epoch-tag differences cancel in the DD); T is the
standard-atmosphere troposphere at each antenna (the base and rover heights differ by hundreds of metres);
receiver PCO/PCV per band from ANTEX. Ionosphere, satellite PCO, wind-up (rover-common) and tides cancel
or are below 1 cm on baselines of a few km and are ignored.

Filter states: rover ARP position (ECEF) + one single-difference (rover - base) ambiguity per satellite and
band [cycles]; DD residuals map onto SD ambiguities, so reference-satellite changes need no state change.
Ambiguities are reset on loss-of-lock flags, geometry-free jumps or data gaps. Integer fixing: LAMBDA
(MLAMBDA search, Chang et al. 2005, as in RTKLIB) on the DD float ambiguities with a ratio test; on
success the fixed position is the float position conditioned on the integers, and the integers are held
in the filter as tight pseudo-observations ("fix and hold").
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..core.geodesy import azel, ecef2lla
from ..core.obsmodel import sagnac_rotate, transmit_states
from ..core.tropo import slant_delay

C = 299792458.0
FREQ = {"1": 1575.42e6, "5": 1176.45e6}
LAM = {b: C / f for b, f in FREQ.items()}
ATX_CODE = {"G": {"1": "G01", "5": "G05"}, "E": {"1": "E01", "5": "E05"}}
FALLBACK = {"G05": ["G02", "G01"], "E05": ["E01", "G05", "G02", "G01"], "E01": ["G01"], "G01": []}


# --------------------------------------------------------------------------------------------- LAMBDA
def _ld(Q):
    n = Q.shape[0]
    A = Q.copy()
    L = np.zeros((n, n))
    d = np.zeros(n)
    for i in range(n - 1, -1, -1):
        d[i] = A[i, i]
        if d[i] <= 0.0:
            raise np.linalg.LinAlgError("LD factorization failed")
        a = np.sqrt(d[i])
        L[i, :i + 1] = A[i, :i + 1] / a
        for j in range(i):
            A[j, :j + 1] -= L[i, :j + 1] * L[i, j]
        L[i, :i + 1] /= L[i, i]
    return L, d


def _gauss(L, Z, i, j):
    mu = round(L[i, j])
    if mu != 0:
        L[i:, j] -= mu * L[i:, i]
        Z[:, j] -= mu * Z[:, i]


def _perm(L, d, j, delta, Z):
    eta = d[j] / delta
    lam = d[j + 1] * L[j + 1, j] / delta
    d[j] = eta * d[j + 1]
    d[j + 1] = delta
    a0 = L[j, :j].copy()
    a1 = L[j + 1, :j].copy()
    L[j, :j] = -L[j + 1, j] * a0 + a1
    L[j + 1, :j] = eta * a0 + lam * a1
    L[j + 1, j] = lam
    L[j + 2:, [j, j + 1]] = L[j + 2:, [j + 1, j]]
    Z[:, [j, j + 1]] = Z[:, [j + 1, j]]


def _reduction(L, d, Z):
    n = len(d)
    j = k = n - 2
    while j >= 0:
        if j <= k:
            for i in range(j + 1, n):
                _gauss(L, Z, i, j)
        delta = d[j] + L[j + 1, j] ** 2 * d[j + 1]
        if delta + 1e-6 < d[j + 1]:
            _perm(L, d, j, delta, Z)
            k = j
            j = n - 2
        else:
            j -= 1


def _search(L, d, zs, m=2, loopmax=10000):
    n = len(d)
    S = np.zeros((n, n))
    dist = np.zeros(n)
    zb = np.zeros(n)
    z = np.zeros(n)
    step = np.zeros(n)
    zn = np.zeros((n, m))
    s = np.zeros(m)
    nn = 0
    imax = 0
    maxdist = 1e99
    k = n - 1
    dist[k] = 0.0
    zb[k] = zs[k]
    z[k] = round(zb[k])
    y = zb[k] - z[k]
    step[k] = np.sign(y) if y != 0 else 1.0
    for _ in range(loopmax):
        newdist = dist[k] + y * y / d[k]
        if newdist < maxdist:
            if k != 0:
                k -= 1
                dist[k] = newdist
                S[k, :k + 1] = S[k + 1, :k + 1] + (z[k + 1] - zb[k + 1]) * L[k + 1, :k + 1]
                zb[k] = zs[k] + S[k, k]
                z[k] = round(zb[k])
                y = zb[k] - z[k]
                step[k] = np.sign(y) if y != 0 else 1.0
            else:
                if nn < m:
                    if nn == 0 or newdist > s[imax]:
                        imax = nn
                    zn[:, nn] = z
                    s[nn] = newdist
                    nn += 1
                else:
                    if newdist < s[imax]:
                        zn[:, imax] = z
                        s[imax] = newdist
                        imax = int(np.argmax(s))
                    maxdist = s[imax]
                z[0] += step[0]
                y = zb[0] - z[0]
                step[0] = -step[0] - np.sign(step[0])
        else:
            if k == n - 1:
                break
            k += 1
            z[k] += step[k]
            y = zb[k] - z[k]
            step[k] = -step[k] - np.sign(step[k])
    order = np.argsort(s[:nn])
    return zn[:, order], s[:nn][order]


def lambda_fix(a, Q, m=2):
    """Integer least squares (LAMBDA). Returns (best m candidates (n, m), squared norms (m,))."""
    L, d = _ld(Q)
    Z = np.eye(len(a))
    _reduction(L, d, Z)
    z = Z.T @ a
    E, s = _search(L, d, z, m)
    F = np.linalg.solve(Z.T, E)
    return np.round(F), s


# ------------------------------------------------------------------------------------------- config
@dataclass
class RtkConfig:
    systems: str = "GE"
    bands: tuple = ("1", "5")
    mask_deg: float = 15.0
    sigma_phase: float = 0.003           # m, zenith, per receiver
    sigma_code: float = 0.30             # m, zenith, per receiver
    sigma_pos_step: float = 3.0          # m per epoch of unmodelled motion (kinematic)
    slip_innov_m: float = 0.15           # phase DD innovation treated as an undetected slip
    code_reject_m: float = 3.0           # single-difference code residual (minus median) -> drop satellite
    fix_resid_m: float = 0.05            # max phase DD residual at the fixed solution
    nis_restart: float = 25.0            # normalised innovation squared per phase DD -> restart ambiguities
    sigma_amb_init: float = 30.0         # cycles
    q_amb: float = 1e-8                  # cycles^2 per epoch
    ratio: float = 3.0
    min_fix_amb: int = 6
    max_amb_sigma: float = 0.20          # cycles: only converged DD float ambiguities enter LAMBDA
    hold: bool = True
    hold_after: int = 4                  # consecutive epochs with the same integers before holding
    hold_sigma: float = 0.01             # cycles
    gap_s: float = 61.0
    gf_jump_m: float = 0.05
    tropo: bool = True
    rover_antenna: str = ""
    base_antenna: str = ""


@dataclass
class RtkEpoch:
    t: float
    xyz: np.ndarray
    status: str                          # "fix" | "float" | "none"
    ratio: float
    n_sat: int
    n_amb: int
    sigma_enu: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))


# ------------------------------------------------------------------------------------------ helpers
def _rcv_band(atx, key, sys, band):
    """(PCO enu [m], (zenith grid, pcv [m]) or None) for one antenna, system and band."""
    if atx is None or not key or key not in atx.rcv:
        return np.zeros(3), None
    e = atx.rcv[key]
    code = ATX_CODE[sys][band]
    pco = pcv = None
    for k in [code, *FALLBACK.get(code, [])]:
        if pco is None and k in e["pco"]:
            v = np.asarray(e["pco"][k], float) / 1000.0
            pco = np.array([v[1], v[0], v[2]])
        if pcv is None and k in e.get("noazi", {}) and "zen" in e:
            z = np.asarray(e["zen"], float)
            vv = np.asarray(e["noazi"][k], float) / 1000.0
            n = min(len(z), len(vv))
            pcv = (z[:n], vv[:n])
    return (pco if pco is not None else np.zeros(3)), pcv


def _ant_corr(antmodel, sys, band, los_enu, el_deg):
    """Range correction for the receiver antenna: -PCO.los + PCV(zenith) [m]."""
    pco, pcv = antmodel[(sys, band)]
    corr = -los_enu @ pco
    if pcv is not None:
        corr = corr + np.interp(90.0 - el_deg, pcv[0], pcv[1])
    return corr


def epoch_table(obs: pd.DataFrame, t: float, tol=0.02):
    """Rows of one epoch (nearest within tol s), indexed by satellite."""
    g = obs[np.abs(obs.gpst.to_numpy() - t) < tol]
    return g.set_index("sat")


class RtkFilter:
    def __init__(self, base_xyz, orbit, cfg: RtkConfig, atx=None, x0=None):
        self.base = np.asarray(base_xyz, float)
        self.orbit = orbit
        self.cfg = cfg
        self.blat, self.blon, self.bh = (float(v[0]) for v in ecef2lla(self.base[None]))
        self.ant_r = {(s, b): _rcv_band(atx, cfg.rover_antenna, s, b) for s in "GE" for b in "15"}
        self.ant_b = {(s, b): _rcv_band(atx, cfg.base_antenna, s, b) for s in "GE" for b in "15"}
        self.x = np.zeros(3) if x0 is None else np.asarray(x0, float).copy()
        self.P = np.eye(3) * (100.0 ** 2 if x0 is None else 10.0 ** 2)
        self.idx: dict = {}                  # (sat, band) -> state index
        self.last: dict = {}                 # (sat, band) -> (t, gf_sd)
        self.held: dict = {}                 # (sat, band) -> fixed SD integer offset used for hold
        self.t_prev = None
        self.prev_fix: dict = {}             # DD key -> integer at the previous epoch
        self.fix_run = 0
        self.n_slip = 0
        self.n_reject = 0
        self.n_badfix = 0
        self.n_restart = 0
        self._phase_rows = []

    # -- state bookkeeping
    def _add(self, key, value):
        n = len(self.x)
        self.idx[key] = n
        self.x = np.append(self.x, value)
        P = np.zeros((n + 1, n + 1))
        P[:n, :n] = self.P
        P[n, n] = self.cfg.sigma_amb_init ** 2
        self.P = P

    def _drop(self, key):
        i = self.idx.pop(key)
        keep = [k for k in range(len(self.x)) if k != i]
        self.x = self.x[keep]
        self.P = self.P[np.ix_(keep, keep)]
        self.idx = {k: (v if v < i else v - 1) for k, v in self.idx.items()}
        self.held.pop(key, None)

    def _reset(self, key, value):
        if key in self.idx:
            i = self.idx[key]
            self.x[i] = value
            self.P[i, :] = 0.0
            self.P[:, i] = 0.0
            self.P[i, i] = self.cfg.sigma_amb_init ** 2
            self.held.pop(key, None)
        else:
            self._add(key, value)

    # -- geometry for one receiver
    def _geom(self, rows, t, rx, lat, lon, h, ant):
        out = {}
        doy = (pd.Timestamp("1980-01-06") + pd.to_timedelta(t, "s")).dayofyear
        rows = rows[[s[0] in self.cfg.systems for s in rows.index]]
        rows = rows[np.isfinite(rows["C1"].to_numpy(float))]
        if rows.empty:
            return out
        sats = rows.index.to_numpy()
        pr = rows["C1"].to_numpy(float)
        st, _ = transmit_states(self.orbit, sats, np.full(len(sats), t), pr)
        ok = np.all(np.isfinite(st.pos), axis=1)
        # Earth rotation over the geometric travel time (not pr/c: a u-blox pseudorange carries a receiver
        # clock offset of up to ~20 ms, i.e. ~40 m of spurious satellite rotation)
        tau = np.linalg.norm(st.pos - rx, axis=1) / C
        for _ in range(2):
            ps = sagnac_rotate(st.pos, tau)
            tau = np.linalg.norm(ps - rx, axis=1) / C
        rho = np.linalg.norm(ps - rx, axis=1)
        az, el = azel(rx, ps)
        u = (ps - rx) / rho[:, None]
        cl, sl = np.cos(np.radians(el)), np.sin(np.radians(el))
        los = np.column_stack([cl * np.sin(np.radians(az)), cl * np.cos(np.radians(az)), sl])
        trop = slant_delay(el, lat, h, doy)[0] if self.cfg.tropo else np.zeros(len(sats))
        for k, sat in enumerate(sats):
            if ok[k]:
                out[sat] = {"rho": float(rho[k]), "u": u[k], "el": float(el[k]), "trop": float(trop[k]), "los": los[k],
                                "row": rows.iloc[k]}
        return out

    def step(self, t, rover_rows, base_rows):
        cfg = self.cfg
        # predict
        n = len(self.x)
        Q = np.zeros((n, n))
        Q[:3, :3] = np.eye(3) * cfg.sigma_pos_step ** 2
        Q[3:, 3:] = np.eye(n - 3) * cfg.q_amb
        self.P = self.P + Q
        if not np.any(self.x[:3]):
            return None
        lat, lon, h = (float(v[0]) for v in ecef2lla(self.x[None, :3]))
        # each receiver's geometry at its own epoch tag (u-blox tags drift by tens of ms from the base's)
        t_r = float(rover_rows["gpst"].iloc[0]) if "gpst" in rover_rows else t
        t_b = float(base_rows["gpst"].iloc[0]) if "gpst" in base_rows else t
        gr = self._geom(rover_rows, t_r, self.x[:3].copy(), lat, lon, h, self.ant_r)
        gb = self._geom(base_rows, t_b, self.base, self.blat, self.blon, self.bh, self.ant_b)
        common = [s for s in gr if s in gb and gr[s]["el"] >= cfg.mask_deg]
        # gross code errors (reflected-only signals off the quay or the ship's own superstructure): the
        # single-difference code residual at the current position, per system, minus its median
        keep = []
        for sys in cfg.systems:
            qq = [s for s in common if s[0] == sys]
            if len(qq) < 3:
                keep += qq
                continue
            r = np.array([(gr[s]["row"].C1 - gb[s]["row"].C1) - (gr[s]["rho"] - gb[s]["rho"]) for s in qq])
            r = r - np.median(r)
            keep += [s for s, v in zip(qq, r) if abs(v) <= cfg.code_reject_m]
            self.n_reject += int(np.sum(np.abs(r) > cfg.code_reject_m))
        common = keep
        if len(common) < 5:
            self.t_prev = t
            return RtkEpoch(t, self.x[:3].copy(), "none", 0.0, len(common), 0)

        # cycle slips / gaps -> reset SD ambiguities; drop states of satellites gone
        present = set()
        for s in common:
            rr, rb = gr[s]["row"], gb[s]["row"]
            ok5 = all(np.isfinite([rr.get("L5", np.nan), rb.get("L5", np.nan), rr.get("C5", np.nan),
                                   rb.get("C5", np.nan)]))
            gf = (LAM["1"] * (rr.L1 - rb.L1) - LAM["5"] * (rr.L5 - rb.L5)) if ok5 else np.nan
            for b in cfg.bands:
                Lr, Lb = rr.get(f"L{b}", np.nan), rb.get(f"L{b}", np.nan)
                Pr, Pb = rr.get(f"C{b}", np.nan), rb.get(f"C{b}", np.nan)
                if not np.all(np.isfinite([Lr, Lb, Pr, Pb])):
                    continue
                key = (s, b)
                present.add(key)
                lli = int(np.nan_to_num(rr.get(f"LLI{b}", 0))) | int(np.nan_to_num(rb.get(f"LLI{b}", 0)))
                if lli & 2:                      # half-cycle ambiguity not yet resolved: phase unusable
                    continue
                init = ((Lr - Lb) - (Pr - Pb) / LAM[b])
                prev = self.last.get(key)
                slip = (key not in self.idx or (lli & 1) or prev is None or t - prev[0] > cfg.gap_s
                        or (np.isfinite(gf) and np.isfinite(prev[1]) and abs(gf - prev[1]) > cfg.gf_jump_m))
                if slip:
                    self._reset(key, init)
                self.last[key] = (t, gf)
        for key in [k for k in self.idx if k not in present]:
            self._drop(key)

        # DD measurements
        H, y, Rblocks = [], [], []
        self._phase_rows = []
        n = len(self.x)
        nsat = 0
        for sys in cfg.systems:
            for b in cfg.bands:
                sats = [s for s in common if s[0] == sys and (s, b) in self.idx]
                if len(sats) < 2:
                    continue
                ref = max(sats, key=lambda s: gr[s]["el"])
                others = [s for s in sats if s != ref]
                nsat = max(nsat, len(sats))
                for kind in ("phase", "code"):
                    rows_h, rows_y, sig = [], [], []
                    def model(s, sys=sys, b=b):
                        a, c = gr[s], gb[s]
                        return (a["rho"] - c["rho"] + a["trop"] - c["trop"]
                                + _ant_corr(self.ant_r, sys, b, a["los"], a["el"])
                                - _ant_corr(self.ant_b, sys, b, c["los"], c["el"]))
                    def meas(s, b=b, kind=kind):
                        a, c = gr[s]["row"], gb[s]["row"]
                        if kind == "phase":
                            return LAM[b] * (a[f"L{b}"] - c[f"L{b}"])
                        return a[f"C{b}"] - c[f"C{b}"]
                    s0 = cfg.sigma_phase if kind == "phase" else cfg.sigma_code
                    var = {s: 2 * (s0 ** 2 + (s0 / np.sin(np.radians(gr[s]["el"]))) ** 2) for s in sats}
                    m_ref, z_ref = model(ref), meas(ref)
                    for s in others:
                        hr = np.zeros(n)
                        hr[:3] = -(gr[s]["u"] - gr[ref]["u"])
                        yy = (meas(s) - z_ref) - (model(s) - m_ref)
                        if kind == "phase":
                            hr[self.idx[(s, b)]] = LAM[b]
                            hr[self.idx[(ref, b)]] = -LAM[b]
                            self._phase_rows.append(((s, b), (ref, b), b, yy, hr[:3].copy(), self.x[:3].copy()))
                            yy -= LAM[b] * (self.x[self.idx[(s, b)]] - self.x[self.idx[(ref, b)]])
                        rows_h.append(hr)
                        rows_y.append(yy)
                        sig.append(var[s])
                    if rows_h:
                        k = len(rows_h)
                        R = np.full((k, k), var[ref]) + np.diag(sig)
                        H += rows_h
                        y += rows_y
                        Rblocks.append(R)
        if not H:
            self.t_prev = t
            return RtkEpoch(t, self.x[:3].copy(), "none", 0.0, len(common), 0)
        H = np.array(H)
        y = np.array(y)
        R = _blockdiag(Rblocks)
        # innovation screening: a phase DD far from its prediction is an undetected slip -> reset that
        # satellite's ambiguity (its row then carries no integer information this epoch)
        S = H @ self.P @ H.T + R
        amb_cols = np.arange(3, n)
        is_phase = np.any(H[:, amb_cols] != 0, axis=1)
        # whole-filter consistency: phase innovations far outside their predicted spread mean the held
        # integers (or the state) are wrong -> drop the hold and restart all ambiguities from the code
        ip = np.where(is_phase)[0]
        if len(ip) >= 4:
            Sp = S[np.ix_(ip, ip)]
            nis = float(y[ip] @ np.linalg.solve(Sp, y[ip])) / len(ip)
            if nis > cfg.nis_restart:
                for key, c in list(self.idx.items()):
                    self.P[c, :] = 0.0
                    self.P[:, c] = 0.0
                    self.P[c, c] = cfg.sigma_amb_init ** 2
                self.P[:3, :3] += np.eye(3) * 10.0 ** 2
                self.held.clear()
                self.prev_fix.clear()
                self.fix_run = 0
                self.n_restart += 1
                S = H @ self.P @ H.T + R
        bad = is_phase & (np.abs(y) > np.maximum(cfg.slip_innov_m, 5 * np.sqrt(np.diag(S))))
        if bad.any() and self.fix_run >= cfg.hold_after:   # only meaningful once integers are held
            for r in np.where(bad)[0]:
                cols = amb_cols[H[r, amb_cols] > 0]       # +lambda column = the non-reference satellite
                for c in cols:
                    key = next(k for k, v in self.idx.items() if v == c)
                    self.P[c, :] = 0.0
                    self.P[:, c] = 0.0
                    self.P[c, c] = cfg.sigma_amb_init ** 2
                    self.held.pop(key, None)
            self.n_slip += int(bad.sum())
            S = H @ self.P @ H.T + R
        K = np.linalg.solve(S, H @ self.P).T
        self.x = self.x + K @ y
        self.P = (np.eye(n) - K @ H) @ self.P
        self.P = 0.5 * (self.P + self.P.T)

        status, ratio, xyz, nfix = self._resolve(common, gr)
        self.t_prev = t
        return RtkEpoch(t, xyz, status, ratio, len(common), nfix)

    def _resolve(self, common, gr):
        cfg = self.cfg
        # DD ambiguity transformation D: per system/band, SD(s) - SD(ref)
        rows, keys = [], []
        n = len(self.x)
        for sys in cfg.systems:
            for b in cfg.bands:
                sats = [s for s in common if s[0] == sys and (s, b) in self.idx]
                if len(sats) < 2:
                    continue
                ref = max(sats, key=lambda s: gr[s]["el"])
                for s in sats:
                    if s == ref:
                        continue
                    d = np.zeros(n)
                    d[self.idx[(s, b)]] = 1.0
                    d[self.idx[(ref, b)]] = -1.0
                    rows.append(d)
                    keys.append(((s, b), (ref, b)))
        if len(rows) < cfg.min_fix_amb:
            return "float", 0.0, self.x[:3].copy(), 0
        D_all = np.array(rows)
        a_all = D_all @ self.x
        Q_all = D_all @ self.P @ D_all.T
        # partial ambiguity resolution: try the best-determined subset first, dropping the most uncertain
        # (newly risen or just-reset satellites) until the ratio test passes or too few remain
        sd = np.sqrt(np.diag(Q_all))
        order = np.argsort(sd)
        order = order[sd[order] <= cfg.max_amb_sigma]
        best_ratio = 0.0
        if len(order) < cfg.min_fix_amb:
            self.fix_run = 0
            return "float", 0.0, self.x[:3].copy(), 0
        for nsel in range(len(order), cfg.min_fix_amb - 1, -1):
            sel = np.sort(order[:nsel])
            D, a, Qa = D_all[sel], a_all[sel], Q_all[np.ix_(sel, sel)]
            try:
                F, s = lambda_fix(a, Qa)
            except np.linalg.LinAlgError:
                continue
            ratio = float(s[1] / s[0]) if len(s) > 1 and s[0] > 0 else 0.0
            best_ratio = max(best_ratio, ratio)
            if ratio >= cfg.ratio:
                break
        else:
            self.fix_run = 0
            return "float", best_ratio, self.x[:3].copy(), 0
        Qba = self.P[:3] @ D.T
        af = F[:, 0]
        xb = self.x[:3] - Qba @ np.linalg.solve(Qa, a - af)
        cur = {keys[i]: int(af[k]) for k, i in enumerate(sel)}
        # validation: every fixed phase DD must fit the fixed position to a few cm
        worst = 0.0
        for ks, kr_, b, y0, h3, xlin in self._phase_rows:
            if (ks, kr_) in cur:
                v = y0 - h3 @ (xb - xlin) - LAM[b] * cur[(ks, kr_)]
                worst = max(worst, abs(v))
        if worst > cfg.fix_resid_m:
            self.fix_run = 0
            self.n_badfix += 1
            return "float", ratio, self.x[:3].copy(), 0
        same = all(self.prev_fix.get(k, v) == v for k, v in cur.items())
        self.fix_run = self.fix_run + 1 if same else 1
        self.prev_fix = cur
        if cfg.hold and self.fix_run >= cfg.hold_after:
            # tight pseudo-observations D x = af
            Rh = np.eye(len(af)) * cfg.hold_sigma ** 2
            S = D @ self.P @ D.T + Rh
            K = np.linalg.solve(S, D @ self.P).T
            self.x = self.x + K @ (af - D @ self.x)
            self.P = (np.eye(n) - K @ D) @ self.P
            self.P = 0.5 * (self.P + self.P.T)
        return "fix", ratio, xb, len(af)


def _blockdiag(blocks):
    n = sum(b.shape[0] for b in blocks)
    M = np.zeros((n, n))
    i = 0
    for b in blocks:
        k = b.shape[0]
        M[i:i + k, i:i + k] = b
        i += k
    return M


def run_rtk(rover: pd.DataFrame, base: pd.DataFrame, base_xyz, orbit, cfg: RtkConfig, atx=None, x0=None,
            t_start=None, t_end=None, single_epoch=False, stop_at_first_fix=False, log_every=0):
    """Process common epochs (base epoch grid). Returns a DataFrame of RtkEpoch rows.
    single_epoch=True re-initialises the filter every epoch (instantaneous ambiguity resolution)."""
    # pair epochs to the nearest whole second (receiver tags can be tens of ms off)
    kr = np.round(rover.gpst.to_numpy())
    kb = np.round(base.gpst.to_numpy())
    near_r = np.abs(rover.gpst.to_numpy() - kr) < 0.05
    ts = np.intersect1d(np.unique(kb), np.unique(kr[near_r]))
    if t_start is not None:
        ts = ts[ts >= t_start]
    if t_end is not None:
        ts = ts[ts <= t_end]
    rv = rover[near_r & np.isin(kr, ts)]
    bs = base[np.isin(kb, ts)]
    rg = dict(tuple(rv.groupby(np.round(rv.gpst.to_numpy()))))
    bg = dict(tuple(bs.groupby(np.round(bs.gpst.to_numpy()))))
    f = RtkFilter(base_xyz, orbit, cfg, atx, x0)
    out = []
    for k, t in enumerate(ts):
        if single_epoch:
            f = RtkFilter(base_xyz, orbit, cfg, atx, x0)
        e = f.step(float(t), rg[t].set_index("sat"), bg[t].set_index("sat"))
        if e is None:
            continue
        out.append({"t": e.t, "x": e.xyz[0], "y": e.xyz[1], "z": e.xyz[2], "status": e.status, "ratio": e.ratio,
                        "n_sat": e.n_sat, "n_amb": e.n_amb})
        if log_every and k % log_every == 0:
            print(k, len(ts), e.status, round(e.ratio, 1), e.n_sat, flush=True)
        if stop_at_first_fix and e.status == "fix":
            break
    return pd.DataFrame(out)
