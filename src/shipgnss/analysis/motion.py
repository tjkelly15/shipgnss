"""Ship / antenna motion from high-rate GNSS: heave, sway, roll/pitch proxy, band separation, spectra.

Vertical antenna motion zeta(t) at the 2 Hz epoch rate from TIME-DIFFERENCED CARRIER PHASE (TDCP):
for consecutive epochs k -> k+1 and every satellite tracked on L1 without a slip,
    lambda*dL - [rho_{k+1}(x_k) - rho_k(x_k)] + c*d(dt_sat) = -e_{k+1} . dx + c*d(dt_rx)
solved per epoch by weighted least squares (weights sin^2 e), batched over all epochs with bincount
normal equations. Satellite positions at transmit time t - C/c with Earth-rotation correction; broadcast
orbits are adequate because orbit errors cancel in the 0.5 s difference (< 1 mm). The linearisation
point x_k comes from a code solution / static position (metre errors -> sub-mm in dx).
Cycle slips: rows with LLI bit 0 at epoch k+1 are excluded; remaining slips / half-cycle jumps are
removed by an iterative residual test (|v| > max(k*MAD-sigma, floor)). dx is rotated to ENU and
summed within continuous segments; integration drift (troposphere, ionosphere, multipath at 30-120 s,
random walk) is removed by high-pass filtering to the wave band.

Bands (zero-phase Butterworth, periods in seconds):
    wave        3-20 s     heave, roll, pitch
    reflection  30-120 s   carrier multipath from the 17-20 m reflections (an ARTIFACT in TDCP, not
                           ship motion: f = 2 h cos e de/dt / lambda gives ~40-100 s for h ~ 17 m)
    slow        > 1 h      tide, draft, squat (from code heights: consistency only)

Roll/pitch proxy (ASSUMPTION): the antenna sits a lever arm L above the roll centre, so wave-band
horizontal sway of the antenna across track is ~ L sin(phi) -> phi ~ asin(sway_cross / L); along-track
sway gives a pitch proxy the same way. This attributes all wave-band sway to rotation (upper bound;
true lateral translation of the hull also contributes). The induced change of antenna height above
the water from tilt alone is dRH = L (1 - cos phi) (second order), the bound reported as the tilt effect
on GNSS-IR reflector heights. The first-order vertical part of tilt (lateral antenna offset times
sin phi) is already contained in zeta.

Course over ground (COG) is the heading proxy (no gyro data): heading = COG assumes no leeway/crab.

The private `_code_wls_track` is a TEMPORARY minimal code-only solver used only when
`shipgnss.est.wls.WlsSolver` is not available; it is not the project's positioning solution.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import signal

from .. import config
from ..core.geodesy import azel, ecef2lla, enu_rotation

C = config.C


# --------------------------------------------------------------------------------------- config
@dataclass
class MotionConfig:
    systems: tuple[str, ...] = ("G", "E")
    el_mask: float = 15.0
    min_sats: int = 6
    resid_k: float = 4.0            # reject |v| > max(resid_k * MAD sigma, resid_floor_m)
    resid_floor_m: float = 0.02
    max_iter: int = 6
    max_rms_m: float = 0.02         # epoch rejected if post-fit RMS above this
    max_dt_s: float = 1.6           # epochs further apart are not differenced (bridges a dropped epoch)
    min_segment_s: float = 300.0
    wave_band_s: tuple[float, float] = (3.0, 20.0)
    refl_band_s: tuple[float, float] = (30.0, 120.0)
    slow_cut_s: float = 3600.0
    heave_hp_s: float = 25.0        # high-pass cut for the zeta used in heave-corrected GNSS-IR
    filter_order: int = 4
    lever_arm_m: float = 17.0       # ASSUMED antenna height above the roll centre (~ waterline)
    cog_smooth_s: float = 60.0
    min_speed_ms: float = 0.5       # below this COG is undefined


# --------------------------------------------------------------------------------------- utilities
def _sagnac(pos: np.ndarray, tau: np.ndarray) -> np.ndarray:
    th = config.OMEGA_E * tau
    c, s = np.cos(th), np.sin(th)
    return np.stack([c * pos[:, 0] + s * pos[:, 1], -s * pos[:, 0] + c * pos[:, 1], pos[:, 2]], axis=1)


def _states_pair(orbit, sat: np.ndarray, t_a: np.ndarray, t_b: np.ndarray):
    """Satellite (pos, clk) at t_a and t_b using the SAME broadcast record for both (the one
    selected at t_b), so ephemeris switches do not appear as jumps in epoch differences.
    Orbits without discrete records (precise, interpolated) fall back to two states() calls."""
    if not (hasattr(orbit, "_select") and hasattr(orbit, "_propagate")):
        sa, sb = orbit.states(sat, t_a), orbit.states(sat, t_b)
        return sa.pos, sa.clk, sb.pos, sb.clk
    n = sat.size
    pa, pb = np.full((n, 3), np.nan), np.full((n, 3), np.nan)
    ca, cb = np.full(n, np.nan), np.full(n, np.nan)
    for s in np.unique(sat):
        rows = np.flatnonzero(sat == s)
        k = orbit._select(s, t_b[rows])
        if k is None:
            continue
        good = k >= 0
        rows, k = rows[good], k[good]
        if rows.size == 0:
            continue
        rec = orbit._by_sat[s].iloc[k]
        pa[rows], ca[rows] = orbit._propagate(rec, t_a[rows], s[0])
        pb[rows], cb[rows] = orbit._propagate(rec, t_b[rows], s[0])
    return pa, ca, pb, cb


def _track_xyz(track, t):
    from .gnssir import track_xyz
    return track_xyz(track, t)


def batched_wls(epoch: np.ndarray, h: np.ndarray, y: np.ndarray, w: np.ndarray, n_epoch: int):
    """Solve min sum w (y - h x)^2 independently for every epoch (rows grouped by `epoch`).
    h (n,p). Returns x (n_epoch,p) (NaN where singular) and per-row residuals."""
    p = h.shape[1]
    nm = np.zeros((n_epoch, p, p))
    b = np.zeros((n_epoch, p))
    for i in range(p):
        b[:, i] = np.bincount(epoch, w * h[:, i] * y, n_epoch)
        for j in range(i, p):
            v = np.bincount(epoch, w * h[:, i] * h[:, j], n_epoch)
            nm[:, i, j] = v
            nm[:, j, i] = v
    x = np.full((n_epoch, p), np.nan)
    good = np.linalg.cond(nm) < 1e8
    if good.any():
        x[good] = np.linalg.solve(nm[good], b[good][..., None])[..., 0]
    res = y - np.einsum("np,np->n", h, x[epoch])
    return x, res


def _robust_iterate(epoch, h, y, w, n_epoch, cfg: MotionConfig):
    """Iterative residual test: per epoch, drop the single worst row if |v| exceeds
    max(resid_k * MAD-sigma, resid_floor_m) or if the epoch's RMS exceeds max_rms_m
    (RAIM-style exclusion); repeat (vectorized over epochs)."""
    keep = np.ones(y.size, bool)
    p = h.shape[1]
    for _ in range(cfg.max_iter):
        x, _ = batched_wls(epoch[keep], h[keep], y[keep], w[keep], n_epoch)
        r_all = y - np.einsum("np,np->n", h, x[epoch])
        ar = np.abs(r_all)
        mad = _group_median(epoch[keep], ar[keep], n_epoch)
        thr = np.maximum(cfg.resid_k * 1.4826 * mad, cfg.resid_floor_m)
        cnt = np.bincount(epoch[keep], minlength=n_epoch)
        rms = np.sqrt(np.bincount(epoch[keep], ar[keep] ** 2, n_epoch) / np.maximum(cnt, 1))
        # worst kept row per epoch: sort by (epoch, |v|), last of each group
        idx = np.flatnonzero(keep)
        o = idx[np.lexsort((ar[idx], epoch[idx]))]
        last = o[np.r_[epoch[o][1:] != epoch[o][:-1], True]]
        e_l = epoch[last]
        bad = (ar[last] > thr[e_l]) | ((rms[e_l] > cfg.max_rms_m) & (ar[last] > cfg.resid_floor_m))
        drop = last[bad & (cnt[e_l] > p + 1)]
        if drop.size == 0:
            break
        keep[drop] = False
    x, _ = batched_wls(epoch[keep], h[keep], y[keep], w[keep], n_epoch)
    r_all = y - np.einsum("np,np->n", h, x[epoch])
    n = np.bincount(epoch[keep], minlength=n_epoch)
    rms = np.sqrt(np.bincount(epoch[keep], r_all[keep] ** 2, n_epoch) / np.maximum(n, 1))
    return x, n, rms, keep


def _group_median(g: np.ndarray, v: np.ndarray, n_groups: int) -> np.ndarray:
    o = np.lexsort((v, g))
    gs, vs = g[o], v[o]
    cnt = np.bincount(gs, minlength=n_groups)
    start = np.r_[0, np.cumsum(cnt)[:-1]]
    med = np.full(n_groups, np.nan)
    ok = cnt > 0
    lo = start[ok] + (cnt[ok] - 1) // 2
    hi = start[ok] + cnt[ok] // 2
    med[ok] = 0.5 * (vs[lo] + vs[hi])
    return med


def bandpass(x: np.ndarray, fs: float, period_s: tuple[float | None, float | None], order: int = 4):
    """Zero-phase Butterworth filter. period_s=(short, long): (3,20) band-pass, (None, 25) high-pass
    keeping periods < 25 s, (3600, None) low-pass keeping periods > 1 h."""
    short, long_ = period_s
    nyq = fs / 2
    if short is not None and long_ is not None:
        sos = signal.butter(order, [1 / long_ / nyq, 1 / short / nyq], btype="band", output="sos")
    elif long_ is not None:
        sos = signal.butter(order, 1 / long_ / nyq, btype="high", output="sos")
    else:
        sos = signal.butter(order, 1 / short / nyq, btype="low", output="sos")
    return signal.sosfiltfilt(sos, x)


def welch_psd(x: np.ndarray, fs: float, seg: np.ndarray | None = None, nperseg: int = 1024):
    """Welch PSD averaged over continuous segments (weighted by length). Returns f [Hz], psd [m^2/Hz]."""
    seg = np.zeros(x.size, int) if seg is None else np.asarray(seg)
    acc, wsum, f = None, 0, None
    for s in np.unique(seg):
        v = x[(seg == s) & np.isfinite(x)]
        if v.size < nperseg:
            continue
        f, p = signal.welch(v, fs=fs, nperseg=nperseg, detrend="linear")
        acc = p * v.size if acc is None else acc + p * v.size
        wsum += v.size
    if acc is None:
        return np.array([]), np.array([])
    return f, acc / wsum


def dominant_period(f: np.ndarray, psd: np.ndarray, band_s=(3.0, 20.0)) -> float:
    if f.size == 0:
        return np.nan
    with np.errstate(divide="ignore"):
        per = 1 / f
    m = (per >= band_s[0]) & (per <= band_s[1])
    return float(per[m][np.argmax(psd[m])]) if m.any() else np.nan


# --------------------------------------------------------------------------------------- processor
class MotionProcessor:
    """TDCP displacements -> heave zeta(t), sway, COG, roll/pitch proxy.

    usage:
        mp = MotionProcessor(BroadcastOrbit(nav), MotionConfig())
        d = mp.tdcp(obs, track)            # per-epoch displacement increments
        m = mp.motion(d)                   # integrated + filtered series (gpst, zeta, sway, cog, ...)
        zeta_for_gnssir = (m.gpst, m.zeta)
    """

    def __init__(self, orbit, cfg: MotionConfig | None = None):
        self.orbit = orbit
        self.cfg = cfg or MotionConfig()

    # ------------------------------------------------------------ TDCP
    def tdcp(self, obs: pd.DataFrame, track) -> pd.DataFrame:
        cfg = self.cfg
        all_t = np.unique(obs["gpst"].to_numpy())
        o = obs.loc[obs["sys"].isin(cfg.systems), ["gpst", "sat", "sys", "C1", "L1", "LLI1"]]
        o = o[np.isfinite(o["C1"]) & np.isfinite(o["L1"])]
        o = o.assign(sat=o["sat"].astype(str)).sort_values(["sat", "gpst"]).reset_index(drop=True)
        t = o["gpst"].to_numpy()
        sat = o["sat"].to_numpy()
        ep = np.searchsorted(all_t, t)
        same = np.r_[False, (sat[1:] == sat[:-1]) & (ep[1:] == ep[:-1] + 1)]
        same &= np.r_[False, np.diff(t) <= cfg.max_dt_s]
        same &= (o["LLI1"].to_numpy() & 1) == 0
        cur = np.flatnonzero(same)
        prv = cur - 1
        # satellite states at transmit time, same ephemeris record for both epochs of a pair
        rx_all = _track_xyz(track, all_t)
        c1 = o["C1"].to_numpy()
        p0, c0, p1, c1s = _states_pair(self.orbit, sat[cur], t[prv] - c1[prv] / C, t[cur] - c1[cur] / C)
        x_ref = rx_all[ep[prv]]                                 # linearisation at epoch k
        lam = np.array([config.wavelength(s[0], "1") for s in sat[cur]])

        def rng(p):
            tau = np.linalg.norm(p - x_ref, axis=1) / C
            p = _sagnac(p, tau)
            d = p - x_ref
            r = np.linalg.norm(d, axis=1)
            return r, d / r[:, None], p

        r1, e1, p1 = rng(p1)
        r0, _, _ = rng(p0)
        L = o["L1"].to_numpy()
        y = lam * (L[cur] - L[prv]) - (r1 - r0) + C * (c1s - c0)
        _, el = azel(x_ref, p1)
        ok = np.isfinite(y) & (el >= cfg.el_mask)
        epoch_pair = ep[cur][ok]                              # index of epoch k+1 in all_t
        uniq, inv = np.unique(epoch_pair, return_inverse=True)
        h = np.column_stack([-e1[ok], np.ones(ok.sum())])
        w = np.sin(np.radians(el[ok])) ** 2
        x, n, rms, keep = _robust_iterate(inv, h, y[ok], w, uniq.size, cfg)
        tk = all_t[uniq]
        good = (n >= cfg.min_sats) & (rms <= cfg.max_rms_m) & np.all(np.isfinite(x), axis=1)
        xr = rx_all[uniq]
        lat, lon, _ = ecef2lla(np.where(np.isfinite(xr), xr, rx_all[np.isfinite(rx_all[:, 0])][0]))
        enu = np.einsum("nij,nj->ni", enu_rotation(lat, lon), x[:, :3])
        df = pd.DataFrame({"gpst": tk, "dt": tk - all_t[uniq - 1], "de": enu[:, 0], "dn": enu[:, 1],
                           "du": enu[:, 2], "dclk_m": x[:, 3], "n_sat": n, "rms": rms, "ok": good,
                           "lat": lat, "lon": lon})
        df.attrs = {"n_rows": int(ok.sum()), "n_rejected": int((~keep).sum())}
        return df

    # ------------------------------------------------------------ integration and filtering
    def integrate(self, d: pd.DataFrame) -> pd.DataFrame:
        """Cumulative ENU displacement within continuous segments of good TDCP epochs.
        Output on the epoch grid of d (each row = epoch k+1), with the segment's first epoch k added."""
        cfg = self.cfg
        d = d[d["ok"]].reset_index(drop=True)
        t = d["gpst"].to_numpy()
        t0 = t - d["dt"].to_numpy()
        brk = np.r_[True, np.abs(t0[1:] - t[:-1]) > 1e-3]
        seg = np.cumsum(brk) - 1
        out = []
        for s in np.unique(seg):
            m = seg == s
            dur = t[m][-1] - t0[m][0]
            if dur < cfg.min_segment_s:
                continue
            g = d[m]
            e = np.r_[0.0, np.cumsum(g["de"])]
            n = np.r_[0.0, np.cumsum(g["dn"])]
            u = np.r_[0.0, np.cumsum(g["du"])]
            out.append(pd.DataFrame({"gpst": np.r_[t0[m][0], t[m]], "e": e, "n": n, "u": u, "seg": s}))
        if not out:
            return pd.DataFrame(columns=["gpst", "e", "n", "u", "seg"])
        r = pd.concat(out, ignore_index=True)
        r["seg"] = pd.factorize(r["seg"])[0]
        return r

    def motion(self, d: pd.DataFrame, heading_const: float | None = None) -> pd.DataFrame:
        """Integrated TDCP -> heave and sway series per continuous segment.

        Columns: gpst, seg, e, n, u (integrated, drifting), ve, vn, vu [m/s] (epoch-wise),
        zeta (u high-passed at heave_hp_s, used by heave-corrected GNSS-IR), u_wave, u_refl
        (band-passed), e_wave, n_wave, speed, cog [deg], along_wave, cross_wave, roll_deg, pitch_deg.
        """
        cfg = self.cfg
        p = self.integrate(d)
        if p.empty:
            return p
        parts = []
        for s, g in p.groupby("seg"):
            g = g.copy()
            tt = g["gpst"].to_numpy()
            fs = 1.0 / np.median(np.diff(tt))
            for c in ("e", "n", "u"):
                g["v" + c] = np.gradient(g[c].to_numpy(), tt)
            g["zeta"] = bandpass(g["u"].to_numpy(), fs, (None, cfg.heave_hp_s), cfg.filter_order)
            g["u_wave"] = bandpass(g["u"].to_numpy(), fs, cfg.wave_band_s, cfg.filter_order)
            g["e_wave"] = bandpass(g["e"].to_numpy(), fs, cfg.wave_band_s, cfg.filter_order)
            g["n_wave"] = bandpass(g["n"].to_numpy(), fs, cfg.wave_band_s, cfg.filter_order)
            dur = tt[-1] - tt[0]
            if dur > 3 * cfg.refl_band_s[1]:
                g["u_refl"] = bandpass(g["u"].to_numpy(), fs, cfg.refl_band_s, cfg.filter_order)
            else:
                g["u_refl"] = np.nan
            # course over ground from smoothed velocity
            nsm = max(1, round(cfg.cog_smooth_s * fs))
            ve = pd.Series(g["ve"].to_numpy()).rolling(nsm, center=True, min_periods=1).mean().to_numpy()
            vn = pd.Series(g["vn"].to_numpy()).rolling(nsm, center=True, min_periods=1).mean().to_numpy()
            g["speed"] = np.hypot(ve, vn)
            cog = np.degrees(np.arctan2(ve, vn)) % 360.0
            g["cog"] = np.where(g["speed"] >= cfg.min_speed_ms, cog, np.nan)
            parts.append(g)
        m = pd.concat(parts, ignore_index=True)
        self._sway(m, heading_const)
        return m

    def _sway(self, m: pd.DataFrame, heading_const: float | None):
        """Rotate wave-band horizontal motion into along/cross-track. Where COG is undefined
        (berth) use heading_const if given, else the segment's principal axis of wave-band sway
        (major axis taken as cross-track: roll usually dominates)."""
        cfg = self.cfg
        hdg = m["cog"].to_numpy().copy()
        if heading_const is not None:
            hdg = np.where(np.isfinite(hdg), hdg, heading_const)
        for s in m["seg"].unique():
            k = (m["seg"] == s).to_numpy() & ~np.isfinite(hdg)
            if k.any():
                cov = np.cov(m.loc[k, "e_wave"], m.loc[k, "n_wave"])
                _w, v = np.linalg.eigh(cov)
                major = v[:, 1]                                  # (e, n) direction of major axis
                hdg[k] = (np.degrees(np.arctan2(major[0], major[1])) + 90.0) % 360.0
        chi = np.radians(hdg)
        e, n = m["e_wave"].to_numpy(), m["n_wave"].to_numpy()
        m["heading_used"] = hdg
        m["along_wave"] = e * np.sin(chi) + n * np.cos(chi)
        m["cross_wave"] = e * np.cos(chi) - n * np.sin(chi)        # starboard positive
        m["roll_deg"] = np.degrees(np.arcsin(np.clip(m["cross_wave"] / cfg.lever_arm_m, -1, 1)))
        m["pitch_deg"] = np.degrees(np.arcsin(np.clip(m["along_wave"] / cfg.lever_arm_m, -1, 1)))

    # ------------------------------------------------------------ summaries
    def summary(self, m: pd.DataFrame, label: str = "") -> dict:
        cfg = self.cfg
        fs = 1.0 / np.median(np.diff(m["gpst"].to_numpy()[:1000]))
        f, pu = welch_psd(m["u_wave"].to_numpy(), fs, m["seg"].to_numpy())
        L = cfg.lever_arm_m
        roll = np.radians(m["roll_deg"].to_numpy())
        roll_p99 = np.nanpercentile(np.abs(roll), 99)
        return {"label": label, "hours": float(len(m) / fs / 3600),
                    "heave_rms_m": float(np.sqrt(np.nanmean(m["u_wave"] ** 2))),
                    "heave_p99_abs_m": float(np.nanpercentile(np.abs(m["u_wave"]), 99)),
                    "zeta_rms_m": float(np.sqrt(np.nanmean(m["zeta"] ** 2))),
                    "refl_band_rms_m": float(np.sqrt(np.nanmean(m["u_refl"] ** 2))),
                    "dominant_period_s": dominant_period(f, pu, cfg.wave_band_s),
                    "sway_cross_rms_m": float(np.sqrt(np.nanmean(m["cross_wave"] ** 2))),
                    "sway_along_rms_m": float(np.sqrt(np.nanmean(m["along_wave"] ** 2))),
                    "roll_rms_deg": float(np.degrees(np.sqrt(np.nanmean(roll ** 2)))),
                    "roll_p99_deg": float(np.degrees(roll_p99)),
                    "pitch_rms_deg": float(np.sqrt(np.nanmean(m["pitch_deg"] ** 2))),
                    "lever_arm_m": L,
                    "drh_tilt_rms_m": float(L * (1 - np.cos(np.sqrt(np.nanmean(roll ** 2))))),
                    "drh_tilt_p99_m": float(L * (1 - np.cos(roll_p99))),
                    "speed_median_ms": float(np.nanmedian(m["speed"]))}


def band_split(t: np.ndarray, z: np.ndarray, cfg: MotionConfig | None = None) -> dict:
    """Split a regularly sampled series into wave, reflection-oscillation and slow bands."""
    cfg = cfg or MotionConfig()
    fs = 1.0 / np.median(np.diff(t))
    out = {"wave": bandpass(z, fs, cfg.wave_band_s, cfg.filter_order),
           "reflection": bandpass(z, fs, cfg.refl_band_s, cfg.filter_order)}
    if (t[-1] - t[0]) > 3 * cfg.slow_cut_s:
        out["slow"] = bandpass(z - np.mean(z), fs, (cfg.slow_cut_s, None), 2) + np.mean(z)
    return out


def course_over_ground(track, t: np.ndarray, smooth_s: float = 60.0, min_speed: float = 0.5):
    """COG [deg] and speed [m/s] from a Trajectory / position track by smoothed differencing.
    Returns (cog, speed); cog NaN where speed < min_speed."""
    t = np.asarray(t, float)
    xyz = _track_xyz(track, t)
    lat, lon, _ = ecef2lla(np.nan_to_num(xyz, nan=0.0) + np.where(np.isfinite(xyz), 0, np.nan))
    v = np.gradient(xyz, t, axis=0)
    enu = np.einsum("nij,nj->ni", enu_rotation(lat, lon), v)
    dt = np.median(np.diff(t))
    k = max(1, round(smooth_s / dt))
    ve = pd.Series(enu[:, 0]).rolling(k, center=True, min_periods=1).mean().to_numpy()
    vn = pd.Series(enu[:, 1]).rolling(k, center=True, min_periods=1).mean().to_numpy()
    spd = np.hypot(ve, vn)
    cog = np.where(spd >= min_speed, np.degrees(np.arctan2(ve, vn)) % 360, np.nan)
    return cog, spd


# --------------------------------------------------------------------------------------- Doppler
def doppler_vertical_velocity(obs: pd.DataFrame, orbit, track, cfg: MotionConfig | None = None,
                              step: int = 1) -> pd.DataFrame:
    """Epoch-wise ENU receiver velocity from L1 Doppler (-lambda D = e.(v_s - v_r) + c d(dt_r)/dt - c
    d(dt_s)/dt), batched WLS with the same residual test as TDCP. Cross-check for TDCP only (the
    project's Doppler estimator is est.doppler)."""
    cfg = cfg or MotionConfig()
    all_t = np.unique(obs["gpst"].to_numpy())[::step]
    o = obs.loc[obs["sys"].isin(cfg.systems) & obs["gpst"].isin(all_t), ["gpst", "sat", "C1", "D1"]]
    o = o[np.isfinite(o["D1"]) & np.isfinite(o["C1"])]
    t = o["gpst"].to_numpy()
    sat = o["sat"].astype(str).to_numpy()
    st = orbit.states(sat, t - o["C1"].to_numpy() / C, with_velocity=True)
    st2 = orbit.states(sat, t - o["C1"].to_numpy() / C + 0.5)
    st1 = orbit.states(sat, t - o["C1"].to_numpy() / C - 0.5)
    cdrift = (st2.clk - st1.clk)
    rx = _track_xyz(track, t)
    d = st.pos - rx
    r = np.linalg.norm(d, axis=1)
    e = d / r[:, None]
    lam = np.array([config.wavelength(s[0], "1") for s in sat])
    y = -lam * o["D1"].to_numpy() - np.einsum("ij,ij->i", e, st.vel) + C * cdrift
    _, el = azel(rx, st.pos)
    ok = np.isfinite(y) & (el >= cfg.el_mask)
    ep = np.searchsorted(all_t, t[ok])
    uniq, inv = np.unique(ep, return_inverse=True)
    h = np.column_stack([-e[ok], np.ones(ok.sum())])
    c2 = MotionConfig(**{**cfg.__dict__, "resid_floor_m": 0.2, "max_rms_m": 0.5})
    x, n, rms, _ = _robust_iterate(inv, h, y[ok], np.sin(np.radians(el[ok])) ** 2, uniq.size, c2)
    xr = _track_xyz(track, all_t[uniq])
    lat, lon, _ = ecef2lla(xr)
    enu = np.einsum("nij,nj->ni", enu_rotation(lat, lon), x[:, :3])
    return pd.DataFrame({"gpst": all_t[uniq], "ve": enu[:, 0], "vn": enu[:, 1], "vu": enu[:, 2],
                         "clock_drift": x[:, 3], "n_sat": n, "rms": rms,
                         "ok": (n >= cfg.min_sats) & (rms < 0.5)})


# --------------------------------------------------------------------------------------- receiver track
def receiver_track(obs: pd.DataFrame, orbit, step_s: float = 1.0, x0=None, day: str | None = None):
    """Code-based receiver track: est.wls.WlsSolver if present, else the temporary private solver."""
    try:
        from ..est.wls import WlsSolver
    except ImportError:
        WlsSolver = None
    if WlsSolver is not None:
        try:
            kw = {} if x0 is None else {"x0": x0}
            kb = None
            if day is not None:
                from ..core.obsmodel import klobuchar_params_for_day
                kb = klobuchar_params_for_day(day)
            if kb is not None:
                kw |= {"iono": "klobuchar", "klobuchar": kb}
            else:
                kw |= {"iono": "none"}
            traj = WlsSolver(orbit, systems=("G", "E"), **kw).solve(obs, decimate_s=step_s)
            if traj.ok.mean() > 0.5:
                return traj, "est.wls.WlsSolver"
        except Exception as exc:  # noqa: BLE001  (not yet working: fall back, but say so)
            import warnings
            warnings.warn(f"est.wls.WlsSolver failed ({exc!r}); using temporary private solver")
    return _code_wls_track(obs, orbit, step_s, x0), "motion._code_wls_track (temporary)"


def _on_grid(t: np.ndarray, step_s: float) -> np.ndarray:
    r = t % step_s
    return np.minimum(r, step_s - r) < 0.25


def _code_wls_track(obs: pd.DataFrame, orbit, step_s: float = 1.0, x0=None, el_mask: float = 10.0,
                    systems=("G", "E")):
    """TEMPORARY minimal code-only (L1) WLS: unknowns x, y, z, GPS clock, Galileo ISB per epoch;
    no troposphere/ionosphere (metre-level height bias). Batched Gauss-Newton over all epochs."""
    from ..est.trajectory import Trajectory
    o = obs.loc[obs["sys"].isin(systems), ["gpst", "sat", "sys", "C1"]]
    o = o[np.isfinite(o["C1"]) & _on_grid(o["gpst"].to_numpy(), step_s)]
    t = o["gpst"].to_numpy()
    sat = o["sat"].astype(str).to_numpy()
    isg = (o["sys"].astype(str).to_numpy() != "G").astype(float)
    pr = o["C1"].to_numpy()
    st = orbit.states(sat, t - pr / C)
    okst = st.valid
    t, sat, isg, pr, spos, sclk = t[okst], sat[okst], isg[okst], pr[okst], st.pos[okst], st.clk[okst]
    tu, ep = np.unique(t, return_inverse=True)
    if x0 is None:
        x0 = obs.attrs.get("header", {}).get("approx_xyz")
    x0 = np.asarray(x0 if x0 is not None else [0.0, 0.0, 0.0], float)
    X = np.tile(np.r_[x0, 0.0, 0.0], (tu.size, 1))
    mcfg = MotionConfig(resid_floor_m=10.0, resid_k=5.0, max_iter=3)
    use = np.ones(t.size, bool)
    for it in range(8):
        rx = X[ep, :3]
        p = _sagnac(spos, np.linalg.norm(spos - rx, axis=1) / C)
        d = p - rx
        r = np.linalg.norm(d, axis=1)
        y = pr - (r + X[ep, 3] + isg * X[ep, 4] - C * sclk)
        h = np.column_stack([-d / r[:, None], np.ones(t.size), isg])
        if it >= 2:
            _, el = azel(rx, p)
            use = el >= el_mask
        w = np.where(use, 1.0, 1e-6)
        if it < 6:
            dx, _ = batched_wls(ep, h, y, w, tu.size)
        else:
            dx, n, rms, _ = _robust_iterate(ep, h, y, w, tu.size, mcfg)
        dx = np.nan_to_num(dx)
        X += dx
        if it >= 6 and np.nanmax(np.abs(dx[:, :3])) < 1e-3:
            break
    n = np.bincount(ep, use.astype(float), tu.size)
    traj = Trajectory(tu, X[:, :3], n_sat=n, rms=rms, clock=X[:, 3], isb={"E": X[:, 4]})
    bad = (n < 6) | (rms > 30)
    traj.xyz[bad] = np.nan
    return traj
