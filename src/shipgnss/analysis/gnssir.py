"""GNSS interferometric reflectometry (GNSS-IR) from shipborne SNR, for static or moving receivers.

Method (Larson et al. 2008; Roesler & Larson 2018, gnssrefl):
    SNR [dB-Hz] -> linear amplitude 10^(S/20); per satellite arc (elevation window, one direction, no
    gaps) remove a low-order polynomial in sin(e); the residual oscillates as
        dSNR ~ A cos(4 pi h sin(e) / lambda + phi)
    so a Lomb-Scargle periodogram over "frequency" omega = 4 pi h / lambda (abscissa sin e) peaks at the
    reflector height h (vertical distance antenna phase centre -> reflecting surface).

Moving ship: elevation/azimuth are computed per observation from a receiver track (static ECEF or a
`Trajectory`, anything with `.interp(t) -> (N,3)` ECEF); the local vertical follows the ship. The
interferometric delay 2 h sin(e) depends only on height above a horizontal reflector, so horizontal
ship motion does not enter, but the antenna's vertical motion zeta(t) (heave + roll/pitch-induced
vertical) does:
    phase(t) = 4 pi (h0 + zeta(t)) sin e(t) / lambda.
The heave-corrected variant fits h0 with zeta removed: for every trial h0 it fits
a cos(omega x + psi) + b sin(omega x + psi), psi_k = 4 pi zeta_k x_k / lambda (a generalised
Lomb-Scargle with a known per-sample phase offset). It is applied to the FAR window (sea surface)
only: the ship's own deck (near window) moves rigidly with the antenna, so its RH is not modulated.

Two RH windows are kept: near field (deck/superstructure, default 2-6 m) and far field (sea / quay,
default 6-40 m), plus the global peak over the full range. Peak-to-noise ratio (PNR) = peak amplitude
/ mean amplitude in the window searched (prototype and gnssrefl-style), except for the near window,
whose noise is the mean over the full RH range (2-6 m is only ~8 resolution cells, so its own mean is
dominated by the peak and the PNR would be biased low).

Refraction (optional, `refraction=`):
    "bennett"     Bennett (1982) formula evaluated at the geometric elevation, scaled by
                  (P/1010)(283/(273+T)) -- this is what gnssrefl's simple refraction model
                  (refraction.corr_el_angles) applies; gnssrefl takes P,T from GPT2w, we default to a
                  standard atmosphere (1013.25 hPa, 15 C) unless pressure/temperature are given.
    "saemundsson" Saemundsson (1986), the formally correct true -> apparent inversion of Bennett.
    "none"        geometric elevation.
Corrected (apparent) elevation = geometric + R. The two models differ by < 0.01 deg at 3-15 deg.

Time is gpst; bands "1"/"5" (config.wavelength).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import config
from ..core.geodesy import azel

REFRACTION_MODELS = ("none", "bennett", "saemundsson")


# --------------------------------------------------------------------------------------- configuration
@dataclass
class GnssIrConfig:
    systems: tuple[str, ...] = ("G", "E")
    bands: tuple[str, ...] = ("1", "5")
    el_min: float = 3.0
    el_max: float = 15.0
    max_gap_s: float = 30.0
    min_points: int = 600                # at 2 Hz = 300 s (prototype: 300 at 1 Hz)
    min_dsine: float = 0.10
    detrend_order: int = 2
    rh_min: float = 2.0
    rh_max: float = 40.0
    rh_step: float = 0.05                # coarse grid; peaks refined on a fine grid
    rh_fine_step: float = 0.002
    near_window: tuple[float, float] = (2.0, 6.0)
    far_window: tuple[float, float] = (6.0, 40.0)
    pnr_min: float = 3.0
    amp_min: float = 0.0                 # minimum peak amplitude (linear SNR units, volts/volts)
    refraction: str = "none"
    pressure_hpa: float = 1013.25
    temperature_c: float = 15.0
    decimate_s: float | None = None      # optionally thin the 2 Hz data (e.g. 1.0)
    split_times: tuple[float, ...] = ()  # gpst where arcs must be cut (e.g. departure from berth)
    keep_spectra: bool = True

    def __post_init__(self):
        if self.refraction not in REFRACTION_MODELS:
            raise ValueError(f"refraction must be one of {REFRACTION_MODELS}")

    @property
    def rh_grid(self) -> np.ndarray:
        return np.arange(self.rh_min, self.rh_max + 0.5 * self.rh_step, self.rh_step)


# --------------------------------------------------------------------------------------- helpers
def refraction_correction_deg(el_deg, model: str = "bennett", pressure_hpa: float = 1013.25,
                              temperature_c: float = 15.0) -> np.ndarray:
    """Refraction R [deg] to add to the geometric elevation to get the apparent elevation."""
    e = np.maximum(np.asarray(el_deg, dtype=float), -0.5)
    if model == "none":
        return np.zeros_like(e)
    scale = (pressure_hpa / 1010.0) * (283.0 / (273.0 + temperature_c))
    if model == "bennett":
        arcmin = 1.0 / np.tan(np.radians(e + 7.31 / (e + 4.4)))
    elif model == "saemundsson":
        arcmin = 1.02 / np.tan(np.radians(e + 10.3 / (e + 5.11)))
    else:
        raise ValueError(model)
    return arcmin * scale / 60.0


def ls_amplitude(x: np.ndarray, y: np.ndarray, omega: np.ndarray, phase: np.ndarray | None = None,
                 chunk: int = 3_000_000) -> np.ndarray:
    """Least-squares (Lomb-Scargle) sinusoid amplitude at angular frequencies omega.

    For each omega fits y ~ a cos(omega x + phase) + b sin(omega x + phase) and returns sqrt(a^2+b^2).
    `phase` (per sample, optional) is a known phase modulation (heave correction); phase=None is the
    classical Lomb-Scargle amplitude (identical to scipy's normalize='amplitude' for zero-mean y).
    Vectorized over the frequency grid (chunked to bound memory).
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    omega = np.atleast_1d(np.asarray(omega, float))
    n = x.size
    out = np.empty(omega.size)
    step = max(1, chunk // max(n, 1))
    for i in range(0, omega.size, step):
        th = np.multiply.outer(omega[i:i + step], x)
        if phase is not None:
            th += phase
        e = np.exp(1j * th)
        zy = e @ y
        z2 = (e * e).sum(axis=1)
        cc = 0.5 * (n + z2.real)
        ss = 0.5 * (n - z2.real)
        cs = 0.5 * z2.imag
        det = cc * ss - cs ** 2
        a = (ss * zy.real - cs * zy.imag) / det
        b = (cc * zy.imag - cs * zy.real) / det
        out[i:i + step] = np.hypot(a, b)
    return out


def circmean_deg(a) -> float:
    a = np.radians(np.asarray(a, float))
    return float(np.degrees(np.arctan2(np.nanmean(np.sin(a)), np.nanmean(np.cos(a)))) % 360.0)


def track_xyz(track, t: np.ndarray) -> np.ndarray:
    """Receiver ECEF (N,3) at times t from a static (3,) position, a Trajectory-like object
    (`.interp(t)`), or a DataFrame with gpst,x,y,z."""
    t = np.asarray(t, float)
    if hasattr(track, "interp"):
        out = track.interp(t)
        return np.asarray(getattr(out, "xyz", out), float).reshape(-1, 3)
    if isinstance(track, pd.DataFrame):
        return np.stack([np.interp(t, track["gpst"], track[c]) for c in "xyz"], axis=1)
    p = np.asarray(track, float).reshape(-1)
    if p.size != 3:
        raise TypeError("track must be a (3,) ECEF position, a Trajectory or a gpst/x/y/z DataFrame")
    return np.broadcast_to(p, (t.size, 3))


def _as_series_fn(v) -> Callable[[np.ndarray], np.ndarray] | None:
    """None | float | callable | (gpst, values) | DataFrame[gpst, value] -> callable(t)."""
    if v is None:
        return None
    if callable(v):
        return v
    if np.isscalar(v):
        return lambda t: np.full(np.shape(t), float(v))
    if isinstance(v, pd.DataFrame):
        tt, vv = v.iloc[:, 0].to_numpy(float), v.iloc[:, 1].to_numpy(float)
    else:
        tt, vv = (np.asarray(a, float) for a in v)

    def f(t):
        t = np.asarray(t, float)
        out = np.interp(t, tt, vv, left=np.nan, right=np.nan)
        return out
    return f


def _heading_fn(v):
    """Heading needs circular interpolation: interpolate sin/cos."""
    if v is None or callable(v) or np.isscalar(v):
        return _as_series_fn(v)
    if isinstance(v, pd.DataFrame):
        tt, hh = v.iloc[:, 0].to_numpy(float), v.iloc[:, 1].to_numpy(float)
    else:
        tt, hh = (np.asarray(a, float) for a in v)
    fs = _as_series_fn((tt, np.sin(np.radians(hh))))
    fc = _as_series_fn((tt, np.cos(np.radians(hh))))
    return lambda t: np.degrees(np.arctan2(fs(t), fc(t))) % 360.0


# --------------------------------------------------------------------------------------- processor
@dataclass
class ArcResult:
    rh: float
    amp: float
    pnr: float
    edge: bool


class GnssIrProcessor:
    """Arc segmentation + Lomb-Scargle reflector heights for every satellite and band.

    usage:
        p = GnssIrProcessor(GnssIrConfig(), orbit=BroadcastOrbit(nav))
        geo = p.geometry(obs, track, heading=None)       # el/az per observation
        arcs = p.arcs(geo, zeta=None)                    # arc table (one row per arc per band)
    """

    def __init__(self, cfg: GnssIrConfig | None = None, orbit=None):
        self.cfg = cfg or GnssIrConfig()
        self.orbit = orbit
        self.spectra: dict = {}
        self._grid = self.cfg.rh_grid

    # ---------------------------------------------------------------- geometry
    def geometry(self, obs: pd.DataFrame, track, heading=None, el_margin: float = 1.0) -> pd.DataFrame:
        """Elevation and azimuth (geographic and ship-frame) per observation row.

        heading: None (ship-frame azimuth NaN), constant [deg], callable(t), or (gpst, deg) arrays
        (e.g. course over ground from `analysis.motion.course_over_ground`). Rows far outside the
        elevation window are dropped. Returns columns gpst, sat, sys, S1, S5, el, az, az_ship, el_app.
        """
        c = self.cfg
        cols = ["gpst", "sat", "sys"] + [f"S{b}" for b in c.bands]
        df = obs.loc[obs["sys"].isin(c.systems), cols]
        if c.decimate_s:
            r = df["gpst"].to_numpy() % c.decimate_s
            df = df[np.minimum(r, c.decimate_s - r) < 0.25]
        df = df[np.isfinite(df[[f"S{b}" for b in c.bands]]).any(axis=1)]
        t = df["gpst"].to_numpy(float)
        sat = df["sat"].astype(str).to_numpy()
        st = self.orbit.states(sat, t)
        rx = track_xyz(track, t)
        ok = st.valid & np.all(np.isfinite(rx), axis=1)
        az = np.full(t.size, np.nan)
        el = np.full(t.size, np.nan)
        az[ok], el[ok] = azel(rx[ok], st.pos[ok])
        out = df.assign(el=el, az=az)
        out["sat"] = sat
        out = out[(out["el"] >= c.el_min - el_margin) & (out["el"] <= c.el_max + el_margin)].copy()
        hf = _heading_fn(heading)
        out["az_ship"] = ((out["az"] - hf(out["gpst"].to_numpy())) % 360.0) if hf else np.nan
        out = self.apply_refraction(out.sort_values(["sat", "gpst"]).reset_index(drop=True))
        out.attrs = {}
        return out

    def apply_refraction(self, geo: pd.DataFrame) -> pd.DataFrame:
        """(Re)compute the elevation used for sin(e), `el_app`, with this processor's refraction
        model, so one geometry table can serve several refraction variants."""
        c = self.cfg
        geo = geo.copy()
        geo["el_app"] = geo["el"] + refraction_correction_deg(geo["el"], c.refraction, c.pressure_hpa,
                                                              c.temperature_c)
        return geo

    # ---------------------------------------------------------------- spectra and peaks
    def _peak(self, x, y, lam, amp, window, phase=None, noise_window=None) -> ArcResult:
        g = self._grid
        w = (g >= window[0]) & (g <= window[1])
        if not w.any():
            return ArcResult(np.nan, np.nan, np.nan, True)
        aw = amp[w]
        k = int(np.argmax(aw))
        edge = k == 0 or k == aw.size - 1
        if noise_window is None:
            noise = float(np.mean(aw))
        else:
            noise = float(np.mean(amp[(g >= noise_window[0]) & (g <= noise_window[1])]))
        h_c = g[w][k]
        fine = np.arange(h_c - 1.5 * self.cfg.rh_step, h_c + 1.5 * self.cfg.rh_step, self.cfg.rh_fine_step)
        fine = fine[(fine >= window[0]) & (fine <= window[1])]
        af = ls_amplitude(x, y, 4 * np.pi * fine / lam, phase)
        j = int(np.argmax(af))
        return ArcResult(float(fine[j]), float(af[j]), float(af[j] / noise), bool(edge))

    def analyze_arc(self, x: np.ndarray, snr_db: np.ndarray, lam: float, zeta: np.ndarray | None = None,
                    x_body: np.ndarray | None = None):
        """One arc: x = sin(elevation), snr_db [dB-Hz], wavelength [m], optional zeta [m] (antenna
        vertical displacement, up positive, zero mean over the arc) -> *_hc far-window columns, and
        optional x_body = sin(body-frame elevation) -> *_tc near-window (deck) columns.
        Returns (dict, spectra)."""
        c = self.cfg
        y = 10.0 ** (np.asarray(snr_db, float) / 20.0)
        y = y - np.polyval(np.polyfit(x, y, c.detrend_order), x)
        omega = 4 * np.pi * self._grid / lam
        amp = ls_amplitude(x, y, omega)
        res = {}
        full = (c.rh_min, c.rh_max)
        for name, win in (("all", full), ("near", c.near_window), ("far", c.far_window)):
            p = self._peak(x, y, lam, amp, win, noise_window=full if name == "near" else None)
            res |= {f"rh_{name}": p.rh, f"amp_{name}": p.amp, f"pnr_{name}": p.pnr,
                    f"qc_{name}": bool(p.pnr >= c.pnr_min and not p.edge and p.amp >= c.amp_min)}
        spec = {"amp": amp}
        if zeta is not None:
            phase = 4 * np.pi * np.asarray(zeta, float) * x / lam
            amp_hc = ls_amplitude(x, y, omega, phase)
            for name, win in (("all", full), ("far", c.far_window)):
                p = self._peak(x, y, lam, amp_hc, win, phase)
                res |= {f"rh_{name}_hc": p.rh, f"amp_{name}_hc": p.amp, f"pnr_{name}_hc": p.pnr,
                        f"qc_{name}_hc": bool(p.pnr >= c.pnr_min and not p.edge and p.amp >= c.amp_min)}
            spec["amp_hc"] = amp_hc
        if x_body is not None:
            # tilt-corrected near field: the deck is fixed to the hull, so its interferometric delay
            # follows the elevation in the ship's body frame, not the local-level elevation.
            yb = 10.0 ** (np.asarray(snr_db, float) / 20.0)
            yb = yb - np.polyval(np.polyfit(x_body, yb, c.detrend_order), x_body)
            amp_tc = ls_amplitude(x_body, yb, omega)
            p = self._peak(x_body, yb, lam, amp_tc, c.near_window, noise_window=full)
            res |= {"rh_near_tc": p.rh, "amp_near_tc": p.amp, "pnr_near_tc": p.pnr,
                    "qc_near_tc": bool(p.pnr >= c.pnr_min and not p.edge and p.amp >= c.amp_min)}
            spec["amp_tc"] = amp_tc
        return res, spec

    # ---------------------------------------------------------------- arc segmentation
    def segment(self, geo: pd.DataFrame, band: str) -> pd.DataFrame:
        """Rows of one band in the elevation window with an `arc` index (vectorized)."""
        c = self.cfg
        s = f"S{band}"
        el = geo["el"].to_numpy()
        sat = geo["sat"].to_numpy()
        geo["gpst"].to_numpy()
        same = np.r_[sat[1:] == sat[:-1], False]
        d = np.r_[np.diff(el), 0.0]
        d = np.where(same, d, np.r_[0.0, d[:-1]])          # last row of a sat uses previous step
        rising = d > 0
        keep = (el >= c.el_min) & (el <= c.el_max) & np.isfinite(geo[s].to_numpy()) & (geo[s].to_numpy() > 0)
        g = geo.loc[keep, ["gpst", "sat", "sys", s, "el", "el_app", "az", "az_ship"]].copy()
        g["rising"] = rising[keep]
        tt, ss, rr = g["gpst"].to_numpy(), g["sat"].to_numpy(), g["rising"].to_numpy()
        brk = np.r_[True, (ss[1:] != ss[:-1]) | (np.diff(tt) > c.max_gap_s) | (rr[1:] != rr[:-1])]
        if c.split_times:
            side = np.searchsorted(np.sort(np.asarray(c.split_times, float)), tt)
            brk |= np.r_[True, side[1:] != side[:-1]]
        g["arc"] = np.cumsum(brk) - 1
        return g

    def arcs(self, geo: pd.DataFrame, zeta=None, tilt=None) -> pd.DataFrame:
        """Arc table for all bands. zeta: None, callable(t)->m, (gpst, m) arrays: antenna vertical
        displacement used by the heave-corrected variant (columns *_hc). When zeta is given, samples
        where it is unavailable are dropped for both variants so the ablation is like-for-like.

        tilt: None or (gpst, roll_deg, pitch_deg) (roll + = starboard down, pitch + = bow down, e.g.
        the proxies from analysis.motion). Needs ship-frame azimuth (geometry(heading=...)). Gives the
        tilt-corrected near-window variant (*_tc) using the small-angle body-frame elevation
            e_body = e + roll sin(az_ship) + pitch cos(az_ship)."""
        c = self.cfg
        zf = _as_series_fn(zeta)
        if tilt is not None:
            rf, pf = _as_series_fn((tilt[0], tilt[1])), _as_series_fn((tilt[0], tilt[2]))
        rows = []
        self.spectra = {}
        for band in c.bands:
            g = self.segment(geo, band)
            if zf is not None:
                g["zeta"] = zf(g["gpst"].to_numpy())
                g = g[np.isfinite(g["zeta"])]
            if tilt is not None:
                tt_ = g["gpst"].to_numpy()
                a_s = np.radians(g["az_ship"].to_numpy())
                g["el_body"] = (g["el_app"] + np.nan_to_num(rf(tt_)) * np.sin(a_s)
                                + np.nan_to_num(pf(tt_)) * np.cos(a_s))
            arc = g["arc"].to_numpy()
            starts = np.r_[0, np.flatnonzero(np.diff(arc)) + 1]
            ends = np.r_[starts[1:], arc.size]
            for a, b in zip(starts, ends):
                if b - a < c.min_points:
                    continue
                sub = g.iloc[a:b]
                x = np.sin(np.radians(sub["el_app"].to_numpy()))
                if np.ptp(x) < c.min_dsine:
                    continue
                sysc = sub["sys"].iat[0]
                lam = config.wavelength(sysc, band)
                z = None
                if zf is not None:
                    z = sub["zeta"].to_numpy()
                    z = z - z.mean()
                xb = None
                if tilt is not None and np.isfinite(sub["el_body"]).all():
                    xb = np.sin(np.radians(sub["el_body"].to_numpy()))
                res, spec = self.analyze_arc(x, sub[f"S{band}"].to_numpy(), lam, z, xb)
                tt = sub["gpst"].to_numpy()
                key = f"{sub['sat'].iat[0]}_{int(tt[0])}_{band}"
                row = {"arc_id": key, "sat": sub["sat"].iat[0], "sys": sysc, "band": band,
                           "rising": bool(sub["rising"].iat[0]), "t_start": tt[0], "t_end": tt[-1],
                           "t_mid": float(tt.mean()), "n": int(b - a), "el_min": float(sub["el"].min()),
                           "el_max": float(sub["el"].max()), "dsine": float(np.ptp(x)),
                           "az": circmean_deg(sub["az"]), "az_start": float(sub["az"].iat[0]),
                           "az_end": float(sub["az"].iat[-1]),
                           "az_ship": circmean_deg(sub["az_ship"]) if sub["az_ship"].notna().any() else np.nan,
                           "refraction": c.refraction}
                if z is not None:
                    row["zeta_rms"] = float(np.sqrt(np.mean(z ** 2)))
                row |= res
                rows.append(row)
                if c.keep_spectra:
                    self.spectra[key] = spec
        return pd.DataFrame(rows)

    def run(self, obs: pd.DataFrame, track, heading=None, zeta=None, tilt=None) -> pd.DataFrame:
        return self.arcs(self.geometry(obs, track, heading), zeta, tilt)


# --------------------------------------------------------------------------------------- summaries
def sector_summary(arcs: pd.DataFrame, sectors: dict[str, tuple[float, float]], window: str = "far",
                   az_col: str = "az", qc: bool = True, suffix: str = "") -> pd.DataFrame:
    """Robust RH statistics per azimuth sector and band. sectors: name -> (az_lo, az_hi) degrees,
    wrapping through north allowed (lo > hi)."""
    out = []
    rh, q = f"rh_{window}{suffix}", f"qc_{window}{suffix}"
    for name, (lo, hi) in sectors.items():
        az = arcs[az_col]
        ins = (az >= lo) & (az < hi) if lo <= hi else (az >= lo) | (az < hi)
        for band, g in arcs[ins].groupby("band"):
            n_all = len(g)
            if qc:
                g = g[g[q].astype(bool)]
            v = g[rh].dropna().to_numpy()
            out.append({"sector": name, "az_lo": lo, "az_hi": hi, "band": band, "window": window + suffix,
                            "n_arcs": n_all, "n_qc": v.size,
                            "rh_median": np.median(v) if v.size else np.nan,
                            "rh_mean": v.mean() if v.size else np.nan,
                            "rh_std": v.std(ddof=1) if v.size > 1 else np.nan,
                            "rh_mad_std": 1.4826 * np.median(np.abs(v - np.median(v))) if v.size else np.nan,
                            "rh_p25": np.percentile(v, 25) if v.size else np.nan,
                            "rh_p75": np.percentile(v, 75) if v.size else np.nan})
    return pd.DataFrame(out)


def band_cross_check(arcs: pd.DataFrame, window: str = "far", max_dt_s: float = 600.0,
                     suffix: str = "") -> pd.DataFrame:
    """Pair band-1 and band-5 arcs of the same satellite pass; RH difference (L1/L5 consistency)."""
    rh, q = f"rh_{window}{suffix}", f"qc_{window}{suffix}"
    a1 = arcs[arcs["band"] == "1"]
    a5 = arcs[arcs["band"] == "5"]
    m = a1.merge(a5, on=["sat", "rising"], suffixes=("_1", "_5"))
    m = m[np.abs(m["t_mid_1"] - m["t_mid_5"]) < max_dt_s]
    m = m[m[f"{q}_1"].astype(bool) & m[f"{q}_5"].astype(bool)]
    out = m[["sat", "rising", "t_mid_1", "az_1", f"{rh}_1", f"{rh}_5", f"pnr_{window}{suffix}_1",
             f"pnr_{window}{suffix}_5"]].copy()
    out.columns = ["sat", "rising", "t_mid", "az", "rh_1", "rh_5", "pnr_1", "pnr_5"]
    out["d_rh"] = out["rh_1"] - out["rh_5"]
    return out.reset_index(drop=True)


def stacked_spectrum(proc: GnssIrProcessor, arcs: pd.DataFrame, band: str, key: str = "amp",
                     normalize_window: tuple[float, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Mean of per-arc spectra (each divided by its mean in `normalize_window`, default far)."""
    g = proc._grid
    win = normalize_window or proc.cfg.far_window
    w = (g >= win[0]) & (g <= win[1])
    specs = [proc.spectra[k][key] for k in arcs.loc[arcs["band"] == band, "arc_id"]
             if k in proc.spectra and key in proc.spectra[k]]
    if not specs:
        return g, np.full(g.size, np.nan)
    s = np.array([v / np.mean(v[w]) for v in specs])
    return g, s.mean(axis=0)


# --------------------------------------------------------------------------------------- plotting
BAND_COLORS = {"1": "#2a78d6", "5": "#eb6834"}   # categorical slots 1-2 (blue, orange)


def plot_rh_vs_azimuth(ax, arcs: pd.DataFrame, window: str = "far", az_col: str = "az", suffix: str = "",
                       qc_only: bool = True, show_failed: bool = True, title: str | None = None,
                       markers: dict | None = None):
    rh, q = f"rh_{window}{suffix}", f"qc_{window}{suffix}"
    markers = markers or {"1": "o", "5": "s"}
    for band, g in arcs.groupby("band"):
        ok = g[q].astype(bool)
        lbl = {"1": "L1/E1", "5": "L5/E5a"}.get(band, band)
        ax.scatter(g.loc[ok, az_col], g.loc[ok, rh], s=22, marker=markers.get(band, "o"),
                   color=BAND_COLORS.get(band), label=f"{lbl} (PNR>={GnssIrConfig.pnr_min:g}, n={ok.sum()})",
                   edgecolor="k", linewidth=0.3, zorder=3)
        if show_failed and not qc_only:
            ax.scatter(g.loc[~ok, az_col], g.loc[~ok, rh], s=8, marker=markers.get(band, "o"),
                       facecolor="none", edgecolor=BAND_COLORS.get(band), alpha=0.4, zorder=2)
    ax.set_xlim(0, 360)
    ax.set_xticks(range(0, 361, 45))
    ax.set_xlabel("azimuth of arc [deg]" + (" (ship frame)" if az_col == "az_ship" else " (geographic)"))
    ax.set_ylabel(f"reflector height, {window} window [m]")
    ax.grid(alpha=0.3)
    if title:
        ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="upper right")
    return ax


def plot_arc_example(axes, proc: GnssIrProcessor, geo: pd.DataFrame, arc_row: pd.Series, zeta=None):
    """Two panels: detrended linear SNR vs sin(e), and periodogram (with/without heave correction)."""
    band = arc_row["band"]
    g = proc.segment(geo, band)
    sub = g[(g["sat"] == arc_row["sat"]) & (g["gpst"] >= arc_row["t_start"]) & (g["gpst"] <= arc_row["t_end"])]
    x = np.sin(np.radians(sub["el_app"].to_numpy()))
    y = 10 ** (sub[f"S{band}"].to_numpy() / 20)
    y = y - np.polyval(np.polyfit(x, y, proc.cfg.detrend_order), x)
    axes[0].plot(x, y, lw=0.5, color=BAND_COLORS.get(band))
    axes[0].set_xlabel("sin(elevation)")
    axes[0].set_ylabel("detrended SNR [V/V]")
    spec = proc.spectra.get(arc_row["arc_id"])
    if spec is not None:
        axes[1].plot(proc._grid, spec["amp"], color="0.3", lw=1, label="uncorrected")
        if "amp_hc" in spec:
            axes[1].plot(proc._grid, spec["amp_hc"], color=BAND_COLORS.get(band), lw=1, label="heave-corrected")
        axes[1].set_xlabel("reflector height [m]")
        axes[1].set_ylabel("LS amplitude")
        axes[1].legend(fontsize=7)
    return axes
