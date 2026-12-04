"""Code multipath and C/N0 diagnostics (question 2: the sea as an error source).

Code-minus-carrier on two frequencies (Estey & Meertens 1999, TEQC):
    MP1 = P1 - (1 + 2/(a-1)) Φ1 + (2/(a-1)) Φ5          a = (f1/f5)^2, Φ in metres
    MP5 = P5 - (2a/(a-1)) Φ1 + (2a/(a-1) - 1) Φ5
Geometry, clocks, troposphere and first-order ionosphere cancel; what remains is code multipath + noise
plus a constant (ambiguities, hardware biases) that is removed per continuous phase arc.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import config


@dataclass
class MultipathConfig:
    gap_s: float = 5.0          # new arc after a data gap
    slip_gf_m: float = 0.05     # new arc after a geometry-free phase jump this large (cycle slip)
    gross_m: float = 15.0       # new arc after an MP jump this large (gross code error / reset)
    min_arc_s: float = 300.0    # discard short arcs (mean removal unreliable)
    elev_bins: tuple = tuple(range(0, 95, 5))


class MultipathAnalyzer:
    def __init__(self, cfg: MultipathConfig | None = None):
        self.cfg = cfg or MultipathConfig()

    def code_minus_carrier(self, obs: pd.DataFrame) -> pd.DataFrame:
        """Return obs rows with both bands and columns MP1, MP5 (arc-mean removed) and arc id."""
        need = ["C1", "L1", "C5", "L5"]
        df = obs.dropna(subset=need).copy()
        df.attrs = {}
        df["sys"] = df["sys"].astype(str)
        df["sat"] = df["sat"].astype(str)
        out = []
        for s, g in df.groupby("sys"):
            f1, f5 = config.FREQ[s]["1"], config.FREQ[s]["5"]
            a = (f1 / f5) ** 2
            p1 = g["L1"].to_numpy() * config.C / f1
            p5 = g["L5"].to_numpy() * config.C / f5
            k = 2 / (a - 1)
            g = g.assign(MP1=g["C1"].to_numpy() - (1 + k) * p1 + k * p5,
                         MP5=g["C5"].to_numpy() - (2 * a / (a - 1)) * p1 + (2 * a / (a - 1) - 1) * p5)
            out.append(g)
        df = pd.concat(out).sort_values(["sat", "gpst"]).reset_index(drop=True)
        # arc segmentation per satellite: gaps, loss-of-lock flags, MP jumps
        t = df["gpst"].to_numpy()
        same_sat = np.r_[False, df["sat"].to_numpy()[1:] == df["sat"].to_numpy()[:-1]]
        new = ~same_sat
        new |= np.r_[True, np.diff(t) > self.cfg.gap_s]
        new |= (df["LLI1"].to_numpy() & 1).astype(bool) | (df["LLI5"].to_numpy() & 1).astype(bool)
        gf = np.zeros(len(df))
        for s in df["sys"].unique():
            m = (df["sys"] == s).to_numpy()
            gf[m] = (df["L1"].to_numpy()[m] * config.C / config.FREQ[s]["1"]
                     - df["L5"].to_numpy()[m] * config.C / config.FREQ[s]["5"])
        dt = np.r_[1.0, np.maximum(np.diff(t), 1e-3)]
        new |= np.r_[True, np.abs(np.diff(gf)) > self.cfg.slip_gf_m * np.maximum(1.0, dt[1:])]
        for col in ("MP1", "MP5"):
            new |= np.r_[True, np.abs(np.diff(df[col].to_numpy())) > self.cfg.gross_m]
        df["arc"] = np.cumsum(new)
        dur = df.groupby("arc")["gpst"].transform(lambda x: x.max() - x.min())
        df = df[dur >= self.cfg.min_arc_s].copy()
        for col in ("MP1", "MP5"):
            df[col] = df[col] - df.groupby("arc")[col].transform("mean")
        return df

    @staticmethod
    def add_geometry(df: pd.DataFrame, az: np.ndarray, el: np.ndarray, heading_deg=None) -> pd.DataFrame:
        df = df.assign(az=az, el=el)
        if heading_deg is not None:
            df["az_ship"] = (az - np.asarray(heading_deg)) % 360.0
        return df

    def by_elevation(self, df: pd.DataFrame) -> pd.DataFrame:
        """RMS of MP1/MP5 and mean C/N0 per elevation bin and system."""
        bins = np.asarray(self.cfg.elev_bins)
        df = df.assign(ebin=pd.cut(df["el"], bins, right=False, labels=bins[:-1]))
        g = df.groupby(["sys", "ebin"], observed=True)
        rms = lambda x: float(np.sqrt(np.mean(np.square(x))))  # noqa: E731
        return g.agg(MP1_rms=("MP1", rms), MP5_rms=("MP5", rms), S1=("S1", "mean"), S5=("S5", "mean"),
                     n=("MP1", "size")).reset_index()

    @staticmethod
    def cn0_residual(df: pd.DataFrame, band: str = "1") -> np.ndarray:
        """C/N0 minus the per-system median C/N0 at the same 1° elevation: isolates fading
        (interference with reflections) from the antenna gain pattern."""
        col = "S" + band
        key = df["sys"].astype(str) + "_" + np.floor(df["el"]).astype(int).astype(str)
        return (df[col] - df.groupby(key)[col].transform("median")).to_numpy()


# ------------------------------------------------------------------ ship-frame vs Earth-frame separation
EL_BANDS = ((5, 15), (15, 30), (30, 60), (60, 90))


def azimuth_rms_map(df: pd.DataFrame, az_col: str, value: str = "MP1", az_bin: float = 15.0,
                    el_bands=EL_BANDS, min_n: int = 200) -> pd.DataFrame:
    """RMS of `value` per (elevation band, azimuth bin) in the frame given by az_col
    ('az' = geographic, 'az_ship' = relative to the ship's course). Bins with < min_n samples -> NaN."""
    d = df.dropna(subset=[az_col, value])
    rows = []
    for lo, hi in el_bands:
        b = d[(d["el"] >= lo) & (d["el"] < hi)]
        k = np.floor(b[az_col].to_numpy() / az_bin).astype(int)
        v = b[value].to_numpy()
        for kk in range(int(round(360 / az_bin))):
            m = k == kk
            n = int(m.sum())
            rms = float(np.sqrt(np.mean(v[m] ** 2))) if n >= min_n else np.nan
            rows.append((lo, hi, kk * az_bin, n, rms))
    return pd.DataFrame(rows, columns=["el_lo", "el_hi", "az0", "n", "rms"])


def map_correlation(a: pd.DataFrame, b: pd.DataFrame) -> tuple[float, int]:
    """Pearson correlation between two azimuth RMS maps after removing each elevation band's mean,
    so the elevation dependence shared by both frames does not count."""
    m = a.merge(b, on=["el_lo", "el_hi", "az0"], suffixes=("_a", "_b")).dropna(subset=["rms_a", "rms_b"])
    if len(m) < 6:
        return np.nan, len(m)
    ra = m["rms_a"] - m.groupby("el_lo")["rms_a"].transform("mean")
    rb = m["rms_b"] - m.groupby("el_lo")["rms_b"].transform("mean")
    return float(np.corrcoef(ra, rb)[0, 1]), len(m)
