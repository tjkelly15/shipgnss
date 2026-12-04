"""Receiver trajectory container shared by every estimator (WLS, PPP, ...).

Conventions: gpst float seconds (GPS time since 1980-01-06), xyz ECEF WGS84 metres,
lat/lon degrees, h = ellipsoidal height (WGS84) in metres.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..core.geodesy import ecef2lla, ecef_to_enu_offsets


@dataclass
class Trajectory:
    gpst: np.ndarray                      # (N,)
    xyz: np.ndarray                       # (N,3) ECEF [m]
    n_sat: np.ndarray | None = None       # (N,) satellites used
    rms: np.ndarray | None = None         # (N,) post-fit residual RMS [m]
    clock: np.ndarray | None = None       # (N,) receiver clock (reference system, GPS if used) [m]
    isb: dict = field(default_factory=dict)   # {"E": (N,), "C": (N,)} inter-system bias vs reference [m]
    lat: np.ndarray | None = None         # deg
    lon: np.ndarray | None = None         # deg
    h: np.ndarray | None = None           # ellipsoidal height [m]
    extra: dict = field(default_factory=dict)  # any other per-epoch arrays (pdop, ref system, ...)

    def __post_init__(self):
        self.gpst = np.asarray(self.gpst, dtype=float)
        self.xyz = np.atleast_2d(np.asarray(self.xyz, dtype=float)).reshape(-1, 3)
        n = self.gpst.size
        if self.lat is None or self.lon is None or self.h is None:
            if n:
                self.lat, self.lon, self.h = ecef2lla(self.xyz)
            else:
                self.lat = self.lon = self.h = np.zeros(0)
        for name in ("n_sat", "rms", "clock"):
            v = getattr(self, name)
            setattr(self, name, np.full(n, np.nan) if v is None else np.asarray(v))

    def __len__(self) -> int:
        return self.gpst.size

    @property
    def ok(self) -> np.ndarray:
        return np.all(np.isfinite(self.xyz), axis=1)

    def subset(self, mask) -> Trajectory:
        mask = np.asarray(mask)
        return Trajectory(self.gpst[mask], self.xyz[mask], self.n_sat[mask], self.rms[mask],
                          self.clock[mask], {k: v[mask] for k, v in self.isb.items()},
                          self.lat[mask], self.lon[mask], self.h[mask],
                          {k: np.asarray(v)[mask] for k, v in self.extra.items()})

    def interp(self, t, max_gap_s: float | None = 120.0) -> np.ndarray:
        """Linearly interpolated ECEF position (M,3) at gpst t between valid epochs; NaN outside the
        span or where the bracketing valid epochs are more than max_gap_s apart (None: no limit)."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        g = self.ok
        ts, xs = self.gpst[g], self.xyz[g]
        out = np.full((t.size, 3), np.nan)
        if ts.size == 0:
            return out
        inside = (t >= ts[0]) & (t <= ts[-1])
        if max_gap_s is not None and ts.size > 1:
            i = np.clip(np.searchsorted(ts, t), 1, ts.size - 1)
            inside &= (ts[i] - ts[i - 1]) <= max_gap_s
        for k in range(3):
            out[inside, k] = np.interp(t[inside], ts, xs[:, k])
        return out

    def enu(self, ref: np.ndarray | None = None) -> np.ndarray:
        """ENU offsets [m] from ref (ECEF; default: median of valid positions)."""
        if ref is None:
            ref = np.nanmedian(self.xyz[self.ok], axis=0)
        return ecef_to_enu_offsets(self.xyz, np.asarray(ref, float))

    def to_frame(self) -> pd.DataFrame:
        d = {"gpst": self.gpst, "x": self.xyz[:, 0], "y": self.xyz[:, 1], "z": self.xyz[:, 2],
             "lat": self.lat, "lon": self.lon, "h": self.h,
             "n_sat": self.n_sat, "rms": self.rms, "clock": self.clock}
        for k, v in self.isb.items():
            d[f"isb_{k}"] = v
        for k, v in self.extra.items():
            d[k] = v
        return pd.DataFrame(d)

    @classmethod
    def from_frame(cls, df: pd.DataFrame) -> Trajectory:
        isb = {c[4:]: df[c].to_numpy() for c in df.columns if c.startswith("isb_")}
        return cls(df["gpst"].to_numpy(), df[["x", "y", "z"]].to_numpy(),
                   df.get("n_sat"), df.get("rms"), df.get("clock"), isb)
