"""Cached per-day ship track: code WLS position + Doppler velocity + course over ground.

Course over ground (COG) stands in for heading: a single antenna cannot measure heading, and on a ship
under way at 10+ kn the drift angle (heading minus COG) is typically a few degrees. When the ship is
slow (< 1.5 m/s) or moored, COG is undefined and the track reports NaN heading.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..core import obsmodel
from ..core.orbits import BroadcastOrbit
from ..est.doppler import doppler_velocity
from ..est.wls import WlsSolver
from ..io.rinex import load_nav, load_obs


def ship_track(day: str, decimate_s: float = 5.0, systems=("G", "E")) -> pd.DataFrame:
    """DataFrame [gpst, x, y, z, lat, lon, h, ve, vn, vu, speed, cog_deg] at decimate_s spacing."""
    out = config.CACHE / "laura_bassi" / day / f"track_{int(decimate_s)}s.parquet"
    if out.exists():
        return pd.read_parquet(out)
    obs, nav = load_obs(day), load_nav(day)
    orb = BroadcastOrbit(nav, max_age_s=2 * 3600)
    klob = obsmodel.klobuchar_params_for_day(day)
    traj = WlsSolver(orb, systems=systems, klobuchar=klob).solve(obs, decimate_s=decimate_s)
    vel = doppler_velocity(obs, orb, traj, systems=systems, decimate_s=decimate_s)
    df = traj.to_frame().merge(vel[["gpst", "ve", "vn", "vu"]], on="gpst", how="left")
    df["speed"] = np.hypot(df["ve"], df["vn"])
    # smooth velocity over ~1 min before taking the course, to suppress sway at wave periods
    k = max(1, int(round(60 / decimate_s)))
    ve_s = df["ve"].rolling(k, center=True, min_periods=1).mean()
    vn_s = df["vn"].rolling(k, center=True, min_periods=1).mean()
    cog = np.degrees(np.arctan2(ve_s, vn_s)) % 360.0
    df["cog_deg"] = np.where(np.hypot(ve_s, vn_s) > 1.5, cog, np.nan)
    df.to_parquet(out)
    return df
