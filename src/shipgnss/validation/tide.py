"""Tide-gauge loaders. All return pandas DataFrames with ``gpst`` (GPS s), ``utc`` (naive datetime, UTC).

1. ``load_trieste_hourly``: CNR-ISMAR Trieste Molo Sartorio (GLOSS 340), SEANOE doi 10.17882/62758 (CC BY 4.0).
   Station 45.6472 N 13.7596 E, ~5.2 km from the berth (45.61308 N, 13.80928 E), inside Trieste harbour.
   Source time: FIXED UTC+1 all year (also in summer, i.e. CEST-1h!): UTC = file time - 1 h. Hourly instantaneous values.
   Datum: cm above tide-gauge zero ZIT ("Zero Istituto Talassografico"), 3.993 m below the gauge benchmark PM;
   PM = 2.3310 m above the IGM (Genova 1942 / Italian national levelling) datum as of the 2002 levelling
   => h_IGM = h_tgzero - 3.993 + 2.3310 = h_tgzero - 1.662 m (NOT ellipsoidal; ties to the ellipsoid need a GNSS-levelling
   of the benchmark, geoid undulation ~ +46.5 m in Trieste (EGM2008) and tens of mm/yr land motion unknown).
   Accuracy: digital float gauge, 0.1 cm precision, 1 cm accuracy (Raicich et al.). QC flag column kept.
2. ``load_ioc``: IOC Sea Level Station Monitoring Facility JSON (service.php?query=data&code=...), 1-min raw,
   time UTC, units m, level RELATIVE to an arbitrary, station-specific offset (radar 'rad', pressure 'prs', ...):
   use for tidal AMPLITUDE/PHASE only, or after mean alignment; NOT a datum tie. Real-time data are unvalidated.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from shipgnss.timeutil import GPS_EPOCH, LEAP_SECONDS

HERE_TRIESTE_BERTH = (45.61308, 13.80928)
TRIESTE_GAUGE = (45.6472, 13.7596)
ZIT_TO_PM_M = 3.993          # PM (benchmark) is 3.993 m above ZIT
PM_ABOVE_IGM_M = 2.3310      # PM above IGM datum, 2002 levelling


def _gpst(utc: pd.Series) -> np.ndarray:
    return np.asarray(pd.DatetimeIndex(utc) - pd.Timestamp(GPS_EPOCH)).astype("timedelta64[ms]").astype(float) / 1000.0 + LEAP_SECONDS


def load_trieste_hourly(start: str, end: str,
                        path: str = "data/raw/tide/seanoe/Hourly_sea_level.dat") -> pd.DataFrame:
    """Hourly Trieste sea level between UTC ``start``/``end``. Columns: utc, gpst, h_tgzero_m, h_igm_m, flag."""
    d = pd.read_csv(path, header=0, names=["date", "time", "h_cm", "flag"], skipinitialspace=True)
    t = pd.to_datetime(d.date + " " + d.time, format="%d/%m/%Y %H:%M:%S") - pd.Timedelta(hours=1)  # UTC+1 -> UTC
    d = d.assign(utc=t)
    d = d[(d.utc >= pd.Timestamp(start)) & (d.utc <= pd.Timestamp(end))].copy()
    d["h_tgzero_m"] = d.h_cm / 100.0
    d["h_igm_m"] = d.h_tgzero_m - ZIT_TO_PM_M + PM_ABOVE_IGM_M
    d["gpst"] = _gpst(d.utc)
    return d[["gpst", "utc", "h_tgzero_m", "h_igm_m", "flag"]].reset_index(drop=True)


def load_ioc(path: str) -> pd.DataFrame:
    """IOC JSON -> [gpst, utc, level_m, sensor]; level relative to arbitrary station zero (see module doc)."""
    d = pd.DataFrame(json.load(open(path)))
    d["utc"] = pd.to_datetime(d.stime)
    d["level_m"] = d.slevel.astype(float)
    d["gpst"] = _gpst(d.utc)
    return d[["gpst", "utc", "level_m", "sensor"]].sort_values("gpst").reset_index(drop=True)
