"""Time conventions.

Every module uses one time scale: **gpst**, float seconds of GPS time since the GPS epoch
(1980-01-06 00:00:00). GPS time has no leap seconds; UTC = GPS - 18 s for the whole 2025/26 voyage.
Tide gauges, radiosondes and ERA5 are stamped in UTC (sometimes local time): convert at load time.
"""
from __future__ import annotations

import datetime as dt

import numpy as np

GPS_EPOCH = dt.datetime(1980, 1, 6)
LEAP_SECONDS = 18  # GPS - UTC since 2017-01-01; unchanged through 2026


def gpst_from_datetime(t: dt.datetime) -> float:
    """GPS-time datetime (naive) -> gpst seconds."""
    return (t - GPS_EPOCH).total_seconds()


def gpst_from_utc(t: dt.datetime) -> float:
    return gpst_from_datetime(t) + LEAP_SECONDS


def utc_from_gpst(s: float) -> dt.datetime:
    return GPS_EPOCH + dt.timedelta(seconds=float(s) - LEAP_SECONDS)


def gpst_to_utc_datetime64(s: np.ndarray) -> np.ndarray:
    """Vectorized gpst -> numpy datetime64[ms] in UTC."""
    ms = np.round((np.asarray(s, dtype=float) - LEAP_SECONDS) * 1000).astype("int64")
    return np.datetime64(GPS_EPOCH, "ms") + ms.astype("timedelta64[ms]")


def week_sow(s: np.ndarray):
    s = np.asarray(s, dtype=float)
    week = np.floor(s / 604800.0)
    return week.astype(int), s - week * 604800.0


def day_start_gpst(date: dt.date) -> float:
    """gpst at 00:00:00 GPS time of a calendar date (the dataset's daily files are cut in GPS time)."""
    return gpst_from_datetime(dt.datetime(date.year, date.month, date.day))
