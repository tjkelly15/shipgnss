"""Download ERA5 (ARCO, no login) point/track series for all case studies into data/raw/era5/*.csv.
Tracks are LINEAR interpolations between the stated end points (placeholders until the ship track is available)."""
import os, sys
import numpy as np, pandas as pd
from shipgnss.timeutil import GPS_EPOCH, LEAP_SECONDS
from shipgnss.validation.era5 import extract_era5

OUT = "data/raw/era5"; os.makedirs(OUT, exist_ok=True)
CASES = {  # name: (start UTC, end UTC, (lat0, lon0), (lat1, lon1))
    "C1_trieste_berth":      ("2025-09-26 00:00", "2025-10-04 23:00", (45.61308, 13.80928), (45.61308, 13.80928)),
    "C2a_adriatic_0927":     ("2025-09-27 00:00", "2025-09-27 23:00", (45.6, 13.8), (44.5, 13.5)),
    "C2b_adriatic_1004_05":  ("2025-10-04 12:00", "2025-10-05 23:00", (45.6, 13.8), (41.3, 17.5)),
    "C3_pacific_1102":       ("2025-11-02 00:00", "2025-11-02 23:00", (-0.9, -87.2), (-2.6, -89.0)),
    "C4_lyttelton":          ("2025-11-21 00:00", "2025-11-28 23:00", (-43.61, 172.72), (-43.61, 172.72)),
    "C5_southern_ocean_1201":("2025-12-01 00:00", "2025-12-01 23:00", (-57.0, 178.0), (-62.0, 178.0)),
    "C6a_ross_mzs":          ("2025-12-08 00:00", "2025-12-13 23:00", (-74.69, 164.16), (-74.69, 164.16)),
    "C6b_ross_0114":         ("2026-01-14 00:00", "2026-01-14 23:00", (-75.2, -175.1), (-75.2, -175.1)),
}
for name, (a, b, p0, p1) in CASES.items():
    if len(sys.argv) > 1 and sys.argv[1] not in name: continue
    t = pd.date_range(a, b, freq="1h")
    f = np.linspace(0, 1, len(t))
    lat = p0[0] + f * (p1[0] - p0[0]); lon = p0[1] + f * (p1[1] - p0[1])
    gpst = (t - pd.Timestamp(GPS_EPOCH)).total_seconds().to_numpy() + LEAP_SECONDS
    df = extract_era5(gpst, lat, lon); df.insert(0, "utc", t)
    df.to_csv(f"{OUT}/era5_{name}.csv", index=False)
    print(name, len(df), df[["tcwv", "sp", "t2m", "swh", "mwp", "pp1d"]].describe().loc[["min", "max"]].round(2).to_dict(), flush=True)
os._exit(0)
