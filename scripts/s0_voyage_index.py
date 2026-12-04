"""S0: index the archive and build a voyage table from each day's RINEX header.

Writes data/cache/archive_index.csv and data/tables/voyage_index.csv
(day, first/last obs time, approx position at file start, lat/lon, obs file size).
"""
import csv
import re

import numpy as np

from shipgnss import config
from shipgnss.core.geodesy import ecef2lla
from shipgnss.io.archive import ZenodoArchive

arc = ZenodoArchive()
members = arc.build_index()
days = sorted({m.day for m in members})
print(f"{len(members)} members, {len(days)} days")

out = config.TABLES / "voyage_index.csv"
done = set()
if out.exists():
    with open(out) as fh:
        done = {r["day"] for r in csv.DictReader(fh)}
sizes = {m.day: m.size for m in members if m.kind == "obs"}
with open(out, "a", newline="") as fh:
    wr = csv.writer(fh)
    if not done:
        wr.writerow(["day", "first_obs", "last_obs", "x", "y", "z", "lat", "lon", "h", "obs_bytes"])
    for day in days:
        if day in done or day not in sizes:
            continue
        head = arc.header_text(day, nbytes=65536)
        pos = re.search(r"^(.{60})APPROX POSITION XYZ", head, re.M)
        first = re.search(r"^(.{43}).*TIME OF FIRST OBS", head, re.M)
        last = re.search(r"^(.{43}).*TIME OF LAST OBS", head, re.M)
        xyz = np.array([float(v) for v in pos.group(1).split()[:3]]) if pos else np.full(3, np.nan)
        lat, lon, h = (ecef2lla(xyz[None, :])[k][0] for k in range(3)) if pos else (np.nan,) * 3
        f = " ".join(first.group(1).split()) if first else ""
        la = " ".join(last.group(1).split()) if last else ""
        wr.writerow([day, f, la, *xyz, lat, lon, h, sizes[day]])
        fh.flush()
        print(day, f"{lat:8.3f} {lon:9.3f}", f, "->", la)
print("bytes fetched", arc.bytes_fetched)
