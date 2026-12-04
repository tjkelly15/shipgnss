"""Download-only prefetcher for the S4 days (one range request at a time); parsing is done by s4_ws_download.py."""
import sys
import time

from shipgnss import config
from shipgnss.analysis.weather_station import s4_days
from shipgnss.io.archive import ZenodoArchive

arc = ZenodoArchive(min_interval=2.0)
days = [d for d in s4_days() if d > (sys.argv[1] if len(sys.argv) > 1 else "")]
for day in days:
    if (config.CACHE / "laura_bassi" / day / "obs.parquet").exists():
        continue
    t0 = time.time()
    try:
        for kind in ("nav", "obs"):
            arc.fetch(day, kind)
        print(f"GOT {day} {time.time() - t0:.0f}s", flush=True)
    except Exception as ex:  # noqa: BLE001
        print(f"FAIL {day} {ex}", flush=True)
