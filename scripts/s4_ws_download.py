"""Stage 1 of the S4 weather-station run: download + parse the voyage days (sequential, one request at a time).

usage: uv run python scripts/s4_ws_download.py            (all S4 days)
For each day: ZenodoArchive.fetch(day, "nav"/"obs") -> io.rinex.load_obs (parquet cache) -> the 760 MB text
RINEX written by load_obs is deleted (the parquet is the cache) -> pipeline.track.ship_track (cached).
Progress lines go to stdout; a day that fails is logged and skipped.
"""
from __future__ import annotations

import gc
import sys
import time
import traceback

from shipgnss import config
from shipgnss.analysis.weather_station import s4_days
from shipgnss.io.archive import ZenodoArchive
from shipgnss.io.rinex import load_nav, load_obs
from shipgnss.pipeline.track import ship_track


def main(days):
    arc = ZenodoArchive(min_interval=2.0)
    for day in days:
        t0 = time.time()
        try:
            cdir = config.CACHE / "laura_bassi" / day
            if not (cdir / "obs.parquet").exists():
                for kind in ("nav", "obs"):
                    arc.fetch(day, kind)
            obs = load_obs(day)
            load_nav(day)
            n = len(obs)
            del obs
            gc.collect()
            rnx = cdir / "obs.rnx"
            if rnx.exists():
                rnx.unlink()
            ship_track(day)
            print(f"OK {day} rows={n} {time.time() - t0:.0f}s fetched={arc.bytes_fetched / 1e6:.0f}MB", flush=True)
        except Exception as ex:  # noqa: BLE001 - keep going, report
            print(f"FAIL {day} {type(ex).__name__}: {ex}", flush=True)
            traceback.print_exc()


if __name__ == "__main__":
    main(sys.argv[1:] or s4_days())
