"""Fetch case-study days (obs + nav) using the full archive index."""
import sys
from shipgnss.io.archive import ZenodoArchive
arc = ZenodoArchive(min_interval=2.0)
for day in sys.argv[1:]:
    for kind in ("nav", "obs"):
        print(arc.fetch(day, kind), flush=True)
print("bytes", arc.bytes_fetched)
