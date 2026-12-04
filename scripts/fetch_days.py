"""Download days' obs+nav from the archive. usage: fetch_days.py 20250926 20250927 ..."""
import sys
from shipgnss.io.archive import ZenodoArchive, Member

KNOWN = {  # offsets found during the go/no-go test, so these fetch before the full index exists
    ("20250926", "nav"): Member("./20250926/nav.rnx.gz", 194388, 576),
    ("20250926", "obs"): Member("./20250926/obs.crx.gz", 42163892, 195648),
    ("20250927", "nav"): Member("./20250927/nav.rnx.gz", 283849, 42360384),
    ("20250927", "obs"): Member("./20250927/obs.crx.gz", 64925291, 42645056),
}
arc = ZenodoArchive(min_interval=2.0)
orig = arc.member
arc.member = lambda day, kind: KNOWN.get((day, kind)) or orig(day, kind)
for day in sys.argv[1:]:
    for kind in ("nav", "obs"):
        print(arc.fetch(day, kind), flush=True)
