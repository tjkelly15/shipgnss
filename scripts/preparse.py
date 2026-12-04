"""Decompress + parse days into the parquet cache in parallel. usage: preparse.py day1 day2 ..."""
import sys, time
from joblib import Parallel, delayed
from shipgnss.io.rinex import load_obs, load_nav
def one(day):
    t = time.time(); load_nav(day); n = len(load_obs(day)); return day, n, round(time.time() - t)
for r in Parallel(n_jobs=3)(delayed(one)(d) for d in sys.argv[1:]):
    print(*r, flush=True)
