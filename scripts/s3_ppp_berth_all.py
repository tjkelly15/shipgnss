"""PPP on every Trieste berth day (Sep 26 - Oct 4, stopping before departure) for the water-vapour series.

Satellite code biases + GPS IFCB come from the GRAZ reference station on DOY 270 (2025-09-27) and are
reused for later days: code biases are stable at the cm level over weeks; the IFCB repeats with the
orbit but drifts slowly — documented approximation (the DOY 269/270 runs use their own day's values).
"""
import importlib.util

from shipgnss import config
from shipgnss.core.precise import PreciseOrbit
from shipgnss.io.rinex import load_obs
from shipgnss.pipeline.track import ship_track

spec = importlib.util.spec_from_file_location("s2ppp", config.ROOT / "scripts" / "s2_ppp_validation.py")
s2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s2)

DAYS = ["20250928", "20250929", "20250930", "20251001", "20251002", "20251003", "20251004"]
b, ifcb = s2.ref_biases("GRAZ", 270, PreciseOrbit.from_day("20250927"))
trk = ship_track("20251004")
t_dep = float(trk.gpst[trk.speed.rolling(120, center=True, min_periods=60).median() > 1.0].iloc[0]) - 600.0
for day in DAYS:
    orb = PreciseOrbit.from_day(day)
    if day == "20251004":
        obs_fn = lambda: (lambda o: o[o.gpst < t_dep])(load_obs("20251004"))  # noqa: E731
    else:
        obs_fn = lambda d=day: load_obs(d)  # noqa: E731
    r = s2.run_cached(f"ship_{day}_5s", obs_fn, orb, s2.ship_cfg(b, ifcb), s2.BERTH_X0, "kinematic")
    print(day, r.diagnostics.get("wall_s"), flush=True)
