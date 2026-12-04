"""Confound check for 'rough sea -> less multipath': is it the sea state or the ship's own motion?

Day 2025-10-04: moored at the Trieste berth until ~16 h GPS, then under way in the Gulf of Trieste.
Same sky, same day, similar sea state; the only big change is motion. Compare low-elevation code
multipath before and after departure, with ERA5 wave height for both segments.
"""
import numpy as np
import pandas as pd

from shipgnss import config
from shipgnss.analysis.multipath import MultipathAnalyzer
from shipgnss.io.rinex import load_nav, load_obs
from shipgnss.pipeline.track import ship_track
from shipgnss.validation.era5 import extract_era5

import importlib.util
spec = importlib.util.spec_from_file_location("s2mp", config.ROOT / "scripts" / "s2_multipath.py")
s2mp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s2mp)

day = "20251004"
obs = load_obs(day, decimate_s=1)
obs = obs[obs["sys"].astype(str).isin(["G", "E"])]
mpa = MultipathAnalyzer()
mp = mpa.code_minus_carrier(obs)
trk = ship_track(day)
az, el = s2mp.geometry(mp, trk, load_nav(day))
mp = mp.assign(az=az, el=el)
speed = np.interp(mp.gpst, trk.gpst, trk.speed.fillna(0).to_numpy())
mp["state"] = np.where(speed > 2.0, "underway", np.where(speed < 0.3, "moored", "manoeuvring"))
rows = []
for state, g in mp.groupby("state"):
    t_sel = trk[(trk.speed > 2.0) if state == "underway" else (trk.speed < 0.3)] if state != "manoeuvring" else trk
    hr = t_sel.iloc[:: 720] if len(t_sel) > 720 else t_sel.iloc[:1]
    era = extract_era5(hr.gpst.to_numpy(), hr.lat.to_numpy(), hr.lon.to_numpy(), variables=("swh",))
    for lo, hi in ((5, 15), (15, 30), (30, 90)):
        b = g[(g.el >= lo) & (g.el < hi)]
        rows.append(dict(state=state, el=f"{lo}-{hi}", n=len(b), hours=g.gpst.nunique() / 3600,
                         mp1_rms=float(np.sqrt(np.mean(b.MP1 ** 2))), mp5_rms=float(np.sqrt(np.mean(b.MP5 ** 2))),
                         swh_m=float(np.nanmean(era["swh"]))))
res = pd.DataFrame(rows)
res.to_csv(config.TABLES / "s2_multipath_confound_20251004.csv", index=False)
print(res.round(2).to_string())
