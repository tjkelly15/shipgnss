"""S10: significant wave height from the 2 Hz carrier-phase (TDCP) heave on the 56 underway days.

Answers the fact-check question whether the PPP-scatter wave height (4 x the 1-h scatter of the 5-s PPP height)
and the 2 Hz heave agree. For each day used in the ERA5 wave comparison (s6_simple_deck.sea_state_stats), the
TDCP heave is band-passed to 3-20 s (analysis.motion, as in S2), the hourly standard deviation is taken over
underway hours with at least 30 min of heave, and the daily value is 4 x the median hourly sigma, the same
statistic as the PPP version. Output: data/tables/s10_tdcp_waves.csv (+ .md summary).
usage: s10_tdcp_waves.py [n_jobs]
"""
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from shipgnss import config

sys.path.insert(0, str(config.ROOT / "scripts"))


def one_day(day: str):
    import s2_motion_c2 as s2
    t0 = time.time()
    try:
        _, _, _, _, _, d, m, _ = s2.day_products(day)
    except Exception as exc:                                  # keep going; report the failure
        return day, None, f"{type(exc).__name__}: {exc}", time.time() - t0
    m = m[["gpst", "u_wave"]].dropna()
    m = m.assign(hour=np.floor((m.gpst - 18.0 + 1800.0) / 3600.0) * 3600.0 + 18.0)
    hr = m.groupby("hour").u_wave.agg(["std", "size"]).reset_index()
    hr = hr[hr["size"] >= 0.5 * 3600 * 2].rename(columns={"hour": "gpst", "std": "heave_std"})
    hr["day"] = int(day)
    return day, hr[["day", "gpst", "heave_std"]], "", time.time() - t0


def main():
    import s6_simple_deck as deck
    dd, st = deck.sea_state_stats()
    days = [str(int(d)) for d in dd.index]
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    print(f"{len(days)} days, n_jobs={n_jobs}", flush=True)
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(one_day)(d) for d in days)
    errs = [(d, e) for d, h, e, _ in res if e]
    for d, e in errs:
        print("FAILED", d, e, flush=True)
    heave = pd.concat([h for _, h, e, _ in res if not e], ignore_index=True)

    hr = pd.read_csv(config.TABLES / "s4_ws_hourly.csv")
    p = hr[(hr["mode"] == "post") & (hr.state == "underway")].dropna(subset=["swh", "h_std"])
    j = p.merge(heave, on=["day", "gpst"], how="inner")
    out = j.groupby("day").agg(era5=("swh", "mean"), ppp=("h_std", lambda x: 4 * x.median()),
                               tdcp=("heave_std", lambda x: 4 * x.median()), n=("swh", "size"))
    out = out[out.n >= 6]
    out.to_csv(config.TABLES / "s10_tdcp_waves.csv")

    def stats(a, b):
        e = a - b
        return {"rms": float(np.sqrt((e ** 2).mean())), "bias": float(e.mean()), "r": float(np.corrcoef(a, b)[0, 1]),
                "slope": float(np.polyfit(b, a, 1)[0])}
    rows = {"TDCP 2 Hz vs ERA5": stats(out.tdcp, out.era5), "PPP 5 s vs ERA5": stats(out.ppp, out.era5),
            "TDCP vs PPP": stats(out.tdcp, out.ppp)}
    md = [f"# S10 TDCP wave height, {len(out)} days ({len(days)} requested, {len(errs)} failed)", "",
          "| comparison | RMS (m) | bias (m) | r | slope |", "|---|---|---|---|---|"]
    md += [f"| {k} | {v['rms']:.2f} | {v['bias']:+.2f} | {v['r']:.2f} | {v['slope']:.2f} |" for k, v in rows.items()]
    for lo, hi in ((0, 2), (2, 3), (3, 20)):
        g = out[(out.era5 >= lo) & (out.era5 < hi)]
        if len(g):
            md.append(f"- ERA5 {lo}-{hi} m: {len(g)} days, TDCP-ERA5 bias {(g.tdcp - g.era5).mean():+.2f}, "
                      f"RMS {np.sqrt(((g.tdcp - g.era5) ** 2).mean()):.2f}; PPP-ERA5 bias {(g.ppp - g.era5).mean():+.2f}")
    md.append(f"- median TDCP/PPP ratio {np.median(out.tdcp / out.ppp):.2f}")
    (config.TABLES / "s10_tdcp_waves.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
