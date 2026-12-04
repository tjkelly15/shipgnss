"""Refit of the tide regression (Table 2, combined L1 + L5 rows) with one intercept per band and a linear time
term, RH = a_band + b T + c t, on the same arcs as the per-band rows (each band screened at 1.5 m from its own
median). The S3 pooled fit used one intercept and screened around the pooled median, which dropped 1 ESE and
4 S-SW arcs and mixed the 0.14 / 0.31 m L1-L5 height offsets into the slope.
Writes data/tables/s3_tide_regression_band.csv and prints every variant for comparison."""
import numpy as np
import pandas as pd

from shipgnss import config

SECTORS = {"ESE 98-138": (98, 138), "S-SW 150-240": (150, 240)}


def fit(d, cols):
    A = np.column_stack([d[c] for c in cols])
    coef, *_ = np.linalg.lstsq(A, d.rh_far, rcond=None)
    r = d.rh_far - A @ coef
    cov = np.linalg.inv(A.T @ A) * np.var(r, ddof=A.shape[1])
    return coef, np.sqrt(np.diag(cov)), float(np.std(r))


def design(d):
    d = d.copy()
    d["one"] = 1.0
    d["L5"] = (d.band == "5").astype(float)
    d["T"] = d.tide_m - d.tide_m.mean()
    d["t"] = (d.t_mid - d.t_mid.mean()) / 86400.0
    return d


def main():
    a = pd.read_csv(config.TABLES / "s3_tide_test_arcs.csv")
    q = a[a.qc_far.astype(bool)].copy()
    q["band"] = q.band.astype(str)
    rows = []
    for name, (lo, hi) in SECTORS.items():
        s = q[q.az.between(lo, hi)]
        g = pd.concat([b[np.abs(b.rh_far - np.median(b.rh_far)) < 1.5] for _, b in s.groupby("band")])
        d = design(g)
        variants = {"shared intercept": ["one", "T"], "band intercept": ["one", "L5", "T"],
                    "band intercept + time": ["one", "L5", "T", "t"]}
        for v, cols in variants.items():
            c, sd, res = fit(d, cols)
            k = cols.index("T")
            rows.append(dict(sector=name, fit=v, n=len(d), n_L1=int((d.band == "1").sum()), n_L5=int((d.band == "5").sum()),
                             rh_mean=float(d.rh_far.mean()), slope=float(c[k]), slope_sigma=float(sd[k]),
                             l5_minus_l1=float(c[1]) if "L5" in cols else np.nan,
                             trend_m_per_day=float(c[cols.index("t")]) if "t" in cols else np.nan,
                             resid_std=res, tide_range=float(np.ptp(d.tide_m))))
    out = pd.DataFrame(rows)
    out.to_csv(config.TABLES / "s3_tide_regression_band.csv", index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
