"""RINEX 3.04 readers for the Laura Bassi files.

Observations -> one long pandas DataFrame (one row per satellite per epoch), cached as parquet:
    gpst  float64  receiver epoch time, GPS seconds since 1980-01-06 (true epoch, not rounded)
    sat   str      'G05', 'E11', 'C23'
    sys   str      'G' | 'E' | 'C'
    C1 L1 D1 S1 LLI1   band-1 code [m], phase [cycles], Doppler [Hz], C/N0 [dB-Hz], loss-of-lock flag
    C5 L5 D5 S5 LLI5   band-5 (L5 / E5a / B2a) likewise
Band 1 is L1C (GPS), E1 (L1X, Galileo), B1I (C2I, BeiDou); band 5 is L5X / E5aX / B2aX.

Navigation -> DataFrame of broadcast ephemerides for G, E, C with named Keplerian columns.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import hatanaka
import numpy as np
import pandas as pd

from .. import config
from ..timeutil import GPS_EPOCH

OBS_COLS = ["C1", "L1", "D1", "S1", "LLI1", "C5", "L5", "D5", "S5", "LLI5"]
SYSTEMS = ("G", "E", "C")


def _gpst(y, mo, d, h, mi, sec) -> float:
    return (dt.datetime(y, mo, d, h, mi) - GPS_EPOCH).total_seconds() + sec


def parse_obs_header(lines: list[str]) -> dict:
    hdr = {"types": {}, "approx_xyz": None}
    cur = None
    for ln in lines:
        label = ln[60:].strip()
        if label == "SYS / # / OBS TYPES":
            if ln[0] != " ":
                cur = ln[0]
                hdr["types"][cur] = []
            hdr["types"][cur] += ln[7:58].split()
        elif label == "APPROX POSITION XYZ":
            hdr["approx_xyz"] = np.array([float(v) for v in ln[:42].split()])
        elif label == "ANT # / TYPE":
            hdr["antenna"] = ln[20:40].strip()
        elif label == "REC # / TYPE / VERS":
            hdr["receiver"] = ln[20:40].strip()
    return hdr


def _field_slots(types: dict, codes_map: dict | None = None) -> dict:
    """For each system, index of each of our OBS_COLS in the RINEX record (or -1).

    codes_map: {sys: {"1": "1C", "5": "5Q"}} overriding ``config.RINEX_CODES`` (other receivers)."""
    slots = {}
    codes_map = codes_map or config.RINEX_CODES
    for s in SYSTEMS:
        if s not in codes_map:
            continue
        t = types.get(s, [])
        codes = codes_map[s]
        idx = []
        for col in OBS_COLS:
            if col.startswith("LLI"):
                band = col[-1]
                name = "L" + codes[band]
            else:
                name = col[0] + codes[col[1]]
            idx.append(t.index(name) if name in t else -1)
        slots[s] = idx
    return slots


def read_obs_text(path: Path, decimate_s: float | None = None,
                  codes_map: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Parse a plain RINEX 3 obs file. decimate_s keeps epochs whose time is within 0.25 s of a
    multiple of decimate_s (handles the receiver's drifting x.002/x.998 epoch stamps).
    codes_map overrides the band -> RINEX code mapping (default ``config.RINEX_CODES``)."""
    with open(path, encoding="ascii", errors="replace") as fh:
        head = []
        for ln in fh:
            head.append(ln)
            if "END OF HEADER" in ln:
                break
        hdr = parse_obs_header(head)
        slots = _field_slots(hdr["types"], codes_map)
        cols = {k: [] for k in ["gpst", "sat"] + OBS_COLS}
        keep = False
        t = 0.0
        for ln in fh:
            if ln[0] == ">":
                sec = float(ln[19:29])
                t = _gpst(int(ln[2:6]), int(ln[7:9]), int(ln[10:12]), int(ln[13:15]), int(ln[16:18]), sec)
                keep = ln[31] in "01"       # epoch flag OK / power failure (skip event records)
                if decimate_s:
                    r = t % decimate_s
                    keep = keep and min(r, decimate_s - r) < 0.25
                continue
            if not keep:
                continue
            s = ln[0]
            if s not in slots:
                continue
            cols["gpst"].append(t)
            cols["sat"].append(ln[0:3])
            n = len(ln)
            for col, k in zip(OBS_COLS, slots[s]):
                if k < 0:
                    cols[col].append(np.nan)
                    continue
                a = 3 + 16 * k
                if col.startswith("LLI"):
                    c = ln[a + 14] if a + 14 < n else " "
                    cols[col].append(int(c) if c.isdigit() else 0)
                else:
                    v = ln[a:a + 14].strip() if a < n else ""
                    cols[col].append(float(v) if v else np.nan)
    df = pd.DataFrame(cols)
    df["sat"] = df["sat"].astype("category")
    df["sys"] = df["sat"].astype(str).str[0].astype("category")
    for c in ("LLI1", "LLI5"):
        df[c] = df[c].astype("int8")
    return df, hdr


def load_obs(day: str, decimate_s: float | None = None, raw_dir: Path | None = None) -> pd.DataFrame:
    """Load a day's observations, decompressing and caching on first use.

    Cache: data/cache/laura_bassi/<day>/obs[_dec<N>].parquet ; header saved alongside as .npz.
    """
    raw_dir = raw_dir or (config.RAW / "laura_bassi" / day)
    cdir = config.CACHE / "laura_bassi" / day
    cdir.mkdir(parents=True, exist_ok=True)
    tag = f"_dec{int(decimate_s)}" if decimate_s else ""
    pq = cdir / f"obs{tag}.parquet"
    if pq.exists():
        df = pd.read_parquet(pq)
        df.attrs["header"] = dict(np.load(cdir / "obs_header.npz", allow_pickle=True))
        return df
    crx = raw_dir / "obs.crx.gz"
    rnx = cdir / "obs.rnx"
    if not rnx.exists():
        rnx.write_bytes(hatanaka.decompress(crx.read_bytes()))
    df, hdr = read_obs_text(rnx, decimate_s)
    df.to_parquet(pq)
    np.savez(cdir / "obs_header.npz", approx_xyz=hdr["approx_xyz"],
             antenna=hdr.get("antenna", ""), receiver=hdr.get("receiver", ""),
             types=np.array(hdr["types"], dtype=object))
    df.attrs["header"] = hdr
    return df


def load_obs_file(path: Path, codes_map: dict, decimate_s: float | None = None,
                  cache_name: str | None = None) -> pd.DataFrame:
    """Load any RINEX 3 obs file (plain, .gz, Hatanaka .crx[.gz]) with an explicit band -> code map,
    e.g. a geodetic land station: ``{"G": {"1": "1C", "5": "5Q"}, "E": {"1": "1C", "5": "5Q"}}``.
    Same DataFrame layout as ``load_obs``; cached as parquet in data/cache/rinex/<cache_name>.parquet."""
    path = Path(path)
    cdir = config.CACHE / "rinex"
    cdir.mkdir(parents=True, exist_ok=True)
    tag = "_".join(f"{s}{c['1']}{c['5']}" for s, c in sorted(codes_map.items()))
    name = cache_name or path.name.split(".")[0]
    pq = cdir / f"{name}_{tag}{f'_dec{int(decimate_s)}' if decimate_s else ''}.parquet"
    if pq.exists():
        df = pd.read_parquet(pq)
        z = np.load(pq.with_suffix(".npz"), allow_pickle=True)
        df.attrs["header"] = {"approx_xyz": z["approx_xyz"], "antenna": str(z["antenna"]),
                              "receiver": str(z["receiver"])}
        return df
    raw = path.read_bytes()
    if ".crx" in path.name or ".CRX" in path.name or path.name.endswith(".d.gz"):
        raw = hatanaka.decompress(raw)
    elif path.suffix == ".gz":
        import gzip
        raw = gzip.decompress(raw)
    rnx = cdir / f"{name}.rnx"
    rnx.write_bytes(raw)
    df, hdr = read_obs_text(rnx, decimate_s, codes_map)
    rnx.unlink()
    df = df[df["sys"].astype(str).isin(list(codes_map))].reset_index(drop=True)
    df.to_parquet(pq)
    np.savez(pq.with_suffix(".npz"), approx_xyz=hdr["approx_xyz"], antenna=hdr.get("antenna", ""),
             receiver=hdr.get("receiver", ""))
    df.attrs["header"] = hdr
    return df


# ---------------------------------------------------------------------------------------- navigation
NAV_COLS = ["toc", "af0", "af1", "af2",
            "iode", "crs", "dn", "m0",
            "cuc", "e", "cus", "sqrta",
            "toe", "cic", "omega0", "cis",
            "i0", "crc", "omega", "omegadot",
            "idot", "f22", "week", "f24",
            "acc", "health", "tgd", "f28",
            "ttm", "f30"]


def _f(s: str) -> float:
    s = s.strip().replace("D", "E")
    return float(s) if s else np.nan


def read_nav(path: Path) -> pd.DataFrame:
    """Broadcast ephemerides (G, E, C). Times: toc as gpst (BDT records converted to GPST),
    toe kept as seconds-of-week in the system's own week (BDT for BeiDou)."""
    text = path.read_bytes()
    if path.suffix == ".gz":
        import gzip
        text = gzip.decompress(text)
    lines = text.decode("ascii", errors="replace").splitlines()
    i = next(k for k, ln in enumerate(lines) if "END OF HEADER" in ln) + 1
    rows = []
    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            i += 1
            continue
        s = ln[0]
        n_extra = 3 if s in "RS" else 7
        block = lines[i:i + 1 + n_extra]
        i += 1 + n_extra
        if s not in SYSTEMS or len(block) < 8:
            continue
        b0 = block[0]
        t = _gpst(int(b0[4:8]), int(b0[9:11]), int(b0[12:14]), int(b0[15:17]), int(b0[18:20]),
                  float(b0[21:23]))
        if s == "C":
            t += 14.0            # BDT -> GPST
        vals = [t] + [_f(b0[23 + 19 * k:42 + 19 * k]) for k in range(3)]
        for b in block[1:]:
            b = b.ljust(80)
            vals += [_f(b[4 + 19 * k:23 + 19 * k]) for k in range(4)]
        rows.append([b0[0:3].replace(" ", "0"), s] + vals[:len(NAV_COLS)])
    df = pd.DataFrame(rows, columns=["sat", "sys"] + NAV_COLS)
    return df


def load_nav(day: str) -> pd.DataFrame:
    cdir = config.CACHE / "laura_bassi" / day
    cdir.mkdir(parents=True, exist_ok=True)
    pq = cdir / "nav.parquet"
    if pq.exists():
        return pd.read_parquet(pq)
    df = read_nav(config.RAW / "laura_bassi" / day / "nav.rnx.gz")
    df.to_parquet(pq)
    return df
