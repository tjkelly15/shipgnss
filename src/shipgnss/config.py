"""Project paths and physical constants shared by every module."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"          # downloaded files, one folder per source
CACHE = DATA / "cache"      # parsed parquet / npz caches
RESULTS = DATA             # outputs live next to the inputs
FIGURES = DATA / "figures"  # generated, git-ignored
TABLES = DATA / "tables"    # result tables (tracked)

for _p in (RAW, CACHE, FIGURES, TABLES):
    _p.mkdir(parents=True, exist_ok=True)

# Zenodo record of the 2025/26 Laura Bassi expedition (CC BY 4.0)
ZENODO_ZIP_URL = ("https://zenodo.org/api/records/20344101/files/"
                  "Antarctica_41th_Expedition_GNSS.zip/content")
TAR_MEMBER = "rinex3_all.tar"        # stored (uncompressed) member of the zip, at local-header offset 0
TAR_SIZE = 16952954880

C = 299_792_458.0
OMEGA_E = 7.2921151467e-5
WGS84_A = 6378137.0
WGS84_F = 1 / 298.257223563
WGS84_E2 = WGS84_F * (2 - WGS84_F)
MU = {"G": 3.986005e14, "E": 3.986004418e14, "C": 3.986004418e14}
F_REL = -4.442807633e-10

# carrier frequencies [Hz] by system and band label used throughout ("1" and "5")
FREQ = {
    "G": {"1": 1575.42e6, "5": 1176.45e6},
    "E": {"1": 1575.42e6, "5": 1176.45e6},
    "C": {"1": 1561.098e6, "5": 1176.45e6},   # B1I and B2a
}
# RINEX observation codes mapped to band labels, per system (from the dataset's header)
RINEX_CODES = {
    "G": {"1": "1C", "5": "5X"},
    "E": {"1": "1X", "5": "5X"},
    "C": {"1": "2I", "5": "5X"},
}


def wavelength(sys: str, band: str) -> float:
    return C / FREQ[sys][band]
