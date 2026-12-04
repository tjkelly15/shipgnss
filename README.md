# Water's Effect on Shipborne GNSS: processing pipeline

AA 272 final project. The GNSS receiver on the R/V Laura Bassi (2025/26 Antarctic expedition) is used as a
sensor of the water around it:
- sea level at the Trieste berth, from the antenna height and from sea-surface reflections;
- wave height, from the antenna's motion;
- code multipath against sea state;
- precipitable water vapor, from the tropospheric delay;
- short-baseline RTK at the berth for docking.

## Folder layout

| Path | Contents |
|---|---|
| `src/shipgnss/` | The library. `io` reads the archive and RINEX; `core` holds orbits, geodesy, troposphere and tides; `est` does positioning (WLS, Doppler, PPP, RTK); `analysis` does reflections, motion, multipath and water vapor; `validation` loads tide gauge, ERA5, radiosonde, land GNSS and ship weather data; `config` holds paths and constants |
| `scripts/` | The pipeline steps, numbered in run order (`s0` to `s9`), plus the download and comparison scripts |
| `data/tables/` | Result tables written by the pipeline and read by the figure scripts (tracked in git) |
| `data/raw/`, `data/cache/` | Downloads and parsed caches, about 30 GB for the full run (git-ignored) |
| `data/figures/` | Generated figures (git-ignored) |

Conventions:
- Time is `gpst`, float seconds of GPS time since 1980-01-06; UTC = gpst − 18 s.
- Positions are in ECEF WGS84 meters.
- Every height names its datum (ellipsoid, geoid or gauge zero).
- Band "1" is GPS L1C, Galileo E1 and BeiDou B1I; band "5" is L5, E5a and B2a.

## Setup

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). From this folder:

```
uv sync
```

Run every step as `uv run python scripts/<step>.py`.

## Quick path: redraw the report figures

```
uv run python scripts/s9_print_figures.py
```

This reads `data/tables/` and writes `data/figures/print/fig01_track.pdf` through `fig07_waves_rtk.pdf`. The two
sea-level figures also need the Trieste tide-gauge file `data/raw/tide/seanoe/Hourly_sea_level.dat`; its
source is in the data sources table below.

## Full pipeline

All raw data is open and needs no login.

**1. Ship GNSS data** (Zenodo record 20344101, 2 Hz RINEX 3, GPS, Galileo and BeiDou on L1 and L5)
- `s0_voyage_index.py` indexes the 80 GB archive by HTTP range requests. It writes `data/cache/archive_index.csv`
  and the per-day voyage table `data/tables/voyage_index.csv`.
- `fetch_days.py <yyyymmdd ...>` or `fetch_cases.py` downloads the observation and navigation files for chosen days.
- `preparse.py <days>` decompresses the files and caches each day as parquet.

**2. Comparison data** (independent of the ship's GNSS)
- `val_era5.py`: ERA5 hourly fields (water vapor, pressure, wave height) from the public Google ARCO bucket.
- `val_tables.py`: radiosonde water vapor from IGRA2 soundings.
- The tide-gauge, land-station and ship-weather files are downloaded once into `data/raw/` (see the data sources table).

**3. Checks and methods**
- `s1_core_checks.py`: orbit and clock checks, WLS ablation at the berth, Doppler velocity.
- `s2_ppp_validation.py`: PPP at the EPN station MEDI against its known position (2.3 cm 3-D after 2 h) and EPN
  delays, then at the ship's berth.
- `s2_gnssir_c1.py`: reflection heights at the berth. `s2_motion_c2.py`: heave, sway and the roll proxy underway.
- `s2_multipath.py`, then `s2_multipath_confound.py`: code multipath against elevation, sea state and the ship's motion.

**4. Sea level at the berth**
- `s3_tide_test.py`: reflection-based sea level compared with the Trieste tide gauge.
- `s3_ssh_validation.py`: sea level from the antenna height compared with the tide gauge, with one constant offset fitted.
- `s3_tide_refit.py`: refits the tide regression with one intercept per band and a linear time term (the combined
  rows of the report's Table 2, `s3_tide_regression_band.csv`). Reads only `data/tables/`.
- `s3_ppp_berth_all.py`: PPP for every berth day (the water vapor series).

**5. Whole voyage: water vapor and sea state**
- `s4_ws_prefetch.py` downloads the voyage days, then `s4_ws_download.py` parses them.
- `s4_weather_station.py` runs PPP for each day and produces water vapor, wave height and radiosonde matches
  (`s4_ws_hourly.csv`, `s4_ws_30min.csv`, `s4_ws_radiosondes.csv`).
- `s4_ws_shipmet.py` repeats the dry delay with the ship's own barometer.
- `s10_tdcp_waves.py [n_jobs]`: wave height from the 2 Hz carrier-phase heave on the 56 days at sea, compared with
  ERA5 and with the 5 s PPP version (`s10_tdcp_waves.csv` / `.md`). Needs the parsed ship data; about 1 h with 3 jobs.

**6. Positioning**
- `s7_rtk_test.py`: short-baseline RTK at the berth (fix rate and time to first fix).
- `s9_open_ocean_accuracy.py`: mid-ocean bounds from forward against smoothed and broadcast against precise solutions.

**7. Figures**
- `s9_print_figures.py`: the report figures, vector PDFs at printed size.
- `s6_simple_deck.py`: the slide figures (it imports `s5_deck_figures.py`).
- Diagnostic plots: `s0_voyage_map.py`, `s2_multipath_figure.py`, `s3_world_map.py`, `val_plots.py`.

## Data sources (all open, no login)

| Data | Source | Saved to |
|---|---|---|
| Ship GNSS | OGS, Zenodo record 20344101 (CC BY 4.0) | `data/raw/laura_bassi/` |
| Trieste tide gauge (hourly, fixed UTC+1, cm above gauge zero; h_IGM = h_gauge − 1.662 m) | CNR-ISMAR Molo Sartorio, SEANOE doi 10.17882/62758, https://www.seanoe.org/data/00516/62758/data/127270.zip | `data/raw/tide/seanoe/` |
| Radiosondes (Udine/Rivolto 16045, Ljubljana 14015, S. Pietro Capofiume 16144) | IGRA2, NOAA NCEI, https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/access/ | `data/raw/radiosonde/` |
| ERA5 (hourly, 0.25°) | `gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3`, anonymous access | `data/raw/era5/` |
| Land GNSS delays and coordinates; precise orbits and clocks | EPN and IGS products, https://igs.bkg.bund.de/root_ftp/ | `data/raw/landgnss/`, `data/raw/igs/` |
| Ship weather station (Vaisala WXT536, 1 min) | OGS, https://laurabassi.ogs.it | `data/raw/shipmet/` |
| Antenna position (52 m forward of the aft perpendicular, 5.3 m to starboard, 22.9 m above the baseline) | Authors' reply AC1, ESSD preprint essd-2026-432 | — |

Full citations are in the project report.
