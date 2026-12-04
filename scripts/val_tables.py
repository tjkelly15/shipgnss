"""Write PWV table from radiosondes to data/raw/radiosonde/pwv_*.csv"""
import pandas as pd
from shipgnss.validation.radiosonde import load_igra2, pwv_table
for sid, name in [("ITM00016045", "udine_rivolto"), ("SIM00014015", "ljubljana"), ("ITM00016144", "sanpietro_capofiume")]:
    df = load_igra2(f"data/raw/radiosonde/{sid}-data.txt.zip", "2025-09-25", "2025-10-06 23:00")
    pwv_table(df).to_csv(f"data/raw/radiosonde/pwv_{name}.csv", index=False)
