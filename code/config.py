"""Shared settings for every step: data and output paths, sample definitions,
outcome lists, program costs and the constants used by the estimators.

The three replication files go in data/ (or set PROJECT2_DATA to another folder).
Files are matched on the end of their name, so a download prefix is fine.
PROJECT2_QUICK=1 (set by run_all.py --quick) cuts the bootstrap draws and sample
splits for a fast test run; the numbers from a quick run are not final.
"""

import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("PROJECT2_DATA", ROOT / "data"))


def find_data(stem):
    """Find the single file in DATA_DIR whose name ends with `stem`."""
    hits = [p for p in DATA_DIR.glob("*") if p.name.lower().endswith(stem.lower())]
    if len(hits) != 1:
        raise FileNotFoundError(
            f'Expected one file ending in "{stem}" in {DATA_DIR}, found {len(hits)}. '
            "Put the replication files in the data folder (see README)."
        )
    return hits[0]


HH_FILE = find_data("pooled_hh_postanalysis.dta")  # household outcomes and controls
SUMSTATS_FILE = find_data("pooled_hh_baseline_sumstats.dta")  # baseline household size, all countries
MB_FILE = find_data("pooled_mb.dta")  # adult-level file (health, mental health)

OUT = ROOT / "output"
TAB = OUT / "tables"  # LaTeX tables (read by the paper)
CSV = OUT / "tables_csv"  # the same tables as CSV files
FIG = OUT / "figures"  # PDF figures (paper) and PNG copies
INT = OUT / "intermediate"  # pickles passed between scripts
DATA_OUT = OUT / "data"  # household-level results for further work
for p in (TAB, CSV, FIG, INT, DATA_OUT):
    p.mkdir(parents=True, exist_ok=True)

QUICK = os.environ.get("PROJECT2_QUICK", "0") == "1"
N_JOBS = int(os.environ.get("PROJECT2_JOBS", "-1"))  # parallel workers; -1 = all cores

SEED = 2026
N_FOLDS = 5  # cross-fitting folds, grouped by village
N_BOOT = 50 if QUICK else 500  # cluster bootstrap replications for CIs
N_BOOT_SMALL = 30 if QUICK else 200  # for RATE, Lee bounds and cost-benefit CIs
N_SPLITS_GATES = 6 if QUICK else 100  # village splits for generic ML inference (step 06b)

COUNTRIES = {1: "Ethiopia", 2: "Ghana", 3: "Honduras", 4: "India", 5: "Pakistan", 6: "Peru"}
MAIN = ["Ethiopia", "Ghana", "Honduras", "Pakistan", "Peru"]  # full compliance; India is the holdout
INDIA_TAKEUP = 0.52

# Outcome indices in control-group SD, built as in the authors' do-file 3. Consumption is primary.
OUTCOMES = {
    "cons": "Consumption",
    "asset": "Assets",
    "increv": "Income and revenues",
    "fin": "Financial inclusion",
    "foodsec": "Food security",
}
PRIMARY = "z_cons_fup"
ROUNDS = {"end": "Endline 1", "fup": "Endline 2"}

# Components of the baseline poverty index (within-country percentiles; higher = less poor)
INDEX_COMPONENTS = {
    "f_cons": "Consumption per person",
    "f_asset": "Asset index",
    "f_foodsec": "Food security",
    "f_inc": "Total income",
    "f_sav": "Savings",
    "f_percep": "Self-rated economic status",
}

# Program costs per participant, 2014 USD PPP, from the authors' cost-benefit workbook (their Table 4)
TRANSFER = {
    "Ethiopia": 1227.87,
    "Ghana": 680.21,
    "Honduras": 723.75,  # direct transfer (asset + stipend)
    "Pakistan": 2048.15,
    "Peru": 1095.12,
    "India": 699.83,
}
COST_TOTAL = {
    "Ethiopia": 3591.24,
    "Ghana": 4672.05,
    "Honduras": 2669.65,  # total cost, spent at start of year 0
    "Pakistan": 5150.14,
    "Peru": 4959.76,
    "India": 1256.75,
}
AUTHORS_BC = {"Ethiopia": 2.60, "Ghana": 1.33, "Honduras": -1.98, "Pakistan": 1.79, "Peru": 1.46}
DISCOUNT = 0.05

# Benchmark Exercise: Recipe B keep-rule
BENCH_GAMMA = 1.5
BENCH_S = "f_cons"  # selection variable S: baseline consumption per person
