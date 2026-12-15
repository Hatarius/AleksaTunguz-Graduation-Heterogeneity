"""Step 12: export the results in formats that are easy to use outside LaTeX.

output/results.xlsx                  every table as a sheet, plus all quoted numbers
output/data/household_results.csv    one row per experimental household: poverty indices,
                                     outcomes and the doubly robust scores
output/tables_csv/, output/figures/  CSV and PNG copies, written by the earlier steps
"""

import csv
import pandas as pd
from config import OUT, CSV, INT, DATA_OUT, OUTCOMES

# %% Workbook
order = sorted(p for p in CSV.glob("tab_*.csv"))
contents = []
with pd.ExcelWriter(OUT / "results.xlsx", engine="openpyxl") as xw:
    for p in order:
        rows = list(csv.reader(open(p, encoding="utf-8")))
        title = next((r[0][7:] for r in rows if r and r[0].startswith("Table: ")), "")
        contents.append((p.stem, title))
    pd.DataFrame(contents, columns=["sheet", "table"]).to_excel(xw, sheet_name="contents", index=False)
    for p in order:
        rows = list(csv.reader(open(p, encoding="utf-8")))
        pd.DataFrame(rows).to_excel(xw, sheet_name=p.stem[:31], index=False, header=False)
    pd.read_csv(CSV / "numbers.csv").to_excel(xw, sheet_name="numbers", index=False)

# %% Household-level results file and codebook
hh = pd.read_pickle(INT / "analysis.pkl")
idx = pd.read_pickle(INT / "indices.pkl")
sc = pd.read_pickle(INT / "scores.pkl")
keep = (
    ["id", "cname", "treatment", "e", "geo", "geo_cluster", "rand_unit", "hhsize", "pov", "pov_q", "pov_t"]
    + [c.replace("f_", "r_") for c in ["f_cons", "f_asset", "f_foodsec", "f_inc", "f_sav", "f_percep"]]
    + [f"z_{k}_{r}" for k in OUTCOMES for r in ["bsl", "end", "fup"]]
)
out = hh.loc[hh["main"] & hh["ident"], keep].merge(idx, on="id", how="left")
out = out.merge(sc[["id"] + [c for c in sc.columns if c.startswith("psi_")]], on="id", how="left")
out = out.rename(
    columns={
        "cname": "country",
        "e": "propensity",
        "geo": "village",
        "geo_cluster": "stratum",
        "pov": "pov_equal",
        "pov_q": "pov_quintile",
        "pov_t": "pov_tercile",
    }
)
out.to_csv(DATA_OUT / "household_results.csv", index=False)
pd.DataFrame(
    {
        "column": [
            "pov_equal",
            "pov_w",
            "pov_ml",
            "pov_pca",
            "r_*",
            "z_<outcome>_<round>",
            "psi_<outcome>_<round>",
            "propensity",
        ],
        "meaning": [
            "Equal-weight poverty index, within-country percentile (0 = poorest)",
            "Learned-weight index (non-negative least squares), within-country percentile",
            "ML proxy means test (ensemble), within-country percentile",
            "First principal component of the six components, within-country percentile",
            "Within-country percentile of each index component (missing where not collected)",
            "Outcome index in control SD; rounds bsl = baseline, end = endline 1, fup = endline 2",
            "Cross-fitted doubly robust (AIPW) score; its mean in any baseline-defined group is that group's treatment effect",
            "Known design probability of treatment",
        ],
    }
).to_csv(DATA_OUT / "household_results_codebook.csv", index=False)
print(f"results.xlsx: {len(order)} tables; household_results.csv: {len(out):,} rows, {out.shape[1]} columns")
