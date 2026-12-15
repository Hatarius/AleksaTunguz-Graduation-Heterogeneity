"""Step 01: build the analysis dataset.

Merges the three replication files and builds everything later steps need: baseline
variables (as within-country percentiles), the equal-weight poverty index, the outcome
indices at both endlines, the transfer per person, the design propensity and the
lists of features the models use.

Reads:  data/pooled_hh_postanalysis.dta, pooled_hh_baseline_sumstats.dta, pooled_mb.dta
Writes: intermediate/analysis.pkl (one row per household, all six countries)
        intermediate/features.json
"""

import json
import numpy as np
import pandas as pd
from config import HH_FILE, SUMSTATS_FILE, MB_FILE, INT, COUNTRIES, MAIN, TRANSFER, INDEX_COMPONENTS, OUTCOMES

hh = pd.read_stata(HH_FILE, convert_categoricals=False)
hh["cname"] = hh["country"].map(COUNTRIES)
hh["main"] = hh["cname"].isin(MAIN)
hh["india"] = hh["cname"].eq("India")

# %% 1. Baseline variables
# The authors code missing baseline values as 0 with a flag; set them back to NaN
# so they are not read as real zeros.
BASE = {
    "cons": "ctotal_pcmonth",
    "food": "cfood_pcmonth",
    "asset": "asset_index",
    "prod": "asset_prod_index",
    "hhasset": "asset_hh_index",
    "foodsec": "index_foodsecurity",
    "agri": "iagri_month",
    "biz": "ibusiness_month",
    "labor": "ipaidlabor_month",
    "animals": "ranimals_month",
    "sav": "sav_totalamt",
    "loan": "loan_totalamt",
    "percep": "percep_econ",
}
for k, stem in BASE.items():
    v = hh[f"{stem}_bsl"].astype(float).copy()
    for flag in (f"m_{stem}_bsl", f"m_country_{stem}_bsl"):
        if flag in hh:
            v[hh[flag] == 1] = np.nan
    if k == "percep":
        v[v == 0] = np.nan
    hh[f"b_{k}"] = v
    # b_ = raw value, r_ = within-country percentile, m_ = missing flag, f_ = percentile with missing set to 0.5
    hh[f"r_{k}"] = hh.groupby("cname")[f"b_{k}"].rank(pct=True)
    hh[f"m_{k}"] = hh[f"b_{k}"].isna().astype(int)
    hh[f"f_{k}"] = hh[f"r_{k}"].fillna(0.5)

# household size from the baseline summary file
ss = pd.read_stata(SUMSTATS_FILE, convert_categoricals=False)[["id", "hhsize_bsl"]]
hh = hh.merge(ss, on="id", how="left")
hh.loc[hh["hhsize_bsl"] <= 0, "hhsize_bsl"] = np.nan
mb = pd.read_stata(MB_FILE, convert_categoricals=False)
# respondent health and mental health, averaged over the surveyed adults in each household
avars = ["index_health_bsl", "index_mentalhealth_bsl"]
am = mb.groupby("id_hh")[avars].mean().reset_index().rename(columns={"id_hh": "id"})
hh = hh.merge(am, on="id", how="left")
for k, v in [("health", "index_health_bsl"), ("mental", "index_mentalhealth_bsl")]:
    hh[f"b_{k}"] = hh[v]
    hh[f"r_{k}"] = hh.groupby("cname")[v].rank(pct=True)
    hh[f"m_{k}"] = hh[v].isna().astype(int)
    hh[f"f_{k}"] = hh[f"r_{k}"].fillna(0.5)

hh["m_hhsize"] = hh["hhsize_bsl"].isna().astype(int)
hh["hhsize"] = hh["hhsize_bsl"].fillna(hh.groupby("cname")["hhsize_bsl"].transform("median"))
hh["size_g"] = pd.cut(hh["hhsize"], [0, 3, 5, 7, 100], labels=False)  # 1-3, 4-5, 6-7, 8+ members
hh["r_hhsize"] = hh.groupby("cname")["hhsize"].rank(pct=True)

# %% 2. Baseline poverty index
# total income = sum of the four income sources (missing only if all four are)
hh["b_inc"] = hh[["b_agri", "b_biz", "b_labor", "b_animals"]].sum(axis=1, min_count=1)
hh["r_inc"] = hh.groupby("cname")["b_inc"].rank(pct=True)
hh["m_inc"] = hh["b_inc"].isna().astype(int)
hh["f_inc"] = hh["r_inc"].fillna(0.5)
# Equal-weight index: average of the available component percentiles, re-ranked within country
# (0 = poorest, 1 = least poor). Savings is missing in Ethiopia and Pakistan and self-rated status
# in Ghana and Peru, so those countries use five components.
comp = list(INDEX_COMPONENTS)
hh["pov_raw"] = hh[[c.replace("f_", "r_") for c in comp]].mean(axis=1)
hh["pov_raw"] = hh["pov_raw"].fillna(hh.groupby("cname")["pov_raw"].transform("median"))
hh["pov"] = hh.groupby("cname")["pov_raw"].rank(pct=True)
hh["pov_q"] = hh.groupby("cname")["pov"].transform(lambda v: pd.qcut(v.rank(method="first"), 5, labels=False))
hh["pov_t"] = hh.groupby("cname")["pov"].transform(lambda v: pd.qcut(v.rank(method="first"), 3, labels=False))
hh["n_comp"] = hh[[c.replace("f_", "r_") for c in comp]].notna().sum(axis=1)

# %% 3. Transfer per person
# package value (USD PPP) / household size, in $100s, capped at the 98th percentile
hh["transfer"] = hh["cname"].map(TRANSFER)
hh["tpc_raw"] = hh["transfer"] / hh["hhsize"] / 100
cap = hh.loc[hh["main"], "tpc_raw"].quantile(0.98)
hh["tpc"] = hh["tpc_raw"].clip(upper=cap)
hh["tpc_cap_value"] = cap


# %% 4. Outcomes
def zscore(stem, rnd):
    """Standardize by the control mean and SD within country and round, as the authors do."""
    v = hh[f"{stem}_{rnd}"].astype(float)
    if rnd == "bsl":
        flag = f"m_{stem}_bsl"
        if flag in hh:
            v = v.where(hh[flag] == 0)
        if f"m_country_{stem}_bsl" in hh:
            v = v.where(hh[f"m_country_{stem}_bsl"] == 0)
    c = hh["treatment"] == 0
    mu = v[c].groupby(hh.loc[c, "cname"]).mean()
    sd = v[c].groupby(hh.loc[c, "cname"]).std()
    return (v - hh["cname"].map(mu)) / hh["cname"].map(sd)


def zindex(stems, rnd):
    """Average several z-scores and re-standardize (summary index)."""
    z = pd.concat([zscore(s, rnd) for s in stems], axis=1).mean(axis=1)
    c = hh["treatment"] == 0
    mu = z[c].groupby(hh.loc[c, "cname"]).mean()
    sd = z[c].groupby(hh.loc[c, "cname"]).std()
    return (z - hh["cname"].map(mu)) / hh["cname"].map(sd)


for r in ["bsl", "end", "fup"]:
    hh[f"z_cons_{r}"] = zscore("ctotal_pcmonth", r)
    hh[f"z_asset_{r}"] = zscore("asset_index", r)
    hh[f"z_foodsec_{r}"] = zscore("index_foodsecurity", r)
    hh[f"z_fin_{r}"] = zindex(["loan_totalamt", "sav_totalamt", "sav_depositamt"], r)
    hh[f"z_increv_{r}"] = zindex(["ranimals_month", "iagri_month", "ibusiness_month", "ipaidlabor_month"], r)

# mean of whichever endlines are observed (used in step 10)
for k in OUTCOMES:
    hh[f"z_{k}_mav"] = hh[[f"z_{k}_end", f"z_{k}_fup"]].mean(axis=1)

# consumption in dollars (per person, winsorized at p99 within country and round) and the
# household total, used for the cost-benefit analysis
for r in ["bsl", "end", "fup"]:
    v = hh[f"ctotal_pcmonth_{r}"].astype(float)
    if r == "bsl":
        v = hh["b_cons"]
    hi = v.groupby(hh["cname"]).transform(lambda x: x.quantile(0.99))
    hh[f"w_cons_{r}"] = v.clip(upper=hi)
    hh[f"hh_cons_{r}"] = hh[f"w_cons_{r}"] * hh["hhsize"]

# baseline outcome for ANCOVA: missing set to 0 with a flag, as in the authors' code
for k in OUTCOMES:
    hh[f"z_{k}_bsl0"] = hh[f"z_{k}_bsl"].fillna(0)
    hh[f"m_z_{k}_bsl"] = hh[f"z_{k}_bsl"].isna().astype(int)
hh["w_cons_bsl0"] = hh["w_cons_bsl"].fillna(0)
hh["hh_cons_bsl0"] = hh["hh_cons_bsl"].fillna(0)

# %% 5. Design propensity and experimental sample
# e_strat = treated share in the randomization stratum. Pure-control villages (geo_cluster 0)
# were not part of the household lottery.
css = [c for c in hh.columns if c.startswith("css_")]
hh["e_strat"] = hh.groupby("geo_cluster")["treatment"].transform("mean")
ident0 = hh["geo_cluster"] != 0
# The short-survey dummies (css_*) are correlated with treatment, so the propensity is
# adjusted for each household's short-survey pattern on the logit scale.
lg = lambda p: np.log(p / (1 - p))
hh["css_pat"] = hh[css].astype(int).astype(str).agg("".join, axis=1)
ep = hh[ident0].groupby(["cname", "css_pat"])["treatment"].mean()
ec = hh[ident0].groupby("cname")["treatment"].mean()
epi = pd.Series([ep.get((c, p), np.nan) for c, p in zip(hh["cname"], hh["css_pat"])], index=hh.index).clip(
    0.05, 0.95
)
e = 1 / (1 + np.exp(-(lg(hh["e_strat"].clip(0.02, 0.98)) + lg(epi) - lg(hh["cname"].map(ec)))))
hh["e"] = e.fillna(hh["e_strat"])
# experimental sample: randomized strata with both arms present
hh["ident"] = ident0 & hh["e_strat"].between(0.05, 0.95)

for c in ["Ghana", "Honduras", "Pakistan", "Peru"]:
    hh[f"c_{c}"] = (hh["cname"] == c).astype(int)

# %% 6. Feature lists and labels
ctrl = [c for c in hh.columns if c.startswith("control_") and "dcountry" not in c]
feat = {
    # X: baseline features used for heterogeneity
    "X": [
        "hhsize",
        "tpc",
        "f_cons",
        "f_food",
        "f_asset",
        "f_prod",
        "f_hhasset",
        "f_foodsec",
        "f_agri",
        "f_biz",
        "f_labor",
        "f_animals",
        "f_sav",
        "f_loan",
        "f_percep",
        "f_health",
        "f_mental",
        "m_cons",
        "m_asset",
        "m_foodsec",
        "m_hhsize",
        "m_health",
        "m_mental",
        "c_Ghana",
        "c_Honduras",
        "c_Pakistan",
        "c_Peru",
    ],
    # W: extra controls for the nuisance models only (survey design, authors' controls)
    "W": css + ctrl,
    "css": css,
    # authors' ANCOVA controls (stratum fixed effects are added separately)
    "ancova": ctrl + [c for c in hh.columns if c.startswith("control_dcountry")],
    # Benchmark selection variable S; hiding S also drops food consumption, which is close to a copy of it
    "S": "f_cons",
    "S_drop": ["f_cons", "m_cons", "f_food"],
}
LABELS = {
    "hhsize": "Household size",
    "tpc": "Transfer per person",
    "pov": "Poverty index (0 = poorest)",
    "f_cons": "Consumption pc",
    "f_food": "Food consumption pc",
    "f_asset": "Asset index",
    "f_prod": "Productive assets",
    "f_hhasset": "Household assets",
    "f_foodsec": "Food security",
    "f_agri": "Agricultural income",
    "f_biz": "Business income",
    "f_labor": "Paid labour income",
    "f_animals": "Livestock revenue",
    "f_sav": "Savings",
    "f_loan": "Loans",
    "f_percep": "Self-rated economic status",
    "f_health": "Physical health (respondent)",
    "f_mental": "Mental health (respondent)",
    "f_inc": "Total income",
    "m_cons": "Consumption not recorded (flag)",
    "m_asset": "Assets not recorded (flag)",
    "m_foodsec": "Food security not recorded (flag)",
    "m_hhsize": "Size not recorded (flag)",
    "m_health": "Health not recorded (flag)",
    "m_mental": "Mental health not recorded (flag)",
    "c_Ghana": "Ghana",
    "c_Honduras": "Honduras",
    "c_Pakistan": "Pakistan",
    "c_Peru": "Peru",
}
feat["labels"] = LABELS

# %% 7. Save
hh.to_pickle(INT / "analysis.pkl")
(INT / "features.json").write_text(json.dumps(feat, indent=1))

m = hh[hh["main"]]
ex = m[m["ident"]]
print("households: main", len(m), "| experimental", len(ex), "| India", hh["india"].sum())
print("experimental with primary outcome", ex["z_cons_fup"].notna().sum())
print(
    "hh size missing (main):",
    m["m_hhsize"].sum(),
    "| components observed:",
    m.groupby("cname")["n_comp"].mean().round(2).to_dict(),
)
print(
    "health missing share",
    m["m_health"].mean().round(3),
    "| mental missing share",
    m["m_mental"].mean().round(3),
)
print(
    "Spearman(pov, hhsize) main:",
    round(m["pov"].corr(m["hhsize"], method="spearman"), 3),
    "| Spearman(f_cons, hhsize):",
    round(m["f_cons"].corr(m["hhsize"], method="spearman"), 3),
)
print(
    "propensity range in experimental sample:", ex["e"].describe()[["min", "mean", "max"]].round(3).to_dict()
)
