"""Step 02: design checks and the average effects.

Sample table, baseline balance (with a joint test), attrition by arm and by poverty
quintile, spillovers onto control households, and the replication of the authors'
Table 3. Also computes the experimental benchmark effect used in step 04.

Reads:  analysis.pkl, features.json
Writes: tab_sample, tab_balance, tab_attrition, tab_spill, tab_ate; benchmark.json
"""

import json
import numpy as np
import pandas as pd
from scipy.stats import norm, chi2
from config import INT, MAIN, N_BOOT, SEED, INDIA_TAKEUP, OUTCOMES, PRIMARY
from utils import fe_ols, ols, write_table, save_numbers, fmt, fse, cluster_boot_idx

hh = pd.read_pickle(INT / "analysis.pkl")
F = json.loads((INT / "features.json").read_text())
m = hh[hh["main"]].copy()
ex = m[m["ident"]].copy()
anc = [c for c in F["ancova"] if c in m]

# %% 1. Sample by country
cols = MAIN + ["All"]


def stat(g):
    """Summary column for one country (or all)."""
    c = g[g["treatment"] == 0]
    return {
        "Households": f"{len(g):,}",
        "Share treated": f"{g['treatment'].mean():.2f}",
        "In randomized strata (experimental sample)": f"{g['ident'].mean():.2f}",
        "Household size": f"{g['hhsize'].mean():.1f}",
        "Baseline consumption pc (USD/month)": f"{g['b_cons'].mean():.1f}",
        "Index components observed": f"{g['n_comp'].mean():.1f}",
        "Package value (USD)": f"{g['transfer'].mean():,.0f}",
        "Control consumption pc, endline 2": f"{c['ctotal_pcmonth_fup'].mean():.1f}",
        "Surveyed at endline 2": f"{g['attrition_fup'].eq(0).mean():.2f}",
    }


T1 = {k: stat(m[m["cname"] == k]) for k in MAIN}
T1["All"] = stat(m)
rows = [" & ".join([r] + [T1[k][r] for k in cols]) for r in T1["All"]]
write_table(
    "tab_sample",
    "Sample and baseline characteristics by country",
    "tab:sample",
    "l" + "r" * len(cols),
    [" & " + " & ".join(cols)],
    rows,
    "Five-country sample (India is held out). Consumption is per person per month in 2014 USD PPP. Index components "
    "observed: number of the six poverty-index components measured at baseline (savings were not collected in Ethiopia "
    "and Pakistan, self-rated economic status not in Ghana and Peru). Package value is the direct cost of the asset and "
    "consumption stipend per household from the authors' cost-benefit workbook. The experimental sample is households "
    "in strata where treatment was assigned at the household level with both arms present; the rest are controls in "
    "pure-control villages.",
    resize=True,
)

# %% 2. Household size under the two poverty rankings (numbers for the text; figure in 02a)
m["cons_q"] = m.groupby("cname")["r_cons"].transform(
    lambda v: pd.qcut(v.rank(method="first"), 5, labels=False)
)
sz_p = m.groupby("pov_q")["hhsize"].mean()
sz_c = m.groupby("cons_q")["hhsize"].mean()
rho = m[["pov", "hhsize", "r_cons"]].corr(method="spearman")
save_numbers(
    rhoPovSize=f"{rho.loc['pov','hhsize']:.2f}",
    rhoConsSize=f"{rho.loc['r_cons','hhsize']:.2f}",
    sizeQonePov=f"{sz_p.iloc[0]:.1f}",
    sizeQfivePov=f"{sz_p.iloc[4]:.1f}",
    sizeQoneCons=f"{sz_c.iloc[0]:.1f}",
    sizeQfiveCons=f"{sz_c.iloc[4]:.1f}",
)

# %% 3. Baseline balance
BAL = [
    ("pov", "Poverty index (0 to 1)"),
    ("hhsize", "Household size"),
    ("b_cons", "Consumption pc (USD)"),
    ("z_asset_bsl", "Asset index (SD)"),
    ("z_foodsec_bsl", "Food security index (SD)"),
    ("z_increv_bsl", "Income and revenues index (SD)"),
    ("z_fin_bsl", "Financial inclusion index (SD)"),
    ("b_percep", "Self-rated economic status (1 to 10)"),
    ("b_health", "Physical health index"),
    ("b_mental", "Mental health index"),
]
rows, nd = [], []
for v, lab in BAL:
    d = m.dropna(subset=[v])
    b, se, n = fe_ols(d, v, ["treatment"])
    c0 = d.loc[d["treatment"] == 0, v]
    sd = np.sqrt((c0.var() + d.loc[d["treatment"] == 1, v].var()) / 2)
    nd.append(b["treatment"] / sd)
    p = 2 * (1 - norm.cdf(abs(b["treatment"] / se["treatment"])))
    neg = lambda x, dg: f"{x:.{dg}f}".replace("-", "$-$")
    rows.append(
        f"{lab} & {neg(c0.mean(), 2)} & {fmt(b['treatment'], se['treatment'])} & {fse(se['treatment'])} & {neg(b['treatment']/sd, 3)} & {p:.2f} & {n:,}"
    )
# joint test: regress treatment on all variables (plus missing flags) within strata, Wald test
jv = []
for v, _ in BAL:
    m[f"_j_{v}"] = m[v].fillna(0)
    m[f"_jm_{v}"] = m[v].isna().astype(int)
    jv += [f"_j_{v}", f"_jm_{v}"]
M = m[["treatment"] + jv].astype(float)
M = M - M.groupby(m["geo_cluster"]).transform("mean")
Z = M[jv].to_numpy()
Z = Z[:, Z.std(0) > 1e-10]
Y = M["treatment"].to_numpy()
XtXi = np.linalg.pinv(Z.T @ Z)
bj = XtXi @ Z.T @ Y
ej = Y - Z @ bj
S = pd.DataFrame(Z * ej[:, None]).groupby(m["rand_unit"].to_numpy()).sum().to_numpy()
V = XtXi @ S.T @ S @ XtXi
pj = 1 - chi2.cdf(bj @ np.linalg.pinv(V) @ bj, Z.shape[1])
rows += ["\\midrule", f"Joint test, all variables ($p$-value) & & & & & {pj:.2f} & {len(m):,}"]
write_table(
    "tab_balance",
    "Baseline balance between treatment and control households",
    "tab:balance",
    "lrrrrrr",
    [" & Control mean & Difference & SE & Normalized diff. & $p$-value & $N$"],
    rows,
    "Five-country sample. Each row regresses the baseline variable on treatment with randomization-stratum "
    "fixed effects; standard errors clustered at the unit of randomization. The normalized difference divides "
    "the difference by the pooled standard deviation. The joint test regresses treatment on all variables and "
    "missing-value flags with stratum fixed effects (cluster-robust Wald test). Health indices are averages over "
    "the surveyed adults. * $p<0.10$, ** $p<0.05$, *** $p<0.01$.",
    resize=True,
)
save_numbers(maxNormDiff=f"{np.max(np.abs(nd)):.3f}", jointBalanceP=f"{pj:.2f}")

# %% 4. Attrition and compliance
rows = []


def resp(d, flag):
    """Response rates by arm and the within-stratum difference."""
    d = d.copy()
    d["_s"] = flag.loc[d.index].astype(int)
    b, se, n = fe_ols(d, "_s", ["treatment"])
    return (
        d.loc[d.treatment == 0, "_s"].mean(),
        d.loc[d.treatment == 1, "_s"].mean(),
        b["treatment"],
        se["treatment"],
    )


for lab, flag in [
    ("Surveyed at endline 1", m["attrition_end"].eq(0)),
    ("Surveyed at endline 2", m["attrition_fup"].eq(0)),
    ("Primary outcome observed (consumption, endline 2)", m[PRIMARY].notna()),
]:
    c0, c1, b, se = resp(m, flag)
    rows.append(f"{lab} & {c0:.3f} & {c1:.3f} & {fmt(b, se)} & {fse(se)}")
attr_q = []
for q in range(5):
    c0, c1, b, se = resp(m[m["pov_q"] == q], m[PRIMARY].notna())
    attr_q.append((b, se))
    rows.append(
        f"\\quad Poverty quintile {q+1}{' (poorest)' if q == 0 else ' (least poor)' if q == 4 else ''} & {c0:.3f} & {c1:.3f} & {fmt(b, se)} & {fse(se)}"
    )
rows += ["\\midrule", "Took up the program (treated households) & & 1.00 & & "]
write_table(
    "tab_attrition",
    "Survey response and compliance by treatment arm",
    "tab:attrition",
    "lrrrr",
    [" & Control & Treatment & Difference & SE"],
    rows,
    "Five-country sample. Differences from regressions of the response indicator on treatment with stratum fixed "
    "effects, clustered at the unit of randomization. Compliance is complete in all five countries (Banerjee et al. 2015); "
    f"in the India holdout {INDIA_TAKEUP:.0%} of assigned households took up the program. * $p<0.10$, ** $p<0.05$, *** $p<0.01$.".replace(
        "%", "\\%"
    ),
)
c0, c1, b, se = resp(m, m[PRIMARY].notna())
save_numbers(
    respControl=f"{c0:.3f}",
    respTreat=f"{c1:.3f}",
    respDiff=f"{b:.3f}",
    respDiffSE=f"{se:.3f}",
    respDiffQone=f"{attr_q[0][0]:.3f}",
    respDiffQoneSE=f"{attr_q[0][1]:.3f}",
    respDiffQfive=f"{attr_q[4][0]:.3f}",
    respDiffQfiveSE=f"{attr_q[4][1]:.3f}",
    respDiffMax=f"{max(abs(x[0]) for x in attr_q):.3f}",
)

# %% 5. Spillovers: controls in treatment villages vs pure-control villages
sp = m[(m["treatment"] == 0) & m["cname"].isin(["Ghana", "Honduras", "Peru"])].copy()
sp["pov_c"] = sp["pov"] - 0.5
sp["spill_x_pov"] = sp["spillover_treat"] * sp["pov_c"]
rows = []
for k, lab in OUTCOMES.items():
    cells = []
    for r in ["end", "fup"]:
        ctrl = [f"z_{k}_bsl0", f"m_z_{k}_bsl", "c_Honduras", "c_Peru"]
        b, se, n = ols(sp, f"z_{k}_{r}", ["spillover_treat"] + ctrl, cluster="geo")
        bx, sx, _ = ols(sp, f"z_{k}_{r}", ["spillover_treat", "spill_x_pov", "pov_c"] + ctrl, cluster="geo")
        cells += [
            fmt(b["spillover_treat"], se["spillover_treat"]),
            fse(se["spillover_treat"]),
            fmt(bx["spill_x_pov"], sx["spill_x_pov"]),
            fse(sx["spill_x_pov"]),
        ]
        if k == "cons" and r == "fup":
            save_numbers(spillCons=f"{b['spillover_treat']:.3f}", spillConsSE=f"{se['spillover_treat']:.3f}")
        if k == "increv" and r == "end":
            save_numbers(
                spillIncOne=f"{b['spillover_treat']:.3f}",
                spillIncOneSE=f"{se['spillover_treat']:.3f}",
                spillIncX=f"{bx['spill_x_pov']:.3f}",
                spillIncXSE=f"{sx['spill_x_pov']:.3f}",
            )
            for t, nm in [(0, "Poor"), (2, "Rich")]:
                bt, st, _ = ols(sp[sp["pov_t"] == t], f"z_{k}_{r}", ["spillover_treat"] + ctrl, cluster="geo")
                save_numbers(
                    **{
                        f"spillInc{nm}": f"{bt['spillover_treat']:.3f}",
                        f"spillInc{nm}SE": f"{st['spillover_treat']:.3f}",
                    }
                )
        if k == "foodsec" and r == "end":
            save_numbers(spillFoodX=f"{bx['spill_x_pov']:.3f}", spillFoodXSE=f"{sx['spill_x_pov']:.3f}")
    rows.append(f"{lab} & " + " & ".join(cells) + f" & {n:,}")
write_table(
    "tab_spill",
    "Spillovers: control households in treatment villages versus pure-control villages",
    "tab:spill",
    "lrrrrrrrrr",
    [
        " & \\multicolumn{4}{c}{Endline 1} & \\multicolumn{4}{c}{Endline 2} & ",
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
        " & Difference & SE & $\\times$ index & SE & Difference & SE & $\\times$ index & SE & $N$",
    ],
    rows,
    "Ghana, Honduras and Peru, control households only. ``Difference' regresses the outcome index on an indicator for "
    "living in a treatment village, with country dummies and the baseline outcome. ``$\\times$ index' adds the poverty index "
    "(centered) and its interaction with that indicator; a negative value means the spillover is larger for poorer households. "
    "Standard errors clustered by village. * $p<0.10$, ** $p<0.05$, *** $p<0.01$.",
    resize=True,
)

# %% 6. Replication of the authors' Table 3
PUB = {
    ("cons", "end"): 0.122,
    ("cons", "fup"): 0.120,
    ("foodsec", "end"): 0.107,
    ("foodsec", "fup"): 0.113,
    ("asset", "end"): 0.258,
    ("asset", "fup"): 0.249,
    ("fin", "end"): 0.367,
    ("fin", "fup"): 0.212,
    ("increv", "end"): 0.383,
    ("increv", "fup"): 0.273,
}
SS = {"cons", "increv", "fin"}  # outcomes that get short-survey controls at endline 1 (do-file 3)


def ancova(d, k, r):
    """The authors' ANCOVA for outcome k in round r, with stratum fixed effects."""
    X = ["treatment", f"z_{k}_bsl0", f"m_z_{k}_bsl"] + anc + (F["css"] if (k in SS and r == "end") else [])
    return fe_ols(d, f"z_{k}_{r}", X)


six = hh.copy()
ate = {}
rows = []
for k, lab in OUTCOMES.items():
    est, ses = [], []
    for r in ["end", "fup"]:
        b6, s6, n6 = ancova(six, k, r)
        b5, s5, n5 = ancova(m, k, r)
        r2 = fe_ols.r2
        ate[(k, r)] = (b5["treatment"], s5["treatment"], n5)
        est += [
            f"{PUB[(k, r)]:.3f}",
            fmt(b6["treatment"], s6["treatment"]),
            fmt(b5["treatment"], s5["treatment"]),
            f"{n5:,}",
            f"{r2:.2f}",
        ]
        ses += ["", fse(s6["treatment"]), fse(s5["treatment"]), "", ""]
    rows.append(f"{lab} & " + " & ".join(est))
    rows.append(" & " + " & ".join(ses))
# experimental benchmark for step 04: consumption at endline 2, experimental sample, bootstrap CI
d5 = ex.dropna(subset=[PRIMARY]).reset_index(drop=True)
X5 = ["treatment", "z_cons_bsl0", "m_z_cons_bsl"] + anc
b, se, n = fe_ols(d5, PRIMARY, X5)
boot = [
    fe_ols(d5.iloc[ix], PRIMARY, X5)[0]["treatment"] for ix in cluster_boot_idx(d5["rand_unit"], N_BOOT, SEED)
]
lo, hi = np.percentile(boot, [2.5, 97.5])
(INT / "benchmark.json").write_text(
    json.dumps(dict(tau=b["treatment"], se=se["treatment"], lo=lo, hi=hi, n=n))
)
save_numbers(
    tauRCT=f"{b['treatment']:.3f}",
    tauRCTse=f"{se['treatment']:.3f}",
    tauRCTlo=f"{lo:.3f}",
    tauRCThi=f"{hi:.3f}",
    tauRCTn=f"{n:,}",
    sizeMain=f"{len(m):,}",
    sizeExp=f"{len(ex):,}",
    sizeExpY=f"{n:,}",
    sizeIndia=f"{hh['india'].sum():,}",
    sizePureControl=f"{(m['geo_cluster'] == 0).sum():,}",
)
rows += [
    "\\midrule",
    "Consumption, experimental sample & & & & & & & & "
    + fmt(b["treatment"], se["treatment"])
    + f" & {n:,} & ",
    " & & & & & & & & " + fse(se["treatment"]) + " & & ",
]
write_table(
    "tab_ate",
    "Average effects of the Graduation program: replication of Banerjee et al. (2015, Table 3)",
    "tab:ate",
    "lrrrrrrrrrr",
    [
        " & \\multicolumn{5}{c}{Endline 1} & \\multicolumn{5}{c}{Endline 2}",
        "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}",
        " & Published & Six & Five & & Within & Published & Six & Five & & Within",
        " & & countries & countries & $N$ & $R^2$ & & countries & countries & $N$ & $R^2$",
    ],
    rows,
    "Effects in control SD; standard errors clustered at the unit of randomization. ANCOVA with the baseline outcome, the authors' "
    'controls and stratum fixed effects. "Published": the authors\' Table 3; "Six countries": their specification rerun; "Five '
    'countries": India dropped. Last row: the same regression on the experimental sample (no pure-control villages), the benchmark '
    "$\\hat\\tau_{RCT}$. * $p<0.10$, ** $p<0.05$, *** $p<0.01$.",
    resize=True,
)
for (k, r), (b, s, n) in ate.items():
    save_numbers(
        **{
            f"ate{k.capitalize()}{'One' if r == 'end' else 'Two'}": f"{b:.3f}",
            f"ate{k.capitalize()}{'One' if r == 'end' else 'Two'}SE": f"{s:.3f}",
        }
    )

print("Table 3 replication (five countries):", {f"{k}_{r}": round(v[0], 3) for (k, r), v in ate.items()})
print("balance max |nd|", round(np.max(np.abs(nd)), 3), "joint p", round(pj, 3))
print("response diff by quintile", [(round(x, 3), round(s, 3)) for x, s in attr_q])
