"""Step 10: robustness of the Level 1 gradients.

(a) Lee (2009) trimming bounds for the effect in each poverty quintile.
(b) India holdout: the same gradients in the sixth country, never used for training.
(c) Alternative poverty rankings and the mean-of-endlines outcome.
(d) Gradients country by country.
(e) Precision: averaging the endlines and combining income and financial inclusion.

Reads:  analysis.pkl, features.json, indices.pkl, scores.pkl
Writes: tab_lee, tab_india, tab_altidx, tab_country, tab_precision
"""

import json
import numpy as np
import pandas as pd
from config import INT, OUTCOMES, MAIN, N_FOLDS, N_BOOT_SMALL, SEED, INDIA_TAKEUP
from utils import aipw_scores, cl_mean, proj, fe_ols, write_table, save_numbers, fmt, fse, cluster_boot_idx

hh = pd.read_pickle(INT / "analysis.pkl")
F = json.loads((INT / "features.json").read_text())
IDX = pd.read_pickle(INT / "indices.pkl")
SC = pd.read_pickle(INT / "scores.pkl")
hh = hh.merge(IDX, on="id", how="left")
d = hh[hh["main"] & hh["ident"]].reset_index(drop=True)
d["e_logit"] = np.log(d["e"] / (1 - d["e"]))
XW_cols = F["X"] + ["pov", "f_inc"] + F["W"] + ["e_logit"]


def slope(psi, x, cl, extra=None):
    """Gradient of the scores in ranking x (centered), with an optional control."""
    Z = [np.ones(len(psi)), np.asarray(x) - 0.5] + ([np.asarray(extra)] if extra is not None else [])
    b, se = proj(psi, np.column_stack(Z), cl)
    return b[1], se[1]


# %% (a) Lee bounds by poverty quintile
def lee(sub, y):
    """Lee bounds: trim the arm with higher response from the top or bottom."""
    obs = sub[y].notna()
    r1, r0 = obs[sub.treatment == 1].mean(), obs[sub.treatment == 0].mean()
    y1 = sub.loc[(sub.treatment == 1) & obs, y].to_numpy()
    y0 = sub.loc[(sub.treatment == 0) & obs, y].to_numpy()
    if r1 >= r0:
        p = (r1 - r0) / r1
        ys = np.sort(y1)
        k = int(np.floor(p * len(ys)))
        lo = ys[: len(ys) - k].mean() - y0.mean()
        hi = ys[k:].mean() - y0.mean()
    else:
        p = (r0 - r1) / r0
        ys = np.sort(y0)
        k = int(np.floor(p * len(ys)))
        lo = y1.mean() - ys[k:].mean()
        hi = y1.mean() - ys[: len(ys) - k].mean()
    return lo, hi, y1.mean() - y0.mean(), p


rows, lee_res = [], {}
for k in ["cons", "increv", "fin"]:
    y = f"z_{k}_fup"
    for q in range(5):
        sub = d[d["pov_q"] == q].reset_index(drop=True)
        lo, hi, dm, p = lee(sub, y)
        bl = [
            lee(sub.iloc[ix].reset_index(drop=True), y)
            for ix in cluster_boot_idx(sub["rand_unit"], N_BOOT_SMALL, SEED)
        ]
        clo = np.percentile([b[0] for b in bl], 2.5)
        chi = np.percentile([b[1] for b in bl], 97.5)
        lee_res[(k, q)] = (lo, hi, clo, chi, dm, p)
for q in range(5):
    cells = []
    for k in ["cons", "increv", "fin"]:
        lo, hi, clo, chi, dm, p = lee_res[(k, q)]
        cells += [f"{dm:.3f}", f"[{lo:.3f}, {hi:.3f}]", f"[{clo:.3f}, {chi:.3f}]"]
    rows.append(
        f"Q{q+1}{' (poorest)' if q == 0 else ' (least poor)' if q == 4 else ''} & {lee_res[('cons', q)][5]:.3f} & "
        + " & ".join(cells).replace("-", "$-$")
    )
write_table(
    "tab_lee",
    "Lee trimming bounds for the effect in each poverty quintile (endline 2)",
    "tab:lee",
    "lrrccrccrcc",
    [
        " & Share & \\multicolumn{3}{c}{Consumption} & \\multicolumn{3}{c}{Income and revenues} & \\multicolumn{3}{c}{Financial inclusion}",
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}",
        " & trimmed & Difference & Bounds & 95\\% CI & Difference & Bounds & 95\\% CI & Difference & Bounds & 95\\% CI",
    ],
    rows,
    "Experimental sample, within-country poverty quintiles. Difference: treated minus control mean among respondents. Bounds trim "
    "the arm with the higher response rate from the top or the bottom (Lee 2009); share trimmed is shown for consumption. "
    f"CI: 2.5th percentile of the lower bound and 97.5th of the upper bound over {N_BOOT_SMALL} cluster-bootstrap replications.",
    resize=True,
    size="\\footnotesize",
)

# %% (b) India holdout
ind = hh[hh["india"]].reset_index(drop=True)
Xi = [c for c in XW_cols if not c.startswith("c_") and c != "e_logit" and c in ind]
ind_res = {}
for k in OUTCOMES:
    y = f"z_{k}_fup"
    s = ind[ind[y].notna()].reset_index(drop=True)
    e = s["treatment"].groupby(s["geo_cluster"]).transform("mean").clip(0.05, 0.95)
    psi = aipw_scores(s[y], s["treatment"], e, s[Xi].fillna(0), s["geo"], N_FOLDS)[0]
    ate, ase = cl_mean(psi, s["rand_unit"])
    b, se = slope(psi, s["pov"], s["rand_unit"])
    t = s.groupby(pd.qcut(s["pov"].rank(method="first"), 3, labels=False)).apply(lambda g: g.index.to_numpy())
    ind_res[k] = dict(
        ate=ate,
        ase=ase,
        g=b,
        gse=se,
        n=len(s),
        ter=[cl_mean(psi[ix], s["rand_unit"].to_numpy()[ix]) for ix in t],
    )
rows = []
for k, lab in OUTCOMES.items():
    o = ind_res[k]
    rows.append(
        f"{lab} & {fmt(o['ate'], o['ase'])} & "
        + " & ".join(f"{e:.3f}".replace("-", "$-$") for e, _ in o["ter"])
        + f" & {fmt(o['g'], o['gse'])} & {fse(o['gse'])} & {o['g'] / INDIA_TAKEUP:.3f} & {o['n']:,}".replace(
            " -", " $-$"
        )
    )
write_table(
    "tab_india",
    "Out-of-sample check: effects by baseline poverty in India (endline 2)",
    "tab:india",
    "lrrrrrrrr",
    [
        " & ITT & \\multicolumn{3}{c}{ITT by poverty tercile} & \\multicolumn{2}{c}{Gradient (ITT)} & Gradient per & ",
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}",
        " & & Poorest & Middle & Least poor & Estimate & SE & participant & $N$",
    ],
    rows,
    f"India holdout, never used in training any model. Intent-to-treat effects from doubly robust scores with the stratum treated share "
    f"as propensity; the poverty index is ranked within India. Only {INDIA_TAKEUP:.0%} of assigned households took up the program, so "
    "the per-participant gradient divides by the take-up rate, assuming no effect on non-takers. Terciles rather than quintiles because "
    "of the smaller sample. * $p<0.10$, ** $p<0.05$, *** $p<0.01$.".replace("%", "\\%"),
    resize=True,
)

# %% (c) Alternative rankings and outcome definition
alts = [
    ("r_cons", "Consumption pc only"),
    ("pov_pca", "Principal component"),
    ("pov_w", "Learned weights"),
    ("pov_ml", "ML proxy means test"),
]
D = d.merge(SC[["id"] + [f"psi_{k}_fup" for k in OUTCOMES]], on="id", how="left")
alt_res = {}
for k in OUTCOMES:
    s = D[D[f"psi_{k}_fup"].notna()]
    row = [slope(s[f"psi_{k}_fup"], s["pov"], s["rand_unit"])]
    for c, _ in alts:
        x = s[c].fillna(0.5)
        row.append(slope(s[f"psi_{k}_fup"], x, s["rand_unit"]))
    row.append(
        slope(s[f"psi_{k}_fup"], s["pov_ml"], s["rand_unit"], s["lnN"] if "lnN" in s else np.log(s["hhsize"]))
    )
    # outcome averaged over the available endlines
    y = f"z_{k}_mav"
    s2 = d[d[y].notna()].reset_index(drop=True)
    psi = aipw_scores(s2[y], s2["treatment"], s2["e"], s2[XW_cols].fillna(0), s2["geo"], N_FOLDS)[0]
    row.append(slope(psi, s2["pov"], s2["rand_unit"]))
    alt_res[k] = row
rows = []
for k, lab in OUTCOMES.items():
    rows.append(f"{lab} & " + " & ".join(fmt(b, s) for b, s in alt_res[k]))
    rows.append(" & " + " & ".join(fse(s) for _, s in alt_res[k]))
write_table(
    "tab_altidx",
    "The poverty gradient under alternative rankings and outcome definitions (endline 2)",
    "tab:altidx",
    "lrrrrrrr",
    [
        " & Equal-weight & Consumption & Principal & Learned & ML proxy & ML proxy, & Mean of",
        " & index & pc only & component & weights & means test & given size & endlines",
    ],
    rows,
    "Experimental sample. Each cell regresses the doubly robust scores on a within-country poverty ranking (0 poorest, 1 least poor): "
    'the coefficient is the effect for the least-poor minus the poorest household. "Consumption pc only" is the Project 1 measure. '
    'Learned rankings are cross-fitted on untreated households (Table \\ref{tab:index}). "Given size" adds log household size. '
    "The last column uses the mean of whichever endlines are observed. Standard errors clustered at the unit of randomization. "
    "* $p<0.10$, ** $p<0.05$, *** $p<0.01$.",
    resize=True,
)

# %% (d) By country
rows, ctry_res = [], {}
for k, lab in OUTCOMES.items():
    cells = []
    for c in MAIN:
        s = D[(D["cname"] == c) & D[f"psi_{k}_fup"].notna()]
        b, se = slope(s[f"psi_{k}_fup"], s["pov"], s["rand_unit"])
        ctry_res[(k, c)] = (b, se)
        cells.append((b, se))
    rows.append(f"{lab} & " + " & ".join(fmt(b, s) for b, s in cells))
    rows.append(" & " + " & ".join(fse(s) for _, s in cells))
nC = [f"{(D['cname'] == c).sum():,}" for c in MAIN]
rows += ["\\midrule", "Households & " + " & ".join(nC)]
write_table(
    "tab_country",
    "The poverty gradient country by country (endline 2)",
    "tab:country",
    "l" + "r" * len(MAIN),
    [" & " + " & ".join(MAIN)],
    rows,
    "Experimental sample. Coefficient from regressing the doubly robust scores on the within-country poverty index (least poor minus "
    "poorest). Standard errors clustered at the unit of randomization. * $p<0.10$, ** $p<0.05$, *** $p<0.01$.",
)


# %% (e) Precision: averaged endlines and a combined income + financial inclusion index
# Averaging endlines reduces round-to-round noise (McKenzie 2012). The combined index averages the two
# control-standardized indices and re-standardizes them within country and round (Kling, Liebman and Katz 2007).
def restd(v, r):
    """Re-standardize against the control group within country."""
    c = d["treatment"] == 0
    mu = v.where(c).groupby(d["cname"]).transform("mean")
    sd = v.where(c).groupby(d["cname"]).transform("std")
    return (v - mu) / sd


for r in ["end", "fup"]:
    d[f"z_econ_{r}"] = restd(d[[f"z_increv_{r}", f"z_fin_{r}"]].mean(axis=1), r)
d["z_econ_mav"] = d[["z_econ_end", "z_econ_fup"]].mean(axis=1)
d["z_econ_bsl0"] = d[["z_increv_bsl0", "z_fin_bsl0"]].mean(axis=1)
anc = [c for c in F["ancova"] if c in d]
prec_rows, prec = [], {}
SPEC = [
    ("Income and revenues", "z_increv_fup", "Endline 2 (main)"),
    ("", "z_increv_mav", "Mean of endlines"),
    ("Financial inclusion", "z_fin_fup", "Endline 2 (main)"),
    ("", "z_fin_mav", "Mean of endlines"),
    ("Combined index", "z_econ_fup", "Endline 2"),
    ("", "z_econ_mav", "Mean of endlines"),
]
for lab, y, spec in SPEC:
    s2 = d[d[y].notna()].reset_index(drop=True)
    psi = aipw_scores(s2[y], s2["treatment"], s2["e"], s2[XW_cols].fillna(0), s2["geo"], N_FOLDS)[0]
    cl_ = s2["rand_unit"].to_numpy()
    b, se = slope(psi, s2["pov"], cl_)
    bN, seN = slope(psi, s2["pov"], cl_, np.log(s2["hhsize"]))
    q1 = cl_mean(psi[s2["pov_q"].to_numpy() == 0], cl_[s2["pov_q"].to_numpy() == 0])[0]
    q5 = cl_mean(psi[s2["pov_q"].to_numpy() == 4], cl_[s2["pov_q"].to_numpy() == 4])[0]
    prec[y] = (b, se, bN, seN, q1, q5, len(s2))
    prec_rows.append(
        f"{lab} & {spec} & {q1:.3f} & {q5:.3f} & {fmt(b, se)} & {fse(se)} & {b / se:.2f} & {fmt(bN, seN)} & {len(s2):,}".replace(
            " -0", " $-$0"
        )
    )
# same outcome with an interacted ANCOVA and stratum fixed effects, for comparison
s2 = d[d["z_econ_mav"].notna()].reset_index(drop=True)
s2["P"] = s2["pov"] - 0.5
s2["DP"] = s2["treatment"] * s2["P"]
bA, seA, nA = fe_ols(
    s2,
    "z_econ_mav",
    ["treatment", "DP", "P", "z_econ_bsl0"] + anc + [c for c in F["X"] if not c.startswith("c_")],
)
prec_rows += [
    "\\midrule",
    f"Combined index & Mean of endlines, ANCOVA with stratum fixed effects & & & {fmt(bA['DP'], seA['DP'])} & {fse(seA['DP'])} & {bA['DP'] / seA['DP']:.2f} & & {nA:,}",
]
write_table(
    "tab_precision",
    "Sharpening the poverty gradient: averaging endlines and combining income and financial inclusion",
    "tab:precision",
    "llrrrrrrr",
    [
        " & Outcome definition & Q1 (poorest) & Q5 (least poor) & Gradient & SE & $t$ & Gradient given size & $N$"
    ],
    prec_rows,
    "Experimental sample. Effects from doubly robust scores as in Table \\ref{tab:l1}; gradient: effect for the least-poor minus the poorest "
    'household on the equal-weight index. "Mean of endlines" averages each household\'s standardized outcome over the endlines observed. '
    "Combined index: mean of the income and financial-inclusion indices, re-standardized against the control group within country and round. "
    "Last row: regression of the outcome on treatment, treatment times the centered index, the index, the baseline outcome, baseline "
    "covariates and stratum fixed effects. Standard errors clustered at the unit of randomization. * $p<0.10$, ** $p<0.05$, *** $p<0.01$.",
    resize=True,
)
b, se, bN, seN, q1, q5, n = prec["z_econ_mav"]
save_numbers(
    precEconGrad=f"{b:.3f}",
    precEconSE=f"{se:.3f}",
    precEconT=f"{b / se:.1f}",
    precEconQone=f"{q1:.3f}",
    precEconQfive=f"{q5:.3f}",
    precEconGradN=f"{bN:.3f}",
    precIncMavGrad=f"{prec['z_increv_mav'][0]:.3f}",
    precIncMavSE=f"{prec['z_increv_mav'][1]:.3f}",
    precFinMavGrad=f"{prec['z_fin_mav'][0]:.3f}",
    precFinMavSE=f"{prec['z_fin_mav'][1]:.3f}",
    precEconFupGrad=f"{prec['z_econ_fup'][0]:.3f}",
    precEconFupSE=f"{prec['z_econ_fup'][1]:.3f}",
    precAncova=f"{bA['DP']:.3f}",
    precAncovaSE=f"{seA['DP']:.3f}",
)
print(
    "precision",
    {k: tuple(round(x, 3) for x in v[:4]) for k, v in prec.items()},
    "ANCOVA",
    round(bA["DP"], 3),
    round(seA["DP"], 3),
)

# %% Numbers for the text
save_numbers(
    indiaGradInc=f"{ind_res['increv']['g']:.3f}",
    indiaGradIncSE=f"{ind_res['increv']['gse']:.3f}",
    indiaGradFin=f"{ind_res['fin']['g']:.3f}",
    indiaGradFinSE=f"{ind_res['fin']['gse']:.3f}",
    indiaGradCons=f"{ind_res['cons']['g']:.3f}",
    indiaGradConsSE=f"{ind_res['cons']['gse']:.3f}",
    altConsInc=f"{alt_res['increv'][1][0]:.3f}",
    altConsIncSE=f"{alt_res['increv'][1][1]:.3f}",
    altMLInc=f"{alt_res['increv'][4][0]:.3f}",
    altMLCons=f"{alt_res['cons'][4][0]:.3f}",
    altMLConsSE=f"{alt_res['cons'][4][1]:.3f}",
    altMLConsN=f"{alt_res['cons'][5][0]:.3f}",
    altMLConsNSE=f"{alt_res['cons'][5][1]:.3f}",
    leeIncQoneLo=f"{lee_res[('increv', 0)][0]:.3f}",
    leeIncQoneHi=f"{lee_res[('increv', 0)][1]:.3f}",
    leeIncQfiveLo=f"{lee_res[('increv', 4)][0]:.3f}",
    leeIncQfiveHi=f"{lee_res[('increv', 4)][1]:.3f}",
    leeMaxTrim=f"{max(v[5] for v in lee_res.values()):.3f}",
)
print("Lee", {f"{k}{q}": tuple(round(x, 3) for x in v) for (k, q), v in lee_res.items() if k == "increv"})
print("India", {k: (round(v["g"], 3), round(v["gse"], 3), round(v["ate"], 3)) for k, v in ind_res.items()})
print("alt", {k: [round(b, 3) for b, _ in v] for k, v in alt_res.items()})
print("country", {k: round(v[0], 3) for k, v in ctry_res.items()})
