"""Step 03b: six validity checks for the poverty index.

There is no ground truth for baseline poverty, so each check compares the
equal-weight index with the alternatives (consumption only, assets only, first
principal component, learned weights, ML proxy means test). Higher index = less poor.

  1. Convergent and discriminant validity: correlation with external proxies that are
     not index components, and with variables that should not matter.
  2. Predictive validity: does the ranking predict who stays poor without the program?
     Cross-validated AUC (folds grouped by village), with India out of sample.
  3. Known groups: groups that must differ versus a placebo split and the treatment arm.
  4. Robustness to construction: random weights, other normalizations, dropping components.
  5. Internal consistency: Cronbach's alpha, item-rest correlations, first PC share.
  6. Classification against a reference: inclusion and exclusion errors.

Reads:  analysis.pkl, indices.pkl
Writes: tab_val_conv, tab_val_pred, tab_val_known, tab_val_robust, tab_val_internal,
        tab_val_class, tab_validity (summary)
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from config import INT, SEED, INDEX_COMPONENTS
from utils import write_table, save_numbers

rng = np.random.default_rng(SEED)
hh = pd.read_pickle(INT / "analysis.pkl").merge(pd.read_pickle(INT / "indices.pkl"), on="id", how="left")
comp = list(INDEX_COMPONENTS)
rcomp = [c.replace("f_", "r_") for c in comp]
labc = list(INDEX_COMPONENTS.values())
five = hh["main"].to_numpy()
ctry = hh["cname"].to_numpy()

IDX = {
    "Consumption only": "r_cons",
    "Asset index only": "r_asset",
    "Equal-weight (primary)": "pov",
    "Principal component": "pov_pca",
    "Learned weights": "pov_w",
    "ML proxy means test": "pov_ml",
}
for k, c in IDX.items():
    hh[f"I_{c}"] = hh[c].fillna(hh.groupby("cname")[c].transform("median")).fillna(0.5)
I = {k: f"I_{c}" for k, c in IDX.items()}

# reference outcome for checks 2 and 6: bottom 40% of later welfare (or consumption) without the program
tc = [f"z_{k}_{r}" for k in ["cons", "asset", "foodsec", "increv"] for r in ["end", "fup"]]
hh["welfare"] = hh[tc].mean(axis=1)
hh["perm_cons"] = hh[["z_cons_end", "z_cons_fup"]].mean(axis=1)
untr = (hh["treatment"] == 0) & hh["welfare"].notna()
hh["poor_w"] = np.where(untr, (hh.groupby("cname")["welfare"].rank(pct=True) <= 0.4).astype(float), np.nan)
hh["poor_c"] = np.where(
    hh["perm_cons"].notna() & (hh["treatment"] == 0),
    (hh.groupby("cname")["perm_cons"].rank(pct=True) <= 0.4).astype(float),
    np.nan,
)


# external proxies, each measured in only some countries (none is an index component)
def flag_country(col, c):
    """Variable col for country c only, with flagged values set to missing."""
    v = hh[col].where(hh["cname"] == c)
    m = hh.get(col + "_m")
    return v.where(m == 0) if m is not None else v


hh["ppi"] = flag_country("control_ppi_total", "Peru")
hh["educ_head"] = flag_country("control_educ_head", "Peru").fillna(
    flag_country("control_educ_head_", "Honduras")
)
hh["phone"] = flag_country("control_cellular", "Honduras")
hh["land"] = hh["control_tot_surface"].where(hh["cname"] == "Ghana")
hh["health"] = hh["b_health"]
hh["mental"] = hh["b_mental"]
hh["placebo"] = (pd.to_numeric(hh["id"], errors="coerce").fillna(0).astype(np.int64) % 2).astype(float)

# %% Check 1: convergent and discriminant validity
PROX = [
    ("Peru PPI poverty score (Peru)", "ppi", "+"),
    ("Head has formal education (Honduras, Peru)", "educ_head", "+"),
    ("Owns a phone (Honduras)", "phone", "+"),
    ("Land area (Ghana)", "land", "+"),
    ("Respondent physical health index", "health", "+"),
    ("Respondent mental health index", "mental", "+"),
    ("Household size (should be near zero)", "hhsize", "0"),
    ("Placebo: odd household ID", "placebo", "0"),
    ("Assigned to treatment (should be zero)", "treatment", "0"),
]


def wrho(col, x, mask=five):
    """Within-country Spearman correlation, averaged over countries (weighted by N)."""
    out, w = [], []
    for c in np.unique(ctry[mask]):
        k = mask & (ctry == c) & hh[x].notna().to_numpy()
        if k.sum() > 30 and hh.loc[k, x].nunique() > 1:
            out.append(spearmanr(hh.loc[k, col], hh.loc[k, x])[0])
            w.append(k.sum())
    return np.average(out, weights=w) if out else np.nan, int(np.sum(w))


conv = {}
rows = []
for lab, x, sgn in PROX:
    vals = [wrho(I[k], x) for k in IDX]
    conv[x] = [v for v, _ in vals]
    rows.append(
        f"{lab} & {sgn} & "
        + " & ".join(f"{v:.2f}" for v, _ in vals).replace("-", "$-$")
        + f" & {vals[0][1]:,}"
    )
write_table(
    "tab_val_conv",
    "Index validity, check 1: correlation with external proxies and with variables that should not matter",
    "tab:val_conv",
    "lc" + "r" * len(IDX) + "r",
    [" & Expected & " + " & ".join(IDX) + " & $N$"],
    rows,
    "Five-country sample. Within-country Spearman correlations, averaged over countries weighted by sample size; higher index "
    "= less poor. The proxies are not components of any index. Country-specific proxies use only that country. The PPI is the "
    "Progress out of Poverty Index scorecard collected by the Peru team. Health indices refer to the surveyed adults.",
    resize=True,
)


# %% Check 2: predictive validity
def cv_auc(cols, ycol, mask):
    """Logistic regression AUC with five village-grouped folds (mean and SD across folds)."""
    d = hh[mask & hh[ycol].notna()].reset_index(drop=True)
    X = d[cols].to_numpy()
    y = d[ycol].to_numpy()
    aucs = []
    for tr, te in GroupKFold(5).split(X, groups=d["geo"]):
        p = LogisticRegression(max_iter=1000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y[te], p))
    return np.mean(aucs), np.std(aucs)


def out_auc(cols, ycol):
    """Fit on the five countries, score on India."""
    tr = five & hh[ycol].notna().to_numpy()
    te = hh["india"].to_numpy() & hh[ycol].notna().to_numpy()
    if hh.loc[te, cols[0]].nunique() < 3:
        return np.nan
    m = LogisticRegression(max_iter=1000).fit(hh.loc[tr, cols], hh.loc[tr, ycol])
    return roc_auc_score(hh.loc[te, ycol], m.predict_proba(hh.loc[te, cols])[:, 1])


pred = {}
rows = []
for ylab, ycol in [
    ("Persistently poor: later welfare", "poor_w"),
    ("Persistently poor: later consumption", "poor_c"),
]:
    for k in IDX:
        a, s = cv_auc([I[k]], ycol, pd.Series(five))
        ab, sb = cv_auc([I[k], I["Consumption only"]], ycol, pd.Series(five))
        ai = out_auc([I[k]], ycol)
        pred[(ycol, k)] = (a, s, ab, ai)
        ais = "--" if np.isnan(ai) else f"{ai:.3f}"
        rows.append(f"{ylab if k == 'Consumption only' else ''} & {k} & {a:.3f} ({s:.3f}) & {ab:.3f} & {ais}")
    rows.append("\\addlinespace")
rows = rows[:-1]
write_table(
    "tab_val_pred",
    "Index validity, check 2: predicting persistent poverty without the program",
    "tab:val_pred",
    "llrrr",
    [" & Ranking & AUC, five countries (SD across folds) & AUC with consumption added & AUC in India"],
    rows,
    "Untreated households. Persistently poor: bottom 40\\% within country of later welfare (mean of consumption, asset, food "
    "security and income indices over both endlines) or of later consumption. Logistic regression of the poor indicator on the "
    'ranking; AUC from five folds grouped by village. "With consumption added" tests whether the ranking adds information beyond '
    "baseline consumption. India: model fit on the five countries and scored on India, which no ranking was trained on.",
    resize=True,
)

# %% Check 3: known groups
hh["ppi_poor"] = np.where(hh["ppi"].notna(), (hh["ppi"] < hh["ppi"].median()).astype(float), np.nan)
hh["no_educ"] = 1 - hh["educ_head"]
hh["no_phone"] = 1 - hh["phone"]
hh["landless"] = np.where(hh["land"].notna(), (hh["land"] <= hh["land"].quantile(0.33)).astype(float), np.nan)
KG = [
    ("PPI below the Peru median", "ppi_poor", True),
    ("Head without formal education", "no_educ", True),
    ("No phone (Honduras)", "no_phone", True),
    ("Bottom third of land area (Ghana)", "landless", True),
    ("Placebo: odd household ID", "placebo", False),
    ("Assigned to treatment", "treatment", False),
]


def known(col, g):
    """Cohen's d and probability of superiority between group g and the rest."""
    d = hh[five & hh[g].notna().to_numpy()]
    a = d.loc[d[g] == 1, col]
    b = d.loc[d[g] == 0, col]
    u, p = mannwhitneyu(b, a, alternative="two-sided")  # the poorer group should rank lower
    dd = (b.mean() - a.mean()) / np.sqrt((a.var() + b.var()) / 2)
    return dd, u / (len(a) * len(b)), p, len(d)


kg = {}
rows = []
for lab, g, must in KG:
    vals = [known(I[k], g) for k in IDX]
    kg[g] = vals
    rows.append(
        f"{lab} & {'Yes' if must else 'No'} & "
        + " & ".join(f"{d:.2f} / {a:.2f}" for d, a, _, _ in vals).replace("-", "$-$")
        + f" & {vals[0][3]:,}"
    )
write_table(
    "tab_val_known",
    "Index validity, check 3: groups that must (and must not) differ",
    "tab:val_known",
    "lc" + "r" * len(IDX) + "r",
    [" & Must differ & " + " & ".join(IDX) + " & $N$"],
    rows,
    "Each cell: Cohen's $d$ / probability of superiority (the chance that a randomly drawn household outside the group ranks as "
    "less poor than one inside it; 0.5 = no difference). Groups are defined from variables that are not index components and "
    "are measured only in the country named. The placebo and the randomized treatment arm should show $d\\approx0$ and 0.5.",
    resize=True,
)

# %% Check 4: robustness to construction choices
m5 = hh[five].copy().reset_index(drop=True)
R = m5[rcomp].to_numpy()
avail = ~np.isnan(R)
base = np.nanmean(R, axis=1)
cty5 = m5["cname"].to_numpy()


def within_rank(s):
    """Within-country percentile rank (missing set to the country median)."""
    s = pd.Series(s)
    s = s.fillna(s.groupby(cty5).transform("median"))
    return s.groupby(cty5).rank(pct=True).to_numpy()


base_r = within_rank(base)
base_poor = base_r <= 0.4


def compare(score):
    """Rank correlation with the primary index and share changing bottom-40% status."""
    r = within_rank(score)
    rho = np.mean([spearmanr(base_r[cty5 == c], r[cty5 == c])[0] for c in np.unique(cty5)])
    return rho, np.mean((r <= 0.4) != base_poor)


def wavg(W):
    """Weighted average of the available components."""
    Wm = np.where(avail, W, 0.0)
    Rm = np.where(avail, R, 0.0)
    return (Rm * Wm).sum(1) / Wm.sum(1)


dir_r, dir_f = [], []
for _ in range(1000):
    r_, f_ = compare(wavg(np.tile(rng.dirichlet(np.ones(len(comp))), (len(R), 1))))
    dir_r.append(r_)
    dir_f.append(f_)
alts = {}
# other normalizations of the raw components (logs for money values)
raw = {
    "f_cons": "b_cons",
    "f_asset": "z_asset_bsl",
    "f_foodsec": "z_foodsec_bsl",
    "f_inc": "b_inc",
    "f_sav": "b_sav",
    "f_percep": "b_percep",
}
RAW = np.column_stack(
    [np.log1p(m5[v].clip(lower=0)) if v in ("b_cons", "b_inc", "b_sav") else m5[v] for v in raw.values()]
).astype(float)
RAW[~avail] = np.nan


def by_country(fn):
    """Apply fn to the raw components separately in each country."""
    out = np.full_like(RAW, np.nan)
    for c in np.unique(cty5):
        k = cty5 == c
        out[k] = fn(RAW[k])
    return out


Zs = by_country(lambda A: (A - np.nanmean(A, 0)) / np.nanstd(A, 0))
Mm = by_country(lambda A: (A - np.nanmin(A, 0)) / (np.nanmax(A, 0) - np.nanmin(A, 0)))
alts["z-scores of raw components"] = compare(np.nanmean(Zs, 1))
alts["Min-max scaling of raw components"] = compare(np.nanmean(Mm, 1))
alts["First principal component"] = compare(m5["pov_pca"].fillna(0.5).to_numpy())
alts["Learned weights"] = compare(m5["pov_w"].to_numpy())
for j, lab in enumerate(labc):
    keep = [i for i in range(len(comp)) if i != j]
    alts[f"Drop {lab.lower()}"] = compare(np.nanmean(np.where(avail[:, keep], R[:, keep], np.nan), 1))
rows = [
    f"Random weights (1,000 Dirichlet draws): median & {np.median(dir_r):.3f} & {np.median(dir_f):.3f}",
    f"Random weights: 5th percentile of $\\rho$, 95th of flips & {np.percentile(dir_r, 5):.3f} & {np.percentile(dir_f, 95):.3f}",
    "\\midrule",
] + [f"{k} & {r_:.3f} & {f_:.3f}" for k, (r_, f_) in alts.items()]
write_table(
    "tab_val_robust",
    "Index validity, check 4: robustness of the ranking to construction choices",
    "tab:val_robust",
    "lrr",
    [" & Rank correlation with primary index & Share changing poor status"],
    rows,
    "Five-country sample. Each alternative is ranked within country and compared with the equal-weight index: rank correlation "
    "(within-country Spearman, averaged) and the share of households that move into or out of the bottom 40\\% within country. "
    "Random weights are drawn from a flat Dirichlet distribution over the components measured in each country. Even two unrelated "
    "rankings would move about 48\\% of households across a 40\\% cutoff, so flip shares should be read against that.",
    resize=True,
)

# %% Check 5: internal consistency
rows, ic = [], {}
for c in sorted(np.unique(cty5)):
    k = cty5 == c
    cols = [j for j in range(len(comp)) if avail[k, j].mean() > 0.5]
    X = pd.DataFrame(R[k][:, cols], columns=[labc[j] for j in cols]).dropna()
    kk = X.shape[1]
    alpha = kk / (kk - 1) * (1 - X.var(ddof=1).sum() / X.sum(axis=1).var(ddof=1))
    itr = {col: np.corrcoef(X[col], X.drop(columns=col).sum(axis=1))[0, 1] for col in X}
    pca = PCA().fit(StandardScaler().fit_transform(X))
    load = pca.components_[0] * np.sign(pca.components_[0].sum())
    ic[c] = (alpha, min(itr.values()), max(itr.values()), pca.explained_variance_ratio_[0], (load < 0).sum())
    rows.append(
        f"{c} & {kk} & {alpha:.2f} & {min(itr.values()):.2f} to {max(itr.values()):.2f} & {pca.explained_variance_ratio_[0]:.2f} & "
        f"{1 / kk:.2f} & {(load < 0).sum()}".replace("-0", "$-$0")
    )
write_table(
    "tab_val_internal",
    "Index validity, check 5: do the components hang together?",
    "tab:val_internal",
    "lrrrrrr",
    [
        " & Components & Cronbach's $\\alpha$ & Item-rest correlations & First PC share & Share if unrelated & Opposite-sign loadings"
    ],
    rows,
    'Baseline within-country percentiles of the components measured in each country. "Share if unrelated" is the first-PC share '
    "expected if the components were uncorrelated (one over the number of components). Low values here are expected for a "
    "formative index, which combines distinct dimensions of deprivation rather than measuring one latent trait with several items.",
    resize=True,
)


# %% Check 6: classification against a reference
def classify(col, ref, mask, head=None):
    """AUC and inclusion/exclusion errors when flagging the same headcount as the reference."""
    d = hh[mask & hh[ref].notna().to_numpy()]
    h_ = d[ref].mean() if head is None else head
    flag = (d.groupby("cname")[col].rank(pct=True) <= h_).astype(int)
    t = d[ref].astype(int)
    fp = ((flag == 1) & (t == 0)).sum()
    tn = ((flag == 0) & (t == 0)).sum()
    fn = ((flag == 0) & (t == 1)).sum()
    tp = ((flag == 1) & (t == 1)).sum()
    return roc_auc_score(t, -d[col]), fp / (fp + tn), fn / (fn + tp), len(d)


cls = {}
rows = []
for rlab, ref in [
    ("Persistently poor, later welfare (untreated)", "poor_w"),
    ("PPI below the median (Peru)", "ppi_poor"),
]:
    for k in IDX:
        a, inc, exc, n = classify(I[k], ref, five)
        cls[(ref, k)] = (a, inc, exc)
        rows.append(
            f"{rlab if k == 'Consumption only' else ''} & {k} & {a:.3f} & {inc:.3f} & {exc:.3f} & {n:,}"
        )
    rows.append("\\addlinespace")
rows = rows[:-1]
write_table(
    "tab_val_class",
    "Index validity, check 6: classifying households against a reference measure",
    "tab:val_class",
    "llrrrr",
    [" & Ranking & AUC & Inclusion error & Exclusion error & $N$"],
    rows,
    "No field-verified subsample exists, so two references stand in for ground truth: being in the bottom 40\\% of later welfare "
    "without the program (untreated households, five countries) and having a PPI score below the median (Peru). Households are "
    "flagged as poor at the same headcount as the reference, within country. Inclusion error: share of non-poor households flagged; "
    "exclusion error: share of poor households missed.",
    resize=True,
)

# %% Summary table (main text)
S = {k: [] for k in IDX}
for k in IDX:
    j = list(IDX).index(k)
    S[k] = [
        conv["ppi"][j],
        conv["health"][j],
        conv["hhsize"][j],
        pred[("poor_w", k)][0],
        pred[("poor_w", k)][3],
        kg["no_educ"][j][1],
        kg["placebo"][j][1],
        cls[("poor_w", k)][2],
    ]
cell = lambda v: "--" if np.isnan(v) else f"{v:.2f}".replace("-", "$-$")
line = lambda lab, i: f"\\quad {lab} & " + " & ".join(cell(S[k][i]) for k in IDX)
only_eq = lambda lab, v: f"\\quad {lab} & -- & -- & {v} & -- & -- & --"
panel = lambda t: f"\\multicolumn{{7}}{{l}}{{\\textit{{{t}}}}}"
rows = [
    panel("1. Correlation with other measures of welfare"),
    line("Peru poverty scorecard (higher)", 0),
    line("Respondent health (higher)", 1),
    line("Household size (near 0)", 2),
    panel("2. Predicts who stays poor without the program"),
    line("AUC, five countries (higher)", 3),
    line("AUC, India holdout (higher)", 4),
    panel("3. Separates groups that should, and should not, differ"),
    line("Unschooled head ranked poorer (above 0.5)", 5),
    line("Placebo split (0.5)", 6),
    panel("4. Robust to the choice of weights"),
    only_eq("Random weights, 5th pct. of rank corr. (higher)", f"{np.percentile(dir_r, 5):.2f}"),
    panel("5. Components hang together"),
    only_eq(
        "Cronbach's $\\alpha$ across countries",
        f"{min(v[0] for v in ic.values()):.2f}--{max(v[0] for v in ic.values()):.2f}",
    ),
    panel("6. Classifies the persistently poor"),
    line("Exclusion error, 40\\% headcount (lower)", 7),
]
hdr = {
    "Consumption only": ("Consumption", "only"),
    "Asset index only": ("Assets", "only"),
    "Equal-weight (primary)": ("Equal-weight", "(primary)"),
    "Principal component": ("Principal", "component"),
    "Learned weights": ("Learned", "weights"),
    "ML proxy means test": ("ML proxy", "means test"),
}
write_table(
    "tab_validity",
    "Six validity checks of the baseline poverty index",
    "tab:validity",
    "l" + "c" * len(IDX),
    [" & " + " & ".join(hdr[k][0] for k in IDX), " & " + " & ".join(hdr[k][1] for k in IDX)],
    rows,
    "Five-country sample unless stated. Each column ranks households a different way (higher = less poor); the target "
    "value for each row is in parentheses. Persistent poverty: bottom 40\\% of later welfare among untreated households. "
    "Checks 4 and 5 apply to the equal-weight index only. Details in Appendix Tables \\ref{tab:val_conv}--\\ref{tab:val_class}.",
    size="\\small",
    resize=True,
)

save_numbers(
    valPPIeq=f"{conv['ppi'][2]:.2f}",
    valPPIcons=f"{conv['ppi'][0]:.2f}",
    valPPIml=f"{conv['ppi'][5]:.2f}",
    valSizeEq=f"{conv['hhsize'][2]:.2f}",
    valSizeCons=f"{conv['hhsize'][0]:.2f}",
    valAUCeq=f"{pred[('poor_w', 'Equal-weight (primary)')][0]:.3f}",
    valAUCcons=f"{pred[('poor_w', 'Consumption only')][0]:.3f}",
    valAUCml=f"{pred[('poor_w', 'ML proxy means test')][0]:.3f}",
    valAUCeqBoth=f"{pred[('poor_w', 'Equal-weight (primary)')][2]:.3f}",
    valAUCeqIndia=f"{pred[('poor_w', 'Equal-weight (primary)')][3]:.3f}",
    valDirMed=f"{np.median(dir_r):.3f}",
    valDirFive=f"{np.percentile(dir_r, 5):.3f}",
    valDirFlip=f"{np.median(dir_f):.3f}",
    valDirFlipNF=f"{np.percentile(dir_f, 95):.3f}",
    valAlphaMin=f"{min(v[0] for v in ic.values()):.2f}",
    valAlphaMax=f"{max(v[0] for v in ic.values()):.2f}",
    valPCMin=f"{min(v[3] for v in ic.values()):.2f}",
    valPCMax=f"{max(v[3] for v in ic.values()):.2f}",
    valExclEq=f"{cls[('poor_w', 'Equal-weight (primary)')][2]:.3f}",
    valExclCons=f"{cls[('poor_w', 'Consumption only')][2]:.3f}",
    valKnownEduc=f"{kg['no_educ'][2][1]:.2f}",
    valKnownPPI=f"{kg['ppi_poor'][2][1]:.2f}",
)
print("convergent", {x: [round(v, 2) for v in vals] for x, vals in conv.items()})
print("predictive", {k: tuple(round(x, 3) for x in v) for k, v in pred.items()})
print("known", {g: [(round(d, 2), round(a, 2)) for d, a, _, _ in v] for g, v in kg.items()})
print(
    "robust dirichlet median/5th",
    round(np.median(dir_r), 3),
    round(np.percentile(dir_r, 5), 3),
    "flips",
    round(np.median(dir_f), 3),
)
print("alts", {k: tuple(round(x, 3) for x in v) for k, v in alts.items()})
print("internal", {c: tuple(round(x, 2) for x in v) for c, v in ic.items()})
print("classify", {k: tuple(round(x, 3) for x in v) for k, v in cls.items()})
