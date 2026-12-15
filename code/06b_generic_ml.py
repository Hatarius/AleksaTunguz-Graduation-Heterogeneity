"""Step 06b: generic machine learning inference (Chernozhukov, Demirer, Duflo and
Fernandez-Val), following their Algorithm 1.

For each of N_SPLITS_GATES random splits of villages into an auxiliary half A and a
main half M (balanced within country):
  1. On A, each ML method predicts the untreated outcome B(Z) and the treated outcome;
     the effect proxy S(Z) is the difference. The causal forest gives S(Z) directly.
  2. On M, weighted least squares with weights 1/[e(1-e)] and controls (country
     dummies, B, S) gives:
       BLP:   Y on (D-e) and (D-e)(S - mean S)       -> ATE and heterogeneity loading
       GATES: Y on (D-e) x 1(S in quintile k)        -> sorted group effects
     plus CLAN (top vs bottom quintile characteristics), GATES by predicted poverty
     (groups = quintiles of predicted untreated welfare), and benefit-cost ratios
     by group for consumption.
  3. Each method's performance: Lambda = beta2^2 Var(S) and Lambda-bar = mean gamma_k^2.

Results are aggregated over splits by medians (VEIN): 90% intervals are medians of the
split-level 95% bounds and p-values are twice the median p-value.

Run `python 06b_generic_ml.py tables` to rebuild the tables from saved splits.

Reads:  analysis.pkl, features.json, scores.pkl
Writes: tab_cddf_methods, tab_blp, tab_gates, tab_gates_pov, tab_clan, tab_clan_app,
        tab_cb_gates, fig_gates; cddf_splits.pkl
"""

import json
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import norm
from joblib import Parallel, delayed
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNetCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GroupKFold
from econml.grf import CausalForest
from config import INT, FIG, SEED, OUTCOMES, COST_TOTAL, DISCOUNT, N_SPLITS_GATES, N_JOBS
from utils import gbr, write_table, save_numbers
from plotstyle import plt, save, BLACK, LIGHT, REF

K = 5
ALPHA = 0.05
hh = pd.read_pickle(INT / "analysis.pkl")
F = json.loads((INT / "features.json").read_text())
SC = pd.read_pickle(INT / "scores.pkl")
d = hh[hh["main"] & hh["ident"]].reset_index(drop=True)
d = d.merge(SC[["id", "psi_hh_cons_end", "psi_hh_cons_fup"]], on="id", how="left")
d["e_logit"] = np.log(d["e"] / (1 - d["e"]))
d["cost"] = d["cname"].map(COST_TOTAL) * (1 + DISCOUNT) ** 3
d["pv"] = (
    2 * (1 + DISCOUNT) * 12 * d["psi_hh_cons_end"]
    + (12 + 12 / ((1 + DISCOUNT) * DISCOUNT)) * d["psi_hh_cons_fup"]
)
tc = [f"z_{k}_{r}" for k in ["cons", "asset", "foodsec", "increv"] for r in ["end", "fup"]]
d["welfare"] = d[tc].mean(axis=1)
Zc = F["X"] + ["pov", "f_inc"] + F["W"] + ["e_logit"]
Z = d[Zc].fillna(0).to_numpy(float)
D = d["treatment"].to_numpy(float)
e = d["e"].to_numpy()
w = 1 / (e * (1 - e))
geo = d["geo"].to_numpy()
cl = d["rand_unit"].to_numpy()
CD = pd.get_dummies(d["cname"]).astype(float).to_numpy()
CLAN = [
    "pov",
    "hhsize",
    "f_cons",
    "f_asset",
    "f_foodsec",
    "f_inc",
    "f_sav",
    "f_loan",
    "f_animals",
    "f_biz",
    "f_labor",
    "f_health",
    "f_mental",
    "c_Ghana",
    "c_Honduras",
    "c_Pakistan",
    "c_Peru",
]
CLAN_X = d[CLAN].to_numpy(float)
YS = {k: d[f"z_{k}_fup"].to_numpy() for k in OUTCOMES}
METHODS = ["Elastic net", "Boosting", "Random forest", "Neural net", "Causal forest"]


def make(name, seed):
    """ML method used to build the proxies B(Z) and S(Z)."""
    if name == "Elastic net":
        return make_pipeline(
            StandardScaler(), ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], alphas=30, cv=3, max_iter=5000)
        )
    if name == "Boosting":
        return gbr(seed)
    if name == "Random forest":
        return RandomForestRegressor(
            n_estimators=300, min_samples_leaf=20, max_features=1 / 3, random_state=seed, n_jobs=1
        )
    if name == "Neural net":
        return make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(32, 16), alpha=1.0, early_stopping=True, max_iter=1000, random_state=seed
            ),
        )


def wls_v(y, X, wt, clu):
    """Weighted least squares: coefficients and clustered covariance matrix."""
    Xw = X * wt[:, None]
    XtXi = np.linalg.pinv(X.T @ Xw)
    b = XtXi @ (Xw.T @ y)
    u = (y - X @ b) * wt
    S = pd.DataFrame(X * u[:, None]).groupby(clu).sum().to_numpy()
    G = len(S)
    return b, XtXi @ (S.T @ S) @ XtXi * G / (G - 1)


def quint(v):
    """Quintile (0-4) of v."""
    return pd.qcut(pd.Series(v).rank(method="first"), K, labels=False).to_numpy()


def one_split(s):
    """Run every method on split s; returns a dict of results keyed by (outcome, method)."""
    rng = np.random.default_rng(SEED + s)
    A = np.zeros(len(d), bool)
    for c in d["cname"].unique():  # half of each country's villages go to A
        v = np.unique(geo[d["cname"].to_numpy() == c])
        A |= np.isin(geo, rng.choice(v, len(v) // 2, replace=False))
    M = ~A
    out = {}
    # predicted untreated welfare (for GATES by predicted poverty), trained on controls in A
    okw = A & (D == 0) & ~np.isnan(d["welfare"].to_numpy())
    Bw = gbr(SEED + s).fit(Z[okw], d["welfare"].to_numpy()[okw]).predict(Z)
    qBw = np.full(len(d), -1)
    for c in d["cname"].unique():  # quintiles within country, main half only
        k = M & (d["cname"].to_numpy() == c)
        qBw[k] = quint(Bw[k])
    for kname, Yall in YS.items():
        ok = ~np.isnan(Yall)
        a = A & ok
        m = M & ok
        for meth in METHODS:
            if meth == "Causal forest":
                mu = np.full(len(d), np.nan)
                ia = np.where(a)[0]
                for tr, te in GroupKFold(3).split(ia, groups=geo[ia]):
                    mu[ia[te]] = gbr(SEED + s).fit(Z[ia[tr]], Yall[ia[tr]]).predict(Z[ia[te]])
                cf = CausalForest(
                    n_estimators=500,
                    min_samples_leaf=25,
                    max_samples=0.45,
                    honest=True,
                    inference=False,
                    random_state=SEED + s,
                    n_jobs=1,
                ).fit(Z[a], (D - e)[a], (Yall - mu)[a])
                S = cf.predict(Z).ravel()
                B = gbr(SEED + s).fit(Z[a & (D == 0)], Yall[a & (D == 0)]).predict(Z)
            else:
                B = make(meth, SEED + s).fit(Z[a & (D == 0)], Yall[a & (D == 0)]).predict(Z)
                S = make(meth, SEED + s).fit(Z[a & (D == 1)], Yall[a & (D == 1)]).predict(Z) - B
            if np.std(S[m]) < 1e-8:  # add small noise to a constant proxy, as the paper suggests
                S = S + rng.normal(0, np.std(Yall[ok]) / 20, len(S))
            y = Yall[m]
            dm = (D - e)[m]
            wm = w[m]
            clm = cl[m]
            Sm = S[m]
            ctrl = np.column_stack([CD[m], B[m], Sm])
            # BLP
            b, V = wls_v(y, np.column_stack([ctrl, dm, dm * (Sm - Sm.mean())]), wm, clm)
            blp = (b[-2], np.sqrt(V[-2, -2]), b[-1], np.sqrt(V[-1, -1]))
            # GATES and the top-minus-bottom difference
            g = quint(Sm)
            G = np.column_stack([dm * (g == j) for j in range(K)])
            bg, Vg = wls_v(y, np.column_stack([ctrl, G]), wm, clm)
            gam = bg[-K:]
            Vgam = Vg[-K:, -K:]
            bd, Vd = wls_v(y, np.column_stack([ctrl, dm, G[:, 1:]]), wm, clm)
            sd_g = np.sqrt(np.diag(Vgam))
            corr = Vgam / np.outer(sd_g, sd_g)
            draws = rng.multivariate_normal(np.zeros(K), corr, 4000, method="eigh")
            crit = np.quantile(np.abs(draws).max(1), 1 - ALPHA)
            cmean = [y[(g == j) & (D[m] == 0)].mean() for j in range(K)]
            # within-country versions: country ATEs absorbed, proxy demeaned and grouped by country
            cm_ = d["cname"].to_numpy()[m]
            Sc = Sm - pd.Series(Sm).groupby(cm_).transform("mean").to_numpy()
            DC = CD[m] * dm[:, None]
            bw, Vw = wls_v(y, np.column_stack([ctrl, DC, dm * Sc]), wm, clm)
            gw = np.zeros(len(Sm), int)
            for c in np.unique(cm_):
                gw[cm_ == c] = quint(Sm[cm_ == c])
            bdw, Vdw = wls_v(y, np.column_stack([ctrl, DC] + [dm * (gw == j) for j in range(1, K)]), wm, clm)
            within = dict(het=(bw[-1], np.sqrt(Vw[-1, -1])), diff=(bdw[-1], np.sqrt(Vdw[-1, -1])))
            # CLAN: top versus bottom group
            X5 = CLAN_X[m]
            clan = []
            tb = (g == 0) | (g == K - 1)
            for j in range(len(CLAN)):
                bb, VV = wls_v(
                    X5[tb, j],
                    np.column_stack([np.ones(tb.sum()), (g[tb] == K - 1).astype(float)]),
                    np.ones(tb.sum()),
                    clm[tb],
                )
                clan.append((bb[0], bb[0] + bb[1], bb[1], np.sqrt(VV[1, 1])))
            rec = dict(
                blp=blp,
                gam=gam,
                gse=sd_g,
                crit=crit,
                diff=(bd[-1], np.sqrt(Vd[-1, -1])),
                cmean=cmean,
                clan=clan,
                lam=blp[2] ** 2 * np.var(Sm),
                lambar=np.mean(gam**2),
                within=within,
            )
            # cost-benefit by GATES group (consumption)
            if kname == "cons":
                pv = d["pv"].to_numpy()[m]
                cost = d["cost"].to_numpy()[m]
                cb = []
                for j in range(K):
                    k_ = (g == j) & ~np.isnan(pv)
                    bb, VV = wls_v(pv[k_], np.ones((k_.sum(), 1)), np.ones(k_.sum()), clm[k_])
                    cb.append((bb[0] / cost[k_].mean(), np.sqrt(VV[0, 0]) / cost[k_].mean()))
                rec["cb"] = cb
            out[(kname, meth)] = rec
        # GATES by predicted poverty (method-free): groups = quintiles of predicted untreated welfare
        qb = qBw[m]
        Bout = gbr(SEED + s).fit(Z[a & (D == 0)], Yall[a & (D == 0)]).predict(Z)[m]
        y = Yall[m]
        dm = (D - e)[m]
        G = np.column_stack([dm * (qb == j) for j in range(K)])
        bg, Vg = wls_v(y, np.column_stack([CD[m], Bout, G]), w[m], cl[m])
        bd, Vd = wls_v(y, np.column_stack([CD[m], Bout, dm, G[:, 1:]]), w[m], cl[m])
        rec = dict(
            gam=bg[-K:],
            gse=np.sqrt(np.diag(Vg[-K:, -K:])),
            diff=(bd[-1], np.sqrt(Vd[-1, -1])),
            cmean=[y[(qb == j) & (D[m] == 0)].mean() for j in range(K)],
            pov=[d["pov"].to_numpy()[m][qb == j].mean() for j in range(K)],
        )
        if kname == "cons":
            pv = d["pv"].to_numpy()[m]
            cost = d["cost"].to_numpy()[m]
            cb = []
            for j in range(K):
                k_ = (qb == j) & ~np.isnan(pv)
                bb, VV = wls_v(pv[k_], np.ones((k_.sum(), 1)), np.ones(k_.sum()), cl[m][k_])
                cb.append((bb[0] / cost[k_].mean(), np.sqrt(VV[0, 0]) / cost[k_].mean()))
            rec["cb"] = cb
        out[(kname, "Predicted poverty")] = rec
    return out


# %% Run the splits in parallel (or reload them)
if len(sys.argv) > 1 and sys.argv[1] == "tables" and (INT / "cddf_splits.pkl").exists():
    RES = pd.read_pickle(INT / "cddf_splits.pkl")
else:
    t0 = time.time()
    RES = Parallel(n_jobs=N_JOBS, verbose=5)(delayed(one_split)(s) for s in range(N_SPLITS_GATES))
    pd.to_pickle(RES, INT / "cddf_splits.pkl")
    print(f"{N_SPLITS_GATES} splits in {(time.time() - t0) / 60:.1f} minutes")

# %% Aggregate over splits (VEIN)
z = norm.ppf(1 - ALPHA / 2)


def vein(est, se):
    """Median estimate, median bounds and adjusted p-value over splits."""
    est, se = np.asarray(est), np.asarray(se)
    p = 2 * (1 - norm.cdf(np.abs(est / se)))
    return dict(
        est=np.median(est),
        lo=np.median(est - z * se),
        hi=np.median(est + z * se),
        p=min(1.0, 2 * np.median(p)),
    )


def cell(v, dg=3):
    """Median estimate with stars."""
    s = f"{v['est']:.{dg}f}".replace("-", "$-$")
    return s + ("***" if v["p"] < 0.01 else "**" if v["p"] < 0.05 else "*" if v["p"] < 0.10 else "")


def ci(v, dg=3):
    """Median interval as text."""
    return f"({v['lo']:.{dg}f}, {v['hi']:.{dg}f})".replace("-", "$-$")


agg, best = {}, {}
for k in OUTCOMES:
    for meth in METHODS + ["Predicted poverty"]:
        R = [r[(k, meth)] for r in RES]
        a = {}
        if meth != "Predicted poverty":
            a["ate"] = vein([r["blp"][0] for r in R], [r["blp"][1] for r in R])
            a["het"] = vein([r["blp"][2] for r in R], [r["blp"][3] for r in R])
            a["lam"] = np.median([r["lam"] for r in R])
            a["lambar"] = np.median([r["lambar"] for r in R])
            a["hetw"] = vein([r["within"]["het"][0] for r in R], [r["within"]["het"][1] for r in R])
            a["diffw"] = vein([r["within"]["diff"][0] for r in R], [r["within"]["diff"][1] for r in R])
            a["band"] = (
                np.median([r["gam"] - r["crit"] * r["gse"] for r in R], axis=0),
                np.median([r["gam"] + r["crit"] * r["gse"] for r in R], axis=0),
            )
            a["clan"] = [
                dict(
                    bot=np.median([r["clan"][j][0] for r in R]),
                    top=np.median([r["clan"][j][1] for r in R]),
                    dif=vein([r["clan"][j][2] for r in R], [r["clan"][j][3] for r in R]),
                )
                for j in range(len(CLAN))
            ]
        else:
            a["pov"] = np.median([r["pov"] for r in R], axis=0)
        a["gam"] = [vein([r["gam"][j] for r in R], [r["gse"][j] for r in R]) for j in range(K)]
        a["diff"] = vein([r["diff"][0] for r in R], [r["diff"][1] for r in R])
        a["cmean"] = np.median([r["cmean"] for r in R], axis=0)
        if k == "cons":
            a["cb"] = [vein([r["cb"][j][0] for r in R], [r["cb"][j][1] for r in R]) for j in range(K)]
        agg[(k, meth)] = a
    best[k] = max(METHODS, key=lambda mm: agg[(k, mm)]["lam"])
    best[(k, "gates")] = max(METHODS, key=lambda mm: agg[(k, mm)]["lambar"])

# %% Tables
rows = []
for k, lab in OUTCOMES.items():
    rows.append(f"{lab} & " + " & ".join(f"{agg[(k, mm)]['lam']:.4f}" for mm in METHODS) + f" & {best[k]}")
    rows.append(
        f" & " + " & ".join(f"{agg[(k, mm)]['lambar']:.4f}" for mm in METHODS) + f" & {best[(k, 'gates')]}"
    )
write_table(
    "tab_cddf_methods",
    "Comparing the ML proxies: share of effect variation each captures (endline 2)",
    "tab:cddf_methods",
    "l" + "r" * len(METHODS) + "l",
    [" & " + " & ".join(METHODS) + " & Best"],
    rows,
    f"Medians over {N_SPLITS_GATES} splits. First row per outcome: $\\Lambda=\\hat\\beta_2^2\\,\\widehat{{\\mathrm{{Var}}}}(S)$ (BLP "
    "criterion); second row: $\\bar\\Lambda=\\frac{1}{5}\\sum_k\\hat\\gamma_k^2$ (GATES criterion). Larger is better. Elastic net, "
    "boosting, random forest and the neural net form $S$ as the difference between models fit to treated and to control households "
    "in the auxiliary half; the causal forest is an honest generalized random forest. Results below use the method with the largest $\\Lambda$.",
    resize=True,
)

rows = []
for k, lab in OUTCOMES.items():
    a = agg[(k, best[k])]
    rows.append(
        f"{lab} & {best[k]} & {cell(a['ate'])} & {cell(a['het'])} & {a['het']['p']:.3f} & {cell(a['diff'])} & {a['diff']['p']:.3f} & {cell(a['hetw'])} & {cell(a['diffw'])}"
    )
    rows.append(
        f" & & {ci(a['ate'])} & {ci(a['het'])} & & {ci(a['diff'])} & & {ci(a['hetw'])} & {ci(a['diffw'])}"
    )
write_table(
    "tab_blp",
    "Is there heterogeneity the ML proxies can detect? Best linear predictor and GATES difference (endline 2)",
    "tab:blp",
    "llrrrrrrr",
    [
        " & & & \\multicolumn{4}{c}{Pooled} & \\multicolumn{2}{c}{Within country}",
        "\\cmidrule(lr){4-7}\\cmidrule(lr){8-9}",
        " & Proxy & ATE ($\\beta_1$) & BLP slope ($\\beta_2$) & $p$ & $\\gamma_5-\\gamma_1$ & $p$ & BLP slope ($\\beta_2$) & $\\gamma_5-\\gamma_1$",
    ],
    rows,
    f"Experimental sample; {N_SPLITS_GATES} splits of villages into halves balanced by country. Medians over splits; 90\\% intervals "
    "in parentheses; $p$-values are twice the median $p$-value. BLP slope $\\beta_2=1$: the proxy predicts effects perfectly; $0$: no "
    'detectable heterogeneity. "Within country" compares households only within the same country. * $p<0.10$, ** $p<0.05$, *** $p<0.01$.',
    resize=True,
)


def gates_rows(keys):
    """Table rows for GATES: estimates, intervals and control means."""
    rows = []
    for k, meth, lab in keys:
        a = agg[(k, meth)]
        rows.append(f"{lab} & " + " & ".join(cell(g) for g in a["gam"]) + f" & {cell(a['diff'])}")
        rows.append(" & " + " & ".join(ci(g) for g in a["gam"]) + f" & {ci(a['diff'])}")
        rows.append(
            "\\quad Control mean & " + " & ".join(f"{c:.3f}".replace("-", "$-$") for c in a["cmean"]) + " & "
        )
    return rows


rows = gates_rows([(k, best[k], f"{lab} ({best[k].lower()})") for k, lab in OUTCOMES.items()])
write_table(
    "tab_gates",
    "Sorted group average treatment effects by predicted impact quintile (endline 2)",
    "tab:gates",
    "lrrrrrr",
    [" & G1 (least affected) & G2 & G3 & G4 & G5 (most affected) & G5 $-$ G1"],
    rows,
    'As Table \\ref{tab:blp}. Groups are quintiles of the effect proxy $S(Z)$ in the main half. "Control mean" is the median over '
    "splits of the mean outcome among control households in each group (control SD), showing where each group starts without the program. "
    "90\\% intervals in parentheses. * $p<0.10$, ** $p<0.05$, *** $p<0.01$ (adjusted).",
    resize=True,
    size="\\footnotesize",
)

rows = []
for k, lab in OUTCOMES.items():
    a = agg[(k, "Predicted poverty")]
    rows.append(f"{lab} & " + " & ".join(cell(g) for g in a["gam"]) + f" & {cell(a['diff'])}")
    rows.append(" & " + " & ".join(ci(g) for g in a["gam"]) + f" & {ci(a['diff'])}")
pv_ = agg[("cons", "Predicted poverty")]["pov"]
rows += ["\\midrule", "Mean equal-weight index in the group & " + " & ".join(f"{v:.2f}" for v in pv_) + " & "]
write_table(
    "tab_gates_pov",
    "Group effects by ML-predicted poverty (predicted untreated welfare quintile, endline 2)",
    "tab:gates_pov",
    "lrrrrrr",
    [" & Q1 (poorest predicted) & Q2 & Q3 & Q4 & Q5 (least poor) & Q5 $-$ Q1"],
    rows,
    f"Experimental sample, {N_SPLITS_GATES} village splits. In each split, boosting trained on control households in one half predicts "
    "later welfare from baseline variables; households in the other half are grouped by quintile of the prediction within country. "
    "Medians over splits, 90\\% intervals in parentheses. * $p<0.10$, ** $p<0.05$, *** $p<0.01$.",
    resize=True,
    size="\\footnotesize",
)

CL = {
    "pov": "Poverty index (0 = poorest)",
    "hhsize": "Household size",
    "f_cons": "Consumption pc",
    "f_asset": "Asset index",
    "f_foodsec": "Food security",
    "f_inc": "Total income",
    "f_sav": "Savings",
    "f_loan": "Loans",
    "f_animals": "Livestock revenue",
    "f_biz": "Business income",
    "f_labor": "Paid labour income",
    "f_health": "Physical health (respondent)",
    "f_mental": "Mental health (respondent)",
    "c_Ghana": "Share Ghana",
    "c_Honduras": "Share Honduras",
    "c_Pakistan": "Share Pakistan",
    "c_Peru": "Share Peru",
}


def clan_table(name, label, pair, note):
    """CLAN table for two outcomes."""
    rows = []
    for j, v in enumerate(CLAN):
        cells = []
        for k in pair:
            c = agg[(k, best[k])]["clan"][j]
            cells += [f"{c['bot']:.2f}", f"{c['top']:.2f}", cell(c["dif"], 3)]
        rows.append(f"{CL[v]} & " + " & ".join(cells))
    hdr = " & ".join(f"\\multicolumn{{3}}{{c}}{{{OUTCOMES[k]} ({best[k].lower()})}}" for k in pair)
    write_table(
        name,
        label,
        f'tab:{name.replace("tab_", "")}',
        "lrrrrrr",
        [
            " & " + hdr,
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
            " & Least affected & Most affected & Difference & Least affected & Most affected & Difference",
        ],
        rows,
        note
        + " Bottom and top quintile of the effect proxy in the main half; medians over splits. Baseline variables are "
        "within-country percentiles unless stated. Differences from regressions with standard errors clustered at the randomization "
        "unit; adjusted $p$-values: * $p<0.10$, ** $p<0.05$, *** $p<0.01$. Ethiopia is the omitted country.",
        resize=True,
    )


clan_table(
    "tab_clan",
    "Who gains most where heterogeneity is detected? Classification analysis (CLAN, endline 2)",
    ["asset", "fin"],
    "Assets and financial inclusion, the two outcomes with significant heterogeneity in Table \\ref{tab:blp}.",
)
clan_table(
    "tab_clan_app",
    "Classification analysis for consumption and income (endline 2)",
    ["cons", "increv"],
    "Consumption and income, where the BLP does not detect heterogeneity; shown for completeness.",
)

rows = []
for lab, meth in [
    (f'By predicted impact ({best["cons"].lower()})', best["cons"]),
    ("By predicted poverty", "Predicted poverty"),
]:
    a = agg[("cons", meth)]
    rows.append(f"{lab} & " + " & ".join(cell(c, 2) for c in a["cb"]))
    rows.append(" & " + " & ".join(ci(c, 2) for c in a["cb"]))
write_table(
    "tab_cb_gates",
    "Benefit-cost ratios by group: targeting by predicted impact versus predicted poverty",
    "tab:cb_gates",
    "lrrrrr",
    [" & Q1 & Q2 & Q3 & Q4 & Q5"],
    rows,
    "Consumption-based benefit-cost ratio (method of Table \\ref{tab:cb}) in each quintile, in the spirit of Table 6 of Chernozhukov "
    "et al. First row: quintiles of the consumption effect proxy (Q1 least affected). Second row: quintiles of predicted untreated "
    "welfare (Q1 poorest). Household benefits use the doubly robust scores of Step 5; medians over splits with 90\\% intervals. "
    "Stars test a ratio of zero.",
    resize=True,
)

# %% Figure: GATES with joint bands, and numbers for the text
fig, ax = plt.subplots(1, 5, figsize=(7.8, 2.5), sharey=True)
for j, (k, lab) in enumerate(OUTCOMES.items()):
    a = agg[(k, best[k])]
    est = np.array([g["est"] for g in a["gam"]])
    lo, hi = np.sort(a["band"][0]), np.sort(a["band"][1])  # rearranged to be monotone
    ax[j].fill_between(range(1, 6), lo, hi, color=LIGHT, alpha=0.7, lw=0, label="90% joint band")
    ax[j].plot(range(1, 6), np.sort(est), marker="o", color=BLACK, ms=4, label="GATES")
    ax[j].axhline(a["ate"]["est"], color=BLACK, ls="--", lw=0.8, label="ATE")
    ax[j].axhline(0, color=REF, lw=0.6)
    ax[j].set_xticks(range(1, 6), ["G1", "G2", "G3", "G4", "G5"])
    ax[j].set_title(f"{lab}\n({best[k].lower()})", fontsize=8)
ax[0].set_ylabel("Effect (control SD)")
ax[0].legend(fontsize=6, loc="upper left")
save(fig, FIG / "fig_gates.pdf")

for k in OUTCOMES:
    a = agg[(k, best[k])]
    Kk = k.capitalize()
    pp = agg[(k, "Predicted poverty")]
    save_numbers(
        **{
            f"hetW{Kk}": f"{a['hetw']['est']:.2f}",
            f"hetW{Kk}P": f"{a['hetw']['p']:.3f}",
            f"gDiffW{Kk}": f"{a['diffw']['est']:.3f}",
            f"gDiffW{Kk}P": f"{a['diffw']['p']:.3f}",
        }
    )
    save_numbers(
        **{
            f"bestML{Kk}": best[k],
            f"het{Kk}": f"{a['het']['est']:.2f}",
            f"het{Kk}Lo": f"{a['het']['lo']:.2f}",
            f"het{Kk}Hi": f"{a['het']['hi']:.2f}",
            f"het{Kk}P": f"{a['het']['p']:.3f}",
            f"gDiff{Kk}": f"{a['diff']['est']:.3f}",
            f"gDiff{Kk}P": f"{a['diff']['p']:.3f}",
            f"gtOne{Kk}": f"{a['gam'][0]['est']:.3f}",
            f"gtFive{Kk}": f"{a['gam'][4]['est']:.3f}",
            f"ppDiff{Kk}": f"{pp['diff']['est']:.3f}",
            f"ppDiff{Kk}P": f"{pp['diff']['p']:.3f}",
            f"ppOne{Kk}": f"{pp['gam'][0]['est']:.3f}",
            f"ppFive{Kk}": f"{pp['gam'][4]['est']:.3f}",
            f"cmOne{Kk}": f"{a['cmean'][0]:.3f}",
            f"cmFive{Kk}": f"{a['cmean'][4]:.3f}",
        }
    )
cbI = agg[("cons", best["cons"])]["cb"]
cbP = agg[("cons", "Predicted poverty")]["cb"]
save_numbers(
    cbgOne=f"{cbI[0]['est']:.2f}",
    cbgFive=f"{cbI[4]['est']:.2f}",
    cbpOne=f"{cbP[0]['est']:.2f}",
    cbpFive=f"{cbP[4]['est']:.2f}",
    nSplits=str(N_SPLITS_GATES),
)
j0, j1 = CLAN.index("pov"), CLAN.index("hhsize")
for k in OUTCOMES:
    c_ = agg[(k, best[k])]["clan"]
    Kk = k.capitalize()
    save_numbers(
        **{
            f"clanPov{Kk}Top": f"{c_[j0]['top']:.2f}",
            f"clanPov{Kk}Bot": f"{c_[j0]['bot']:.2f}",
            f"clanPov{Kk}P": f"{c_[j0]['dif']['p']:.3f}",
            f"clanSize{Kk}Top": f"{c_[j1]['top']:.1f}",
            f"clanSize{Kk}Bot": f"{c_[j1]['bot']:.1f}",
            f"clanSize{Kk}P": f"{c_[j1]['dif']['p']:.3f}",
        }
    )
for k in ["asset", "fin"]:
    c_ = agg[(k, best[k])]["clan"]
    print(
        k,
        "CLAN",
        {
            CLAN[j]: (round(c_[j]["bot"], 2), round(c_[j]["top"], 2), round(c_[j]["dif"]["p"], 3))
            for j in range(len(CLAN))
        },
    )
for k in OUTCOMES:
    a = agg[(k, best[k])]
    pp = agg[(k, "Predicted poverty")]
    print(
        f"{k:8s} best {best[k]:13s} (GATES best {best[(k, 'gates')]}) | ATE {a['ate']['est']:.3f} HET {a['het']['est']:.2f} "
        f"[{a['het']['lo']:.2f},{a['het']['hi']:.2f}] p={a['het']['p']:.3f} | G {[round(g['est'], 3) for g in a['gam']]} diff p={a['diff']['p']:.3f} "
        f"| within: het {a['hetw']['est']:.2f} p={a['hetw']['p']:.3f} diff {a['diffw']['est']:.3f} p={a['diffw']['p']:.3f} "
        f"| predicted poverty G {[round(g['est'], 3) for g in pp['gam']]} diff {pp['diff']['est']:.3f} p={pp['diff']['p']:.3f}"
    )
print("lambda", {k: {mm: round(agg[(k, mm)]["lam"], 5) for mm in METHODS} for k in OUTCOMES})
print(
    "CB by impact",
    [round(c["est"], 2) for c in cbI],
    "by predicted poverty",
    [round(c["est"], 2) for c in cbP],
)
