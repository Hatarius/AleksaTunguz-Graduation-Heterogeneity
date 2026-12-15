"""Step 04: Benchmark Exercise.

Breaks the randomization on purpose and checks which observational estimators
recover the experimental effect. Following Recipe B, each household in the
experimental sample is kept with probability

    p_keep = 1 / (1 + exp(-gamma * (2D - 1) * S))

where S is standardized baseline consumption per person. Treated households with
high S and control households with low S are kept more often, so the naive
comparison is biased upward. The estimators are then run on the biased sample,
with and without access to S.

Reads:  analysis.pkl, features.json, benchmark.json (from step 02)
Writes: tab_benchmark, tab_bench_balance, fig_overlap; bench_results.json
"""

import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression, LinearRegression, LassoCV, LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from econml.dml import LinearDML, CausalForestDML
from dowhy import CausalModel
from config import INT, FIG, SEED, N_BOOT, BENCH_GAMMA, PRIMARY
from utils import cl_mean, gbr, gbc, write_table, save_numbers, cluster_boot_idx
from plotstyle import plt, save, ACCENT

hh = pd.read_pickle(INT / "analysis.pkl")
F = json.loads((INT / "features.json").read_text())
B = json.loads((INT / "benchmark.json").read_text())
ex = hh[hh["main"] & hh["ident"] & hh[PRIMARY].notna()].reset_index(drop=True)
ex["Y"] = ex[PRIMARY]

# %% 1. Build the biased sample
S = (ex[F["S"]] - ex[F["S"]].mean()) / ex[F["S"]].std()
rng = np.random.default_rng(SEED)
p_keep = 1 / (1 + np.exp(-BENCH_GAMMA * (2 * ex["treatment"] - 1) * S))
keep = rng.uniform(size=len(ex)) < p_keep
bs = ex[keep].reset_index(drop=True)
bs["S"] = S[keep].to_numpy()
logit_S = LogisticRegression(C=1e6).fit(bs[["S"]], bs["treatment"]).coef_[0, 0]
print(f"kept {keep.sum()} of {len(ex)} ({keep.mean():.2f}); logit coefficient on S {logit_S:.2f}")
print(
    "mean S treated/control in biased sample:",
    bs.groupby("treatment")["S"].mean().round(3).to_dict(),
    "| mean S overall: full",
    round(S.mean(), 3),
    "biased",
    round(bs["S"].mean(), 3),
)

# covariates available to the adjustment methods: baseline features, S and the design propensity
Xcols = F["X"] + ([F["S"]] if F["S"] not in F["X"] else [])
bs["e_logit"] = np.log(bs["e"] / (1 - bs["e"]))
Xcols = Xcols + ["e_logit"]
noS = [c for c in Xcols if c not in F["S_drop"] + [F["S"]]]
Y = bs["Y"].to_numpy()
D = bs["treatment"].to_numpy()
grp = bs["geo"].to_numpy()
cl = bs["rand_unit"].to_numpy()


# %% 2. Estimators
def naive(d):
    """Difference in means."""
    return d.loc[d.treatment == 1, "Y"].mean() - d.loc[d.treatment == 0, "Y"].mean()


def logit_ps(d, cols):
    """Logistic propensity score."""
    mdl = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    return mdl.fit(d[cols], d["treatment"]).predict_proba(d[cols])[:, 1]


def ipw(d, cols):
    """Normalized (Hajek) inverse probability weighting."""
    ps = np.clip(logit_ps(d, cols), 0.01, 0.99)
    t = d["treatment"].to_numpy()
    y = d["Y"].to_numpy()
    w1, w0 = t / ps, (1 - t) / (1 - ps)
    return (w1 * y).sum() / w1.sum() - (w0 * y).sum() / w0.sum(), ps


def boot_ci(fn, d, n=N_BOOT):
    """95% cluster-bootstrap percentile interval."""
    vals = [fn(d.iloc[ix]) for ix in cluster_boot_idx(d["rand_unit"], n, SEED)]
    return np.percentile(vals, [2.5, 97.5])


def aipw(d, cols, kind):
    """Cross-fitted AIPW with an estimated propensity score.
    kind='linear': logistic and OLS nuisances; kind='gbm': gradient boosting."""
    Xm = d[cols].to_numpy(float)
    t = d["treatment"].to_numpy()
    y = d["Y"].to_numpy()
    mu0 = np.zeros(len(d))
    mu1 = mu0.copy()
    ps = mu0.copy()
    for tr, te in GroupKFold(5).split(Xm, groups=d["geo"]):
        if kind == "linear":
            pm = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
            om0, om1 = LinearRegression(), LinearRegression()
        else:
            pm, om0, om1 = gbc(), gbr(), gbr()
        ps[te] = pm.fit(Xm[tr], t[tr]).predict_proba(Xm[te])[:, 1]
        a, b = tr[t[tr] == 0], tr[t[tr] == 1]
        mu0[te] = om0.fit(Xm[a], y[a]).predict(Xm[te])
        mu1[te] = om1.fit(Xm[b], y[b]).predict(Xm[te])
    ps = np.clip(ps, 0.01, 0.99)
    psi = mu1 - mu0 + t * (y - mu1) / ps - (1 - t) * (y - mu0) / (1 - ps)
    est, se = cl_mean(psi, d["rand_unit"])
    return est, est - 1.96 * se, est + 1.96 * se


def dml(d, cols, kind):
    """Partially linear DML (EconML LinearDML) for the ATE."""
    W = d[cols].to_numpy(float)
    if kind == "linear":
        my = make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=SEED, max_iter=20000))
        mt = make_pipeline(StandardScaler(), LogisticRegressionCV(cv=5, max_iter=2000))
    else:
        my, mt = gbr(), gbc()
    est = LinearDML(model_y=my, model_t=mt, discrete_treatment=True, cv=5, random_state=SEED)
    est.fit(d["Y"].to_numpy(), d["treatment"].to_numpy(), X=None, W=W, groups=d["geo"].to_numpy())
    lo, hi = est.ate_interval(alpha=0.05)
    return float(est.ate()), float(np.ravel(lo)[0]), float(np.ravel(hi)[0])


def cforest(d, cols):
    """Causal forest ATE (EconML CausalForestDML)."""
    Xh = d[[c for c in F["X"] if c in cols]].to_numpy(float)
    W = d[[c for c in cols if c not in F["X"]]].to_numpy(float)
    est = CausalForestDML(
        model_y=gbr(),
        model_t=gbc(),
        discrete_treatment=True,
        cv=5,
        n_estimators=1000,
        min_samples_leaf=20,
        max_samples=0.45,
        honest=True,
        inference=True,
        random_state=SEED,
    )
    est.fit(d["Y"].to_numpy(), d["treatment"].to_numpy(), X=Xh, W=W, groups=d["geo"].to_numpy())
    a, s = float(np.ravel(est.ate_)[0]), float(np.ravel(est.ate_stderr_)[0])
    return a, a - 1.96 * s, a + 1.96 * s


# %% 3. Run every estimator on the biased sample
res = []


def add(name, est, lo, hi, n, s_in, sample="Biased"):
    res.append(dict(name=name, est=est, lo=lo, hi=hi, n=n, s=s_in, sample=sample))
    print(f"{name:45s} {est:7.3f}  [{lo:.3f}, {hi:.3f}]")


add("Experimental benchmark $\\hat\\tau_{RCT}$", B["tau"], B["lo"], B["hi"], B["n"], "--", "Experimental")
nv = naive(bs)
lo, hi = boot_ci(naive, bs)
add("Naive difference in means", nv, lo, hi, len(bs), "No")
ip, ps_hat = ipw(bs, Xcols)
lo, hi = boot_ci(lambda d: ipw(d, Xcols)[0], bs)
add("IPW (logistic propensity)", ip, lo, hi, len(bs), "Yes")
add("Doubly robust, linear nuisances", *aipw(bs, Xcols, "linear"), len(bs), "Yes")
add("Doubly robust, gradient boosting nuisances", *aipw(bs, Xcols, "gbm"), len(bs), "Yes")
add("Doubly robust, gradient boosting, S hidden", *aipw(bs, noS, "gbm"), len(bs), "No")
add("Linear DML (Lasso and logistic nuisances)", *dml(bs, Xcols, "linear"), len(bs), "Yes")
add("Non-linear DML (gradient boosting nuisances)", *dml(bs, Xcols, "gbm"), len(bs), "Yes")
add("Causal forest (ATE)", *cforest(bs, Xcols), len(bs), "Yes")

# DoWhy: back-door adjustment for S and baseline covariates
dw_cols = [
    "S",
    "hhsize",
    "f_food",
    "f_prod",
    "f_hhasset",
    "f_loan",
    "f_health",
    "c_Ghana",
    "c_Honduras",
    "c_Pakistan",
    "c_Peru",
    "e_logit",
]
dwd = bs[["Y", "treatment"] + dw_cols].copy()
dwd["treatment"] = dwd["treatment"].astype(bool)
cm = CausalModel(data=dwd, treatment="treatment", outcome="Y", common_causes=dw_cols)
estimand = cm.identify_effect(proceed_when_unidentifiable=True)
dw = cm.estimate_effect(estimand, method_name="backdoor.linear_regression", confidence_intervals=True)
dlo, dhi = np.ravel(dw.get_confidence_intervals())[:2]
add("DoWhy backdoor (linear regression)", float(dw.value), float(dlo), float(dhi), len(bs), "Yes")
(INT / "dowhy_estimand.txt").write_text(str(estimand))

# rerun the best method (smallest gap with S available) with S hidden
cand = [r for r in res[2:] if r["s"] == "Yes" and "DoWhy" not in r["name"]]
best = min(cand, key=lambda r: abs(r["est"] - B["tau"]))
print("best method:", best["name"])
if "gradient boosting nuisances" in best["name"] and "Doubly" in best["name"]:
    best_hidden = res[5]
else:
    nm = best["name"]
    if nm.startswith("IPW"):
        e_, _ = ipw(bs, noS)
        lo, hi = boot_ci(lambda d: ipw(d, noS)[0], bs)
        out = (e_, lo, hi)
    elif nm.startswith("Doubly robust, linear"):
        out = aipw(bs, noS, "linear")
    elif nm.startswith("Linear DML"):
        out = dml(bs, noS, "linear")
    elif nm.startswith("Non-linear DML"):
        out = dml(bs, noS, "gbm")
    else:
        out = cforest(bs, noS)
    add(f'Best method ({nm.split(" (")[0]}), S hidden', *out, len(bs), "No")

# %% 4. Results table
rows = []
for r in res:
    gap = r["est"] - B["tau"]
    rows.append(
        f"{r['name']} & {r['est']:.3f} & [{r['lo']:.3f}, {r['hi']:.3f}] & {r['hi']-r['lo']:.3f} & "
        f"{'--' if r['sample']=='Experimental' else f'{gap:.3f}'} & {r['sample']} & {r['n']:,} & {r['s']}".replace(
            "-", "$-$"
        )
        .replace("$-$$-$", "--")
        .replace("Non$-$linear", "Non-linear")
    )
    if r is res[0]:
        rows.append("\\midrule")
write_table(
    "tab_benchmark",
    "Benchmark Exercise: recovering the experimental effect from a deliberately biased sample",
    "tab:benchmark",
    "lrcrrlrc",
    [" & Estimate & 95\\% CI & CI width & Gap & Sample & $N$ & $S$ included"],
    rows,
    f"Outcome: consumption per person at endline 2 (control SD). Benchmark: ANCOVA on the experimental sample. Biased sample: "
    f"Recipe B keep-rule with $S$ = baseline consumption per person, $\\gamma={BENCH_GAMMA}$, seed {SEED}. Hidden-$S$ rows drop $S$ "
    "and food consumption per person. Cross-fitting uses five village-grouped folds. Gap: estimate minus benchmark.",
    resize=True,
)

# %% 5. Overlap figure and balance before/after weighting
fig, ax = plt.subplots(figsize=(4.6, 2.9))
bins = np.linspace(0, 1, 41)
ax.hist(ps_hat[D == 0], bins=bins, alpha=0.55, color=ACCENT[0], label="Control", density=True)
ax.hist(
    ps_hat[D == 1],
    bins=bins,
    alpha=0.55,
    color=ACCENT[1],
    label="Treated",
    density=True,
    hatch="///",
    edgecolor=ACCENT[1],
    linewidth=0,
)
ax.set_xlabel("Estimated propensity score (biased sample)")
ax.set_ylabel("Density")
ax.legend()
save(fig, FIG / "fig_overlap.pdf")

w = np.where(D == 1, 1 / np.clip(ps_hat, 0.01, 0.99), 1 / (1 - np.clip(ps_hat, 0.01, 0.99)))


def smd(v, wt):
    """Weighted standardized mean difference, treated minus control."""
    a, b = v[D == 1], v[D == 0]
    wa, wb = wt[D == 1], wt[D == 0]
    ma, mb = np.average(a, weights=wa), np.average(b, weights=wb)
    sd = np.sqrt((a.var() + b.var()) / 2)
    return (ma - mb) / sd if sd > 0 else 0


bal_vars = [
    "S",
    "f_cons",
    "f_asset",
    "f_foodsec",
    "hhsize",
    "f_hhasset",
    "f_animals",
    "f_loan",
    "f_health",
    "c_Ghana",
    "c_Pakistan",
    "c_Peru",
]
lab = dict(F["labels"], S="$S$: consumption pc (standardized)")
rows = []
for v in bal_vars:
    x = bs[v].to_numpy(float)
    rows.append(f"{lab[v]} & {smd(x, np.ones_like(x)):.3f} & {smd(x, w):.3f}".replace("-", "$-$"))
xS = S.to_numpy()
full_smd = (xS[ex.treatment == 1].mean() - xS[ex.treatment == 0].mean()) / np.sqrt(
    (xS[ex.treatment == 1].var() + xS[ex.treatment == 0].var()) / 2
)
write_table(
    "tab_bench_balance",
    "Covariate balance in the biased sample before and after inverse-probability weighting",
    "tab:benchbal",
    "lrr",
    [" & Unweighted & IPW-weighted"],
    rows,
    f"Standardized mean differences, treated minus control, in the biased sample ($N={len(bs):,}$). In the full "
    f"experimental sample the standardized difference in $S$ is {full_smd:.3f}.",
)

g = {r["name"]: r for r in res}
dr = g["Doubly robust, gradient boosting nuisances"]
drh = g["Doubly robust, gradient boosting, S hidden"]
save_numbers(
    benchGamma=str(BENCH_GAMMA),
    benchKept=f"{keep.sum():,}",
    benchShare=f"{keep.mean():.2f}",
    benchLogitS=f"{logit_S:.2f}",
    benchNaive=f"{nv:.3f}",
    benchNaiveGap=f"{nv-B['tau']:.3f}",
    benchIPW=f"{ip:.3f}",
    benchDR=f"{dr['est']:.3f}",
    benchDRhidden=f"{drh['est']:.3f}",
    benchSmdS=f"{smd(bs['S'].to_numpy(), np.ones(len(bs))):.2f}",
    benchSmdSw=f"{smd(bs['S'].to_numpy(), w):.2f}",
    benchBest=best["name"].split(" (")[0],
    benchDoWhy=f"{dw.value:.3f}",
    benchSeed=str(SEED),
    benchDRlin=f"{g['Doubly robust, linear nuisances']['est']:.3f}",
    benchLDML=f"{g['Linear DML (Lasso and logistic nuisances)']['est']:.3f}",
    benchNLDML=f"{g['Non-linear DML (gradient boosting nuisances)']['est']:.3f}",
    benchCF=f"{g['Causal forest (ATE)']['est']:.3f}",
    benchBestHidden=f"{[r for r in res if r['name'].startswith('Best method')][0]['est']:.3f}",
)
(INT / "bench_results.json").write_text(json.dumps(res, indent=1))
