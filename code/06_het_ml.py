"""Step 06: Level 1, data-driven heterogeneity.

Asks whether anything predicts who gains, without choosing the variable in advance.
Run for consumption and for income and revenues at endline 2.

(a) S-, T-, X- and DR-learners, LinearDML and a causal forest, with out-of-fold CATEs,
    calibration against the doubly robust scores, and cumulative gain curves.
(b) A causal forest on the full experimental sample: effects by quintile and importance.
(c) Variable-by-variable tests: the doubly robust scores regressed on each candidate,
    first for theory-driven candidates, then for every baseline variable (BH q-values).
BLP, GATES and CLAN are in step 06b.

Reads:  analysis.pkl, features.json, scores.pkl
Writes: tab_meta, tab_theory, tab_allvars, fig_cf, fig_cate, fig_gain; varimp.json
"""

import json
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.model_selection import GroupKFold
from econml.metalearners import SLearner, TLearner, XLearner
from econml.dml import LinearDML, CausalForestDML
from statsmodels.stats.multitest import multipletests
from config import INT, FIG, SEED, N_FOLDS, OUTCOMES
from utils import gbr, gbc, cl_mean, proj, write_table, save_numbers, fmt, fse
from plotstyle import plt, save, ACCENT, LINES, BLACK, GREY, REF

hh = pd.read_pickle(INT / "analysis.pkl")
F = json.loads((INT / "features.json").read_text())
L = dict(F["labels"])
SC = pd.read_pickle(INT / "scores.pkl")
base = hh[hh["main"] & hh["ident"]].reset_index(drop=True)
base["e_logit"] = np.log(base["e"] / (1 - base["e"]))
Xc = F["X"] + ["pov"]
Wc = F["W"] + ["e_logit"]
RUN = {"cons": "Consumption", "increv": "Income and revenues"}
K = 4
num = lambda x, dg=3: f"{x:.{dg}f}".replace("-", "$-$")

# %% (a) and (b): meta-learners and the causal forest
meta_out, cf_out = {}, {}
for k, klab in RUN.items():
    y = f"z_{k}_fup"
    d = base[base[y].notna()].reset_index(drop=True)
    d = d.merge(SC[["id", f"psi_{k}_fup"]], on="id", how="left")
    X = d[Xc].to_numpy(float)
    W = d[Wc].fillna(0).to_numpy(float)
    XW = np.hstack([X, W])
    Y = d[y].to_numpy()
    D = d["treatment"].to_numpy()
    e = d["e"].to_numpy()
    grp = d["geo"].to_numpy()
    cl = d["rand_unit"].to_numpy()
    psi = d[f"psi_{k}_fup"].to_numpy()
    folds = list(GroupKFold(N_FOLDS).split(X, groups=grp))
    ate, ate_se = cl_mean(psi, cl)

    # (a) meta-learners, out-of-fold CATEs
    def oof(fn):
        """Out-of-fold predictions: fn(train_idx, test_idx) returns CATEs for the test rows."""
        out = np.full(len(d), np.nan)
        for tr, te in folds:
            out[te] = fn(tr, te)
        return out

    cate = {
        "S-learner": oof(
            lambda tr, te: SLearner(overall_model=gbr()).fit(Y[tr], D[tr], X=XW[tr]).effect(XW[te])
        ),
        "T-learner": oof(lambda tr, te: TLearner(models=gbr()).fit(Y[tr], D[tr], X=XW[tr]).effect(XW[te])),
        "X-learner": oof(
            lambda tr, te: XLearner(models=gbr(), propensity_model=gbc(), cate_models=gbr())
            .fit(Y[tr], D[tr], X=XW[tr])
            .effect(XW[te])
        ),
        "DR-learner": oof(lambda tr, te: gbr().fit(X[tr], psi[tr]).predict(X[te])),
        "Linear DML": oof(
            lambda tr, te: LinearDML(
                model_y=gbr(), model_t=gbc(), discrete_treatment=True, cv=3, random_state=SEED
            )
            .fit(Y[tr], D[tr], X=X[tr], W=W[tr], groups=grp[tr])
            .effect(X[te])
        ),
        "Causal forest": oof(
            lambda tr, te: CausalForestDML(
                model_y=gbr(),
                model_t=gbc(),
                discrete_treatment=True,
                cv=3,
                n_estimators=800,
                min_samples_leaf=25,
                max_samples=0.45,
                honest=True,
                random_state=SEED,
            )
            .fit(Y[tr], D[tr], X=X[tr], W=W[tr], groups=grp[tr])
            .effect(X[te])
        ),
    }
    nl = LinearDML(model_y=gbr(), model_t=gbc(), discrete_treatment=True, cv=N_FOLDS, random_state=SEED).fit(
        Y, D, X=None, W=XW, groups=grp
    )
    nl_ate = float(nl.ate())
    nl_lo, nl_hi = [float(np.ravel(v)[0]) for v in nl.ate_interval()]
    # calibration: regress the doubly robust scores on each learner's centered CATE
    cal = {}
    for name, v in cate.items():
        b, se = proj(psi, np.column_stack([np.ones(len(d)), v - v.mean()]), cl)
        q = pd.qcut(pd.Series(v).rank(method="first"), 5, labels=False).to_numpy()
        top, bot = cl_mean(psi[q == 4], cl[q == 4]), cl_mean(psi[q == 0], cl[q == 0])
        pt = d["pov_t"].to_numpy()
        cal[name] = dict(
            mean=v.mean(),
            sd=v.std(),
            rho_pov=pd.Series(v).corr(d["pov"], method="spearman"),
            rho_N=pd.Series(v).corr(d["hhsize"], method="spearman"),
            blp=b[1],
            blp_se=se[1],
            top=top[0],
            bot=bot[0],
            poor=v[pt == 0].mean(),
            rich=v[pt == 2].mean(),
        )
    # cumulative gain: treat households in order of predicted effect, sum their doubly robust scores
    qs = np.linspace(0, 1, 41)
    gain = {}
    for name in ["Linear DML", "Causal forest", "DR-learner"]:
        order = np.argsort(-cate[name])
        gain[name] = [psi[order[: int(q * len(d))]].sum() / len(d) for q in qs]
    meta_out[k] = dict(
        ate=ate,
        ate_se=ate_se,
        nl=nl_ate,
        nl_lo=nl_lo,
        nl_hi=nl_hi,
        cal=cal,
        n=len(d),
        cate=cate,
        gain=gain,
        qs=qs,
        aipw_t=[cl_mean(psi[d["pov_t"].to_numpy() == j], cl[d["pov_t"].to_numpy() == j])[0] for j in (0, 2)],
    )

    # (b) causal forest on the full experimental sample
    cf = CausalForestDML(
        model_y=gbr(),
        model_t=gbc(),
        discrete_treatment=True,
        cv=N_FOLDS,
        n_estimators=2000,
        min_samples_leaf=25,
        max_samples=0.45,
        honest=True,
        random_state=SEED,
    ).fit(Y, D, X=X, W=W, groups=grp)
    tau = cf.effect(X)
    imp = pd.Series(cf.feature_importances_, index=[L[c] for c in Xc]).sort_values()
    qpov = d["pov_q"].to_numpy()
    cf_out[k] = dict(
        tau=tau,
        imp=imp,
        ate=float(np.ravel(cf.ate_)[0]),
        ate_se=float(np.ravel(cf.ate_stderr_)[0]),
        by_q=[tau[qpov == j].mean() for j in range(5)],
        aipw_q=[cl_mean(psi[qpov == j], cl[qpov == j]) for j in range(5)],
    )

    print(f"{k}: forest ATE {cf_out[k]['ate']:.3f}, top importance {cf_out[k]['imp'].index[-1]}")

# %% Meta-learner table
rows = []
for k, klab in RUN.items():
    mo = meta_out[k]
    rows.append(
        f"\\multicolumn{{8}}{{l}}{{\\textit{{{klab}, endline 2 (AIPW ATE {mo['ate']:.3f}, SE {mo['ate_se']:.3f}; non-linear DML ATE {mo['nl']:.3f} [{mo['nl_lo']:.3f}, {mo['nl_hi']:.3f}]; $N={mo['n']:,}$)}}}}".replace(
            "-0", "$-$0"
        )
    )
    for name, c in mo["cal"].items():
        rows.append(
            f"\\quad {name} & {num(c['mean'])} & {num(c['sd'])} & {num(c['poor'])} & {num(c['rich'])} & {fmt(c['blp'], c['blp_se'])} & {fse(c['blp_se'])} & {num(c['top'] - c['bot'])}"
        )
    rows.append(
        f"\\quad Doubly robust scores (direct) & {num(mo['ate'])} & & {num(mo['aipw_t'][0])} & {num(mo['aipw_t'][1])} & & & "
    )
    rows.append("\\addlinespace")
rows = rows[:-1]
write_table(
    "tab_meta",
    "Meta-learners, DML and the causal forest on the experimental sample",
    "tab:meta",
    "lrrrrrrr",
    [
        " & Mean CATE & SD of & \\multicolumn{2}{c}{Mean CATE by poverty tercile} & Calibration & & Top minus",
        " & (ATE) & CATE & Poorest & Least poor & slope & SE & bottom quintile",
    ],
    rows,
    "Experimental sample, endline 2. Out-of-fold CATEs (five village-grouped folds, gradient-boosting base learners; causal forest "
    "with 800 honest trees). The last row gives each tercile's effect directly from the doubly robust scores. Calibration slope: "
    "regression of the doubly robust scores on the centered CATE (1 = well calibrated, 0 = no signal). "
    "* $p<0.10$, ** $p<0.05$, *** $p<0.01$.",
    resize=True,
)

# %% Figures: causal forest, CATE distributions, gain curves
fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.6))
for j, (k, klab) in enumerate(RUN.items()):
    co = cf_out[k]
    aq = np.array(co["aipw_q"])
    ax[j].errorbar(
        range(1, 6),
        aq[:, 0],
        yerr=1.96 * aq[:, 1],
        fmt="o",
        color=BLACK,
        capsize=2,
        lw=0.9,
        ms=4,
        label="AIPW quintile effect",
    )
    ax[j].plot(
        range(1, 6), co["by_q"], color=ACCENT[1], marker="s", ms=3.5, ls="--", label="Forest mean CATE"
    )
    ax[j].axhline(0, color=REF, lw=0.6)
    ax[j].set_xticks(range(1, 6), ["Q1", "Q2", "Q3", "Q4", "Q5"])
    ax[j].set_xlabel("Poverty quintile")
    ax[j].set_title(f'({"ab"[j]}) {klab}', loc="left")
ax[0].set_ylabel("Effect (control SD)")
ax[0].legend(fontsize=6.5, loc="lower left")
imp = (cf_out["cons"]["imp"] + cf_out["increv"]["imp"]) / 2
imp10 = imp.sort_values().tail(10)
ax[2].barh(imp10.index, imp10.values, color=GREY, edgecolor=BLACK, linewidth=0.5, height=0.6)
ax[2].set_xlabel("Split importance")
ax[2].set_title("(c) Forest importance", loc="left")
ax[2].tick_params(axis="y", labelsize=6.5)
ax[2].grid(axis="y", visible=False)
save(fig, FIG / "fig_cf.pdf")

NAMES = ["S-learner", "T-learner", "X-learner", "DR-learner", "Linear DML", "Causal forest"]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
for j, (k, klab) in enumerate(RUN.items()):
    mo = meta_out[k]
    lo = np.percentile(np.concatenate([mo["cate"][n] for n in NAMES]), 1)
    hi = np.percentile(np.concatenate([mo["cate"][n] for n in NAMES]), 99)
    bins = np.linspace(lo, hi, 40)
    for i, n in enumerate(NAMES):
        ax[j].hist(
            mo["cate"][n],
            bins=bins,
            histtype="step",
            density=True,
            color=ACCENT[i],
            ls=LINES[i],
            lw=1.1,
            label=n,
        )
    ax[j].axvline(mo["ate"], color=BLACK, lw=0.8, ls="--", label="ATE (doubly robust)")
    ax[j].set_xlabel("Predicted effect, out of fold (control SD)")
    ax[j].set_title(f'({"ab"[j]}) {klab}', loc="left")
ax[0].set_ylabel("Density")
ax[1].legend(fontsize=6.5, loc="upper right")
save(fig, FIG / "fig_cate.pdf")

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
for j, (k, klab) in enumerate(RUN.items()):
    mo = meta_out[k]
    for i, n in enumerate(["Linear DML", "Causal forest", "DR-learner"]):
        ax[j].plot(
            mo["qs"],
            mo["gain"][n],
            color=[BLACK, ACCENT[1], ACCENT[0]][i],
            ls=LINES[i],
            lw=1.2,
            label=f"Ranked by {n}",
        )
    ax[j].plot([0, 1], [0, mo["ate"]], color=GREY, lw=0.9, ls=":", label="Random targeting")
    ax[j].set_xlabel("Share of households treated, highest predicted effect first")
    ax[j].set_title(f'({"ab"[j]}) {klab}', loc="left")
ax[0].set_ylabel("Cumulative gain per household (SD)")
ax[0].legend(fontsize=6.5, loc="upper left")
save(fig, FIG / "fig_gain.pdf")

# %% (c) Variable-by-variable tests
d = base.merge(SC[["id"] + [f"psi_{k}_fup" for k in OUTCOMES]], on="id", how="left")
TIER1 = [
    ("Nutrition trap", "f_foodsec"),
    ("Nutrition trap", "f_food"),
    ("Nutrition trap", "f_health"),
    ("Credit trap", "f_sav"),
    ("Credit trap", "f_loan"),
    ("Productivity", "f_animals"),
    ("Productivity", "f_biz"),
    ("Productivity", "f_prod"),
    ("Psychological", "f_mental"),
    ("Psychological", "f_percep"),
    ("Push size", "hhsize"),
    ("Push size", "tpc"),
]
ALL = [c for c in F["X"] if not c.startswith(("m_", "c_"))]
MISS = {
    "f_health": "m_health",
    "f_mental": "m_mental",
    "f_cons": "m_cons",
    "f_food": "m_cons",
    "f_asset": "m_asset",
    "f_foodsec": "m_foodsec",
}


def vtest(v, k):
    """Effect at the top minus the bottom of baseline variable v (centered percentile, with a
    missing flag where needed). Household size is ranked within country; transfer per person
    is ranked on the pooled sample so it reflects both size and each country's package value."""
    s = d[d[f"psi_{k}_fup"].notna()]
    if v == "hhsize":
        x = s.groupby("cname")[v].rank(pct=True)
    elif v == "tpc":
        x = s[v].rank(pct=True)
    else:
        x = s[v]
    Z = [np.ones(len(s)), x - 0.5]
    if v in MISS:
        Z.append(s[MISS[v]])
    b, se = proj(s[f"psi_{k}_fup"], np.column_stack(Z), s["rand_unit"])
    return b[1], se[1], 2 * (1 - norm.cdf(abs(b[1] / se[1])))


T1, T2 = {}, {}
for k in OUTCOMES:
    r1 = [vtest(v, k) for _, v in TIER1]
    q1 = multipletests([p for _, _, p in r1], method="fdr_bh")[1]
    T1[k] = [(b, s, q) for (b, s, _), q in zip(r1, q1)]
    r2 = [vtest(v, k) for v in ALL]
    q2 = multipletests([p for _, _, p in r2], method="fdr_bh")[1]
    T2[k] = [(b, s, q) for (b, s, _), q in zip(r2, q2)]


def cell(b, s, q):
    """Coefficient with stars and a dagger if q < 0.10."""
    dag = "$^{\\dagger}$" if q < 0.10 else ""
    return f"{fmt(b, s)}{dag}"


rows, prev = [], None
for i, (th, v) in enumerate(TIER1):
    if th != prev:
        if prev is not None:
            rows.append("\\addlinespace")
        rows.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{th}}}}}")
        prev = th
    lab = L[v] + (" (rank within country)" if v == "hhsize" else " (pooled rank)" if v == "tpc" else "")
    rows.append(f"\\quad {lab} & " + " & ".join(cell(*T1[k][i]) for k in OUTCOMES))
    rows.append(" & " + " & ".join(fse(T1[k][i][1]) for k in OUTCOMES))
write_table(
    "tab_theory",
    "Theory-driven candidates: does the effect vary with each baseline variable? (endline 2)",
    "tab:theory",
    "l" + "r" * len(OUTCOMES),
    [" & " + " & ".join(OUTCOMES.values())],
    rows,
    "Experimental sample. Each cell regresses the doubly robust scores on one baseline variable, expressed as a within-country "
    "percentile and centered (with a missing flag where needed), so the coefficient is the effect for the top minus the bottom "
    "of that variable. Standard errors clustered at the unit of randomization. * $p<0.10$, ** $p<0.05$, *** $p<0.01$ (unadjusted); "
    "$^{\\dagger}$ Benjamini--Hochberg $q<0.10$ across the twelve candidates for that outcome.",
    resize=True,
)
rows = []
for i, v in enumerate(ALL):
    rows.append(f"{L[v]} & " + " & ".join(f"{cell(*T2[k][i])} & {T2[k][i][2]:.2f}" for k in OUTCOMES))
write_table(
    "tab_allvars",
    "All baseline variables as moderators (exploratory, endline 2)",
    "tab:allvars",
    "l" + "rr" * len(OUTCOMES),
    [
        " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{v}}}" for v in OUTCOMES.values()),
        " & " + " & ".join("Coef. & $q$" for _ in OUTCOMES),
    ],
    rows,
    "As Table \\ref{tab:theory}, for every continuous baseline variable in the heterogeneity analysis. $q$: Benjamini--Hochberg "
    "across all variables for that outcome. $^{\\dagger}$ $q<0.10$.",
    resize=True,
    size="\\footnotesize",
)

# %% Numbers for the text
for k in RUN:
    Kk = k.capitalize()
    save_numbers(
        **{
            f"cfATE{Kk}": f"{cf_out[k]['ate']:.3f}",
            f"cfTop{Kk}": cf_out[k]["imp"].index[-1],
            f"nlDML{Kk}": f"{meta_out[k]['nl']:.3f}",
            f"calCF{Kk}": f"{meta_out[k]['cal']['Causal forest']['blp']:.2f}",
            f"calCF{Kk}SE": f"{meta_out[k]['cal']['Causal forest']['blp_se']:.2f}",
            f"rhoCFPov{Kk}": f"{meta_out[k]['cal']['Causal forest']['rho_pov']:.2f}",
            f"calLDML{Kk}": f"{meta_out[k]['cal']['Linear DML']['blp']:.2f}",
            f"calLDML{Kk}SE": f"{meta_out[k]['cal']['Linear DML']['blp_se']:.2f}",
            f"cfPoor{Kk}": f"{meta_out[k]['cal']['Causal forest']['poor']:.3f}",
            f"cfRich{Kk}": f"{meta_out[k]['cal']['Causal forest']['rich']:.3f}",
            f"cfSD{Kk}": f"{meta_out[k]['cal']['Causal forest']['sd']:.3f}",
            f"gainCF{Kk}": f"{meta_out[k]['gain']['Causal forest'][20]:.3f}",
            f"gainRand{Kk}": f"{meta_out[k]['ate'] * 0.5:.3f}",
            f"metaMin{Kk}": f"{min(c['mean'] for c in meta_out[k]['cal'].values()):.3f}",
            f"metaMax{Kk}": f"{max(c['mean'] for c in meta_out[k]['cal'].values()):.3f}",
        }
    )
sig1 = {k: [TIER1[i][1] for i, (b, s, q) in enumerate(T1[k]) if q < 0.10] for k in OUTCOMES}
sig2 = {k: [ALL[i] for i, (b, s, q) in enumerate(T2[k]) if q < 0.10] for k in OUTCOMES}
print("tier 1 significant (q<0.10):", sig1)
print("tier 2 significant (q<0.10):", sig2)
json.dump({"tier1": sig1, "tier2": sig2}, open(INT / "varimp.json", "w"))
