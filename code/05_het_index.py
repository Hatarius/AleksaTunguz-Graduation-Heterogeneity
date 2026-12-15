"""Step 05: Level 1, effects by baseline poverty.

(a) Cross-fitted doubly robust (AIPW) scores for every outcome and endline. The mean
    score in any baseline-defined group is that group's effect, and regressing the
    scores on the poverty index gives the poverty gradient (Semenova and Chernozhukov 2021).
(b) Effects by poverty quintile, the gradient (least poor minus poorest), the gradient
    holding household size fixed, and a quadratic term, with sharpened q-values.
(c) The same quadratic estimated with LinearDML.
(d) RATE / TOC: does targeting the poorest first select high- or low-effect households?

Reads:  analysis.pkl, features.json
Writes: tab_l1, tab_l1_end, tab_shape, fig_l1, fig_toc; scores.pkl, l1_results.json
"""

import json
import numpy as np
import pandas as pd
from scipy.stats import norm
from econml.dml import LinearDML
from config import INT, FIG, SEED, N_FOLDS, N_BOOT_SMALL, OUTCOMES, ROUNDS
from utils import (
    aipw_scores,
    cl_mean,
    proj,
    sharpened_q,
    gbr,
    gbc,
    write_table,
    save_numbers,
    fmt,
    fse,
    cluster_boot_idx,
)
from plotstyle import plt, save, ACCENT, MARKERS, LINES, BLACK, REF

hh = pd.read_pickle(INT / "analysis.pkl")
F = json.loads((INT / "features.json").read_text())
d = hh[hh["main"] & hh["ident"]].reset_index(drop=True)
d["e_logit"] = np.log(d["e"] / (1 - d["e"]))
d["lnN"] = np.log(d["hhsize"]) - np.log(d["hhsize"]).mean()
d["P"] = d["pov"] - 0.5
XW_cols = F["X"] + ["pov", "f_inc"] + F["W"] + ["e_logit"]

# %% (a) Doubly robust scores
scores = d[
    [
        "id",
        "cname",
        "rand_unit",
        "geo",
        "treatment",
        "e",
        "pov",
        "P",
        "pov_q",
        "pov_t",
        "hhsize",
        "lnN",
        "tpc",
    ]
].copy()
for k in OUTCOMES:
    for r in ROUNDS:
        y = f"z_{k}_{r}"
        ok = d[y].notna().to_numpy()
        psi = np.full(len(d), np.nan)
        psi[ok] = aipw_scores(
            d.loc[ok, y],
            d.loc[ok, "treatment"],
            d.loc[ok, "e"],
            d.loc[ok, XW_cols].fillna(0),
            d.loc[ok, "geo"],
            N_FOLDS,
        )[0]
        scores[f"psi_{k}_{r}"] = psi
# consumption in dollars and household totals, for the cost-benefit analysis
for r in ROUNDS:
    for y in [f"w_cons_{r}", f"hh_cons_{r}"]:
        ok = d[y].notna().to_numpy()
        psi = np.full(len(d), np.nan)
        psi[ok] = aipw_scores(
            d.loc[ok, y],
            d.loc[ok, "treatment"],
            d.loc[ok, "e"],
            d.loc[ok, XW_cols].fillna(0),
            d.loc[ok, "geo"],
            N_FOLDS,
        )[0]
        scores[f"psi_{y}"] = psi
scores.to_pickle(INT / "scores.pkl")


def gradient(psi, sub, extra=None):
    """Project the scores on the centered index (plus optional controls)."""
    Z = [np.ones(len(sub)), sub["P"].to_numpy()]
    if extra is not None:
        Z += [sub[c].to_numpy() for c in extra]
    b, se = proj(psi, np.column_stack(Z), sub["rand_unit"].to_numpy())
    return b, se


# %% (b) Effects by quintile, gradients and q-values
res = {}
for k in OUTCOMES:
    for r in ROUNDS:
        ok = scores[f"psi_{k}_{r}"].notna()
        s = scores[ok]
        psi = s[f"psi_{k}_{r}"].to_numpy()
        cl = s["rand_unit"].to_numpy()
        ate, ate_se = cl_mean(psi, cl)
        qe = [cl_mean(psi[s["pov_q"] == q], cl[s["pov_q"] == q]) for q in range(5)]
        b1, s1 = gradient(psi, s)
        b2, s2 = gradient(psi, s, ["lnN"])
        Zq = np.column_stack([np.ones(len(s)), s["P"], s["P"] ** 2])
        bq, sq = proj(psi, Zq, cl)
        res[(k, r)] = dict(
            ate=ate,
            ate_se=ate_se,
            q=qe,
            slope=b1[1],
            slope_se=s1[1],
            slope_N=b2[1],
            slope_N_se=s2[1],
            lnN=b2[2],
            lnN_se=s2[2],
            quad=bq[2],
            quad_se=sq[2],
            lin_q=bq[1],
            n=len(s),
            p=2 * (1 - norm.cdf(abs(b1[1] / s1[1]))),
        )
for r in ROUNDS:
    qv = sharpened_q([res[(k, r)]["p"] for k in OUTCOMES])
    for k, q in zip(OUTCOMES, qv):
        res[(k, r)]["qval"] = q
(INT / "l1_results.json").write_text(
    json.dumps({f"{k}|{r}": v for (k, r), v in res.items()}, default=float, indent=1)
)

# Level 1 table for endline 2 (main text) and endline 1 (appendix)
num = lambda x: f"{x:.3f}".replace("-", "$-$")
for r, tab in [("fup", "tab_l1"), ("end", "tab_l1_end")]:
    rows = []
    for k, lab in OUTCOMES.items():
        o = res[(k, r)]
        rows.append(
            f"{lab} & {fmt(o['ate'], o['ate_se'])} & "
            + " & ".join(num(e) for e, _ in o["q"])
            + f" & {fmt(o['slope'], o['slope_se'])} & {o['qval']:.3f} & {fmt(o['slope_N'], o['slope_N_se'])} & {fmt(o['quad'], o['quad_se'])} & {o['n']:,}"
        )
        rows.append(
            f" & {fse(o['ate_se'])} & "
            + " & ".join(fse(se) for _, se in o["q"])
            + f" & {fse(o['slope_se'])} & & {fse(o['slope_N_se'])} & {fse(o['quad_se'])} & "
        )
    write_table(
        tab,
        f"Effects by baseline poverty, {ROUNDS[r].lower()}",
        f'tab:{tab.replace("tab_", "")}',
        "lrrrrrrrrrrr",
        [
            " & & \\multicolumn{5}{c}{Effect by poverty quintile} & \\multicolumn{2}{c}{Gradient} & Gradient & Quadratic & ",
            "\\cmidrule(lr){3-7}\\cmidrule(lr){8-9}",
            " & ATE & Q1 (poorest) & Q2 & Q3 & Q4 & Q5 & Estimate & $q$-value & given size & term & $N$",
        ],
        rows,
        "Experimental sample, outcomes in control SD. Means of cross-fitted doubly robust scores by within-country quintile of the "
        "poverty index. Gradient: coefficient from regressing the scores on the index (0 poorest, 1 least poor), i.e. least poor "
        'minus poorest. "Given size" adds log household size. $q$-values: Anderson sharpened across the five outcomes. Standard errors '
        "clustered at the unit of randomization. * $p<0.10$, ** $p<0.05$, *** $p<0.01$.",
        resize=True,
    )

# figure: effects by quintile at endline 2
fig, ax = plt.subplots(1, 5, figsize=(7.6, 2.4), sharey=True)
for j, (k, lab) in enumerate(OUTCOMES.items()):
    o = res[(k, "fup")]
    e = np.array(o["q"])
    ax[j].errorbar(range(1, 6), e[:, 0], yerr=1.96 * e[:, 1], fmt="o", color=BLACK, capsize=2, lw=0.9, ms=4)
    ax[j].axhline(o["ate"], color=BLACK, lw=0.8, ls="--")
    ax[j].axhline(0, color=REF, lw=0.6)
    ax[j].set_xticks(range(1, 6), ["Q1", "Q2", "Q3", "Q4", "Q5"])
    ax[j].set_title(lab, fontsize=8.5)
    ax[j].set_xlabel("Poverty quintile")
ax[0].set_ylabel("Effect (control SD)")
save(fig, FIG / "fig_l1.pdf")

# %% (c) LinearDML quadratic and (d) RATE
dml_res, rate_res, toc_curves = {}, {}, {}
qs = np.linspace(0.05, 1, 20)
for k in OUTCOMES:
    y = f"z_{k}_fup"
    ok = d[y].notna().to_numpy()
    sub = d[ok].reset_index(drop=True)
    Xm = np.column_stack([sub["P"], sub["P"] ** 2])
    Wm = sub[[c for c in XW_cols if c not in ("pov",)]].fillna(0).to_numpy(float)
    est = LinearDML(model_y=gbr(), model_t=gbc(), discrete_treatment=True, cv=N_FOLDS, random_state=SEED)
    est.fit(sub[y].to_numpy(), sub["treatment"].to_numpy(), X=Xm, W=Wm, groups=sub["geo"].to_numpy())
    cf = np.ravel(est.coef_)
    cse = np.ravel(est.coef__inference().stderr)
    dml_res[k] = dict(lin=cf[0], lin_se=cse[0], quad=cf[1], quad_se=cse[1])
    # TOC curve and RATE (its average), ranking households poorest first
    s = scores[scores[f"psi_{k}_fup"].notna()].reset_index(drop=True)
    psi = s[f"psi_{k}_fup"].to_numpy()

    def autoc(ix):
        """RATE and TOC curve on rows ix."""
        p = psi[ix]
        order = np.argsort(s["pov"].to_numpy()[ix], kind="stable")
        n = len(ix)
        toc = np.array([p[order[: max(1, int(q * n))]].mean() - p.mean() for q in qs])
        return toc.mean(), toc

    a0, toc = autoc(np.arange(len(s)))
    boots = [autoc(ix)[0] for ix in cluster_boot_idx(s["rand_unit"], N_BOOT_SMALL, SEED)]
    rate_res[k] = dict(rate=a0, se=np.std(boots), p=2 * (1 - norm.cdf(abs(a0 / np.std(boots)))))
    toc_curves[k] = toc

rows = []
for k, lab in OUTCOMES.items():
    o, dm, ra = res[(k, "fup")], dml_res[k], rate_res[k]
    rows.append(
        f"{lab} & {fmt(o['quad'], o['quad_se'])} & {fmt(dm['quad'], dm['quad_se'])} & {fmt(dm['lin'], dm['lin_se'])} & {fmt(ra['rate'], ra['se'])} & {ra['p']:.3f}"
    )
    rows.append(f" & {fse(o['quad_se'])} & {fse(dm['quad_se'])} & {fse(dm['lin_se'])} & {fse(ra['se'])} & ")
write_table(
    "tab_shape",
    "Shape of the poverty gradient: hump tests and prioritizing the poorest (endline 2)",
    "tab:shape",
    "lrrrrr",
    [
        " & \\multicolumn{3}{c}{Quadratic in the poverty index} & \\multicolumn{2}{c}{RATE, poorest first}",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}",
        " & DR: squared term & LinearDML: squared term & LinearDML: linear term & AUTOC & $p$-value",
    ],
    rows,
    "Experimental sample, endline 2. DR: regression of the doubly robust scores on the centered index and its square. "
    "LinearDML: partially linear model whose effect is quadratic in the centered index, with gradient-boosting nuisances on "
    "all other baseline variables (five folds grouped by village). RATE: area under the targeting operator characteristic "
    "curve when households are ranked from poorest to least poor, i.e. the average over targeted shares $q$ of the effect "
    "among the poorest $q$ minus the ATE; negative values mean that prioritizing the poorest selects lower-effect households. "
    f"RATE standard errors from {N_BOOT_SMALL} cluster-bootstrap replications with scores held fixed. "
    "* $p<0.10$, ** $p<0.05$, *** $p<0.01$.",
    resize=True,
)

fig, ax = plt.subplots(figsize=(4.8, 3.0))
for j, (k, lab) in enumerate(OUTCOMES.items()):
    ax.plot(qs, toc_curves[k], marker=MARKERS[j], ms=3, color=ACCENT[j], ls=LINES[j], lw=1.1, label=lab)
ax.axhline(0, color=REF, lw=0.6)
ax.set_xlabel("Share of households targeted, poorest first")
ax.set_ylabel("Effect among targeted minus ATE (SD)")
ax.legend(fontsize=7)
save(fig, FIG / "fig_toc.pdf")

# %% Numbers for the text
for k in OUTCOMES:
    K = k.capitalize()
    for r in ROUNDS:
        o = res[(k, r)]
        R = "One" if r == "end" else "Two"
        save_numbers(
            **{
                f"grad{K}{R}": f"{o['slope']:.3f}",
                f"grad{K}{R}SE": f"{o['slope_se']:.3f}",
                f"grad{K}{R}Q": f"{o['qval']:.3f}",
                f"gradN{K}{R}": f"{o['slope_N']:.3f}",
                f"gradN{K}{R}SE": f"{o['slope_N_se']:.3f}",
                f"qone{K}{R}": f"{o['q'][0][0]:.3f}",
                f"qfive{K}{R}": f"{o['q'][4][0]:.3f}",
                f"quad{K}{R}": f"{o['quad']:.3f}",
                f"quad{K}{R}SE": f"{o['quad_se']:.3f}",
                f"dr{K}{R}": f"{o['ate']:.3f}",
            }
        )
    save_numbers(
        **{
            f"rate{K}": f"{rate_res[k]['rate']:.3f}",
            f"rate{K}SE": f"{rate_res[k]['se']:.3f}",
            f"dmlQuad{K}": f"{dml_res[k]['quad']:.3f}",
            f"dmlQuad{K}SE": f"{dml_res[k]['quad_se']:.3f}",
        }
    )
for k in OUTCOMES:
    o = res[(k, "fup")]
    print(
        f"{k:8s} ATE {o['ate']:.3f} Q {[round(e, 3) for e, _ in o['q']]} slope {o['slope']:.3f} ({o['slope_se']:.3f}) q={o['qval']:.3f} "
        f"| givenN {o['slope_N']:.3f} | quad {o['quad']:.3f} ({o['quad_se']:.3f}) | DML quad {dml_res[k]['quad']:.3f} ({dml_res[k]['quad_se']:.3f}) "
        f"| RATE {rate_res[k]['rate']:.3f} ({rate_res[k]['se']:.3f})"
    )
