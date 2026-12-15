"""Step 07: replication of the authors' quantile treatment effects (their Table 5),
and how they differ from effects by baseline poverty.

Quantile regressions as in the authors' do-file 8: outcome on treatment, the baseline
value, a missing flag and country dummies, all six countries. A quantile effect
compares quantiles of the two endline distributions. It equals the effect for the
households that were poorest at baseline only if treatment preserves ranks.

Reads:  analysis.pkl, l1_results.json (step 05)
Writes: tab_qte, fig_qte_contrast
"""

import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.quantile_regression import QuantReg
from config import INT, FIG, OUTCOMES, ROUNDS
from utils import write_table, save_numbers, fmt, fse
from plotstyle import plt, save, ACCENT, BLACK, REF

hh = pd.read_pickle(INT / "analysis.pkl")
# published estimates from the authors' Table 5
QS = [0.10, 0.25, 0.50, 0.75, 0.90]
PUB = {
    ("cons", "end"): [0.065, 0.067, 0.045, 0.099, 0.140],
    ("cons", "fup"): [0.053, 0.061, 0.079, 0.105, 0.206],
    ("foodsec", "end"): [0.013, 0.073, 0, 0, 0],
    ("foodsec", "fup"): [0, 0.032, 0, 0, 0],
    ("asset", "end"): [0.038, 0.072, 0.172, 0.288, 0.357],
    ("asset", "fup"): [0.023, 0.062, 0.135, 0.251, 0.329],
    ("fin", "end"): [0, 0, 0.153, 0.322, 0.587],
    ("fin", "fup"): [0, 0, 0.033, 0.213, 0.418],
    ("increv", "end"): [0.027, 0.053, 0.098, 0.314, 0.491],
    ("increv", "fup"): [0.001, 0.029, 0.171, 0.307, 0.538],
}
# %% Quantile regressions
cd = pd.get_dummies(hh["country"], prefix="cty", drop_first=True).astype(float)
res = {}
for k in OUTCOMES:
    for r in ROUNDS:
        y = f"z_{k}_{r}"
        d = pd.concat([hh[[y, "treatment", f"z_{k}_bsl"]], cd], axis=1).dropna(subset=[y])
        d["mb"] = d[f"z_{k}_bsl"].isna().astype(float)
        d[f"z_{k}_bsl"] = d[f"z_{k}_bsl"].fillna(0)
        Z = sm.add_constant(d[["treatment", f"z_{k}_bsl", "mb"] + list(cd.columns)])
        out = []
        for q in QS:
            f = QuantReg(d[y], Z).fit(q=q, max_iter=5000)
            out.append((f.params["treatment"], f.bse["treatment"]))
        res[(k, r)] = out

rows = []
for k, lab in OUTCOMES.items():
    for r, rl in ROUNDS.items():
        o = res[(k, r)]
        rows.append(
            f"{lab}, {rl.lower()} & "
            + " & ".join(fmt(b, s) for b, s in o)
            + " & "
            + " & ".join(f"{p:.3f}" for p in PUB[(k, r)])
        )
        rows.append(" & " + " & ".join(fse(s) for _, s in o) + " & & & & & ")
write_table(
    "tab_qte",
    "Replication of the authors' quantile treatment effects (Banerjee et al. 2015, Table 5)",
    "tab:qte",
    "l" + "r" * 10,
    [
        " & \\multicolumn{5}{c}{Replication} & \\multicolumn{5}{c}{Published}",
        "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}",
        " & 10th & 25th & 50th & 75th & 90th & 10th & 25th & 50th & 75th & 90th",
    ],
    rows,
    "All six countries, as in the authors' do-file 8: quantile regression of the endline index on treatment, its baseline "
    "value, a missing flag and country dummies. Replication standard errors are heteroskedasticity-robust (the authors "
    "cluster by randomization unit). Zeros arise where the quantile falls on a value shared by many households, which is "
    "common for indices built from categorical answers. The published text describes the consumption effects as 0.027 at "
    "the 10th and 0.491 at the 90th percentile; those are the income and revenues row of the table.",
    resize=True,
    size="\\footnotesize",
)
maxdiff = max(
    abs(res[(k, r)][i][0] - PUB[(k, r)][i]) for k in ["cons", "asset"] for r in ROUNDS for i in range(5)
)
save_numbers(
    qteMaxDiff=f"{maxdiff:.3f}",
    qteConsTen=f"{res[('cons','fup')][0][0]:.3f}",
    qteConsNinety=f"{res[('cons','fup')][4][0]:.3f}",
    qteAssetTen=f"{res[('asset','fup')][0][0]:.3f}",
    qteAssetNinety=f"{res[('asset','fup')][4][0]:.3f}",
    qteIncTen=f"{res[('increv','fup')][0][0]:.3f}",
    qteIncNinety=f"{res[('increv','fup')][4][0]:.3f}",
)

# %% Figure: quantile effects vs effects by baseline poverty quintile
L1 = json.loads((INT / "l1_results.json").read_text())
fig, ax = plt.subplots(1, 4, figsize=(7.6, 2.5), sharey=True)
for j, k in enumerate(["cons", "asset", "increv", "fin"]):
    q = np.array(res[(k, "fup")])
    p = np.array(L1[f"{k}|fup"]["q"])
    ax[j].plot(
        range(1, 6),
        q[:, 0],
        marker="D",
        ms=3.5,
        color=ACCENT[1],
        ls="--",
        label="Quantile effect (endline distribution)",
    )
    ax[j].errorbar(
        range(1, 6),
        p[:, 0],
        yerr=1.96 * p[:, 1],
        fmt="o",
        color=BLACK,
        capsize=2,
        lw=0.9,
        ms=3.5,
        label="Effect by baseline poverty quintile",
    )
    ax[j].axhline(0, color=REF, lw=0.6)
    ax[j].set_xticks(range(1, 6), ["10th\nQ1", "25th\nQ2", "50th\nQ3", "75th\nQ4", "90th\nQ5"], fontsize=6.5)
    ax[j].set_title(OUTCOMES[k], fontsize=8.5)
ax[0].set_ylabel("Effect at endline 2 (control SD)")
ax[0].legend(fontsize=6, loc="upper left")
save(fig, FIG / "fig_qte_contrast.pdf")
print("max |replication - published| for consumption and assets:", round(maxdiff, 4))
for k in OUTCOMES:
    print(k, [round(b, 3) for b, _ in res[(k, "fup")]], "published", PUB[(k, "fup")])
