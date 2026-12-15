"""Step 10b: is the gradient about poverty, or about something that comes with it?

Treatment is randomized, so the gradient correctly describes how the effect varies with
baseline poverty, but poorer households also differ in size, composition, health and
location. This step re-estimates the endline-2 gradient holding those fixed:
  (1) baseline gradient;
  (2) adding log household size;
  (3) adding household composition, head's schooling, respondent age and health,
      and country dummies;
  (4) adding randomization-stratum fixed effects (comparisons within a village group);
  (5) using consumption per equivalent adult (square-root scale) in the index;
  (6) averaging each household's endline-1 and endline-2 scores, within stratum.
Each is a projection of the doubly robust scores, clustered at the randomization unit.

Reads:  analysis.pkl, scores.pkl
Writes: tab_effmod
"""

import numpy as np
import pandas as pd
from config import INT, OUTCOMES, INDEX_COMPONENTS
from utils import proj, write_table, save_numbers, fmt, fse

hh = pd.read_pickle(INT / "analysis.pkl")
SC = pd.read_pickle(INT / "scores.pkl")
d = hh[hh["main"] & hh["ident"]].reset_index(drop=True)
d = d.merge(
    SC[["id", "lnN"] + [f"psi_{k}_{r}" for k in OUTCOMES for r in ("end", "fup")]], on="id", how="left"
)
# for (6): average of the endline-1 and endline-2 scores (whichever are observed)
for k in OUTCOMES:
    d[f"psi_{k}_avg"] = d[[f"psi_{k}_end", f"psi_{k}_fup"]].mean(axis=1)

# for (5): consumption per equivalent adult (square-root scale) and the index rebuilt with it
hh["r_ceq"] = (hh["b_cons"] * np.sqrt(hh["hhsize"])).groupby(hh["cname"]).rank(pct=True)
comp = [c.replace("f_", "r_") for c in INDEX_COMPONENTS]
alt = hh[[c if c != "r_cons" else "r_ceq" for c in comp]].mean(axis=1)
alt = alt.fillna(alt.groupby(hh["cname"]).transform("median"))
hh["pov_eq"] = alt.groupby(hh["cname"]).rank(pct=True)
d = d.merge(hh[["id", "pov_eq", "r_ceq"]], on="id", how="left")

# controls for (3)
DEMO = [
    "control_head_female",
    "control_primeageadult",
    "control_kids",
    "control_educ_head",
    "control_educ_head_",
    "control_primary_age",
]
DEMO += [c + "_m" for c in DEMO if c + "_m" in d]
HEALTH = ["f_health", "f_mental", "m_health", "m_mental"]
CTRY = ["c_Ghana", "c_Honduras", "c_Pakistan", "c_Peru"]


def grad(s, psi, x, extra=()):
    """Gradient of score psi in ranking x, with optional controls (constant columns dropped)."""
    Z = [np.ones(len(s)), s[x].to_numpy() - 0.5] + [s[c].to_numpy(float) for c in extra]
    Z = np.column_stack(Z)
    Z = Z[:, np.r_[True, True, Z[:, 2:].std(0) > 1e-10]] if Z.shape[1] > 2 else Z
    b, se = proj(s[psi].to_numpy(), Z, s["rand_unit"].to_numpy())
    return b[1], se[1]


# %% Estimate columns (1) to (6)
res = {}
for k in OUTCOMES:
    psi = f"psi_{k}_fup"
    s = d[d[psi].notna()].reset_index(drop=True)
    strata = pd.get_dummies(s["geo_cluster"], prefix="st", drop_first=True, dtype=float)
    s = pd.concat([s, strata], axis=1)
    res[k] = [
        grad(s, psi, "pov"),
        grad(s, psi, "pov", ["lnN"]),
        grad(s, psi, "pov", ["lnN"] + DEMO + HEALTH + CTRY),
        grad(s, psi, "pov", list(strata.columns)),
        grad(s, psi, "pov_eq"),
    ]
    sa = d[d[f"psi_{k}_avg"].notna()].reset_index(drop=True)
    sta = pd.get_dummies(sa["geo_cluster"], prefix="st", drop_first=True, dtype=float)
    sa = pd.concat([sa, sta], axis=1)
    res[k].append(grad(sa, f"psi_{k}_avg", "pov", list(sta.columns)))

rows = []
for k, lab in OUTCOMES.items():
    rows.append(f"{lab} & " + " & ".join(fmt(b, se) for b, se in res[k]))
    rows.append(" & " + " & ".join(fse(se) for _, se in res[k]))
rho = d[["pov", "pov_eq", "hhsize"]].corr(method="spearman")
write_table(
    "tab_effmod",
    "Is the gradient about poverty? The endline-2 gradient holding correlates of poverty fixed",
    "tab:effmod",
    "lcccccc",
    [
        " & (1) & (2) & (3) & (4) & (5) & (6)",
        " & Baseline & + Household & + Composition & Within & Equivalence- & Within stratum,",
        " & gradient & size & and health & stratum & scale index & both endlines",
    ],
    rows,
    "Experimental sample. Each cell is the coefficient on the poverty index (0 poorest, 1 least poor) in a regression of the "
    "doubly robust scores on the index and the listed controls. (3) adds household composition, head's schooling, respondent's "
    "age, physical and mental health and country dummies; (4) adds randomization-stratum fixed effects; (5) uses consumption per "
    "equivalent adult (household consumption divided by the square root of size) in the index; (6) averages each household's "
    "endline-1 and endline-2 scores and adds stratum fixed effects. Standard errors clustered at "
    "the unit of randomization. * $p<0.10$, ** $p<0.05$, *** $p<0.01$.",
    resize=True,
)
# %% Numbers for the text
out = {}
for k in ["increv", "fin", "cons"]:
    K = k.capitalize()
    for j, nm in enumerate(["Base", "Size", "Ctrl", "Strat", "Eq", "Avg"]):
        out[f"em{nm}{K}"] = f"{res[k][j][0]:.3f}"
        out[f"em{nm}{K}SE"] = f"{res[k][j][1]:.3f}"
out["rhoEqSize"] = f"{rho.loc['pov_eq', 'hhsize']:.2f}"
out["rhoEqPov"] = f"{rho.loc['pov_eq', 'pov']:.2f}"
save_numbers(**out)
print({k: [(round(b, 3), round(s, 3)) for b, s in v] for k, v in res.items()})
print("rho", rho.round(2).to_dict())
