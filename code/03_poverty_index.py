"""Step 03: learned versions of the poverty index, plus the regularization and tree models.

The equal-weight index comes from step 01. Here the index is also learned from
untreated households (controls and pure controls), whose later outcomes show what
welfare looks like without the program. The target ("later welfare") is the mean
of the consumption, asset, food security and income indices over both endlines.

  (a) Learned weights: non-negative least squares weights on the six components.
  (b) ML proxy means test: OLS, Lasso, Ridge, a pruned tree, bagging, a random forest,
      boosting and a neural net predict later welfare from all baseline variables.
      The ensemble of five of them is the ML index.

All predictions are cross-fitted with folds grouped by village, and India is only
ever scored, never used for training.

Reads:  analysis.pkl, features.json
Writes: tab_pred, tab_reg, tab_index, tab_weights, fig_tree, fig_rf_importance;
        intermediate/indices.pkl
"""

import json
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV, RidgeCV, LinearRegression, Lasso, Ridge
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from config import INT, FIG, SEED, N_FOLDS, INDEX_COMPONENTS
from utils import gbr, write_table, save_numbers
from plotstyle import plt, save, BLACK, GREY

hh = pd.read_pickle(INT / "analysis.pkl").reset_index(drop=True)
F = json.loads((INT / "features.json").read_text())
L = F["labels"]
comp = list(INDEX_COMPONENTS)
targ_cols = [f"z_{k}_{r}" for k in ["cons", "asset", "foodsec", "increv"] for r in ["end", "fup"]]
hh["welfare"] = hh[targ_cols].mean(axis=1)

main = hh["main"].to_numpy()
india = hh["india"].to_numpy()
untr = (hh["treatment"] == 0).to_numpy()
obs = hh["welfare"].notna().to_numpy()
train_all = main & untr & obs  # training set: five-country untreated households with the target
geo = hh["geo"].to_numpy()
ctry = hh["cname"].to_numpy()
y = hh["welfare"].to_numpy()
Xf = F["X"]
X = hh[Xf].to_numpy(float)
idx_main = np.where(main)[0]
folds = list(GroupKFold(N_FOLDS).split(idx_main, groups=geo[idx_main]))


def crossfit(make, Xmat):
    """Out-of-fold predictions for five-country households; India gets the model fit on all five countries."""
    pred = np.full(len(hh), np.nan)
    for tr, te in folds:
        tr_i, te_i = idx_main[tr], idx_main[te]
        fit = tr_i[train_all[tr_i]]
        pred[te_i] = make().fit(Xmat[fit], y[fit]).predict(Xmat[te_i])
    pred[india] = make().fit(Xmat[train_all], y[train_all]).predict(Xmat[india])
    return pred


def fit_rho(score, mask_extra=None):
    """Within-country Spearman correlation with later welfare (untreated households).
    Returns the five-country mean, India, and the within-country ranks."""
    r = pd.Series(score).groupby(ctry).rank(pct=True).to_numpy()
    ev = untr & obs
    out = {}
    for c in np.unique(ctry):
        k = ev & (ctry == c)
        out[c] = spearmanr(r[k], y[k])[0]
    five = np.mean([v for c, v in out.items() if c != "India"])
    return five, out.get("India", np.nan), r


def r2_untreated(pred):
    """Out-of-fold R2 on five-country untreated households."""
    k = main & untr & obs
    return 1 - ((y[k] - pred[k]) ** 2).sum() / ((y[k] - y[k].mean()) ** 2).sum()


# %% 1. Learned weights on the six components (NNLS)
Cm = hh[comp].to_numpy(float)


def nnls_w(Xc, yc):
    """Non-negative least squares weights, normalized to sum to one."""
    w, _ = nnls(Xc - Xc.mean(0), yc - yc.mean())
    return w / w.sum()


score_w = np.full(len(hh), np.nan)
W = []
for tr, te in folds:
    tr_i, te_i = idx_main[tr], idx_main[te]
    fit = tr_i[train_all[tr_i]]
    w = nnls_w(Cm[fit], y[fit])
    W.append(w)
    score_w[te_i] = Cm[te_i] @ w
w_full = nnls_w(Cm[train_all], y[train_all])
score_w[india] = Cm[india] @ w_full
W = np.array(W)

# %% 2. Prediction models for the ML proxy means test
scaled = lambda mdl: (lambda: make_pipeline(StandardScaler(), mdl()))
cvg = lambda: GroupKFold(5)
models = {
    "OLS": scaled(LinearRegression),
    "Lasso": scaled(lambda: LassoCV(alphas=np.logspace(-4, 0, 40), cv=5, max_iter=20000, random_state=SEED)),
    "Ridge": scaled(lambda: RidgeCV(alphas=np.logspace(-2, 5, 40))),
    "Pruned tree": lambda: DecisionTreeRegressor(min_samples_leaf=50, ccp_alpha=0.002, random_state=SEED),
    # bagging: every variable can be used at each split; random forest: a random third
    "Bagging": lambda: RandomForestRegressor(
        n_estimators=500, max_features=1.0, min_samples_leaf=20, random_state=SEED, n_jobs=-1
    ),
    "Random forest": lambda: RandomForestRegressor(
        n_estimators=500, max_features=1 / 3, min_samples_leaf=20, random_state=SEED, n_jobs=-1
    ),
    "Boosting": gbr,
    "Neural net": scaled(
        lambda: MLPRegressor(
            hidden_layer_sizes=(32, 16), alpha=1.0, early_stopping=True, max_iter=2000, random_state=SEED
        )
    ),
}
# tune the tree's pruning parameter (ccp_alpha) by grouped CV on the training set
path = DecisionTreeRegressor(min_samples_leaf=50, random_state=SEED).cost_complexity_pruning_path(
    X[train_all], y[train_all]
)
alphas = np.unique(np.quantile(path.ccp_alphas, np.linspace(0.5, 0.995, 30)))
gs = GridSearchCV(
    DecisionTreeRegressor(min_samples_leaf=50, random_state=SEED),
    {"ccp_alpha": alphas},
    cv=list(GroupKFold(5).split(X[train_all], groups=geo[train_all])),
    scoring="neg_mean_squared_error",
).fit(X[train_all], y[train_all])
best_alpha = gs.best_params_["ccp_alpha"]
models["Pruned tree"] = lambda: DecisionTreeRegressor(
    min_samples_leaf=50, ccp_alpha=best_alpha, random_state=SEED
)

pred = {k: crossfit(f, X) for k, f in models.items()}
pred["Ensemble"] = np.mean(
    [pred[k] for k in ["Lasso", "Ridge", "Random forest", "Boosting", "Neural net"]], axis=0
)

# %% 3. First principal component (unsupervised comparison)
Z = StandardScaler().fit_transform(hh.loc[main, comp])
pca = PCA(1).fit(Z)
pc = np.full(len(hh), np.nan)
pc[main] = pca.transform(Z)[:, 0]
if np.corrcoef(pc[main], hh.loc[main, "pov"])[0, 1] < 0:
    pc = -pc

# %% 4. Prediction error table
rows = []
for k in [
    "OLS",
    "Lasso",
    "Ridge",
    "Pruned tree",
    "Bagging",
    "Random forest",
    "Boosting",
    "Neural net",
    "Ensemble",
]:
    f5, fI, _ = fit_rho(pred[k])
    save_numbers(**{f"rTwo{k.replace(' ', '')}": f"{r2_untreated(pred[k]):.3f}"})
    k_u = main & untr & obs
    mse = ((y[k_u] - pred[k][k_u]) ** 2).mean()
    rows.append(f"{k} & {mse:.4f} & {r2_untreated(pred[k]):.3f} & {f5:.3f} & {fI:.3f}")
write_table(
    "tab_pred",
    "Predicting later welfare of untreated households from baseline data",
    "tab:pred",
    "lrrrr",
    [" & MSE & $R^2$ & Rank correlation, five countries & Rank correlation, India"],
    rows,
    f"Untreated households in the five countries ($N={train_all.sum():,}$). Target: mean of the consumption, asset, food-security and "
    "income indices over both endlines. MSE and $R^2$ are out of fold (five village-grouped folds). Rank correlation: within-country "
    "Spearman correlation with the target; India is never used for training. The ensemble averages Lasso, Ridge, random forest, "
    "boosting and the neural net.",
)

# %% 5. OLS vs Ridge vs Lasso
sc = StandardScaler().fit(X[train_all])
Xs = sc.transform(X[train_all])
yt = y[train_all]
cvs = list(GroupKFold(5).split(Xs, groups=geo[train_all]))
lasso = LassoCV(alphas=np.logspace(-4, 0, 60), cv=cvs, max_iter=20000).fit(Xs, yt)
ridge = RidgeCV(alphas=np.logspace(-2, 5, 60), cv=None).fit(Xs, yt)
olsm = LinearRegression().fit(Xs, yt)


def cv_mse(mdl):
    """Grouped five-fold CV mean squared error."""
    return np.mean([((yt[te] - mdl.fit(Xs[tr], yt[tr]).predict(Xs[te])) ** 2).mean() for tr, te in cvs])


mse = {
    "OLS": cv_mse(LinearRegression()),
    "Ridge": cv_mse(Ridge(alpha=ridge.alpha_)),
    "Lasso": cv_mse(Lasso(alpha=lasso.alpha_, max_iter=20000)),
}
coef = pd.DataFrame({"OLS": olsm.coef_, "Ridge": ridge.coef_, "Lasso": lasso.coef_}, index=Xf)
sel = coef[coef["Lasso"].abs() > 1e-8].sort_values("Lasso", key=np.abs, ascending=False)
num = lambda v: f"{v:.3f}".replace("-", "$-$")
rows = [f"{L[k]} & {num(r.OLS)} & {num(r.Ridge)} & {num(r.Lasso)}" for k, r in sel.head(12).iterrows()]
rows += [
    "\\midrule",
    f"Variables kept (of {len(Xf)}) & {len(Xf)} & {len(Xf)} & {len(sel)}",
    f"Penalty $\\lambda$ & -- & {ridge.alpha_:.1f} & {lasso.alpha_:.4f}",
    f"Cross-validated MSE & {mse['OLS']:.4f} & {mse['Ridge']:.4f} & {mse['Lasso']:.4f}",
]
write_table(
    "tab_reg",
    "Regularized regressions of later welfare on baseline variables (untreated households)",
    "tab:reg",
    "lrrr",
    [" & OLS & Ridge & Lasso"],
    rows,
    f"Untreated households, five countries ($N={train_all.sum():,}$). Predictors standardized, so coefficients are the change "
    "in later welfare (control SD) per one-SD change in the predictor; baseline variables are within-country percentiles. "
    "Twelve largest Lasso coefficients shown. Lasso $\\lambda$ minimizes MSE in five-fold CV with folds grouped by village; "
    "Ridge $\\lambda$ by efficient leave-one-out CV.",
)
save_numbers(
    lassoKept=str(len(sel)),
    lassoK=str(len(Xf)),
    lassoTop=L[sel.index[0]],
    lassoSecond=L[sel.index[1]],
    lassoThird=L[sel.index[2]],
    lassoHH=f"{coef.loc['hhsize', 'Lasso']:.3f}",
    nTrainIndex=f"{train_all.sum():,}",
)

# %% 6. Pruned tree figure and random forest importance
tree = models["Pruned tree"]().fit(X[train_all], y[train_all])
leaf_vals = sorted(tree.tree_.value[tree.tree_.children_left == -1].ravel())
leaf_rank = {round(v, 2): i + 1 for i, v in enumerate(leaf_vals)}  # 1 = lowest later welfare
# same tree with the asset variables removed, to see what it splits on instead
no_asset = [j for j, f in enumerate(Xf) if f not in ("f_asset", "f_prod", "f_hhasset", "m_asset")]
tree_na = DecisionTreeRegressor(min_samples_leaf=50, ccp_alpha=best_alpha, random_state=SEED).fit(
    X[train_all][:, no_asset], y[train_all]
)
pred_na = crossfit(
    lambda: DecisionTreeRegressor(min_samples_leaf=50, ccp_alpha=best_alpha, random_state=SEED),
    X[:, no_asset],
)
fe = tree_na.tree_.feature
save_numbers(
    treeNoAssetRoot=L[Xf[no_asset[fe[0]]]],
    treeNoAssetSecond=L[Xf[no_asset[fe[tree_na.tree_.children_left[0]]]]],
    treeNoAssetLeaves=str(tree_na.get_n_leaves()),
    rTwoTreeNoAsset=f"{r2_untreated(pred_na):.3f}",
)
print(
    "no-asset tree: root",
    L[Xf[no_asset[fe[0]]]],
    "| leaves",
    tree_na.get_n_leaves(),
    "| R2",
    round(r2_untreated(pred_na), 3),
    "| splits",
    [L[Xf[no_asset[f]]] for f in fe if f >= 0],
)
with plt.rc_context({"font.family": "serif", "font.serif": ["DejaVu Serif"]}):  # CM has no <= glyph
    fig, ax = plt.subplots(figsize=(7.6, 3.8), layout=None)
    plot_tree(
        tree,
        feature_names=[L[f] for f in Xf],
        filled=False,
        impurity=False,
        rounded=True,
        precision=2,
        fontsize=6,
        ax=ax,
    )
    # relabel sklearn's node text: samples -> households, value -> mean later welfare
    for t in ax.texts:
        lines = t.get_text().split("\n")
        out = []
        for ln in lines:
            if ln.startswith("samples = "):
                out.append(f"Households: {int(ln.split('= ')[1]):,}")
            elif ln.startswith("value = "):
                out.append(
                    f"Mean welfare: {float(ln.split('= ')[1]):.2f}".replace("-0.00", "0.00").replace(
                        "-", "\u2212"
                    )
                )
            elif " <= " in ln:
                var, cut = ln.split(" <= ")
                out.append(f"{var} \u2264 {float(cut):.2f}")
            elif ln.strip() == "True":
                out.append("Yes")
            elif ln.strip() == "False":
                out.append("No")
            else:
                out.append(ln)
        if len(lines) == 2 and lines[0].startswith("samples"):
            v = float(lines[1].split("= ")[1])
            out = [f"Final group {leaf_rank[round(v, 2)]} of {len(leaf_rank)}"] + out
        t.set_text("\n".join(out))
    save(fig, FIG / "fig_tree.pdf")
tr, te = cvs[0]
rf = models["Random forest"]().fit(X[train_all][tr], yt[tr])
pim = permutation_importance(rf, X[train_all][te], yt[te], n_repeats=10, random_state=SEED, n_jobs=-1)
imp = pd.Series(pim.importances_mean, index=[L[f] for f in Xf]).sort_values().tail(12)
fig, ax = plt.subplots(figsize=(4.6, 3.2))
ax.barh(imp.index, imp.values, color=GREY, edgecolor=BLACK, linewidth=0.5, height=0.6)
ax.set_xlabel("Increase in held-out MSE when permuted")
ax.grid(axis="y", visible=False)
save(fig, FIG / "fig_rf_importance.pdf")
save_numbers(
    treeLeaves=str(tree.get_n_leaves()),
    treeRoot=L[Xf[tree.tree_.feature[0]]],
    rfTop=imp.index[-1],
    rfSecond=imp.index[-2],
)

# %% 7. Compare the rankings and save the learned indices
hh["pov_w"] = pd.Series(score_w).groupby(ctry).rank(pct=True)
hh["pov_ml"] = pd.Series(pred["Ensemble"]).groupby(ctry).rank(pct=True)
hh["pov_pca"] = pd.Series(pc).groupby(ctry).rank(pct=True)
cands = [
    ("Consumption per person only (Project 1)", hh["r_cons"].fillna(0.5).to_numpy()),
    ("Equal-weight index (primary)", hh["pov"].to_numpy()),
    ("First principal component of the six components", hh["pov_pca"].to_numpy()),
    ("Learned weights (non-negative least squares)", hh["pov_w"].to_numpy()),
    ("ML proxy means test (ensemble)", hh["pov_ml"].to_numpy()),
]
rows, val = [], {}
for lab, sc_ in cands:
    f5, fI, r = fit_rho(sc_)
    rs = spearmanr(r[main], hh.loc[main, "hhsize"])[0]
    rp = spearmanr(r[main], hh.loc[main, "pov"])[0]
    val[lab] = (f5, fI, rs)
    fIs = "--" if np.isnan(fI) else f"{fI:.3f}"
    rows.append(f"{lab} & {f5:.3f} & {fIs} & {rs:.2f} & {rp:.2f}".replace("-0", "$-$0"))
wrow = " & ".join(f"{v:.2f}" for v in w_full)
write_table(
    "tab_index",
    "How well each poverty ranking predicts later welfare without the program",
    "tab:index",
    "lrrrr",
    [
        " & \\multicolumn{2}{c}{Rank correlation with later welfare} & \\multicolumn{2}{c}{Rank correlation with}",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
        " & Five countries & India & Household size & Equal-weight index",
    ],
    rows,
    "Untreated households. Rank correlation with later welfare: within-country Spearman correlation between the ranking "
    "(baseline data only) and the mean of the consumption, asset, food security and income indices over both endlines, "
    "averaged over countries, out of fold. India is a holdout: the learned rankings are trained on the five countries only. "
    "Household-size and index correlations are for all five-country households.",
    resize=True,
)
lab_c = list(INDEX_COMPONENTS.values())
rows = [
    "Equal (primary) & " + " & ".join("1/6" for _ in comp),
    "Learned, full sample & " + wrow,
    "Learned, range across folds & " + " & ".join(f"{a:.2f}--{b:.2f}" for a, b in zip(W.min(0), W.max(0))),
]
write_table(
    "tab_weights",
    "Weights on the six components of the poverty index",
    "tab:weights",
    "l" + "r" * len(comp),
    [" & " + " & ".join(lab_c)],
    rows,
    "Learned weights: non-negative least squares of later welfare on the six within-country component percentiles, "
    "untreated households in the five countries, normalized to sum to one. In countries where a component was not collected "
    "it is constant and does not affect the within-country ranking.",
    resize=True,
)
f5_eq, fI_eq, rs_eq = val["Equal-weight index (primary)"]
f5_w, fI_w, rs_w = val["Learned weights (non-negative least squares)"]
f5_ml, fI_ml, rs_ml = val["ML proxy means test (ensemble)"]
f5_c, fI_c, rs_c = val["Consumption per person only (Project 1)"]
save_numbers(
    fitEq=f"{f5_eq:.3f}",
    fitW=f"{f5_w:.3f}",
    fitML=f"{f5_ml:.3f}",
    fitCons=f"{f5_c:.3f}",
    fitEqIndia=f"{fI_eq:.3f}",
    fitWIndia=f"{fI_w:.3f}",
    fitMLIndia=f"{fI_ml:.3f}",
    rhoMLSize=f"{rs_ml:.2f}",
    rhoWSize=f"{rs_w:.2f}",
    wAsset=f"{w_full[comp.index('f_asset')]:.2f}",
    wCons=f"{w_full[comp.index('f_cons')]:.2f}",
    rTwoEnsemble=f"{r2_untreated(pred['Ensemble']):.3f}",
)
hh[["id", "pov_w", "pov_ml", "pov_pca"]].to_pickle(INT / "indices.pkl")
print("learned weights", dict(zip(comp, w_full.round(3))))
print("validation", {k: tuple(round(x, 3) for x in v) for k, v in val.items()})
print("pred R2", {k: round(r2_untreated(v), 3) for k, v in pred.items()})
