"""Step 08: Level 2, does the poverty gradient widen between the two endlines?

Under a threshold poverty trap, households near the threshold use the transfer to
move to a higher path while the poorest drift back, so the effect should hold up for
less-poor households and fade for the poorest. The gradient across baseline poverty
then gets steeper between endline 1 and endline 2. Diminishing returns predicts the
opposite sign, and a one-off windfall predicts uniform fading.

Test: stack the doubly robust scores from both endlines (households observed at both)
and regress them on the index, an endline-2 dummy and their interaction. The
interaction is the change in the gradient. Checks: the same with household size
interacted, and with stratum fixed effects in both rounds. An exploratory
asset-dynamics regression follows Balboni et al. (2022).

Reads:  scores.pkl, analysis.pkl
Writes: tab_l2, tab_assetdyn, fig_l2
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from config import INT, FIG, OUTCOMES
from utils import cl_mean, proj, sharpened_q, write_table, save_numbers, fmt, fse
from plotstyle import plt, save, BLACK, REF, pair

SC = pd.read_pickle(INT / "scores.pkl")
hh = pd.read_pickle(INT / "analysis.pkl")
SC = SC.merge(hh[["id", "geo_cluster"]], on="id", how="left")
# %% 1. Change in the gradient between endlines
res = {}
for k in OUTCOMES:
    s = SC[SC[f"psi_{k}_end"].notna() & SC[f"psi_{k}_fup"].notna()].reset_index(drop=True)
    st = pd.concat(
        [s.assign(psi=s[f"psi_{k}_end"], T=0), s.assign(psi=s[f"psi_{k}_fup"], T=1)], ignore_index=True
    )
    P = st["P"].to_numpy()
    T = st["T"].to_numpy()
    cl = st["rand_unit"].to_numpy()
    Z = np.column_stack([np.ones(len(st)), T, P, P * T])
    b, se = proj(st["psi"], Z, cl)
    # endline-2 gradient and its SE, from the same regression with the dummy flipped
    Z2 = np.column_stack([np.ones(len(st)), 1 - T, P, P * (1 - T)])
    b2, se2 = proj(st["psi"], Z2, cl)
    # size check: let the household-size gradient change too
    N = st["lnN"].to_numpy()
    b3, se3 = proj(st["psi"], np.column_stack([Z, N, N * T]), cl)
    # geography check: stratum fixed effects in both rounds
    Dm = pd.get_dummies(st["geo_cluster"], drop_first=True, dtype=float).to_numpy()
    b4, se4 = proj(st["psi"], np.column_stack([Z, Dm, Dm * T[:, None]]), cl)
    fitted = lambda bb, t, p: bb[0] + bb[1] * t + (bb[2] + bb[3] * t) * (p - 0.5)
    qe = {}
    for t in (0, 1):
        qe[t] = []
        for q in range(5):
            msk = ((st["T"] == t) & (st["pov_q"] == q)).to_numpy()
            qe[t].append(cl_mean(st["psi"].to_numpy()[msk], cl[msk]))
    res[k] = dict(
        g1=b[2],
        g1_se=se[2],
        g2=b2[2],
        g2_se=se2[2],
        chg=b[3],
        chg_se=se[3],
        p=2 * (1 - norm.cdf(abs(b[3] / se[3]))),
        chgN=b3[3],
        chgN_se=se3[3],
        chgS=b4[3],
        chgS_se=se4[3],
        n=len(s),
        p10_1=fitted(b, 0, 0.1),
        p90_1=fitted(b, 0, 0.9),
        p10_2=fitted(b, 1, 0.1),
        p90_2=fitted(b, 1, 0.9),
        qe=qe,
    )
qv = sharpened_q([res[k]["p"] for k in OUTCOMES])
for k, q in zip(OUTCOMES, qv):
    res[k]["q"] = q

rows = []
for k, lab in OUTCOMES.items():
    o = res[k]
    rows.append(
        f"{lab} & {fmt(o['g1'], o['g1_se'])} & {fmt(o['g2'], o['g2_se'])} & {fmt(o['chg'], o['chg_se'])} & {o['q']:.3f} & "
        f"{fmt(o['chgN'], o['chgN_se'])} & {fmt(o['chgS'], o['chgS_se'])} & {o['p10_1']:.2f} & {o['p90_1']:.2f} & {o['p10_2']:.2f} & {o['p90_2']:.2f} & {o['n']:,}".replace(
            " -0", " $-$0"
        )
    )
    rows.append(
        f" & {fse(o['g1_se'])} & {fse(o['g2_se'])} & {fse(o['chg_se'])} & & {fse(o['chgN_se'])} & {fse(o['chgS_se'])} & & & & & "
    )
write_table(
    "tab_l2",
    "Level 2 test: does the poverty gradient widen between endline 1 and endline 2?",
    "tab:l2",
    "lrrrrrrrrrrr",
    [
        " & \\multicolumn{3}{c}{Gradient (least poor minus poorest)} & & \\multicolumn{2}{c}{Change} & \\multicolumn{4}{c}{Fitted effect} & ",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){6-7}\\cmidrule(lr){8-11}",
        " & Endline 1 & Endline 2 & Change & $q$-value & given size & within stratum & P10, EL1 & P90, EL1 & P10, EL2 & P90, EL2 & $N$",
    ],
    rows,
    "Experimental sample, households observed at both endlines. Doubly robust scores from both endlines are stacked and regressed on "
    'the poverty index, an endline-2 indicator and their interaction (the change). "Given size" adds log household size and its '
    "interaction. Fitted effects at the 10th and 90th percentile of the index. $q$-values: Anderson sharpened across the five outcomes. "
    "Standard errors clustered at the unit of randomization. * $p<0.10$, ** $p<0.05$, *** $p<0.01$.",
    resize=True,
)

# %% 2. Figure: fitted gradients at both endlines
ORDER = ["foodsec", "increv", "fin", "cons", "asset"]
fig, axs = plt.subplots(2, 3, figsize=(7.4, 4.6))
ax = axs.ravel()
pg = np.linspace(0, 1, 50)
for j, k in enumerate(ORDER):
    o = res[k]
    for t, lab, ls in [(0, "Endline 1", "--"), (1, "Endline 2", "-")]:
        st = pair(t)
        g = o["g1"] if t == 0 else o["g2"]
        mid = (o["p10_1"] + o["p90_1"]) / 2 if t == 0 else (o["p10_2"] + o["p90_2"]) / 2
        ax[j].plot(
            pg, mid + g * (pg - 0.5), ls=ls, color=st["color"], lw=1.3, label=f"{lab}: fitted gradient"
        )
        e = np.array(o["qe"][t])
        ax[j].plot(
            np.arange(0.1, 1, 0.2),
            e[:, 0],
            st["marker"],
            color=st["color"],
            mfc=st["mfc"],
            ms=4,
            label=f"{lab}: quintile mean",
        )
    ax[j].axhline(0, color=REF, lw=0.6)
    ax[j].set_title(f"{OUTCOMES[k]}\nchange in gradient ${o['chg']:.2f}$ (SE {o['chg_se']:.2f})", fontsize=8)
    ax[j].set_xlabel("Poverty index (0 = poorest)")
    ax[j].set_xlim(0, 1)
    if j % 3 == 0:
        ax[j].set_ylabel("Effect (control SD)")
ax[0].legend(fontsize=6, loc="upper right")
# last panel: change in the gradient with 95% CIs
ch = np.array([[res[k]["chg"], res[k]["chg_se"]] for k in ORDER])
yy = np.arange(len(ORDER))[::-1]
ax[5].errorbar(ch[:, 0], yy, xerr=1.96 * ch[:, 1], fmt="o", color=BLACK, capsize=2, lw=0.9, ms=4)
ax[5].axvline(0, color=REF, lw=0.6)
ax[5].set_yticks(
    yy, ["Food\nsecurity", "Income", "Financial\ninclusion", "Consump-\ntion", "Assets"], fontsize=7
)
ax[5].set_xlabel("Endline 2 minus endline 1")
ax[5].set_title("Change in the gradient (95% CI)", fontsize=8)
save(fig, FIG / "fig_l2.pdf")

# %% 3. Exploratory asset dynamics (in the style of Balboni et al. 2022)
# Change in assets between endlines on the endline-1 level (and its square). Endline-1 assets are
# instrumented with treatment x country x poverty quintile; stratum fixed effects and baseline assets
# as controls. OLS shown for comparison (measurement error biases it towards convergence).
d = hh[hh["main"] & hh["ident"]].dropna(subset=["z_asset_end", "z_asset_fup"]).reset_index(drop=True)
d["dk"] = d["z_asset_fup"] - d["z_asset_end"]
d["k1"] = d["z_asset_end"]
d["k1sq"] = d["k1"] ** 2
inst = []
for c in d["cname"].unique():
    for q in range(5):
        nm = f"iv_{c}_{q}"
        d[nm] = d["treatment"] * (d["cname"] == c) * (d["pov_q"] == q)
        inst.append(nm)
ctrl = ["z_asset_bsl0", "m_z_asset_bsl"]
dm = d[["dk", "k1", "k1sq"] + ctrl + inst].astype(float)
dm = dm - dm.groupby(d["geo_cluster"]).transform("mean")


def tsls(endog):
    """2SLS on the demeaned data; returns coefficients, clustered SEs and the first-stage F."""
    Xe = dm[endog].to_numpy()
    Zx = dm[ctrl].to_numpy()
    Zi = dm[inst].to_numpy()
    y = dm["dk"].to_numpy()
    Zf = np.column_stack([Zx, Zi])
    Xhat = Zf @ np.linalg.lstsq(Zf, Xe, rcond=None)[0]
    R = np.column_stack([Xhat, Zx])
    Xa = np.column_stack([Xe, Zx])
    b = np.linalg.lstsq(R, y, rcond=None)[0]
    u = y - Xa @ b
    Bi = np.linalg.pinv(R.T @ R)
    S = pd.DataFrame(R * u[:, None]).groupby(d["rand_unit"].to_numpy()).sum().to_numpy()
    V = Bi @ S.T @ S @ Bi
    # first-stage F on the excluded instruments (first endogenous variable)
    e1 = Xe[:, 0] - Zx @ np.linalg.lstsq(Zx, Xe[:, 0], rcond=None)[0]
    Zr = Zi - Zx @ np.linalg.lstsq(Zx, Zi, rcond=None)[0]
    g = np.linalg.lstsq(Zr, e1, rcond=None)[0]
    rr = e1 - Zr @ g
    Fst = ((e1 @ e1 - rr @ rr) / Zi.shape[1]) / (rr @ rr / (len(y) - Zf.shape[1]))
    return b[: len(endog)], np.sqrt(np.diag(V))[: len(endog)], Fst


def ols_dm(endog):
    """OLS on the demeaned data with clustered SEs."""
    Xa = dm[endog + ctrl].to_numpy()
    y = dm["dk"].to_numpy()
    b = np.linalg.lstsq(Xa, y, rcond=None)[0]
    u = y - Xa @ b
    Bi = np.linalg.pinv(Xa.T @ Xa)
    S = pd.DataFrame(Xa * u[:, None]).groupby(d["rand_unit"].to_numpy()).sum().to_numpy()
    return b[: len(endog)], np.sqrt(np.diag(Bi @ S.T @ S @ Bi))[: len(endog)]


bo, so = ols_dm(["k1", "k1sq"])
bi, si, Fst = tsls(["k1", "k1sq"])
bl, sl, Fl = tsls(["k1"])
rows = [
    f"Endline-1 asset index & {fmt(bo[0], so[0])} & {fmt(bl[0], sl[0])} & {fmt(bi[0], si[0])}",
    f" & {fse(so[0])} & {fse(sl[0])} & {fse(si[0])}",
    f"Endline-1 asset index squared & {fmt(bo[1], so[1])} & & {fmt(bi[1], si[1])}",
    f" & {fse(so[1])} & & {fse(si[1])}",
    "\\midrule",
    f"First-stage $F$ (endline-1 assets) & & {Fl:.1f} & {Fst:.1f}",
    f"Households & {len(d):,} & {len(d):,} & {len(d):,}",
]
write_table(
    "tab_assetdyn",
    "Exploratory asset dynamics: change in the asset index between endlines",
    "tab:assetdyn",
    "lrrr",
    [" & OLS & 2SLS, linear & 2SLS, quadratic"],
    rows,
    "Experimental sample. Outcome: endline-2 minus endline-1 asset index (control SD). Endline-1 assets instrumented with "
    "treatment interacted with country and poverty quintile (25 instruments); controls: baseline asset index with a missing "
    "flag and stratum fixed effects. A negative slope means households converge back towards a common level; a trap implies "
    "a positive slope over some range (an S-shape). Standard errors clustered at the unit of randomization. "
    "* $p<0.10$, ** $p<0.05$, *** $p<0.01$.",
)

# %% Numbers for the text
for k in OUTCOMES:
    o = res[k]
    K = k.capitalize()
    save_numbers(
        **{
            f"chg{K}": f"{o['chg']:.3f}",
            f"chg{K}SE": f"{o['chg_se']:.3f}",
            f"chg{K}Q": f"{o['q']:.3f}",
            f"chgN{K}": f"{o['chgN']:.3f}",
            f"chgN{K}SE": f"{o['chgN_se']:.3f}",
            f"chgS{K}": f"{o['chgS']:.3f}",
            f"chgS{K}SE": f"{o['chgS_se']:.3f}",
            f"gOne{K}": f"{o['g1']:.3f}",
            f"gTwo{K}": f"{o['g2']:.3f}",
            f"pten{K}One": f"{o['p10_1']:.2f}",
            f"pninety{K}One": f"{o['p90_1']:.2f}",
            f"pten{K}Two": f"{o['p10_2']:.2f}",
            f"pninety{K}Two": f"{o['p90_2']:.2f}",
        }
    )
save_numbers(
    assetDynIV=f"{bl[0]:.3f}",
    assetDynIVSE=f"{sl[0]:.3f}",
    assetDynOLS=f"{bo[0]:.3f}",
    assetDynF=f"{Fl:.1f}",
    assetDynQuad=f"{bi[1]:.3f}",
    assetDynQuadSE=f"{si[1]:.3f}",
)
for k in OUTCOMES:
    o = res[k]
    print(
        f"{k:8s} g1 {o['g1']:.3f} ({o['g1_se']:.3f}) g2 {o['g2']:.3f} ({o['g2_se']:.3f}) change {o['chg']:.3f} ({o['chg_se']:.3f}) q={o['q']:.3f} "
        f"| given N {o['chgN']:.3f} ({o['chgN_se']:.3f}) | P10 {o['p10_1']:.2f}->{o['p10_2']:.2f} P90 {o['p90_1']:.2f}->{o['p90_2']:.2f}"
    )
print(
    "asset dynamics: OLS",
    bo.round(3),
    so.round(3),
    "| IV linear",
    bl.round(3),
    sl.round(3),
    "F",
    round(Fl, 1),
    "| IV quad",
    bi.round(3),
    si.round(3),
    "F",
    round(Fst, 1),
)
