"""Step 02a: describe the experiment.

Table 1 (tab_sites): the five sites, with design, package, survey timing and response.
Table 2 (tab_desc): outcomes and baseline characteristics by arm and survey round,
    with normalized differences and a joint balance test.
Figure 1 (fig_map): where the programs ran.
Figure 2 (fig_traj): raw outcomes over the three rounds for the poorest and the
    least-poor fifth of households, by arm.
Figure 4 (fig_index): what the poverty index measures, and household size under
    the index versus consumption per person.

Reads:  analysis.pkl
Writes: the tables and figures above, plus numbers for the text
"""

import numpy as np
import pandas as pd
from scipy.stats import norm, chi2
from mpl_toolkits.basemap import Basemap
from config import INT, FIG, MAIN, INDEX_COMPONENTS, TRANSFER
from utils import fe_ols, write_table, save_numbers
from plotstyle import plt, save, ACCENT, MARKERS, BLACK, GREY

hh = pd.read_pickle(INT / "analysis.pkl")
m = hh[hh["main"]].copy()

# Site facts from Banerjee et al. (2015), Figure 1. b2t, t2e1, e12: months between the midpoints of
# baseline and transfer, transfer and endline 1, and the two endlines.
SITE = {
    "Ethiopia": dict(
        region="Tigray",
        design="Household",
        asset="Sheep and goats",
        transfer="Jun 2010--Jan 2011",
        b2t=6,
        t2e1=21,
        e12=13,
    ),
    "Ghana": dict(
        region="Northern",
        design="Village, then household",
        asset="Goats and hens",
        transfer="Jul 2011--Jul 2012",
        b2t=10,
        t2e1=18,
        e12=12,
    ),
    "Honduras": dict(
        region="Lempira",
        design="Village, then household",
        asset="Chickens",
        transfer="Aug 2009--Aug 2010",
        b2t=15,
        t2e1=25,
        e12=13,
    ),
    "Pakistan": dict(
        region="Sindh",
        design="Household",
        asset="Goats",
        transfer="Dec 2008--May 2010",
        b2t=11,
        t2e1=25,
        e12=7,
    ),
    "Peru": dict(
        region="Cusco",
        design="Village, then household",
        asset="Guinea pigs",
        transfer="Feb 2011--Jun 2011",
        b2t=7,
        t2e1=29,
        e12=12,
    ),
    "India": dict(
        region="West Bengal",
        design="Household",
        asset="Goats",
        transfer="Feb 2007--Mar 2008",
        b2t=0,
        t2e1=23,
        e12=15,
    ),
}


# %% 1. Table 1: the five sites
def site_col(g, c):
    """One column of Table 1 for country c."""
    s = SITE[c]
    ctl = g[g["treatment"] == 0]
    return [
        f"{len(g):,}",
        f"{g['geo'].nunique():,}",
        s["design"],
        f"{g.loc[g['geo_cluster'] != 0, 'treatment'].mean():.2f}",
        f"{(ctl['geo_cluster'] == 0).mean():.2f}",
        f"{TRANSFER[c]:,.0f}",
        s["asset"],
        s["transfer"],
        f"{s['b2t']}",
        f"{s['t2e1']}",
        f"{s['e12']}",
        f"{s['t2e1'] + s['e12']}",
        f"{g['attrition_end'].eq(0).mean():.2f}",
        f"{g['attrition_fup'].eq(0).mean():.2f}",
    ]


labels = [
    "Households",
    "Villages",
    "Randomized by",
    "Share assigned to treatment$^a$",
    "Controls in pure-control villages$^b$",
    "Package value (USD PPP)",
    "Most common asset",
    "Asset transfers",
    "Baseline to transfer",
    "Transfer to endline 1",
    "Endline 1 to endline 2",
    "Transfer to endline 2",
    "Endline 1",
    "Endline 2",
]
cols = {c: site_col(m[m["cname"] == c], c) for c in MAIN}
rows = ["\\multicolumn{6}{l}{\\textit{A. Design and package}}"]
for i, lab in enumerate(labels):
    if i == 8:
        rows += [
            "\\addlinespace",
            "\\multicolumn{6}{l}{\\textit{B. Timing (months between survey midpoints)}}",
        ]
    if i == 12:
        rows += ["\\addlinespace", "\\multicolumn{6}{l}{\\textit{C. Share of households surveyed}}"]
    rows.append(f"\\quad {lab} & " + " & ".join(cols[c][i] for c in MAIN))
write_table(
    "tab_sites",
    "The five sites of the experiment",
    "tab:sites",
    "l" + "c" * len(MAIN),
    [" & " + " & ".join(f"{c}" for c in MAIN), " & " + " & ".join(f'({SITE[c]["region"]})' for c in MAIN)],
    rows,
    "$^a$Among households in randomized strata. $^b$Share of control households living in villages where no one was "
    "treated. Package value is the direct cost of the asset and stipend per household. Dates and months are from "
    "Figure 1 of Banerjee et al. (2015).",
    resize=True,
)

# %% 2. Table 2: outcomes and covariates by arm and round
# Uses the experimental sample, so the pure-control villages in Ghana, Honduras and Peru do not
# distort the pooled means by arm.
m_all = m
m = m_all[m_all["ident"]].copy()


def w99(v, g):
    """Winsorize at the 99th percentile within group g."""
    hi = v.groupby(g).transform(lambda x: x.quantile(0.99))
    return v.clip(upper=hi)


inc = {
    r: m[[f"iagri_month_{r}", f"ibusiness_month_{r}", f"ipaidlabor_month_{r}", f"ranimals_month_{r}"]].sum(
        axis=1, min_count=1
    )
    for r in ["end", "fup"]
}
inc["bsl"] = m["b_inc"]
VARS = [
    (
        "Consumption per person (USD/month)",
        {"bsl": m["b_cons"], "end": m["ctotal_pcmonth_end"], "fup": m["ctotal_pcmonth_fup"]},
        True,
    ),
    (
        "Asset index (SD)",
        {"bsl": m["b_asset"], "end": m["asset_index_end"], "fup": m["asset_index_fup"]},
        False,
    ),
    (
        "Food security index (SD)",
        {"bsl": m["b_foodsec"], "end": m["index_foodsecurity_end"], "fup": m["index_foodsecurity_fup"]},
        False,
    ),
    ("Income and revenue (USD/month)", inc, True),
    ("Savings (USD)", {"bsl": m["b_sav"], "end": m["sav_totalamt_end"], "fup": m["sav_totalamt_fup"]}, True),
    (
        "Loans outstanding (USD)",
        {"bsl": m["b_loan"], "end": m["loan_totalamt_end"], "fup": m["loan_totalamt_fup"]},
        True,
    ),
    (
        "Self-rated economic status (1--10)",
        {
            "bsl": m["b_percep"],
            "end": m["percep_econ_end"].where(m["percep_econ_end"] > 0),
            "fup": m["percep_econ_fup"].where(m["percep_econ_fup"] > 0),
        },
        False,
    ),
]
BASE_ONLY = [
    ("Poverty index (0 = poorest, 1 = least poor)", m["pov"]),
    ("Household size", m["hhsize_bsl"]),
    ("Respondent physical health (index)", m["b_health"]),
    ("Respondent mental health (index)", m["b_mental"]),
]
T = m["treatment"].eq(1)
surveyed = {"end": m["attrition_end"].eq(0), "fup": m["attrition_fup"].eq(0)}
f2 = lambda x: f"{x:,.2f}".replace("-", "$-$") if abs(x) < 100 else f"{x:,.0f}"


def balance(v):
    """Normalized difference (treated minus control, within stratum) with stars."""
    d = m.assign(_v=v).dropna(subset=["_v"])
    b, se, _ = fe_ols(d, "_v", ["treatment"])
    sd = np.sqrt((d.loc[d.treatment == 0, "_v"].var() + d.loc[d.treatment == 1, "_v"].var()) / 2)
    p = 2 * (1 - norm.cdf(abs(b["treatment"] / se["treatment"])))
    star = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
    return f"{b['treatment'] / sd:.3f}".replace("-", "$-$") + (f"$^{{{star}}}$" if star else "")


rows = ["\\multicolumn{8}{l}{\\textit{A. Outcomes}}"]
for lab, vals, dollar in VARS:
    cells = []
    for r in ["bsl", "end", "fup"]:
        v = vals[r].astype(float)
        if r != "bsl":
            v = v.where(surveyed[r])
        if dollar:
            v = w99(v, m["cname"])
        cells += [f2(v[~T].mean()), f2(v[T].mean())]
        if r == "bsl":
            cells.append(balance(v))
    rows.append(f"\\quad {lab} & " + " & ".join(cells))
rows += ["\\addlinespace", "\\multicolumn{8}{l}{\\textit{B. Baseline characteristics}}"]
for lab, v in BASE_ONLY:
    v = v.astype(float)
    rows.append(f"\\quad {lab} & {f2(v[~T].mean())} & {f2(v[T].mean())} & {balance(v)} & & & & ")
rows += ["\\addlinespace", "\\multicolumn{8}{l}{\\textit{C. Sample}}"]
rows.append(
    "\\quad Households & "
    + f"{(~T).sum():,} & {T.sum():,} & & "
    + " & ".join(f"{(surveyed[r] & ~T).sum():,} & {(surveyed[r] & T).sum():,}" for r in ["end", "fup"])
)
rows.append(
    "\\quad Share surveyed & 1.00 & 1.00 & & "
    + " & ".join(f"{surveyed[r][~T].mean():.3f} & {surveyed[r][T].mean():.3f}" for r in ["end", "fup"])
)
# joint balance test, as in step 02
jv = []
for lab, vals, _ in VARS:
    m[f"_j{len(jv)}"] = vals["bsl"].astype(float).fillna(0)
    m[f"_m{len(jv)}"] = vals["bsl"].isna().astype(int)
    jv += [f"_j{len(jv)}", f"_m{len(jv)}"]
for lab, v in BASE_ONLY:
    m[f"_j{len(jv)}"] = v.astype(float).fillna(0)
    m[f"_m{len(jv)}"] = v.isna().astype(int)
    jv += [f"_j{len(jv)}", f"_m{len(jv)}"]
M = m[["treatment"] + jv].astype(float)
M = M - M.groupby(m["geo_cluster"]).transform("mean")
Z = M[jv].to_numpy()
Z = Z[:, Z.std(0) > 1e-10]
Yt = M["treatment"].to_numpy()
XtXi = np.linalg.pinv(Z.T @ Z)
bj = XtXi @ Z.T @ Yt
ej = Yt - Z @ bj
Sg = pd.DataFrame(Z * ej[:, None]).groupby(m["rand_unit"].to_numpy()).sum().to_numpy()
pj = 1 - chi2.cdf(bj @ np.linalg.pinv(XtXi @ Sg.T @ Sg @ XtXi) @ bj, Z.shape[1])
save_numbers(jointBalanceExpP=f"{pj:.2f}")
rows.append(f"\\quad Joint balance test ($p$-value) & & & {pj:.2f} & & & & ")
write_table(
    "tab_desc",
    "Outcomes and baseline characteristics by treatment arm and survey round",
    "tab:desc",
    "lrrrrrrr",
    [
        " & \\multicolumn{3}{c}{Baseline} & \\multicolumn{2}{c}{Endline 1} & \\multicolumn{2}{c}{Endline 2}",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
        " & Control & Treated & Norm.\\ diff. & Control & Treated & Control & Treated",
    ],
    rows,
    "Experimental sample (households in randomized strata; pure-control villages excluded), means. Dollar values are 2014 USD PPP, winsorized at the 99th percentile within country and round. "
    "Normalized difference: treated minus control within randomization stratum, divided by the pooled standard deviation; "
    "stars from stratum fixed-effects regressions clustered at the unit of randomization. The joint test regresses treatment "
    "on all baseline variables. Savings were not recorded at baseline in Ethiopia and Pakistan. * $p<0.10$, ** $p<0.05$, *** $p<0.01$.",
    resize=True,
)

# %% 3. Figure 1: map of the sites
LOC = {
    "Ethiopia": (13.8, 39.3),
    "Ghana": (9.6, -0.9),
    "Honduras": (14.4, -88.5),
    "Pakistan": (24.8, 68.0),
    "Peru": (-14.4, -71.6),
    "India": (24.1, 88.3),
}
OFF = {
    "Ethiopia": (8, -10),
    "Ghana": (-12, -24),
    "Honduras": (6, 8),
    "Pakistan": (-30, 10),
    "Peru": (8, -4),
    "India": (6, 10),
}
mp = Basemap(projection="mill", llcrnrlat=-30, urcrnrlat=38, llcrnrlon=-110, urcrnrlon=100, resolution="c")
fig, ax = plt.subplots(figsize=(7.2, 7.2 * (mp.ymax - mp.ymin) / (mp.xmax - mp.xmin)), layout=None)
mp.ax = ax
mp.fillcontinents(color="#e6e6e6", lake_color="white")
mp.drawcountries(linewidth=0.3, color="#9a9a9a")
mp.drawcoastlines(linewidth=0.3, color="#9a9a9a")
for c, (la, lo) in LOC.items():
    x, y = mp(lo, la)
    g = hh[hh["cname"] == c]
    n = len(g)
    held = c == "India"
    ax.scatter(
        x, y, s=n / 12, facecolor="white" if held else ACCENT[0], edgecolor=ACCENT[0], linewidth=1, zorder=5
    )
    txt = f"{c} ({SITE[c]['region']})\n{n:,} households" + (
        "\nheld out" if held else f"\n{g.loc[g['geo_cluster'] != 0, 'treatment'].mean():.0%} treated"
    )
    ax.annotate(
        txt,
        (x, y),
        xytext=OFF[c],
        textcoords="offset points",
        fontsize=6.5,
        ha="left" if OFF[c][0] > 0 else "right",
        va="center",
        color=BLACK,
    )
ax.set_axis_off()
fig.subplots_adjust(0, 0, 1, 1)
save(fig, FIG / "fig_map.pdf")

# %% 4. Figure 2: raw trajectories, poorest vs least-poor fifth
PAN = [
    ("Consumption per person (USD/month)", VARS[0][1], True),
    ("Income and revenue (USD/month)", VARS[3][1], True),
    ("Asset index (SD)", VARS[1][1], False),
    ("Food security index (SD)", VARS[2][1], False),
]
fig, ax = plt.subplots(1, 4, figsize=(7.6, 2.5))
for j, (lab, vals, dollar) in enumerate(PAN):
    for q, qlab, col in [(0, "Poorest fifth", ACCENT[1]), (4, "Least-poor fifth", ACCENT[0])]:
        for t, tlab, ls, mfc in [(1, "treated", "-", None), (0, "control", "--", "white")]:
            ys = []
            for r in ["bsl", "end", "fup"]:
                v = vals[r].astype(float)
                if r != "bsl":
                    v = v.where(surveyed[r])
                if dollar:
                    v = w99(v, m["cname"])
                ys.append(v[(m["pov_q"] == q) & (m["treatment"] == t)].mean())
            ax[j].plot(
                [0, 1, 2],
                ys,
                ls=ls,
                marker="o",
                color=col,
                mfc=mfc or col,
                ms=3.5,
                lw=1.1,
                label=f"{qlab}, {tlab}",
            )
    ax[j].set_xticks([0, 1, 2], ["Base-\nline", "End-\nline 1", "End-\nline 2"])
    ax[j].set_title(lab, fontsize=8)
    ax[j].set_xlim(-0.25, 2.25)
handles, labs = ax[0].get_legend_handles_labels()
fig.legend(handles, labs, loc="outside lower center", ncol=4, fontsize=7)
save(fig, FIG / "fig_traj.pdf")

# raw treated-control gaps at endline 2 in the poorest and least-poor fifth (quoted in the text)
gaps = {}
for lab, key in [("Cons", 0), ("Inc", 3)]:
    vals = VARS[key][1]
    v = w99(vals["fup"].astype(float).where(surveyed["fup"]), m["cname"])
    for q, nm in [(0, "Poor"), (4, "Rich")]:
        g = v[(m["pov_q"] == q) & T].mean() - v[(m["pov_q"] == q) & ~T].mean()
        c0 = v[(m["pov_q"] == q) & ~T].mean()
        gaps[f"raw{lab}Gap{nm}"] = f"{g:.1f}"
        gaps[f"raw{lab}Ctl{nm}"] = f"{c0:.1f}"
cons_b = w99(m_all["b_cons"], m_all["cname"])
save_numbers(
    **gaps,
    consBslMean=f"{cons_b.mean():.0f}",
    consBslPoor=f"{cons_b[m_all['pov_q'] == 0].mean():.0f}",
    consBslRich=f"{cons_b[m_all['pov_q'] == 4].mean():.0f}",
    respFupPak=f"{m_all.loc[m_all['cname'] == 'Pakistan', 'attrition_fup'].eq(0).mean():.2f}",
)
print(gaps)

# %% 5. Figure 4: what the poverty index measures (full five-country sample)
m = m_all
m["cons_q"] = m.groupby("cname")["r_cons"].transform(
    lambda v: pd.qcut(v.rank(method="first"), 5, labels=False)
)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
for j, (c, lab) in enumerate(INDEX_COMPONENTS.items()):
    r = c.replace("f_", "r_")
    ax[0].plot(
        range(1, 6), 100 * m.groupby("pov_q")[r].mean(), marker=MARKERS[j], ms=3.5, color=ACCENT[j], label=lab
    )
ax[0].set_xticks(range(1, 6), ["1\npoorest", "2", "3", "4", "5\nleast poor"])
ax[0].set_xlabel("Fifth of the poverty index (within country)")
ax[0].set_ylabel("Mean rank of the component (0 to 100)")
ax[0].set_title("(a) Every component rises with the index", loc="left")
ax[0].legend(fontsize=6.5, loc="upper left")
sz_p = m.groupby("pov_q")["hhsize"].mean()
sz_c = m.groupby("cons_q")["hhsize"].mean()
ax[1].plot(
    range(1, 6),
    sz_c,
    marker="s",
    color=GREY,
    mfc="white",
    ls="--",
    label="Households ranked by consumption per person",
)
ax[1].plot(range(1, 6), sz_p, marker="o", color=BLACK, label="Households ranked by the poverty index")
ax[1].set_xticks(range(1, 6), ["1\npoorest", "2", "3", "4", "5\nleast poor"])
ax[1].set_xlabel("Fifth of the ranking (within country)")
ax[1].set_ylabel("Mean household size (members)")
ax[1].set_title("(b) Household size under the two rankings", loc="left")
ax[1].legend(loc="upper right")
save(fig, FIG / "fig_index.pdf")
