"""Step 09: benefit-cost ratios by baseline poverty.

Follows the authors' Table 4 method, per household, in 2014 USD PPP valued at year 3:

    benefits = 2 x 1.05 x 12 x C2 + 12 x C3 + 12 x C3 / (1.05 x 0.05)

where C2 and C3 are the monthly household consumption effects at endline 1 and
endline 2. Years 1 and 2 are valued at the endline-1 effect and the endline-2 effect
is assumed to last forever. Costs are total program costs per participant compounded
to year 3 at 5%.

Two differences from the authors: the effect is estimated directly on household-total
consumption rather than scaling the per-person effect by mean household size, and the
asset-value benefit is left out because asset values are not measured everywhere.

Reads:  scores.pkl
Writes: tab_cb
"""

import numpy as np
import pandas as pd
from config import INT, COST_TOTAL, AUTHORS_BC, DISCOUNT, N_BOOT_SMALL, SEED
from utils import cl_mean, write_table, save_numbers, cluster_boot_idx

SC = pd.read_pickle(INT / "scores.pkl")
SC["cost"] = SC["cname"].map(COST_TOTAL) * (1 + DISCOUNT) ** 3
G = {
    "Poorest third": SC["pov_t"] == 0,
    "Middle third": SC["pov_t"] == 1,
    "Least-poor third": SC["pov_t"] == 2,
    "All households": SC["pov_t"].notna(),
}


def pv(c2, c3, persist=True):
    """Present value of benefits at year 3."""
    b = 2 * (1 + DISCOUNT) * 12 * c2 + 12 * c3
    return b + (12 * c3 / ((1 + DISCOUNT) * DISCOUNT) if persist else 0)


def bc(sub, persist=True, conv=False):
    """Benefit-cost ratio for a group, with the effects C2 and C3."""
    if conv:  # authors' conversion: per-person effect x mean household size
        c2 = sub["psi_w_cons_end"].mean() * sub["hhsize"].mean()
        c3 = sub["psi_w_cons_fup"].mean() * sub["hhsize"].mean()
    else:
        c2 = sub["psi_hh_cons_end"].mean()
        c3 = sub["psi_hh_cons_fup"].mean()
    return pv(c2, c3, persist) / sub["cost"].mean(), c2, c3


# %% Ratios by poverty tercile
res = {}
for lab, msk in G.items():
    sub = SC[msk & SC["psi_hh_cons_end"].notna() & SC["psi_hh_cons_fup"].notna()].reset_index(drop=True)
    r, c2, c3 = bc(sub)
    rs, _, _ = bc(sub, persist=False)
    ra, _, _ = bc(sub, conv=True)
    boots = [bc(sub.iloc[ix])[0] for ix in cluster_boot_idx(sub["rand_unit"], N_BOOT_SMALL, SEED)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    res[lab] = dict(
        c2=c2,
        c3=c3,
        b=pv(c2, c3),
        cost=sub["cost"].mean(),
        r=r,
        lo=lo,
        hi=hi,
        rs=rs,
        ra=ra,
        n=len(sub),
        se2=cl_mean(sub["psi_hh_cons_end"], sub["rand_unit"])[1],
        se3=cl_mean(sub["psi_hh_cons_fup"], sub["rand_unit"])[1],
    )
num = lambda x, dg=2: f"{x:,.{dg}f}".replace("-", "$-$")
rows = []
for lab, o in res.items():
    if lab == "All households":
        rows.append("\\midrule")
    rows.append(
        f"{lab} & {num(o['c2'], 1)} ({o['se2']:.1f}) & {num(o['c3'], 1)} ({o['se3']:.1f}) & {num(o['b'], 0)} & {num(o['cost'], 0)} & "
        f"{num(o['r'])} & [{num(o['lo'])}, {num(o['hi'])}] & {num(o['rs'])} & {num(o['ra'])}"
    )
# check against the authors' country ratios
chk = []
for c, a in AUTHORS_BC.items():
    sub = SC[(SC["cname"] == c) & SC["psi_hh_cons_end"].notna() & SC["psi_hh_cons_fup"].notna()]
    chk.append(f"{c}: {bc(sub)[0]:.2f} (authors {a:.2f})")
lp = SC[SC["pov_t"] == 2].groupby("cname")["psi_hh_cons_fup"].mean()
lp_txt = "; ".join(f"{c} {v:.1f}" for c, v in lp.items()).replace("-", "$-$")
write_table(
    "tab_cb",
    "Benefit-cost ratios by baseline poverty",
    "tab:cb",
    "lrrrrrcrr",
    [
        " & \\multicolumn{2}{c}{Household consumption effect} & PV of & PV of & \\multicolumn{2}{c}{Benefit-cost ratio} & No & Authors'",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){6-7}",
        " & Endline 1 & Endline 2 & benefits & costs & Estimate & 95\\% CI & persistence & conversion",
    ],
    rows,
    "Experimental sample, within-country terciles of the poverty index. Household consumption effects (USD PPP per month) are "
    "doubly robust per-person effects times household size. Benefits follow the authors' Table 4: the endline-2 effect persists "
    f"from year 3 on, 5\\% discount rate; total costs per participant; asset benefits omitted. CI from {N_BOOT_SMALL} cluster-bootstrap "
    'replications. "No persistence" counts years 1 to 3 only; "Authors\' conversion" multiplies by mean household size.',
    resize=True,
)
print("country check:", "; ".join(chk), "| least-poor effects:", lp_txt)
p, l = res["Poorest third"], res["Least-poor third"]
save_numbers(
    bcPoor=f"{p['r']:.2f}",
    bcPoorLo=f"{p['lo']:.2f}",
    bcPoorHi=f"{p['hi']:.2f}",
    bcRich=f"{l['r']:.2f}",
    bcRichLo=f"{l['lo']:.2f}",
    bcRichHi=f"{l['hi']:.2f}",
    bcMid=f"{res['Middle third']['r']:.2f}",
    bcAll=f"{res['All households']['r']:.2f}",
    bcAllLo=f"{res['All households']['lo']:.2f}",
    bcAllHi=f"{res['All households']['hi']:.2f}",
    bcPoorStatic=f"{p['rs']:.2f}",
    bcRichStatic=f"{l['rs']:.2f}",
    bcAllConv=f"{res['All households']['ra']:.2f}",
)
for lab, o in res.items():
    print(
        f"{lab:18s} C2 {o['c2']:.1f} C3 {o['c3']:.1f} B {o['b']:.0f} cost {o['cost']:.0f} ratio {o['r']:.2f} [{o['lo']:.2f}, {o['hi']:.2f}] static {o['rs']:.2f} conv {o['ra']:.2f}"
    )
print(chk)
print(lp.round(1).to_dict())
save_numbers(lpHon=f"{lp['Honduras']:.1f}", lpPak=f"{lp['Pakistan']:.1f}")
