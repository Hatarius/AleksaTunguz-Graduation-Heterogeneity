"""Helper functions used across the pipeline: regressions with clustered standard
errors, the cross-fitted doubly robust (AIPW) scores, the cluster bootstrap, and
the writers for LaTeX tables and for the numbers quoted in the paper.
"""

import json
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from config import INT, TAB, CSV, SEED


# %% Regressions and formatting
def fe_ols(d, y, X, fe="geo_cluster", cluster="rand_unit"):
    """OLS of y on X with `fe` fixed effects absorbed (like Stata's areg) and
    standard errors clustered at `cluster`. Returns (coef, se, N)."""
    d = d.dropna(subset=[y] + X)
    M = d[[y] + X].astype(float)
    if fe is not None:
        M = M - M.groupby(d[fe]).transform("mean")
    Y = M[y].to_numpy()
    Z = M[X].to_numpy()
    keep = Z.std(0) > 1e-10
    Z = Z[:, keep]
    names = [x for x, k in zip(X, keep) if k]
    XtXi = np.linalg.pinv(Z.T @ Z)
    b = XtXi @ (Z.T @ Y)
    e = Y - Z @ b
    S = pd.DataFrame(Z * e[:, None]).groupby(d[cluster].to_numpy()).sum().to_numpy()
    G = len(S)
    n, k = Z.shape
    V = XtXi @ (S.T @ S) @ XtXi * G / (G - 1) * (n - 1) / max(n - k, 1)
    fe_ols.r2 = 1 - (e @ e) / ((Y - Y.mean()) @ (Y - Y.mean()))  # within R2, read by step 02
    return pd.Series(b, names), pd.Series(np.sqrt(np.diag(V)), names), len(d)


def ols(d, y, X, cluster="rand_unit"):
    """OLS with an intercept and clustered standard errors."""
    d = d.dropna(subset=[y] + X).copy()
    d["_const"] = 1.0
    return fe_ols(d, y, ["_const"] + X, fe=None, cluster=cluster)


def cl_mean(v, cl):
    """Mean of v and its cluster-robust standard error."""
    v = np.asarray(v, float)
    m = v.mean()
    g = pd.Series(v - m).groupby(np.asarray(cl)).sum()
    G = len(g)
    return m, np.sqrt((g**2).sum() * G / (G - 1)) / len(v)


def wls(y, Z, w, cl):
    """Weighted least squares with clustered standard errors."""
    Zw = Z * w[:, None]
    XtXi = np.linalg.pinv(Z.T @ Zw)
    b = XtXi @ (Zw.T @ y)
    u = (y - Z @ b) * w
    S = pd.DataFrame(Z * u[:, None]).groupby(np.asarray(cl)).sum().to_numpy()
    G = len(S)
    return b, np.sqrt(np.diag(XtXi @ (S.T @ S) @ XtXi * G / (G - 1)))


def stars(b, se):
    """Significance stars from a two-sided normal test."""
    t = abs(b / se) if se > 0 else 0
    return "***" if t > 2.576 else "**" if t > 1.96 else "*" if t > 1.645 else ""


def fmt(b, se=None, d=3, star=True):
    """Coefficient as LaTeX text, with stars if se is given."""
    s = f"{b:.{d}f}".replace("-", "$-$")
    if se is not None and star:
        s += stars(b, se)
    return s


def fse(se, d=3):
    return f"({se:.{d}f})"


# %% Learners and doubly robust scores
def gbr(seed=SEED):
    """Gradient boosting regressor used for most nuisance models."""
    return HistGradientBoostingRegressor(
        max_iter=200, max_depth=3, learning_rate=0.05, min_samples_leaf=30, random_state=seed
    )


def gbc(seed=SEED):
    """Gradient boosting classifier (propensity models)."""
    return HistGradientBoostingClassifier(
        max_iter=200, max_depth=3, learning_rate=0.05, min_samples_leaf=30, random_state=seed
    )


def aipw_scores(Y, D, e, X, groups, n_folds=5, learner=gbr):
    """Cross-fitted AIPW scores with a known propensity e:

        psi = mu1(X) - mu0(X) + D (Y - mu1(X)) / e - (1 - D) (Y - mu0(X)) / (1 - e)

    mu0 and mu1 are fit on the other folds (grouped by village), so a household's
    own outcome is never used to predict it. Returns (psi, mu0, mu1, m)."""
    Y = np.asarray(Y, float)
    D = np.asarray(D, int)
    e = np.asarray(e, float)
    X = np.asarray(X, float)
    mu0 = np.full(len(Y), np.nan)
    mu1 = mu0.copy()
    m = mu0.copy()
    for tr, te in GroupKFold(n_folds).split(X, groups=groups):
        t0, t1 = tr[D[tr] == 0], tr[D[tr] == 1]
        mu0[te] = learner().fit(X[t0], Y[t0]).predict(X[te])
        mu1[te] = learner().fit(X[t1], Y[t1]).predict(X[te])
        m[te] = learner().fit(X[tr], Y[tr]).predict(X[te])
    psi = mu1 - mu0 + D * (Y - mu1) / e - (1 - D) * (Y - mu0) / (1 - e)
    return psi, mu0, mu1, m


def r2_oof(y, pred):
    """Out-of-sample R2."""
    y = np.asarray(y)
    pred = np.asarray(pred)
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def cluster_boot_idx(clusters, n_boot, seed=SEED):
    """Yield row indices for each cluster-bootstrap draw."""
    rng = np.random.default_rng(seed)
    cl = np.asarray(clusters)
    uniq, inv = np.unique(cl, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(uniq))]
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        yield np.concatenate([members[k] for k in pick])


# %% Output: LaTeX tables and numbers for the text
def write_table(name, caption, label, colspec, header, body, notes, size="\\small", resize=False):
    """Write a booktabs table to output/tables/<name>.tex and a CSV copy.

    header and body are lists of LaTeX rows without the closing \\\\. With
    resize=True the table is scaled to the text width and the notes go in a
    minipage, since threeparttable cannot measure a resized tabular."""
    tab = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule"] + [h + " \\\\" for h in header] + ["\\midrule"]
    for r in body:
        tab.append(r if r in ("\\midrule", "\\addlinespace") else r + " \\\\")
    tab += ["\\bottomrule", "\\end{tabular}"]
    lines = ["\\begin{table}[H]", "\\centering", size, f"\\caption{{{caption}}}", f"\\label{{{label}}}"]
    if resize:
        lines += (
            ["\\resizebox{\\linewidth}{!}{%"]
            + tab
            + [
                "}",
                "\\par\\smallskip",
                "\\begin{minipage}{\\linewidth}\\footnotesize",
                f"\\textit{{Notes:}} {notes}",
                "\\end{minipage}",
            ]
        )
    else:
        lines += (
            ["\\begin{threeparttable}"]
            + tab
            + [
                "\\begin{tablenotes}[flushleft]",
                "\\footnotesize",
                f"\\item \\textit{{Notes:}} {notes}",
                "\\end{tablenotes}",
                "\\end{threeparttable}",
            ]
        )
    lines.append("\\end{table}")
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    table_to_csv(name, caption, header, body, notes)


def _plain(cell):
    """Strip LaTeX markup from a table cell."""
    c = cell.strip()
    c = re.sub(r"\\multicolumn\{\d+\}\{[^}]*\}\{(.*)\}$", r"\1", c)
    c = re.sub(r"\\(textit|textbf|emph)\{([^}]*)\}", r"\2", c)
    c = c.replace("$-$", "-").replace("\\quad", "").replace("$^{\\dagger}$", " (q<0.10)")
    c = re.sub(r"\\(hat|widehat|bar|mathrm)\{([^}]*)\}", r"\2", c)
    for a, b in [
        ("\\%", "%"),
        ("\\&", "&"),
        ("$", ""),
        ("\\beta", "beta"),
        ("\\gamma", "gamma"),
        ("\\Lambda", "Lambda"),
        ("\\approx", "~"),
        ("\\tau", "tau"),
        ("_{RCT}", "_RCT"),
        ("{", ""),
        ("}", ""),
        ("\\", ""),
    ]:
        c = c.replace(a, b)
    return c.strip()


def _split_row(r):
    """Split a LaTeX row into plain cells, padding multicolumn cells."""
    cells = []
    for c in re.split(r"(?<!\\)&", r):
        m = re.match(r"\s*\\multicolumn\{(\d+)\}", c)
        n = int(m.group(1)) if m else 1
        cells += [_plain(c)] + [""] * (n - 1)
    return cells


def table_to_csv(name, caption, header, body, notes):
    """CSV copy of a table: header rows, body, then caption and notes."""
    import csv

    rows = []
    for h in header:
        if not h.strip().startswith("\\cmidrule"):
            rows.append(_split_row(h))
    for r in body:
        if r.strip() in ("\\midrule", "\\addlinespace") or r.strip().startswith("\\cmidrule"):
            continue
        rows.append(_split_row(r))
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    rows += [
        [""] * width,
        ["Table: " + _plain(caption)] + [""] * (width - 1),
        ["Notes: " + _plain(notes)] + [""] * (width - 1),
    ]
    with open(CSV / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)


NUM_FILE = INT / "numbers.json"


def save_numbers(**kw):
    """Store numbers quoted in the paper; each key becomes a LaTeX macro \\n<Key>."""
    cur = json.loads(NUM_FILE.read_text()) if NUM_FILE.exists() else {}
    for k, v in kw.items():
        assert re.fullmatch("[A-Za-z]+", k), k
        cur[k] = v
    NUM_FILE.write_text(json.dumps(cur, indent=1))


def write_number_macros():
    """Write all stored numbers to numbers.tex (macros) and numbers.csv."""
    cur = json.loads(NUM_FILE.read_text())
    lines = ["% Generated by code/11_numbers.py. Do not edit by hand."]
    for k, v in sorted(cur.items()):
        val = (
            str(v).replace("-", "$-$")
            if isinstance(v, (int, float)) or re.fullmatch(r"-?[\d.,]+", str(v))
            else str(v)
        )
        lines.append(f"\\newcommand{{\\n{k}}}{{{val}}}")
    (TAB / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.Series(cur, name="value").rename_axis("key").to_csv(CSV / "numbers.csv", encoding="utf-8")


def sharpened_q(p):
    """Anderson (2008) sharpened two-stage q-values (Benjamini, Krieger and Yekutieli 2006)."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    ps = p[order]
    qv = np.ones(m)

    def n_rej(level):
        ok = [i + 1 for i in range(m) if ps[i] <= (i + 1) * level / m]
        return max(ok) if ok else 0

    for q in np.arange(1.0, 0.0, -0.001):
        q1 = q / (1 + q)
        r = n_rej(q1)
        q2 = q1 * m / (m - r) if r < m else q1 * m
        k = n_rej(q2)
        for i in range(k):
            qv[order[i]] = q
    return qv


def proj(psi, Z, cl):
    """Regress doubly robust scores on Z (Z includes the intercept), clustered SEs."""
    return wls(np.asarray(psi, float), np.asarray(Z, float), np.ones(len(psi)), cl)
