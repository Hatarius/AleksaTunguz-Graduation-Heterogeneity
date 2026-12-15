"""Matplotlib settings shared by all figures.

Computer Modern font to match the paper, boxed axes with inward ticks and no grid.
Single estimates are black/grey; the muted ACCENT palette is used only when several
series share a panel, and each series also gets its own marker or line style so the
figures still read in black and white.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLACK = "#000000"
GREY = "#7a7a7a"
LIGHT = "#c8c8c8"
ACCENT = [
    "#1b3a5c",
    "#a63d2f",
    "#5b8a72",
    "#a87516",
    "#6d4c7d",
    "#3f3f3f",
]  # navy, brick, sage, ochre, plum, charcoal
MARKERS = ["o", "s", "D", "^", "v", "P"]
LINES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]
REF = GREY  # zero and reference lines

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "axes.edgecolor": BLACK,
        "axes.linewidth": 0.7,
        "axes.labelcolor": BLACK,
        "text.color": BLACK,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.grid": False,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.color": BLACK,
        "ytick.color": BLACK,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "lines.linewidth": 1.3,
        "lines.markersize": 4.5,
        "errorbar.capsize": 2,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "figure.constrained_layout.use": True,
    }
)


def pair(t):
    """Marker style for a two-series comparison: t=0 hollow grey, t=1 filled black."""
    return dict(color=GREY, mfc="white", marker="o") if t == 0 else dict(color=BLACK, mfc=BLACK, marker="o")


def save(fig, path):
    """Save as PDF for the paper plus a PNG copy."""
    fig.savefig(path)
    fig.savefig(str(path).replace(".pdf", ".png"), dpi=200)
    plt.close(fig)
