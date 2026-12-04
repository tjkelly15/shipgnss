"""Shared figure style: light surface, recessive grid, fixed categorical order (L1 blue, L5 orange)."""
import matplotlib.pyplot as plt

PALETTE = {
    "surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781",
    "grid": "#e1e0d9", "axis": "#c3c2b7",
    "series": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"],
}
BAND_STYLE = {"1": dict(color="#2a78d6", marker="o", label="L1"),
              "5": dict(color="#eb6834", marker="^", label="L5")}


def apply_style():
    p = PALETTE
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11,
        "figure.facecolor": p["surface"], "axes.facecolor": p["surface"], "savefig.facecolor": p["surface"],
        "axes.edgecolor": p["axis"], "axes.labelcolor": p["ink2"], "xtick.color": p["muted"],
        "ytick.color": p["muted"], "xtick.labelcolor": p["ink2"], "ytick.labelcolor": p["ink2"],
        "axes.grid": True, "grid.color": p["grid"], "grid.linewidth": 1, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "text.color": p["ink"], "axes.titlesize": 12.5,
    })
