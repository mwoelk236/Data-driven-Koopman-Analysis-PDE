"""
Shared plotting style for all paper figures.

Every figure imports this module, so fonts, colors, markers, and method
names are identical across the case studies.
"""

import os
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# Width of a single-column figure in the manuscript [inch]
FIG_WIDTH = 6.5


def set_style():
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 12,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "legend.fontsize": 12,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "lines.linewidth": 1.4,
        "lines.markersize": 5,
        "axes.linewidth": 0.8,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


# One color and marker per method. Pruned variants keep the color and use a
# hollow marker, so a method and its pruned version are easy to pair.
METHODS = {
    "Analytical": {"color": "black",    "marker": "o", "ls": "-"},
    "DMD":        {"color": "tab:blue", "marker": "x", "ls": "--"},
    "EDMD":       {"color": "tab:green", "marker": "s", "ls": "-."},
    "POD-EDMD":   {"color": "tab:orange", "marker": "^", "ls": ":"},
    "DFT-EDMD":   {"color": "tab:red", "marker": "D", "ls": (0, (5, 2, 1, 2))},
}

# Style of the true solution in prediction plots
TRUTH = {"color": "0.6", "lw": 3.0, "ls": "-", "label": "True"}


def label(method, pruned=False):
    return f"{method} (pruned)" if pruned else method


def line_kw(method, pruned=False):
    """Keyword arguments for ax.plot of a predicted profile."""
    s = METHODS[method]
    return {"color": s["color"], "ls": s["ls"], "lw": 1.4,
            "label": label(method, pruned)}


def scatter_kw(method, pruned=False, size=22):
    """Keyword arguments for ax.scatter of eigenvalues."""
    s = METHODS[method]
    hollow = pruned or method == "Analytical"
    kw = {"marker": s["marker"], "s": size, "linewidths": 1.0,
          "label": label(method, pruned)}
    if s["marker"] in ("x", "+"):
        kw["color"] = s["color"]
    elif hollow:
        kw["facecolors"] = "none"
        kw["edgecolors"] = s["color"]
    else:
        kw["color"] = s["color"]
    return kw


# File formats written by save(). The fluidized bed scripts set
# plot_style.FORMATS = ("png",) to save PNG only.
FORMATS = ("pdf", "png")


def save(fig, outdir, name):
    """Save a figure in each format of FORMATS (PDF for LaTeX, PNG for quick viewing)."""
    os.makedirs(outdir, exist_ok=True)
    for ext in FORMATS:
        fig.savefig(os.path.join(outdir, name + "." + ext))
    plt.close(fig)
    print(f"Saved {name}")


# ------------------------------------------------------------------
# Layout helpers used by all multi-panel figures
# ------------------------------------------------------------------
def shared_labels(fig, xlabel=None, ylabel=None):
    """One x label and one y label for the whole figure."""
    if xlabel is not None:
        fig.supxlabel(xlabel, fontsize=plt.rcParams["axes.labelsize"])
    if ylabel is not None:
        fig.supylabel(ylabel, fontsize=plt.rcParams["axes.labelsize"])


# Place of every method in the legends. Each column is one representation of
# the field (grid values, POD, DFT). The top row holds DMD and the full
# dictionaries, the bottom row the pruned dictionaries.
LEGEND_GRID = [
    ["DMD",           "POD-EDMD",          "DFT-EDMD"],
    ["EDMD (pruned)", "POD-EDMD (pruned)", "DFT-EDMD (pruned)"],
]
# Same methods as one list, e.g. for the order of the table rows
METHOD_ORDER = [m for pair in zip(*LEGEND_GRID) for m in pair]

# Compact legend, so that four columns fit within FIG_WIDTH
LEGEND_KW = {"fontsize": 10, "columnspacing": 1.0, "handlelength": 1.5,
             "handletextpad": 0.5, "frameon": False}


def figure_legend(fig, axes, ncol=4, below=True, both_rows=False, grid=True):
    """
    One legend for the whole figure, placed outside the plotting areas,
    collected from all axes without duplicate entries.

    With grid=False (fluidized bed figures), the entries are placed in ncol
    columns in the order in which they appear. Otherwise, methods are placed
    on LEGEND_GRID, so each method has the same row and column in every
    figure. Other entries (True, Analytical, ...) form a column on the left. An empty row is dropped unless both_rows=True, which
    keeps two rows so that figures shown side by side have equal height.
    A figure without any method uses ncol columns.
    """
    seen = {}
    for ax in (axes.flat if hasattr(axes, "flat") else axes):
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    if not grid:
        loc = ("upper center", (0.5, 0.0)) if below else ("lower center", (0.5, 1.0))
        fig.legend(list(seen.values()), list(seen), loc=loc[0], ncol=ncol,
                   bbox_to_anchor=loc[1], frameon=False)
        return
    on_grid = {l for row in LEGEND_GRID for l in row}
    if on_grid & set(seen):
        nrow = len(LEGEND_GRID)
        refs = [l for l in seen if l not in on_grid]
        cols = [refs[i:i + nrow] for i in range(0, len(refs), nrow)]
        cols += [[row[j] for row in LEGEND_GRID] for j in range(len(LEGEND_GRID[0]))
                 if any(row[j] in seen for row in LEGEND_GRID)]
        rows = [i for i in range(nrow)
                if both_rows or any(i < len(c) and c[i] in seen for c in cols)]
        blank = plt.Line2D([], [], linestyle="none")
        handles, labels = [], []
        for c in cols:                      # matplotlib fills the legend column by column
            for i in rows:
                lab = c[i] if i < len(c) else None
                handles.append(seen.get(lab, blank))
                labels.append(lab if lab in seen else "")
        ncol = len(cols)
    else:
        handles, labels = list(seen.values()), list(seen)
    if below:
        fig.legend(handles, labels, loc="upper center", ncol=ncol,
                   bbox_to_anchor=(0.5, 0.0), **LEGEND_KW)
    else:
        fig.legend(handles, labels, loc="lower center", ncol=ncol,
                   bbox_to_anchor=(0.5, 1.0), **LEGEND_KW)


def decimal_ticks(axes, x=1, y=2):
    """
    Tick labels with a fixed number of decimals (x and y decimals, None to
    leave an axis unchanged), e.g. 0.0, 0.5, 1.0, with a proper minus sign.
    """
    def fmt(n):
        return FuncFormatter(lambda v, _: f"{v:.{n}f}".replace("-", "\u2212"))
    for ax in (axes.flat if hasattr(axes, "flat") else axes):
        if x is not None:
            ax.xaxis.set_major_formatter(fmt(x))
        if y is not None:
            ax.yaxis.set_major_formatter(fmt(y))