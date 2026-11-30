"""Shared set-up for the Extended Data figures: Nature size and fonts, palette, and the files each figure writes."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from slidewas.io import REPO, write_provenance
from slidewas.steps.fig1_overview import ABMIL, INK, INK2, MM, MUTED, NEG, POS, RULE, SURFACE, style  # noqa: F401

OUT = REPO / "paper" / "figures"
GIGA, VIR, UNI, CTP = "#1baf7a", "#6250d6", "#eb6834", "#2a78d6"     # one colour per encoder
LW = 0.9


def new_figure(h_mm, w_mm=183):
    plt.rcParams.update({"font.family": "Arial", "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "axes.unicode_minus": True, "pdf.fonttype": 42})
    return plt.figure(figsize=(w_mm * MM, h_mm * MM))


def letter(ax, s, x=-0.14, y=1.05):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold")


def save(fig, name, source: pd.DataFrame, note: str, inputs, step: str):
    """PDF and PNG of the figure, source data (one row per plotted value) and provenance for all three."""
    pdf, png, tsv = OUT / f"{name}.pdf", OUT / f"{name}.png", OUT / f"{name}-source-data.tsv"
    fig.savefig(pdf, dpi=600)
    fig.savefig(png, dpi=300)
    plt.close(fig)
    with open(tsv, "w") as f:
        f.write(f"# {step}: {note}\n")
        source.to_csv(f, sep="\t", index=False, float_format="%.6g")
    for p in (pdf, png, tsv):
        write_provenance(p, inputs, {"step": step})
    print(pdf)
