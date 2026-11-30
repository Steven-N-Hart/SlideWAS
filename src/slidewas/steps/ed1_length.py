"""Extended Data Fig. 1: choice of string length (PQ codes only).

a  Coverage against effective strings, 4 bits to 8 bytes, with the 0.80 floor.
b  Agreement of four other encoders against effective strings (4 bits to 3 bytes).
c  Agreement gain over the 4-bit code with and without the linear color component (GigaPath, Virchow2; 1M-tile sample).
d  Codebook fitted with and without the test fold: coverage and agreement, for the 2-byte and 3-byte code.

    $PY -m slidewas.steps.ed1_length
"""
import numpy as np
import pandas as pd

from slidewas.io import load_config, step_dir
from slidewas.steps.ed_common import CTP, GIGA, INK, INK2, LW, MUTED, SURFACE, UNI, VIR, letter, new_figure, save, style

STEP = "Extended Data Fig. 1"
CODES = ["pq_b4", "pq_b5", "pq_b6", "pq_b7", "pq_b8", "pq_m3b8"]          # 4 bits ... 3 bytes
BITS = {"pq_b4": "4 bits", "pq_b5": "5", "pq_b6": "6", "pq_b7": "7", "pq_b8": "1 byte", "pq_m3b8": "3 bytes",
        "pq_m4b8": "4 bytes", "pq_m6b8": "6", "pq_m8b8": "8"}
ENC = {"gigapath": ("GigaPath", GIGA), "virchow2": ("Virchow2", VIR), "uni_v2": ("UNI v2", UNI),
       "ctranspath": ("CTransPath", CTP)}
FLOOR = 0.80


def main():
    cfg = load_config()
    cov = pd.read_csv(step_dir(cfg, "x8_coverage") / "coverage.tsv", sep="\t").set_index("code")
    pur = pd.read_csv(step_dir(cfg, "x8_purity") / "purity.tsv", sep="\t")
    stain = pd.read_csv(step_dir(cfg, "x8_controls") / "stain.tsv", sep="\t")
    refit = pd.read_csv(step_dir(cfg, "x8_checks") / "refit.tsv", sep="\t").set_index("code")
    inputs = [step_dir(cfg, s) / f for s, f in (("x8_coverage", "coverage.tsv"), ("x8_purity", "purity.tsv"),
                                                ("x8_controls", "stain.tsv"), ("x8_checks", "refit.tsv"))]
    rows = []
    fig = new_figure(112)
    gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.34, left=0.075, right=0.985, top=0.94, bottom=0.1)

    def xlog(ax):
        ax.set_xscale("log")
        ax.set_xlabel("effective number of strings", fontsize=5.5)

    ax = fig.add_subplot(gs[0, 0])
    style(ax)
    codes = CODES + ["pq_m4b8", "pq_m6b8", "pq_m8b8"]
    c = cov.loc[codes]
    ax.plot(c.effective_strings, c.coverage_ge20, color=INK2, lw=LW, marker="o", ms=2.5, zorder=3)
    r = cov.loc["pq_m3b8"]
    ax.scatter([r.effective_strings], [r.coverage_ge20], s=40, facecolor="none", edgecolor=INK, lw=0.7, zorder=4)
    ax.axhline(FLOOR, color=INK2, lw=0.6, ls="--")
    ax.text(30, FLOOR - 0.02, "floor 0.80", fontsize=4.8, color=INK2, va="top")
    for k, v in c.iterrows():
        ax.text(v.effective_strings * 1.12, v.coverage_ge20 + 0.03, BITS[k], fontsize=4.2, color=INK2, ha="left", va="bottom")
    ax.set_ylim(0, 1.12)
    xlog(ax)
    ax.set_ylabel("coverage", fontsize=5.5)
    letter(ax, "a")
    rows += [{"panel": "a", "series": "coverage", "code": k, "x_effective_strings": v.effective_strings,
              "y": v.coverage_ge20} for k, v in c.iterrows()]

    ax = fig.add_subplot(gs[0, 1])
    style(ax)
    for ref, (lab, col) in ENC.items():
        d = pur[(pur.referee == ref) & pur.code.isin(CODES)].set_index("code").loc[CODES]
        ax.plot(d.effective_strings, d.purity, color=col, lw=LW, marker="o", ms=2.5, label=lab)
        ax.vlines(d.effective_strings, d.purity_lo, d.purity_hi, color=col, lw=0.5)
        rows += [{"panel": "b", "series": lab, "code": k, "x_effective_strings": v.effective_strings, "y": v.purity,
                  "lo": v.purity_lo, "hi": v.purity_hi} for k, v in d.iterrows()]
    xlog(ax)
    ax.set_ylabel("agreement (cosine to the string's mean)", fontsize=5.5)
    ax.legend(loc="upper left", fontsize=4.8, frameon=False, labelcolor=INK2, handlelength=1.2, borderaxespad=0.1)
    letter(ax, "b")

    ax = fig.add_subplot(gs[1, 0])
    style(ax)
    for ref, (lab, col) in ENC.items():
        if ref not in ("gigapath", "virchow2"):
            continue
        for meas, ls, suffix in ((f"{ref}_raw", "-", ""), (f"{ref}_minus_colour", ":", " without color")):
            d = stain[(stain.measure == meas) & stain.code.isin(CODES)].set_index("code").loc[CODES]
            gain = d.purity_sample - d.purity_sample.iloc[0]
            ax.plot(d.effective_strings, gain, color=col, lw=LW, ls=ls, marker="o", ms=2.2, label=lab + suffix)
            rows += [{"panel": "c", "series": lab + suffix, "code": k, "x_effective_strings": v.effective_strings,
                      "y": g} for (k, v), g in zip(d.iterrows(), gain)]
    d = stain[(stain.measure == "colour") & stain.code.isin(CODES)].set_index("code").loc[CODES]
    gain = d.purity_sample - d.purity_sample.iloc[0]
    ax.plot(d.effective_strings, gain, color=MUTED, lw=LW, ls="--", marker="o", ms=2.2, label="color histogram only")
    rows += [{"panel": "c", "series": "color histogram only", "code": k, "x_effective_strings": v.effective_strings,
              "y": g} for (k, v), g in zip(d.iterrows(), gain)]
    ax.axhline(0, color=MUTED, lw=0.5)
    xlog(ax)
    ax.set_ylabel("agreement gain over the 4-bit code", fontsize=5.5)
    ax.legend(loc="upper left", fontsize=4.6, frameon=False, labelcolor=INK2, handlelength=1.6, borderaxespad=0.1)
    letter(ax, "c")

    ax = fig.add_subplot(gs[1, 1])
    style(ax)
    spec = [("coverage", "coverage_in_sample", "coverage_refit", INK2), ("GigaPath", "purity_in_sample_gigapath",
            "purity_refit_gigapath", GIGA), ("Virchow2", "purity_in_sample_virchow2", "purity_refit_virchow2", VIR)]
    y, labels = 0, []
    for code, nm in (("pq_b8", "1 byte"), ("pq_m3b8", "3 bytes")):
        for lab, a, b, col in spec:
            ax.plot([refit.loc[code, b], refit.loc[code, a]], [y, y], color=col, lw=0.6)
            ax.scatter([refit.loc[code, a]], [y], s=9, facecolor=SURFACE, edgecolor=col, lw=0.7, zorder=3)
            ax.scatter([refit.loc[code, b]], [y], s=9, color=col, linewidths=0, zorder=3)
            ax.text(max(refit.loc[code, a], refit.loc[code, b]) + 0.012, y, f"{refit.loc[code, b]:.3f}", fontsize=4.6,
                    color=INK2, va="center")
            rows += [{"panel": "d", "series": f"{lab}, {nm}", "code": code, "in_sample": refit.loc[code, a],
                      "refit_without_test_fold": refit.loc[code, b]}]
            labels.append(f"{lab}, {nm}")
            y -= 1
        y -= 0.5
    ax.set_yticks([0, -1, -2, -3.5, -4.5, -5.5])
    ax.set_yticklabels(labels, fontsize=5)
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("coverage, or agreement (cosine)", fontsize=5.5)
    ax.scatter([], [], s=9, facecolor=SURFACE, edgecolor=INK2, lw=0.7, label="codebook fitted on all tiles")
    ax.scatter([], [], s=9, color=INK2, linewidths=0, label="fitted without the test fold")
    ax.legend(loc="lower right", fontsize=4.8, frameon=False, labelcolor=INK2, handletextpad=0.2, borderaxespad=0.1)
    letter(ax, "d", x=-0.3)

    save(fig, "ed-length", pd.DataFrame(rows), "panels a-d, PQ codes (x_effective_strings = effective number of strings; "
         "y: coverage (a), agreement (b), gain over the 4-bit code (c); d: coverage or agreement with and without the "
         "test fold)", inputs, STEP)


if __name__ == "__main__":
    main()
