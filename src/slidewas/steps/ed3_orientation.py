"""Extended Data Fig. 3: orientation moves tiles across codeword cells (20,000 tiles, 200 slides, 8 symmetries).

a  Agreement with the identity view's 3-byte string under each of the 7 other symmetries (whole string and each byte),
   with the embedding's median cosine to the identity view.
b  The number of distinct strings among a tile's 8 views.
c  Chance that a part changes under some symmetry, by decile of its margin to the second-nearest codeword.
d  The share of tiles that keep one string under all 8 views, by quartile of the identity string's tile count in TCGA.
e  The stability of a call's string under the 8 views, by quartile: the share of the phenome-wide calls of the 11
   trait-cohort pairs that are testable in the cohort, and of those the share that keep their direction at p < 0.05
   (`x21_external`).
f  Share of tiles whose string equals the identity string under all 8 views, the 4 rotations, the mean over the
   4 rotations, and the mean over all 8 views; and the mirror check of the rotation mean.

(Panels follow the order of the text: the effect, its mechanism, stability, then the averaged strings. The variance
within a tile by principal axis and the distance a symmetry moves a tile are in `x17_agree/embedding.json`.)

    $PY -m slidewas.steps.ed3_orientation
"""
import json

import numpy as np
import pandas as pd

from slidewas.io import load_config, step_dir
from slidewas.steps.ed_common import INK, INK2, LW, MUTED, POS, RULE, UNI, GIGA, VIR, letter, new_figure, save, style
from slidewas.steps.fig2_calibration import num
from slidewas.steps.fig4_external import wilson

STEP = "Extended Data Fig. 3"
SYMS = [("r90", "90°"), ("r180", "180°"), ("r270", "270°"), ("m0", "0°"), ("m90", "90°"), ("m180", "180°"),
        ("m270", "270°")]                      # x17_embed.SYMMETRIES after the identity; m: mirrored, then rotated
NOISE = "stored (noise floor)"


def short(n):
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


def main():
    cfg = load_config()
    d, m = step_dir(cfg, "x17_agree"), step_dir(cfg, "x17_mirror")
    agj = json.loads((d / "agree.json").read_text())
    agt = pd.read_csv(d / "agree.tsv", sep="\t").set_index("comparison")
    mar = pd.read_csv(d / "margin.tsv", sep="\t")
    mirror = json.loads((m / "mirror.json").read_text())["rotation_mean_equals_mirror_rotation_mean"]
    freq = pd.read_csv(d / "frequency.tsv", sep="\t")
    distinct = pd.Series(agj["distinct_strings_per_tile_counts"]).rename(int).sort_index()
    ext = step_dir(cfg, "x21_external")
    calls = pd.read_parquet(ext / "calls.parquet", columns=["called_phenome", "testable", "same_direction", "p_one",
                                                            "stability"])
    inputs = [d / "agree.json", d / "agree.tsv", d / "margin.tsv", m / "mirror.json",
              d / "frequency.tsv", ext / "calls.parquet"]
    rows = []

    fig = new_figure(150)
    gs = fig.add_gridspec(3, 2, hspace=0.62, wspace=0.3, left=0.075, right=0.985, top=0.97, bottom=0.06)

    ax = fig.add_subplot(gs[1, 0])
    style(ax)
    for part, col in zip(range(3), (GIGA, VIR, UNI)):
        t = mar[mar.part == part]
        ax.plot(t.decile, t.flip_any, color=col, lw=LW, marker="o", ms=2.2, label=f"part {part + 1}")
        rows += [{"panel": "c", "series": f"part {part + 1}", "x": r.decile, "y": r.flip_any, "margin_lo": r.margin_lo,
                  "margin_hi": r.margin_hi} for r in t.itertuples()]
    ax.set_xticks(range(1, 11))
    ax.set_ylim(0, 1)
    ax.set_xlabel("decile of the margin (1 is closest to a cell boundary)", fontsize=5.5)
    ax.set_ylabel("chance the codeword changes\nunder some symmetry", fontsize=5.5)
    ax.legend(loc="upper right", fontsize=4.8, frameon=False, borderaxespad=0.1, labelcolor=INK2)
    letter(ax, "c")

    ax = fig.add_subplot(gs[2, 1])
    style(ax)
    bars = [("identity string,\nall 8 views", agj["same_under_all8"], INK2), ("identity string,\n4 rotations", agj["same_under_rotations"], INK2),
            ("rotation mean\nvs identity", agt.loc["mean_rotations", "same_string"], POS),
            ("8-view mean\nvs identity", agt.loc["mean_all8", "same_string"], POS),
            ("rotation mean\nvs mirror's", mirror, POS)]
    ax.bar(range(len(bars)), [b[1] for b in bars], color=[b[2] for b in bars], width=0.65, linewidth=0)
    for i, b in enumerate(bars):
        ax.text(i, b[1] + 0.012, f"{b[1]:.0%}", ha="center", fontsize=5, color=INK2)
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars], fontsize=4.6)
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("share of tiles with the same string", fontsize=5.5)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    letter(ax, "f")
    rows += [{"panel": "f", "series": b[0].replace("\n", " "), "x": i, "y": b[1]} for i, b in enumerate(bars)]

    ax = fig.add_subplot(gs[0, 0])
    style(ax)
    x = np.arange(len(SYMS))
    a = agt.loc[[k for k, _ in SYMS]]
    ax.bar(x, a.same_string * 100, width=0.62, color=POS, linewidth=0, zorder=2)
    for i, r in enumerate(a.itertuples()):
        for k in range(3):
            ax.plot(i + (k - 1) * 0.16, getattr(r, f"same_byte{k}") * 100, marker="_", markersize=3.2, color=INK2,
                    markeredgewidth=0.9, zorder=3)
        ax.text(i, r.same_string * 100 + 1.5, num(r.same_string), ha="center", va="bottom", fontsize=4.8, color=INK)
        ax.text(i, -27, f"{r.cosine_median:.3f}", ha="center", va="top", fontsize=4.5, color=INK2)
        rows.append({"panel": "a", "series": "whole string", "x": SYMS[i][0], "y": r.same_string,
                     "byte0": r.same_byte0, "byte1": r.same_byte1, "byte2": r.same_byte2, "cosine": r.cosine_median})
    floor = agt.loc[NOISE].same_string * 100
    ax.axhline(floor, color=INK2, linewidth=0.6, linestyle=(0, (2, 1.5)), zorder=1)
    ax.text(len(SYMS) - 0.55, floor - 1.5, f"same view, re-embedded, {floor:.1f}%", ha="right", va="top",
            fontsize=4.6, color=INK2)
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.6, len(SYMS) - 0.4)
    ax.set_yticks(range(0, 101, 25))
    ax.set_xticks(x)
    ax.set_xticklabels([t for _, t in SYMS], fontsize=5)
    ax.tick_params(axis="x", length=0, pad=1.2)
    ax.set_ylabel("tiles keeping the identity string (%)", fontsize=5.5)
    for xs, txt in (((0, 2), "rotated"), ((3, 6), "mirrored, then rotated")):
        ax.annotate("", xy=(xs[0] - 0.3, -15), xytext=(xs[1] + 0.3, -15), xycoords="data", annotation_clip=False,
                    arrowprops={"arrowstyle": "-", "color": RULE, "lw": 0.6})
        ax.text(np.mean(xs), -17.5, txt, ha="center", va="top", fontsize=5, color=INK2)
    ax.text(-0.95, -27, "cosine", ha="right", va="top", fontsize=4.5, color=INK2)
    ax.plot([], [], marker="s", linestyle="none", markersize=3.2, color=POS, label="whole string")
    ax.plot([], [], marker="_", linestyle="none", markersize=3.6, markeredgewidth=0.9, color=INK2, label="each byte")
    ax.legend(loc="upper left", frameon=False, fontsize=4.8, handletextpad=0.2, borderaxespad=0.1, labelcolor=INK2,
              bbox_to_anchor=(0.0, 0.93))
    letter(ax, "a")

    ax = fig.add_subplot(gs[0, 1])
    style(ax)
    k = distinct.index.to_numpy()
    cum = distinct.cumsum().to_numpy() / distinct.sum() * 100
    ax.step(np.r_[k[0] - 0.5, k], np.r_[0, cum], where="post", color=POS, linewidth=1.0)
    ax.plot(k, cum, linestyle="none", marker="o", markersize=2.2, color=POS, clip_on=False)
    ax.set_xticks(k)
    ax.set_xlim(0.5, 8.5)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 25))
    ax.set_xlabel("distinct strings among a tile's 8 views", fontsize=5.5)
    ax.set_ylabel("tiles with at most this many (%)", fontsize=5.5)
    ax.text(0.97, 0.05, f"mean {agj['distinct_strings_per_tile_mean']:.1f}\n{agj['tiles']:,} tiles",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=4.8, color=INK2, linespacing=1.15)
    letter(ax, "b")
    rows += [{"panel": "b", "series": "cumulative share", "x": int(i), "y": c / 100, "tiles": int(n)}
             for i, c, n in zip(k, cum, distinct.to_numpy())]

    ax = fig.add_subplot(gs[1, 1])
    style(ax)
    ax.bar(freq.quartile, freq.same_under_all8 * 100, width=0.62, color=POS, linewidth=0)
    for r in freq.itertuples():
        ax.text(r.quartile, r.same_under_all8 * 100 + 0.8, f"{r.same_under_all8 * 100:.1f}", ha="center", va="bottom",
                fontsize=4.8, color=INK)
    ax.set_xticks(freq.quartile)
    ax.set_xticklabels([f"{short(r.count_lo)}–{short(r.count_hi)}" for r in freq.itertuples()], fontsize=4.8)
    ax.tick_params(axis="x", length=0, pad=1.2)
    ax.set_xlim(0.4, 4.6)
    ax.set_ylim(0, 35)
    ax.set_yticks([0, 10, 20, 30])
    ax.set_xlabel("TCGA tiles of the string (quartiles)", fontsize=5.5)
    ax.set_ylabel("one string under all 8 views (%)", fontsize=5.5)
    letter(ax, "d")
    rows += [{"panel": "d", "series": "one string under all 8 views", "x": r.quartile, "y": r.same_under_all8,
              "count_lo": r.count_lo, "count_hi": r.count_hi} for r in freq.itertuples()]

    c = calls[calls.called_phenome & calls.stability.notna()].copy()
    c["q"] = pd.qcut(c.stability, 4, labels=False) + 1
    stab = []
    for q, g in c.groupby("q"):
        tst = g[g.testable]
        rep = tst[tst.same_direction & (tst.p_one < 0.05)]
        stab.append({"quartile": q, "stability_lo": g.stability.min(), "stability_hi": g.stability.max(),
                     "calls": len(g), "testable": len(tst), "replicating": len(rep)})
    stab = pd.DataFrame(stab)
    ax = fig.add_subplot(gs[2, 0])
    style(ax)
    for col, den, mk, name in (("testable", "calls", "o", "testable"),
                               ("replicating", "testable", "s", "of testable, same direction, p < 0.05")):
        v = stab[col] / stab[den] * 100
        ci = np.array([wilson(p, n) for p, n in zip(stab[col], stab[den])]) * 100
        ax.errorbar(stab.quartile + (-0.06 if mk == "o" else 0.06), v, yerr=[v - ci[:, 0], ci[:, 1] - v], fmt=mk,
                    markersize=3.0, color=POS if mk == "o" else INK2, elinewidth=0.7, capsize=0, label=name)
    ax.set_xticks(stab.quartile)
    ax.set_xticklabels([f"{r.stability_lo:.2f}–{r.stability_hi:.2f}" for r in stab.itertuples()], fontsize=4.8)
    ax.tick_params(axis="x", length=0, pad=1.2)
    ax.set_xlim(0.5, 4.5)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 25))
    ax.set_xlabel("stability of the associated string (quartiles)", fontsize=5.5)
    ax.set_ylabel("associations (%)", fontsize=5.5)
    ax.legend(loc="upper left", frameon=False, fontsize=4.6, handletextpad=0.2, borderaxespad=0.1, labelcolor=INK2)
    letter(ax, "e")
    for col, den in (("testable", "calls"), ("replicating", "testable")):
        rows += [{"panel": "e", "series": col, "x": r.quartile, "y": getattr(r, col) / getattr(r, den),
                  "numerator": getattr(r, col), "denominator": getattr(r, den), "stability_lo": r.stability_lo,
                  "stability_hi": r.stability_hi} for r in stab.itertuples()]

    save(fig, "ed-orientation", pd.DataFrame(rows).sort_values("panel", kind="stable"), "20,000 tiles from 200 slides under the 8 symmetries of the square "
         "(x17_agree; the mirror check of the rotation mean from x17_mirror)", inputs, STEP)


if __name__ == "__main__":
    main()
