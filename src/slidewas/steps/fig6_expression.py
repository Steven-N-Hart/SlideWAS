"""Figure 6: a transcriptome-wide scan, every gene its own trait.

a  Every string in every gene (top third against bottom third of the gene's expression), genes from the most
   significant to the least, the line (Bonferroni 5 % over every test of the genes). Grey: the density of all tests;
   blue, red: calls, higher or lower in the top third.
b  The 10 strongest genes of the scan of a: every string of each gene, one column per gene (own y-axis).
c  The 10 strongest genes once each gene's label is adjusted for proliferation, tumour purity and leukocyte fraction
   (`x27_adjusted`, `x27_summary/genes.tsv`): every string of each gene, at the adjusted scan's own threshold.
d  Calibration: tests below each threshold in the 20 null scans of every gene and in the true scan, against the number
   expected under a uniform null.
e  Replication in unseen sites: for each gene, the share of its calls (made on 3 training folds, Bonferroni 5 %
   within the gene) that keep their direction in the held-out fold, against the calls checked.
f  Strings find what genes share: string-z correlation on disjoint halves of the patients (`x22_splithalf`) against
   label correlation, for random pairs of genes and for genes against the clinical trait they encode.

    $PY -m slidewas.steps.fig6_expression
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from scipy.stats import spearmanr

from slidewas.io import REPO, load_config, step_dir, write_provenance
from slidewas.steps.fig1_overview import GRID, INK, INK2, MM, MUTED, NEG, POS, RULE, SURFACE, style
from slidewas.steps.fig2_calibration import axes_mm, fig_xy, label, letter

OUT = REPO / "paper" / "figures"
NAME = "fig6-expression"
CAP = 30
W_MM, H_MM = 183, 126
import slidewas.steps.fig2_calibration as _f2          # axes_mm, fig_xy, label and letter read the module's size

_f2.W_MM, _f2.H_MM = W_MM, H_MM
REP = "#1baf7a"                                          # replication (as Fig. 3b)
COLS = 700                                              # density columns of a
Y_BIN = 0.2                                             # density rows of a (-log10 p)
N_TOP = 10                                              # genes drawn in b and c
MIN_CHECKED = 10                                        # genes drawn in c: at least this many calls checked


def read(d, key):
    return pd.read_parquet(d / "tables" / f"{key}.parquet", columns=["p_two", "z"])


# ----------------------------------------------------------------------------------------------------- panels
def panel_a(fig, d, tab, summ, x0, y0, w, h):
    ax = axes_mm(fig, x0, y0, w, h)
    style(ax)
    n = len(tab)
    thr = summ["threshold"]
    ybins = np.arange(0, CAP + Y_BIN, Y_BIN)
    dens = np.zeros((len(ybins) - 1, COLS), dtype=np.int64)
    col_of = np.minimum((np.arange(n) * COLS) // n, COLS - 1)
    called = []
    tabs = Parallel(n_jobs=32, prefer="threads")(delayed(read)(d, k) for k in tab.key)
    for i, t in enumerate(tabs):
        p = t.p_two.to_numpy()
        y = -np.log10(np.clip(p, 10.0 ** -CAP, 1))
        c = p <= thr
        dens[:, col_of[i]] += np.histogram(y[~c], ybins)[0]
        if c.any():
            called.append(np.c_[np.full(c.sum(), i), y[c], np.sign(t.z.to_numpy()[c])])
    called = np.vstack(called) if called else np.zeros((0, 3))
    cmap = LinearSegmentedColormap.from_list("dens", [SURFACE, MUTED, INK2])
    m = np.ma.masked_equal(dens, 0)
    ax.imshow(m, origin="lower", aspect="auto", extent=(0, n, 0, CAP), cmap=cmap,
              norm=LogNorm(vmin=1, vmax=max(2, dens.max())), interpolation="nearest", rasterized=True, zorder=1)
    rng = np.random.default_rng(0)
    o = rng.permutation(len(called))                    # one layer in random order: neither colour hides the other
    ax.scatter(called[o, 0] + rng.uniform(0, 1, len(o)), called[o, 1], s=0.25, linewidths=0, rasterized=True,
               color=np.where(called[o, 2] > 0, POS, NEG), zorder=3)
    ax.axhline(-np.log10(thr), color=INK, lw=0.6, ls="--", zorder=4)
    ax.set_xlim(0, n)
    ax.set_ylim(0, CAP + 0.5)
    ax.set_yticks(range(0, CAP + 1, 10))
    ticks = [t for t in (1, 5000, 10000, 15000, 20000) if t <= n]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:,}" for t in ticks])
    ax.set_xlabel(f"Genes", fontsize=5.5, labelpad=1.5)
    ax.set_ylabel(f"−log$_{{10}}$ p (capped at {CAP})", fontsize=5.5, labelpad=1.5)
    ky = y0 - 3.4
    kx = x0 + 2
    fig.lines.append(plt.Line2D([kx / W_MM, (kx + 4) / W_MM], [1 - ky / H_MM] * 2, transform=fig.transFigure,
                                color=INK, lw=0.6, ls="--"))
    fig.text(*fig_xy(kx + 5, ky), f"Bonferroni 5 % over {summ['tests']:,} tests ({thr:.2g})", ha="left",
             va="center", fontsize=4.8, color=INK2)
    for xx, (c, t) in zip((kx + 46, kx + 72), ((POS, "enriched in the top third"), (NEG, "depleted"))):
        fig.patches.append(plt.Circle(fig_xy(xx + 1, ky), 0.55 / W_MM, transform=fig.transFigure, color=c))
        fig.text(*fig_xy(xx + 2.6, ky), t, ha="left", va="center", fontsize=4.8, color=INK2)
    fig.text(*fig_xy(kx + 86, ky), "gray, density of all other tests", ha="left", va="center", fontsize=4.8,
             color=INK2)
    return {"called_points": int(len(called))}


def panel_b(fig, cal, summ, x0, y0, w, h):
    ax = axes_mm(fig, x0, y0, w, h)
    style(ax)
    e = cal.neglog10_threshold.to_numpy()
    ax.plot(e, cal.null_expected, color=INK2, lw=0.8, ls=":", zorder=2)
    ok = cal.true_observed > 0
    ax.plot(e[ok], cal.true_observed[ok], color=POS, lw=1.1, zorder=3)
    ok = cal.null_observed > 0
    ax.plot(e[ok], cal.null_observed[ok], "o", color=INK, ms=1.4, mew=0, zorder=4)
    thr = -np.log10(summ["threshold"])
    ax.axvline(thr, color=INK, lw=0.6, ls="--", zorder=1)
    nl = summ["null"]
    #ax.text(thr - 0.15, 3e6, f"null associations\nat the threshold\n{nl['calls_at_line']} (expected {nl['expected_calls_at_line']:.1f})",
    #        ha="right", va="center", fontsize=4.6, color=INK, linespacing=1.1)
    ax.set_yscale("log")
    ax.set_xlim(0, 12)
    ax.set_ylim(0.3, 1e10)
    ax.set_yticks([1, 1e2, 1e4, 1e6, 1e8, 1e10])
    ax.set_yticklabels(["1", "$10^{2}$", "$10^{4}$", "$10^{6}$", "$10^{8}$", "$10^{10}$"])
    ax.minorticks_off()
    ax.set_xlabel("−log$_{10}$ threshold", fontsize=5.5, labelpad=1.5)
    ax.set_ylabel("tests below the threshold", fontsize=5.5, labelpad=1.5)
    ax.plot([], [], color=POS, lw=1.1, label="scan")
    ax.plot([], [], "o", color=INK, ms=1.6, mew=0, label=f"{nl['scans']:,} null scans")
    ax.plot([], [], color=INK2, lw=0.8, ls=":", label="expected under the null")
    ax.legend(loc="lower left", frameon=False, fontsize=4.6, labelcolor=INK2, handlelength=1.6, borderaxespad=0.2)


def panel_c(fig, tab, summ, x0, y0, w, h):
    ax = axes_mm(fig, x0, y0, w, h)
    style(ax)
    g = tab[tab.rep_calls >= MIN_CHECKED]
    line = g.calls > 0
    ax.scatter(g.rep_calls[~line], g.rep_same_share[~line], s=0.8, color=MUTED, alpha=0.6, linewidths=0,
               rasterized=True, zorder=2)
    ax.scatter(g.rep_calls[line], g.rep_same_share[line], s=0.8, color=REP, alpha=0.7, linewidths=0,
               rasterized=True, zorder=3)
    ax.axhline(0.5, color=MUTED, lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.minorticks_off()
    xt = [t for t in (10, 100, 1000, 10000) if t <= g.rep_calls.max() * 1.5]
    ax.set_xticks(xt)
    ax.set_xticklabels([f"{t:,}" for t in xt])
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0", "50", "100"])
    #ax.set_xlabel("associations checked in the unseen fold", fontsize=5.5, labelpad=1.5)
    #ax.set_ylabel("same direction (%)", fontsize=5.5, labelpad=1.5)
    r = summ["replication"]
    a, b = r["genes_with_line_call"], r["genes_without_line_call"]
    #ax.text(0.97, 0.2, f"genes with an association at the threshold, {a['same_direction'] / max(1, a['calls_checked']):.0%} "
    #        f"of {a['calls_checked']:,}", transform=ax.transAxes, ha="right", va="bottom", fontsize=4.6, color=REP)
    #ax.text(0.97, 0.08, f"other genes, {b['same_direction'] / max(1, b['calls_checked']):.0%} of "
    #        f"{b['calls_checked']:,}", transform=ax.transAxes, ha="right", va="bottom", fontsize=4.6, color=INK2)


def panel_d(fig, pairs, x0, y0, w, h):
    """String-z correlation of two genes on disjoint halves of the patients (`x22_splithalf`), against the
    correlation of their labels, as Fig. 3c; the matched pairs (a gene and the clinical trait it encodes) named."""
    ax = axes_mm(fig, x0, y0, w, h)
    style(ax)
    rnd, mat = pairs[pairs.set == "random"], pairs[pairs.set == "matched"]
    rnd = rnd[rnd.rho_label.notna() & rnd.rho_split.notna()]
    lim = float(rnd.perm_rho_split.abs().max())        # the control: labels permuted within site
    ax.axhspan(-lim, lim, color=GRID, lw=0, zorder=1)
    ax.axvline(0, color=GRID, lw=0.5, zorder=1)
    ax.scatter(rnd.rho_label, rnd.rho_split, s=0.8, color=MUTED, alpha=0.45, linewidths=0, rasterized=True, zorder=2)
    ax.scatter(mat.rho_label, mat.rho_split, s=4, color=POS, linewidths=0, zorder=3)
    names = {"ER_ihc": "ER", "PR_ihc": "PR", "HER2_ihc": "HER2", "lobular_vs_ductal": "lobular"}
    offs = {"ER_ihc": (-3, 4, "right", "bottom"), "PR_ihc": (2, -5, "center", "top"),
            "HER2_ihc": (3, -5, "left", "top"), "lobular_vs_ductal": (4, 0, "left", "center")}
    for r in mat.itertuples():
        dx, dy, ha, va = offs.get(r.b, (4, 0, "left", "center"))
        ax.annotate(f"{r.a.split('_')[0]}, {names.get(r.b, r.b)}", (r.rho_label, r.rho_split), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va=va, fontsize=4.4, color=INK,
                    arrowprops={"arrowstyle": "-", "color": RULE, "lw": 0.4, "shrinkA": 0, "shrinkB": 1})
    top = max(0.5, float(np.ceil(np.nanmax(np.abs(pairs.rho_split)) * 10 + 1) / 10))
    ax.set_xlim(-1, 1)
    ax.set_ylim(-top, top)
    ax.set_xticks([-1, 0, 1])
    ax.set_xticklabels(["−1", "0", "1"])
    yt = [-0.5, 0, 0.5] if top < 1 else [-1, -0.5, 0, 0.5, 1]
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{t:g}".replace("-", "−") for t in yt])
    ax.set_xlabel("correlation of the two labels", fontsize=5.5, labelpad=1.5)
    ax.set_ylabel("correlation of string z\n(disjoint halves)", fontsize=5.5, labelpad=1.5, linespacing=1.1)
    rho = spearmanr(rnd.rho_label, rnd.rho_split)[0]
    #ax.text(0.97, 0.03, f"{len(rnd):,} random pairs, ρ = {rho:.2f}\ngray band, labels permuted", transform=ax.transAxes,
    #        ha="right", va="bottom", fontsize=4.4, color=INK2, linespacing=1.1)
    return {"spearman_random": float(rho), "pairs_random": int(len(rnd)), "control_max_abs": lim,
            "control_mean": float(rnd.perm_rho_split.mean()),
            "same_patients_control_spearman": float(spearmanr(rnd.rho_label, rnd.perm_rho_same)[0])}


def top_adjusted(adj, n=N_TOP):
    """The n genes with the smallest p in the adjusted scan, with their rank by min p in the unadjusted scan."""
    g = pd.read_csv(adj / "genes.tsv", sep="\t")
    g["rank_before"] = g.min_p_before.rank(method="min").astype(int)
    g = g[g.scanned_after.astype(bool)].sort_values("min_p_after").head(n).reset_index(drop=True)
    g.insert(0, "rank_after", np.arange(1, len(g) + 1))
    return g


def panel_strings(fig, d, genes, thr, x0, y0, w, h):
    """Every string of the genes, one column per gene: gray under the line, blue or red over it. The y-axis rises to
    the next multiple of 5 above the strongest string, so b and c each have their own."""
    ax = axes_mm(fig, x0, y0, w, h)
    style(ax)
    rng = np.random.default_rng(0)
    ytop = int(5 * np.ceil(-np.log10(genes.min_p.min()) / 5))
    called = []
    for i, (key, sym) in enumerate(zip(genes.key, genes.symbol)):
        t = pd.read_parquet(d / "tables" / f"{key}.parquet", columns=["idx", "p_two", "z"])
        p = t.p_two.to_numpy()
        y = -np.log10(np.clip(p, 10.0 ** -ytop, 1))
        c = p <= thr
        x = i + rng.uniform(-0.38, 0.38, len(y))
        ax.scatter(x[~c], y[~c], s=0.3, linewidths=0, color=MUTED, alpha=0.5, rasterized=True, zorder=1)
        ax.scatter(x[c], y[c], s=1.2, linewidths=0, color=np.where(t.z.to_numpy()[c] > 0, POS, NEG),
                   rasterized=True, zorder=3)
        called.append(t[c].assign(symbol=sym, key=key))
    ax.axhline(-np.log10(thr), color=INK, lw=0.6, ls="--", zorder=4)
    ax.set_xlim(-0.5, len(genes) - 0.5)
    ax.set_ylim(0, ytop)
    ax.set_yticks(range(0, ytop + 1, 5))
    ax.set_xticks(range(len(genes)))
    ax.set_xticklabels(genes.symbol, rotation=90, fontsize=4.6, style="italic")
    ax.set_ylabel("−log$_{10}$ p", fontsize=5.5, labelpad=1.5)
    called = pd.concat(called, ignore_index=True)
    return called, {"genes": list(genes.symbol), "y_top": ytop, "called_strings": int(len(called))}


# ----------------------------------------------------------------------------------------------------- main
def main():
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    d = step_dir(cfg, "x22_expression")
    sm = step_dir(cfg, "x22_summary")
    tab = pd.read_csv(sm / "genes.tsv", sep="\t")
    summ = json.loads((sm / "summary.json").read_text())
    cal = pd.read_csv(sm / "calibration.tsv", sep="\t")
    sh = step_dir(cfg, "x22_splithalf")
    pairs = pd.read_csv(sh / "pairs.tsv", sep="\t")
    adj = step_dir(cfg, "x27_summary")
    bins = pd.read_csv(adj / "by_proliferation.tsv", sep="\t")
    top = top_adjusted(adj)
    top_un = tab.sort_values("min_p").head(N_TOP).reset_index(drop=True)
    thr_adj = json.loads((adj / "summary.json").read_text())["after"]["threshold"]

    plt.rcParams.update({"font.family": "Arial", "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "axes.unicode_minus": True, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
    letter(fig, 0, 0, "a")
    label(fig, 6, 0.3, "Every string in every gene, most significant first", fontsize=6.5, fontweight="bold")
    sa = panel_a(fig, d, tab, summ, 12, 12, 82, 52)
    letter(fig, 98, 0, "b")
    label(fig, 104, 0.3, "Top 10, unadjusted", fontsize=6.5, fontweight="bold")
    called_un, sb = panel_strings(fig, d, top_un, summ["threshold"], 108, 12, 31, 52)
    letter(fig, 142, 0, "c")
    label(fig, 148, 0.3, "Top 10, adjusted", fontsize=6.5, fontweight="bold")
    called_adj, sc = panel_strings(fig, step_dir(cfg, "x27_adjusted"), top.assign(min_p=top.min_p_after), thr_adj, 151, 12, 30, 52)
    letter(fig, 0, 73, "d")
    label(fig, 6, 73.3, "Calibrated at that depth", fontsize=6.5, fontweight="bold")
    panel_b(fig, cal, summ, 12, 82, 46, 36)
    letter(fig, 64, 73, "e")
    label(fig, 70, 73.3, "Replication in unseen sites", fontsize=6.5, fontweight="bold")
    panel_c(fig, tab, summ, 76, 82, 48, 36)
    letter(fig, 130, 73, "f")
    label(fig, 136, 73.3, "Strings find what genes share", fontsize=6.5, fontweight="bold")
    rho = panel_d(fig, pairs, 146, 82, 34, 34)
    pdf, png = OUT / f"{NAME}.pdf", OUT / f"{NAME}.png"
    fig.savefig(pdf, dpi=600)
    fig.savefig(png, dpi=300)
    plt.close(fig)

    src_path = OUT / f"{NAME}-source-data.tsv"
    with open(src_path, "w") as f:
        f.write(f"# Figure 6a,e: one row per gene, most significant first. Line {summ['threshold']:.4g} "
                f"(Bonferroni 5% over {summ['tests']:,} tests of {summ['genes_scanned']:,} genes). calls_*: share-sum "
                "saddlepoint p at the line. rep_*: calls on 3 training folds checked in the unseen fold, pooled over 5 "
                "folds. Per-string p and z: x22_expression/tables/<key>.parquet\n")
        tab.drop(columns=["rep_ci_lo", "rep_ci_hi"]).to_csv(f, sep="\t", index=False, float_format="%.6g")
        f.write("\n# Figure 6d: tests at or below each threshold, true scan and null scans, and the expected counts\n")
        cal.to_csv(f, sep="\t", index=False, float_format="%.6g")
        f.write("\n# Figure 6f: random pairs of genes and the matched pairs (a gene and the clinical trait it encodes). "
                "rho_label: correlation of the two labels over patients labelled for both; rho_split: Spearman of string "
                "z of one member in one half of the patients against the other member in the other half, both "
                "directions averaged, mean over 20 splits (the halves of Fig. 3b,c); perm_rho_split: the same with the "
                "labels permuted within site; rho_z_same and perm_rho_same: on the same patients (not plotted: they "
                "follow rho_label without signal)\n")
        pairs.to_csv(f, sep="\t", index=False, float_format="%.6g")
        f.write(f"\n# Figure 6b: the {N_TOP} genes with the smallest p in the scan of a, line {summ['threshold']:.4g}\n")
        top_un.drop(columns=["rep_ci_lo", "rep_ci_hi"]).to_csv(f, sep="\t", index=False, float_format="%.6g")
        f.write(f"\n# Figure 6c: the {N_TOP} genes with the smallest p in the scan with each label adjusted within site "
                "for proliferation (mean z of the 11 PAM50 proliferation genes), ABSOLUTE purity and leukocyte "
                f"fraction (x27_adjusted), line {thr_adj:.4g}. rank_before: rank of the gene by smallest p in the scan "
                "of a. rho_*: Spearman correlation of the gene's expression with each covariate\n")
        top.drop(columns=["scanned_after"]).to_csv(f, sep="\t", index=False, float_format="%.6g")
        f.write("\n# Figure 6b,c: the strings of those genes at or below the line (idx: string index, z: enriched in "
                "the top third if positive). All strings: <x22_expression, x27_adjusted>/tables/<key>.parquet\n")
        pd.concat([called_un.assign(panel="b"), called_adj.assign(panel="c")])[
            ["panel", "symbol", "key", "idx", "z", "p_two"]].to_csv(f, sep="\t", index=False, float_format="%.6g")
        f.write("\n# Text numbers (not plotted): genes and associations by the gene's |Spearman rho| with the "
                "proliferation index, unadjusted (the scan of a) and adjusted, each at its own Bonferroni threshold, "
                "over the genes scanned in both\n")
        bins.to_csv(f, sep="\t", index=False, float_format="%.6g")
    inputs = [sm / f for f in ("genes.tsv", "summary.json", "calibration.tsv")] + [
        sh / "pairs.tsv", adj / "by_proliferation.tsv", adj / "genes.tsv"]
    for path in (pdf, png, src_path):
        write_provenance(path, inputs, {"step": "Figure 6", "panel_a": sa, "panel_b": sb, "panel_c": sc, "panel_f": rho})
    print(json.dumps({"panel_a": sa, "panel_b": sb, "panel_c": sc, "panel_f": rho}, indent=1))


if __name__ == "__main__":
    main()
