"""Figure of X2: SlideWAS on the label-free PQ codewords. Also holds the plot style and the Manhattan helpers
that later figures use.

A  Manhattan: median over the 5 outer folds of -log10 p of each codeword, by part.
B  QQ: the true scans against site-preserving permutations (draws 0-4 of X2, recomputed).
C  Replication: standardized effect in the training folds against the test fold, for every FDR hit.
D  Test AUROC of the association score beside the other patient models (pooled test folds, 95 % CI).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aim1 import seeds
from slidewas.data import load_cohort
from slidewas.io import REPO, load_config, write_provenance
from slidewas.stats import bh_q, logistic_scan_site, permute_within
from slidewas.steps.x1_bits import pq_features

# palette, light mode
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#a3a29c", "#e6e5e1"
POS, NEG = "#2a78d6", "#e34948"   # enriched / depleted in ER-positive (diverging poles, validated)
N_PERM_FIG = 5


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def bh_cutoff(p: np.ndarray, alpha: float) -> float:
    """The largest p-value that passes Benjamini-Hochberg at level alpha (0 if none passes)."""
    ok = p[bh_q(p) <= alpha]
    return float(ok.max()) if len(ok) else 0.0


def manhattan_table(scan: pd.DataFrame, n_folds: int, alpha: float):
    """Per label: worst-fold p, worst-fold BH q and Bonferroni, median slope; and each fold's BH p cutoff.
    A label passes BH in every fold when q <= alpha; then its worst-fold p is below the loosest cutoff."""
    scan = scan.copy()
    scan["q"] = scan.groupby("fold").p.transform(lambda p: bh_q(p.to_numpy()))
    scan["bonf"] = scan.groupby("fold").p.transform(lambda p: np.minimum(p * len(p), 1.0))
    cut = scan.groupby("fold").p.apply(lambda p: bh_cutoff(p.to_numpy(), alpha))
    scan.loc[~scan.converged, ["p", "q", "bonf"]] = 1.0   # BH over all scanned labels, then drop non-converged
    g = scan.groupby("idx").agg(p=("p", "max"), q=("q", "max"), bonf=("bonf", "max"), slope=("slope", "median"),
                                n_folds=("fold", "nunique")).reset_index()
    g.loc[g.n_folds < n_folds, ["p", "q", "bonf"]] = 1.0   # not scanned in every fold
    g["ml"] = -np.log10(np.maximum(g.p, 1e-300))
    return g, cut


def draw_bh(ax, cut, xmax, alpha):
    """The BH cutoff in -log10 p: dashed at the strictest fold, shaded over the five folds' cutoffs."""
    lo, hi = -np.log10(cut.max()), -np.log10(cut.min())
    ax.axhspan(lo, hi, color=GRID, alpha=0.9, zorder=1, linewidth=0)
    ax.axhline(hi, color=INK2, linewidth=1, linestyle="--", zorder=4)
    ax.text(xmax, hi + 0.15, f"BH FDR {alpha:.0%} cutoff: p < {cut.min():.1e} (strictest fold); "
            f"band: the 5 folds' cutoffs", ha="right", va="bottom", fontsize=7, color=INK2, zorder=5,
            bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))


def title(ax, letter, text):
    ax.set_title(f"{letter}   {text}", loc="left", fontsize=10, color=INK, fontweight="bold", pad=8)


def main():
    cfg = load_config()
    S = Path(cfg["paths"]["S"])
    x2 = S / "x2_codeword_swas"
    scan = pd.read_parquet(x2 / "scan.parquet")
    summary = json.loads((x2 / "summary.json").read_text())
    x1 = json.loads((S / "x1_bits" / "results.json").read_text())
    w7 = json.loads((S / "w7" / "results.json").read_text())
    co = load_cohort(cfg)
    w1 = Path(cfg["paths"]["codebook_dir"])
    _, H = pq_features(np.load(w1 / "codes.npy"), np.load(w1 / "centroids.npy"), co)
    y_all, site_all = co.patients.y.to_numpy(), co.patients.site.to_numpy()

    # permuted p-values for the QQ plot: the first draws of X2, same seeds
    perm_p = []
    for k in range(cfg["n_folds"]):
        tr = np.flatnonzero(co.train_mask(k, cfg["n_folds"]))
        idx = scan[scan.fold == k].idx.to_numpy()
        y, site = y_all[tr].astype(int), site_all[tr]
        for d in range(N_PERM_FIG):
            rng = seeds.rng(cfg["scan"]["perm_purpose"], cohort=cfg["cohort"], arm="x2_codeword", draw=d, seed_index=k)
            perm_p.append(logistic_scan_site(H[np.ix_(tr, idx)], permute_within(y, site, rng), site)["p"])
    perm_p = np.concatenate(perm_p)

    # standardized test-fold effect of each hit
    hits = scan[scan.fdr_pass & scan.converged].copy()
    sd_test = {k: H[co.test_mask(k)].std(0) for k in range(cfg["n_folds"])}
    hits["test_slope_sd"] = [r.test_slope * sd_test[r.fold][r.idx] for r in hits.itertuples()]

    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": SURFACE})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), gridspec_kw={"hspace": 0.38, "wspace": 0.62})

    # A: Manhattan
    ax = axes[0, 0]
    style(ax)
    g, cut = manhattan_table(scan, cfg["n_folds"], cfg["scan"]["fdr"])
    g = g.assign(part=g.idx // 256)
    gap = 40
    g["x"] = g.idx + g.part * gap
    surv = g.q <= cfg["scan"]["fdr"]
    n_bonf = int((g.bonf <= 0.05).sum())
    rest = g[~surv]
    ax.scatter(rest.x, rest.ml, s=3, color=MUTED, alpha=0.6, linewidths=0, zorder=2,
               label=f"not significant in every fold ({len(rest):,})")
    for sign, col, lab in ((1, POS, "enriched in ER+"), (-1, NEG, "depleted in ER+")):
        h = g[surv & (np.sign(g.slope) == sign)]
        ax.scatter(h.x, h.ml, s=5, color=col, alpha=0.8, linewidths=0, zorder=3,
                   label=f"q < 0.05 in all 5 folds, {lab} ({len(h):,})")
    draw_bh(ax, cut, g.x.max(), cfg["scan"]["fdr"])
    ax.text(0.99, 0.985, f"{n_bonf:,} also pass Bonferroni (p × 4,096 < 0.05) in all 5 folds",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=INK2)
    print(f"Manhattan: {int(surv.sum())} codewords q<0.05 in all folds; {n_bonf} Bonferroni in all folds")
    centers = g.groupby("part").x.mean()
    ax.set_xticks(centers.values, [str(p + 1) for p in centers.index])
    ax.set_xlabel("PQ part (256 codewords each)", fontsize=9, color=INK2)
    ax.set_ylabel("−log10 p, worst of the 5 folds", fontsize=9, color=INK2)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.95), fontsize=7.5, frameon=False, markerscale=3, labelcolor=INK2)
    title(ax, "A", "Codewords significant after multiple testing")

    # B: QQ
    ax = axes[0, 1]
    style(ax)
    for p, col, lab, s in ((perm_p, MUTED, "ER permuted within site", 4), (scan.p.to_numpy(), POS, "true ER status", 4)):
        o = -np.log10(np.sort(p))
        e = -np.log10((np.arange(1, len(p) + 1) - 0.5) / len(p))
        ax.scatter(e, o, s=s, color=col, linewidths=0, alpha=0.8, zorder=3 if col == POS else 2, label=lab)
    lim = -np.log10(0.5 / len(perm_p))
    ax.plot([0, lim], [0, lim], color=INK2, linewidth=1, linestyle="--", zorder=4)
    lt = np.mean([f["lambda_true"] for f in summary["folds"]])
    lp = np.mean([f["lambda_perm_median"] for f in summary["folds"]])
    ax.text(0.97, 0.05, f"λ true {lt:.1f}\nλ permuted {lp:.2f}", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8.5, color=INK)
    ax.set_xlabel("expected −log10 p", fontsize=9, color=INK2)
    ax.set_ylabel("observed −log10 p", fontsize=9, color=INK2)
    ax.legend(loc="upper left", fontsize=7.5, frameon=False, markerscale=3, labelcolor=INK2)
    title(ax, "B", "Calibration: 5 folds × 4,096 codewords")

    # C: replication
    ax = axes[1, 0]
    style(ax)
    lim = 1.15 * np.abs(np.r_[hits.slope_sd, hits.test_slope_sd]).max()
    for sign, col in ((1, POS), (-1, NEG)):
        h = hits[np.sign(hits.slope_sd) == sign]
        ax.scatter(h.slope_sd, h.test_slope_sd, s=4, color=col, alpha=0.35, linewidths=0, zorder=3)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_yscale("symlog", linthresh=1)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    rep = summary["pooled_replication"]
    rho = np.mean([f["rep_spearman_effects"] for f in summary["folds"]])
    ax.text(0.03, 0.97, f"{rep['n_hits']:,} FDR hits (5 folds)\n{rep['share_same_direction']:.0%} same direction"
            f"\n{rep['share_p05_same_direction']:.0%} same direction and p < 0.05\nSpearman ρ {rho:.2f} (mean of folds)",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color=INK)
    ax.text(0.97, 0.03, "blue: enriched in ER+ in training\nred: depleted\naxes: symmetric log (linear in ±1)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xlabel("effect in the training folds (log-odds per SD of share)", fontsize=9, color=INK2)
    ax.set_ylabel("effect in the unseen test fold", fontsize=9, color=INK2)
    title(ax, "C", "Replication in patients and sites the scan did not see")

    # D: AUROC
    ax = axes[1, 1]
    style(ax)
    a = summary["association_score"]
    rows = [  # label, bits per tile, auroc, ci, highlight
        ("Aim 1 gated ABMIL (raw)", "24,576", 0.894, (0.867, 0.917), False),
        ("Aim 1 mean pooling (raw)", "24,576", 0.867, (0.838, 0.893), False),
        ("Raw mean + logistic", "24,576", x1["raw_mean"]["auroc"], x1["raw_mean"]["ci95"], False),
        ("Codeword histogram + logistic", "128", x1["pq_hist"]["auroc"], x1["pq_hist"]["ci95"], False),
        ("SlideWAS score, label-free codewords", "128", a["auroc"], a["ci95"], True),
        ("SlideWAS score, remapped (pilot)", "≈1", w7["primary"]["auroc"], w7["primary"]["ci95"], False),
    ]
    ax.axvspan(0.867 - 0.02, 0.867 + 0.02, color=GRID, alpha=0.7, zorder=1, linewidth=0)
    ax.axvline(0.867, color=MUTED, linewidth=1, linestyle="--", zorder=2)
    for i, (lab, bits, v, ci, hl) in enumerate(rows[::-1]):
        col = POS if hl else INK2
        ax.plot(ci, [i, i], color=col, linewidth=2, solid_capstyle="round", zorder=3)
        ax.scatter([v], [i], s=60 if hl else 40, color=col, edgecolors=SURFACE, linewidths=2, zorder=4)
        ax.text(ci[1] + 0.004, i, f"{v:.3f}", va="center", fontsize=8.5, color=INK, fontweight="bold" if hl else None)
        ax.text(0.985, i, bits, va="center", ha="right", fontsize=8, color=INK2)
    ax.text(0.985, len(rows) - 0.35, "bits / tile", ha="right", fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]], fontsize=8.5, color=INK)
    ax.set_xlim(0.78, 0.99)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("test AUROC, pooled outer folds (95 % CI)   ·   band: raw mean pooling ± 0.02",
                  fontsize=9, color=INK2)
    title(ax, "D", "Patient score: ER status, 1,011 test patients")

    fig.suptitle("SlideWAS on label-free PQ codewords: ER status, TCGA-BRCA, CONCH v1.5",
                 x=0.07, ha="left", fontsize=12, color=INK, fontweight="bold")
    out = REPO / "reports" / "figures" / "x2_codeword_swas.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    s_out = x2 / "figure.png"
    fig.savefig(s_out, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    write_provenance(s_out, [x2 / "scan.parquet", x2 / "summary.json"], {"step": "X2 figure"})
    print(out)


if __name__ == "__main__":
    main()
