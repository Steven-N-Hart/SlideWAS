"""Figure of X4: SlideWAS on one shared PQ string per tile (default 2 bytes).

A  Manhattan: BH q of each string in its worst fold, strings in code order, grouped by first byte
   (16 blocks of 16 first-byte values, alternating shades, as chromosomes in a GWAS).
B  QQ: the true scans against site-preserving permutations (draws 0-4 of X4, recomputed).
C  Replication: standardized effect in the training folds against the test fold, for every FDR hit.
D  Test AUROC of the association score beside the other patient models (pooled test folds, 95 % CI).

    $PY -m slidewas.steps.x4_figure 2
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aim1 import seeds
from slidewas.data import load_cohort
from slidewas.io import REPO, load_config, write_provenance
from slidewas.stats import logistic_scan_site, permute_within
from slidewas.steps.x2_figure import draw_bh, manhattan_table, GRID, INK, INK2, MUTED, NEG, POS, SURFACE, style, title
from slidewas.words import string_shares

N_PERM_FIG = 5
MUTED2 = "#cfcec9"


def main(M: int):
    cfg = load_config()
    S = Path(cfg["paths"]["S"])
    d = S / "x4_strings" / f"m{M}"
    scan = pd.read_parquet(d / "scan.parquet")
    summary = json.loads((d / "summary.json").read_text())
    strings = pd.read_csv(d / "strings.tsv", sep="\t")
    first_byte = strings.code.str.split().str[0].astype(int).to_numpy()
    x1 = json.loads((S / "x1_bits" / "results.json").read_text())
    x2 = json.loads((S / "x2_codeword_swas" / "summary.json").read_text())["association_score"]
    other = {m: json.loads((S / "x4_strings" / f"m{m}" / "summary.json").read_text())["association_score"]
             for m in (2, 3, 4) if (S / "x4_strings" / f"m{m}" / "summary.json").is_file()}
    co = load_cohort(cfg)
    H, kept = string_shares(np.load(d / "string_id.npy").astype(np.int64), co.tile_patient, len(co.patients),
                            cfg["scan"]["min_carriers"])
    assert (kept == strings.string_id.to_numpy()).all()
    y_all, site_all = co.patients.y.to_numpy(), co.patients.site.to_numpy()

    # permuted p-values for the QQ plot: the first draws of X4, same seeds
    perm_p = []
    for k in range(cfg["n_folds"]):
        tr = np.flatnonzero(co.train_mask(k, cfg["n_folds"]))
        idx = scan[scan.fold == k].idx.to_numpy()
        y, site = y_all[tr].astype(int), site_all[tr]
        for dr in range(N_PERM_FIG):
            rng = seeds.rng(cfg["scan"]["perm_purpose"], cohort=cfg["cohort"], arm=f"x4_strings_m{M}", draw=dr, seed_index=k)
            perm_p.append(logistic_scan_site(H[np.ix_(tr, idx)], permute_within(y, site, rng), site)["p"])
    perm_p = np.concatenate(perm_p)

    hits = scan[scan.fdr_pass & scan.converged].copy()
    sd_test = {k: H[co.test_mask(k)].std(0) for k in range(cfg["n_folds"])}
    hits["test_slope_sd"] = [r.test_slope * sd_test[r.fold][r.idx] for r in hits.itertuples()]

    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": SURFACE})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), gridspec_kw={"hspace": 0.38, "wspace": 0.62})

    # A: Manhattan
    ax = axes[0, 0]
    style(ax)
    g, cut = manhattan_table(scan, cfg["n_folds"], cfg["scan"]["fdr"])
    g["block"] = first_byte[g.idx] // 16
    gap = max(10, len(strings) // 200)
    g["x"] = g.idx + g.block * gap
    surv = g.q <= cfg["scan"]["fdr"]
    n_bonf = int((g.bonf <= 0.05).sum())
    rest = g[~surv]
    for b, col in ((0, MUTED), (1, MUTED2)):
        r = rest[rest.block % 2 == b]
        ax.scatter(r.x, r.ml, s=3, color=col, alpha=0.7, linewidths=0, zorder=2,
                   label=f"not significant in every fold ({len(rest):,})" if b == 0 else None)
    for sign, col, lab in ((1, POS, "enriched in ER+"), (-1, NEG, "depleted in ER+")):
        h = g[surv & (np.sign(g.slope) == sign)]
        ax.scatter(h.x, h.ml, s=5, color=col, alpha=0.8, linewidths=0, zorder=3,
                   label=f"q < 0.05 in all 5 folds, {lab} ({len(h):,})")
    draw_bh(ax, cut, g.x.max(), cfg["scan"]["fdr"])
    n_scan = int(scan.groupby("fold").size().median())
    ax.text(0.99, 0.985, f"{n_bonf:,} also pass Bonferroni (p × strings scanned < 0.05) in all 5 folds",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=INK2)
    print(f"Manhattan: {int(surv.sum())} strings q<0.05 in all folds; {n_bonf} Bonferroni in all folds")
    centers = g.groupby("block").x.mean()
    ax.set_xticks(centers.values[::2], [f"{16 * b}–{16 * b + 15}" for b in centers.index[::2]], fontsize=7)
    ax.set_xlabel("string, in code order, grouped by its first byte (16 blocks, alternating shades)",
                  fontsize=9, color=INK2)
    ax.set_ylabel("−log10 p, worst of the 5 folds", fontsize=9, color=INK2)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.95), fontsize=7.5, frameon=False, markerscale=3, labelcolor=INK2)
    title(ax, "A", f"Whole-tile strings significant after multiple testing")

    # B: QQ
    ax = axes[0, 1]
    style(ax)
    for p, col, lab in ((perm_p, MUTED, "ER permuted within site"), (scan.p.to_numpy(), POS, "true ER status")):
        o = -np.log10(np.sort(p))
        e = -np.log10((np.arange(1, len(p) + 1) - 0.5) / len(p))
        ax.scatter(e, o, s=4, color=col, linewidths=0, alpha=0.8, zorder=3 if col == POS else 2, label=lab)
    lim = -np.log10(0.5 / len(perm_p))
    ax.plot([0, lim], [0, lim], color=INK2, linewidth=1, linestyle="--", zorder=4)
    lt = np.mean([f["lambda_true"] for f in summary["folds"]])
    lp = np.mean([f["lambda_perm_median"] for f in summary["folds"]])
    ax.text(0.97, 0.05, f"λ true {lt:.1f}\nλ permuted {lp:.2f}", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8.5, color=INK)
    ax.set_xlabel("expected −log10 p", fontsize=9, color=INK2)
    ax.set_ylabel("observed −log10 p", fontsize=9, color=INK2)
    ax.legend(loc="upper left", fontsize=7.5, frameon=False, markerscale=3, labelcolor=INK2)
    title(ax, "B", f"Calibration: 5 folds × ~{n_scan:,} strings")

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
    rows = [  # label, bits per tile, auroc, ci, highlight
        ("Aim 1 gated ABMIL (raw)", "24,576", 0.894, (0.867, 0.917), False),
        ("Aim 1 mean pooling (raw)", "24,576", 0.867, (0.838, 0.893), False),
        ("Raw mean + logistic", "24,576", x1["raw_mean"]["auroc"], x1["raw_mean"]["ci95"], False),
        ("SlideWAS, 16 per-part codewords (X2)", "128", x2["auroc"], x2["ci95"], False),
        *[(f"SlideWAS, {m}-byte whole-tile string", str(8 * m), a["auroc"], a["ci95"], m == M)
          for m, a in sorted(other.items(), reverse=True)],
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

    fig.suptitle(f"SlideWAS on one shared {M}-byte PQ string per tile: ER status, TCGA-BRCA, CONCH v1.5",
                 x=0.07, ha="left", fontsize=12, color=INK, fontweight="bold")
    out = REPO / "reports" / "figures" / f"x4_strings_swas_m{M}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    s_out = d / "figure.png"
    fig.savefig(s_out, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    write_provenance(s_out, [d / "scan.parquet", d / "summary.json"], {"step": "X4 figure", "M": M})
    print(out)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
