"""X14 figure: coverage and purity of the 62 external-codebook fits against the in-domain refit.

    $PY -m slidewas.steps.x14_figure [--step x14_verdict] [--out reports/figures/x14_transfer.png]
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from slidewas.io import REPO, load_config, step_dir, write_provenance
from slidewas.steps.x2_figure import GRID, INK, INK2, MUTED, SURFACE, style, title
from slidewas.transfer import DECIDING, JUDGED, subsets

GIGA, VIR = "#1baf7a", "#6250d6"
ALERT = "#e34948"
REF = "#2a78d6"
MARK = {"b04": ("o", "0.4M tiles"), "full": ("s", "all tiles")}
REFEREE_STYLE = {"gigapath": ("GigaPath", GIGA), "virchow2": ("Virchow2", VIR)}
REFEREE_PLOT = tuple((r, *REFEREE_STYLE[r]) for r in DECIDING)
SHORT = {"bcnb": "B", "cptac_brca": "P", "herohe": "H", "camelyon16": "C16", "camelyon17": "C17"}
OFFSET = {"b04": -0.15, "full": 0.15}


def _dir(cfg, d):
    p = Path(d)
    return p if p.is_absolute() else step_dir(cfg, d)


def curve_table(curve):
    """Rows ordered by number of studies, then STUDIES order, then budget (0.4M first)."""
    order = {"+".join(s): i for i, s in enumerate(subsets())}
    c = curve.copy()
    c["x"] = c.studies.map(order)
    c["bx"] = (c.budget != "b04").astype(int)
    c = c.sort_values(["x", "bx"]).reset_index(drop=True)
    c["coverage_up_purity_down"] = c.coverage_up_purity_down.astype(str).str.lower().eq("true")
    return c


def _scatter(ax, c, ycol, s, color=None, norm=None, cmap=None, label=False):
    """Every fit keeps its budget marker and offset; a flagged fit (coverage up, purity down) has a red edge."""
    for b, (m, lab) in MARK.items():
        d = c[c.budget == b]
        flag = d.coverage_up_purity_down.to_numpy()
        face = {"c": color} if color is not None else {"c": d.camelyon_share, "cmap": cmap, "norm": norm}
        ax.scatter(d.x + OFFSET[b], d[ycol], marker=m, s=s, edgecolor=np.where(flag, ALERT, INK2),
                   linewidth=np.where(flag, 1.6, 0.4), zorder=4, label=lab if label else None, **face)


def _ring(ax, c, ycol):
    """Ring around the judged fit, at its offset; not clipped at the axes edge."""
    j = c[c.fit == JUDGED]
    if len(j):
        ax.scatter(j.x + OFFSET["full"], j[ycol], marker="o", s=190, facecolor="none", edgecolor=INK, linewidth=1.5,
                   zorder=6, clip_on=False)


def seed_noise(ref, col):
    """Spread of the X8.4 reference itself: |refit - second-seed refit| of one metric."""
    return abs(float(ref.loc["tcga_refit", col]) - float(ref.loc["tcga_seed2_refit", col]))


def _refband(ax, ref, col, r0, noise, lo_margin=None):
    """Seed-noise band r0 +- 2 x noise (grey), the X8.4 line (and margin band) at r0 (the verdict's reference),
    and the 0.4M TCGA refit as its own dashed line."""
    ax.axhspan(r0 - 2 * noise, r0 + 2 * noise, color=GRID, alpha=0.9, zorder=1, linewidth=0)
    ax.axhline(r0, color=REF, linewidth=1.2, zorder=3)
    ax.text(0.2, r0, f"  X8.4 refit {r0:.3f}", color=REF, fontsize=7.5, va="bottom", transform=ax.get_yaxis_transform())
    if "tcga_b04_refit" in ref.index:
        b0 = float(ref.loc["tcga_b04_refit", col])
        ax.axhline(b0, color=REF, linewidth=1.0, linestyle=(0, (4, 2)), zorder=3)
        ax.text(0.99, b0, f"TCGA 0.4M refit {b0:.3f} ", color=REF, fontsize=7, va="top", ha="right",
                transform=ax.get_yaxis_transform())
    if lo_margin is not None:
        ax.axhspan(r0 - lo_margin, r0, color=REF, alpha=0.10, zorder=1, linewidth=0)
        ax.axhline(r0 - lo_margin, color=REF, linewidth=0.9, linestyle=":", zorder=3)


def _word(flag):
    return "no verdict" if flag is None else ("ok" if flag else "fails")


def short_name(studies):
    return "+".join(SHORT[s] for s in studies.split("+"))


def main(step="x14_verdict", reference_step="x14_reference", purity_step="x8_purity",
         out=REPO / "reports" / "figures" / "x14_transfer.png", checks_step="x8_checks", coverage_step="x8_coverage"):
    cfg = load_config()
    vd = _dir(cfg, step)
    curve = curve_table(pd.read_csv(vd / "curve.tsv", sep="\t"))
    verdict = json.loads((vd / "verdict.json").read_text())
    ref = pd.read_csv(_dir(cfg, reference_step) / "reference.tsv", sep="\t").set_index("fit")
    pur = pd.read_csv(_dir(cfg, purity_step) / "purity.tsv", sep="\t")
    refit = pd.read_csv(_dir(cfg, checks_step) / "refit.tsv", sep="\t").set_index("code")
    cov8 = pd.read_csv(_dir(cfg, coverage_step) / "coverage.tsv", sep="\t").set_index("code")

    tc = cfg["transfer"]
    floor = verdict.get("floor", tc["floor"])
    margin = verdict.get("margin", tc["purity_margin"])
    base = {"coverage": tc["reference"]["coverage"], "purity_gigapath": tc["reference"]["gigapath"],
            "purity_virchow2": tc["reference"]["virchow2"]}
    vref = {k: (verdict.get("reference") or {}).get(k, v) for k, v in base.items()}
    noise = {k: seed_noise(ref, k) for k in base}
    ok = verdict.get("pass")
    note = _word(ok).replace("ok", "pass").replace("fails", "fail")
    norm = matplotlib.colors.Normalize(0, 1)
    cmap = plt.get_cmap("cividis")
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": SURFACE})
    fig, axs = plt.subplots(1, 4, figsize=(17, 6.6), gridspec_kw={"width_ratios": [1.15, 1.15, 0.05, 0.9], "wspace": 0.5})
    axes = [axs[0], axs[1], axs[3]]
    ticks = list(range(31))
    jx = curve[curve.fit == JUDGED]

    ax = axes[0]
    style(ax)
    _refband(ax, ref, "coverage", vref["coverage"], noise["coverage"])
    ax.axhline(floor, color=INK, linewidth=1, linestyle="--", zorder=3)
    ax.text(0.2, floor, f"  floor {floor:.2f}", color=INK, fontsize=7.5, va="top", transform=ax.get_yaxis_transform())
    _scatter(ax, curve, "coverage", 26, norm=norm, cmap=cmap, label=True)
    _ring(ax, curve, "coverage")
    if len(jx):
        ax.annotate(f"{JUDGED}: coverage {_word(verdict.get('coverage_ok'))}",
                    (float(jx.x.iloc[0]) + OFFSET["full"], float(jx.coverage.iloc[0])), xytext=(-8, -22),
                    textcoords="offset points", ha="right", fontsize=8, color=INK, fontweight="bold", zorder=7)
    title(ax, "A", "3-byte coverage of the held-out TCGA tiles")
    ax.set_ylabel("coverage", fontsize=9, color=INK2)

    ax = axes[1]
    style(ax)
    # purity: one shared axis, referee by line colour, fits by marker as in A
    for refname, lab, col in REFEREE_PLOT:
        _refband(ax, ref, f"purity_{refname}", vref[f"purity_{refname}"], noise[f"purity_{refname}"], margin)
        _scatter(ax, curve, f"purity_{refname}", 24, color=col)
        _ring(ax, curve, f"purity_{refname}")
        if len(jx):
            ax.annotate(f"{JUDGED}: {lab} {_word(verdict.get(f'{refname}_ok'))}",
                        (float(jx.x.iloc[0]) + OFFSET["full"], float(jx[f"purity_{refname}"].iloc[0])),
                        xytext=(-8, 14 if refname == "gigapath" else -18), textcoords="offset points", ha="right",
                        fontsize=8, color=col, fontweight="bold", zorder=7)
        ax.text(30.8, curve[f"purity_{refname}"].max(), lab, color=col, fontsize=8.5, fontweight="bold", va="bottom",
                ha="right")
    title(ax, "B", f"purity (shaded: refit - {margin:g})")
    ax.set_ylabel("purity: held-out cosine to the string mean", fontsize=9, color=INK2)

    first = curve.drop_duplicates("x").set_index("x").sort_index()
    ns = first.studies.str.count(r"\+").add(1)
    for ax in axes[:2]:
        ax.set_xlim(-0.8, 31.0)
        ax.set_xticks(ticks)
        ax.set_xticklabels([short_name(first.studies[x]) for x in ticks], rotation=90, fontsize=6, color=INK2)
        for n in range(1, 6):
            xs = ns[ns == n].index
            ax.text((xs.min() + xs.max()) / 2, -0.21, str(n), ha="center", va="top",
                    fontsize=8, color=INK2, transform=ax.get_xaxis_transform())
            if n > 1:
                ax.axvline(xs.min() - 0.5, color=GRID, linewidth=0.8, zorder=0)
        ax.set_xlabel("studies in the fit (31 subsets; digit = number of studies)", fontsize=9, color=INK2, labelpad=26)

    ax = axes[2]
    style(ax)
    for refname, lab, col in REFEREE_PLOT:
        d = pur[(pur.referee == refname) & (pur.code != "pq_b8_seed2")].sort_values("effective_strings")
        ax.plot(d.effective_strings, d.purity, color=col, linewidth=1.6, marker="o", markersize=4, zorder=3)
        ax.text(d.effective_strings.iloc[-1], d.purity.iloc[-1], f"{lab} ", color=col, fontsize=8.5,
                fontweight="bold", ha="right", va="bottom")
        ax.scatter(curve.effective_strings, curve[f"purity_{refname}"], c=col, marker="x", s=22, linewidth=1,
                   zorder=4, alpha=0.8)
        ax.scatter([cov8.loc[c, "effective_strings"] for c in ("pq_b8", "pq_m3b8")],
                   [refit.loc[c, f"purity_refit_{refname}"] for c in ("pq_b8", "pq_m3b8")],
                   marker="D", s=40, facecolor="none", edgecolor=col, linewidth=1.5, zorder=5)
    ax.scatter([], [], c=INK2, marker="x", s=22, label="external fits (3-byte)")
    ax.plot([], [], color=INK2, marker="o", markersize=4, label="TCGA codes, in-sample (X8.2)")
    ax.scatter([], [], marker="D", s=40, facecolor="none", edgecolor=INK2, linewidth=1.5,
               label="TCGA refit, out-of-fold (X8.4; 2- and 3-byte)")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.set_xscale("log")
    title(ax, "C", "purity against effective strings")
    ax.set_xlabel("effective number of strings", fontsize=9, color=INK2)
    ax.set_ylabel("purity", fontsize=9, color=INK2)

    h, l = axes[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], marker="o", linestyle="", markerfacecolor=SURFACE, markeredgecolor=ALERT,
                        markeredgewidth=1.6, markersize=6))
    l.append("red edge: coverage up, purity down (flag)")
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.36, -0.20))
    fig.text(0.01, -0.20, "Subsets: B BCNB, P CPTAC-BRCA, H HEROHE, C16 CAMELYON16, C17 CAMELYON17.", fontsize=7.5,
             color=INK2)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=axs[2])
    cb.set_label("CAMELYON share (A)", fontsize=8, color=INK2)
    cb.ax.tick_params(labelsize=7, colors=INK2)
    fig.suptitle("X14 codebook transfer: 62 external fits (31 subsets x 2 budgets); grey band: X8.4 refit +- 2 x seed noise "
                 "(|refit - second-seed refit|); dashed: TCGA refit at 0.4M tiles; ring: " + JUDGED + "; red marker edge: "
                 "coverage above the refit with a deciding purity below it by more than the margin. Panel C is descriptive.",
                 x=0.01, ha="left", fontsize=8.5, color=INK2, y=0.995)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    write_provenance(out, [vd / "curve.tsv", vd / "verdict.json", _dir(cfg, reference_step) / "reference.tsv",
                           _dir(cfg, purity_step) / "purity.tsv", _dir(cfg, checks_step) / "refit.tsv",
                           _dir(cfg, coverage_step) / "coverage.tsv"], {"step": "X14.5"})
    return {"panel_a": curve[["fit", "studies", "budget", "coverage"]], "annotation": note, "axes": list(axes),
            "reference": vref, "floor": floor, "margin": margin, "seed_noise": noise}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="x14_verdict")
    ap.add_argument("--reference-step", default="x14_reference")
    ap.add_argument("--purity-step", default="x8_purity")
    ap.add_argument("--checks-step", default="x8_checks")
    ap.add_argument("--coverage-step", default="x8_coverage")
    ap.add_argument("--out", default=str(REPO / "reports" / "figures" / "x14_transfer.png"))
    a = ap.parse_args()
    main(a.step, a.reference_step, a.purity_step, a.out, a.checks_step, a.coverage_step)
