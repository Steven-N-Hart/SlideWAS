"""Figure 2: the saddlepoint null is calibrated for zero-inflated shares .

a  Shares are zero-inflated and right-skewed. Left: every string tested in TCGA-BRCA (>= 20 carriers), by the
   fraction of patients who carry it (all others have share 0). Right: the fraction of patients at or above each
   share, for three strings chosen by rule: those at the 10th, 50th and 90th percentiles of carriers (the first
   string in string order at each).
b  Null scans (the trait permuted within site) with any Bonferroni call, saddlepoint against normal approximation, by
   trait kind, each under the rule its calls use (binary: the share sum alone; continuous: share and rank sums, both
   passing with one sign). Survival traits are called by the exact test; their saddlepoint is shown under the
   two-sum rule. 95 % Wilson intervals.
c  Observed over expected count of null p-values below 10^-1 to 10^-6, by trait kind, for each statistic and method.
d, e  Saddlepoint p against exact permutation p (4e9 within-site permutations) for strings within a factor 3 of the
   phenome-wide line (`x13_line`) and, for continuous traits, within a factor 30 (`x23_line_continuous`, share sum);
   d binary, e continuous. Only strings with at least MIN_DRAWS draws beyond; factor-of-2 band.

    $PY -m slidewas.steps.fig2_calibration
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from slidewas.data import load_cohort
from slidewas.io import REPO, load_config, step_dir, write_provenance
from slidewas.steps.fig1_overview import GRID, INK, INK2, MM, MUTED, SURFACE, style
from slidewas.steps.x12_phewas import ALPHA, MIN_CARRIERS
from slidewas.steps.x12_summary import MIN_DRAWS, exact_p
from slidewas.steps.x13_summary import wilson
from slidewas.words import string_shares

OUT = REPO / "paper" / "figures"
NAME = "fig2-calibration"
STRING_CODE = "m3"
KINDS = ("binary", "continuous", "survival")
METHODS = {"spa": ("saddlepoint", "#2a78d6"), "norm": ("normal approximation", "#eb6834")}   # validated pair
STATS = {"sum": ("share sum", "-"), "rank": ("rank sum", (0, (3, 1.6)))}
RULE_OF = {"binary": "sum", "continuous": "both", "survival": "both"}     # the call rule of each kind (Methods)
RULE_NAME = {"sum": "share sum", "both": "both sums"}
PCTS = (10, 50, 90)                                  # carrier percentiles of the strings of panel a
SHADES = (MUTED, INK2, INK)                          # one neutral ramp, light to dark with carriers
BOUNDS = np.arange(1, 7)                             # p thresholds 10^-1 .. 10^-6
W_MM, H_MM = 183, 120


def axes_mm(fig, x, y, w, h):
    return fig.add_axes([x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM])


def fig_xy(x, y):
    return x / W_MM, 1 - y / H_MM


def letter(fig, x, y, s):
    fig.text(*fig_xy(x, y), s, ha="left", va="top", fontsize=8, fontweight="bold", color=INK)


def label(fig, x, y, s, **kw):
    fig.text(*fig_xy(x, y), s, **{"ha": "left", "va": "top", "fontsize": 6, "color": INK, **kw})


# ----------------------------------------------------------------------------------------------------- data
def shares(cfg, S: Path):
    """The patients x strings shares of the null scans (x12_phewas: cohort T2, >= 20 carriers) and the strings."""
    co = load_cohort({**cfg, "task": "T2"})
    src = S / "x4_strings" / STRING_CODE
    H, kept = string_shares(np.load(src / "string_id.npy").astype(np.int64), co.tile_patient, len(co.patients),
                            MIN_CARRIERS)
    strings = pd.read_csv(src / "strings.tsv", sep="\t")
    if not (kept == strings.string_id.to_numpy()).all():
        raise ValueError("The shares do not reproduce strings.tsv.")
    return H, strings, [src / "string_id.npy", src / "strings.tsv"]


def representative(H, strings):
    """The strings at the carrier percentiles PCTS: the first string, in string order, at that carrier count."""
    carriers = (H > 0).sum(0)
    rows = []
    for q in PCTS:
        c = int(np.percentile(carriers, q, method="nearest"))
        j = int(np.flatnonzero(carriers == c)[0])
        x = H[:, j]
        rows.append({"percentile": q, "col": j, "string": strings.string.iloc[j], "carriers": c,
                     "zero_fraction": float((x == 0).mean()), "mean_share": float(x.mean()),
                     "max_share": float(x.max()), "skewness": float(((x - x.mean()) ** 3).mean() / x.std() ** 3)})
    return pd.DataFrame(rows)


def bars(null):
    """Share of null scans with any call, per kind and method, under each rule, with 95 % Wilson intervals."""
    rows = []
    for kind in KINDS:
        g = null[null.kind == kind]
        for meth in METHODS:
            for rule in ("both", "sum", "rank"):
                k, n = int((g[f"{meth}_{rule}"] > 0).sum()), len(g)
                lo, hi = wilson(k, n)
                rows.append({"kind": kind, "method": meth, "rule": rule, "scans": n, "scans_any_call": k,
                             "share": k / n, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def ratios(S: Path, labels: pd.DataFrame, null_x12: pd.DataFrame):
    """Observed / expected count of null p <= 10^-b over all null scans of a kind (the x12_phewas histograms)."""
    hist_dir = S / "x12_phewas" / "null_hist"
    rows = []
    for kind in KINDS:
        labs = labels.label[labels.kind == kind]
        n_tests = int(null_x12[null_x12.kind == kind].strings.sum())
        for meth in METHODS:
            for stat in STATS:
                tot, bins = 0, None
                for k in labs:
                    h = np.load(hist_dir / f"{k}.npz")
                    tot, bins = tot + h[f"{meth}_{stat}"], h["bins"]
                for b in BOUNDS:
                    obs = int(tot[bins[:-1] >= b - 1e-9].sum())
                    rows.append({"kind": kind, "method": meth, "stat": stat, "p_below": 10.0 ** -b, "observed": obs,
                                 "expected": n_tests * 10.0 ** -b, "ratio": obs / (n_tests * 10.0 ** -b)})
    out = pd.DataFrame(rows)
    # the histograms must agree with the exact counts that x12_phewas kept at 10^-3 .. 10^-5
    for r in out[out.p_below.isin([1e-3, 1e-4, 1e-5])].itertuples():
        exact = int(null_x12.loc[null_x12.kind == r.kind, f"{r.method}_{r.stat}_p<{r.p_below:g}"].sum())
        if abs(exact - r.observed) > max(2, 0.01 * exact):
            raise ValueError(f"Histogram count {r.observed} against {exact}: {r.kind} {r.method} {r.stat} {r.p_below}")
    return out


# ----------------------------------------------------------------------------------------------------- panels
def panel_a(fig, H, rep, x0, y0, h):
    n = H.shape[0]
    carry = (H > 0).mean(0)
    ax = axes_mm(fig, x0, y0, 22, h)
    style(ax)
    ax.hist(carry, bins=A_EDGES(n), color=MUTED, edgecolor=SURFACE, linewidth=0.3)
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xlim(A_EDGES(n)[0], 1)
    ax.set_xticks([0.02, 0.1, 0.5, 1])
    ax.set_xticklabels(["2", "10", "50", "100"])
    ax.set_xlabel("patients carrying the string (%)", fontsize=5.5, labelpad=1.5)
    ax.set_ylabel("strings", fontsize=5.5, labelpad=1.5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.text(0.97, 0.97, f"{len(carry):,} strings,\n{n:,} patients,\nmedian {np.median(carry) * 100:.1f}%",
            transform=ax.transAxes, ha="right", va="top", fontsize=5, color=INK2, linespacing=1.15)
    label(fig, x0 - 2, y0 - 5.5, "Shares are zero-inflated and skewed", fontsize=6)

    ax = axes_mm(fig, x0 + 34, y0, 24, h)
    style(ax)
    for r, c in zip(rep.itertuples(), SHADES):
        x = np.sort(H[:, r.col][H[:, r.col] > 0])
        frac = (len(x) - np.arange(len(x))) / n                 # patients with share >= x
        ax.step(np.r_[x[0], x] * 100, np.r_[frac[0], frac], where="post", color=c, linewidth=1.0)
        ax.annotate(r.string, (x[0] * 100, frac[0]), xytext=(-2, 0), textcoords="offset points", ha="right",
                    va="center", fontsize=5, color=INK, family="DejaVu Sans Mono")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.set_xlim(1e-3, 100)
    ax.set_ylim(0.6 / n, 1.0)
    ax.set_xticks([1e-2, 1e-1, 1, 10, 100])
    ax.set_xticklabels(["0.01", "0.1", "1", "10", "100"])
    ax.set_yticks([1e-3, 1e-2, 1e-1, 1])
    ax.set_yticklabels(["0.1", "1", "10", "100"])
    ax.set_xlabel("share of the patient's tiles (%)", fontsize=5.5, labelpad=1.5)
    ax.set_ylabel("patients at or above (%)", fontsize=5.5, labelpad=1.5)
    ax.grid(True, which="major", color=GRID, linewidth=0.4)
    ax.set_axisbelow(True)


def A_EDGES(n):
    """Bins of the carrier fraction, log-spaced from the carrier floor to all patients, with edges between whole
    carrier counts (so that no bin holds one count more than its neighbour by rounding alone)."""
    return (np.unique(np.round(np.geomspace(MIN_CARRIERS, n + 1, 19))) - 0.5) / n


def panel_b(fig, b, x0, y0, w, h):
    ax = axes_mm(fig, x0, y0, w, h)
    style(ax)
    d = b[b.rule == b.kind.map(RULE_OF)]
    top = 10 * np.ceil(d.hi.max() * 100 * 1.15 / 10)
    wbar, gap = 0.36, 0.06
    for i, kind in enumerate(KINDS):
        for j, (meth, (name, col)) in enumerate(METHODS.items()):
            r = d[(d.kind == kind) & (d.method == meth)].iloc[0]
            x = i + (j - 0.5) * (wbar + gap)
            ax.bar(x, r.share * 100, width=wbar, color=col, linewidth=0)
            ax.plot([x, x], [r.lo * 100, r.hi * 100], color=INK2, linewidth=0.6)
            ax.text(x, r.hi * 100 + top * 0.015, num(r.share), ha="center", va="bottom", fontsize=5, color=INK,
                    bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 0.3})
    ax.axhline(ALPHA * 100, color=INK2, linewidth=0.6, linestyle=(0, (2, 1.5)), zorder=0)
    ax.text(-0.62, ALPHA * 100 + top * 0.012, "5%", ha="left", va="bottom", fontsize=4.8, color=INK2)
    ax.set_xlim(-0.65, 2.55)
    ax.set_ylim(0, top)
    ax.set_yticks(np.arange(0, top + 0.1, 10))
    ax.set_xticks(range(len(KINDS)))
    ax.set_xticklabels([f"{k}\n{RULE_NAME[RULE_OF[k]]}" for k in KINDS], fontsize=5.5, linespacing=1.15)
    hi = d[d.kind == "survival"].hi.max() * 100
    ax.text(2, hi + top * 0.09, "exact test\nused instead", ha="center", va="bottom", fontsize=4.8, color=INK2,
            linespacing=1.1)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("null scans with any association (%)", fontsize=5.5, labelpad=1.5)
    for meth, (name, col) in METHODS.items():
        ax.plot([], [], marker="s", linestyle="none", markersize=3.5, color=col, label=name)
    ax.legend(loc="upper right", frameon=False, fontsize=5, handletextpad=0.2, borderaxespad=0.2, labelcolor=INK2)
    label(fig, x0 - 2, y0 - 5.5, "False associations in null scans", fontsize=6)


def num(v):
    """A share as a percentage number (the axis carries the unit)."""
    return f"{v * 100:.0f}" if v >= 0.095 else f"{v * 100:.1f}" if v >= 0.01 else f"{v * 100:.2g}"


def panel_c(fig, r, x0, y0, w, h, gap):
    axes = []
    for i, kind in enumerate(KINDS):
        ax = axes_mm(fig, x0 + i * (w + gap), y0, w, h)
        style(ax)
        for meth, (name, col) in METHODS.items():
            for stat, (sname, ls) in STATS.items():
                d = r[(r.kind == kind) & (r.method == meth) & (r.stat == stat)]
                ax.plot(BOUNDS, d.ratio.clip(lower=0.1), color=col, linestyle=ls, linewidth=1.0, marker="o",
                        markersize=2.2, markeredgewidth=0)
        ax.axhline(1.0, color=INK2, linewidth=0.6, zorder=0)
        ax.set_yscale("log")
        ax.minorticks_off()
        ax.set_ylim(0.2, 600)
        ax.set_xlim(0.6, 6.4)
        ax.set_xticks(BOUNDS)
        ax.set_xticklabels([f"10$^{{-{b}}}$" if b % 2 == 0 else "" for b in BOUNDS], fontsize=5)
        ax.set_yticks([0.3, 1, 3, 10, 30, 100, 300])
        ax.set_yticklabels(["0.3", "1", "3", "10", "30", "100", "300"] if i == 0 else [])
        ax.grid(True, axis="y", which="major", color=GRID, linewidth=0.4)
        ax.set_axisbelow(True)
        ax.set_title(kind, fontsize=5.5, color=INK2, pad=2)
        axes.append(ax)
    axes[0].set_ylabel("observed / expected count", fontsize=5.5, labelpad=1.5)
    axes[1].set_xlabel("p threshold", fontsize=5.5, labelpad=1.5)
    for stat, (sname, ls) in STATS.items():
        axes[0].plot([], [], color=INK2, linestyle=ls, linewidth=1.0, label=sname)
    axes[0].legend(loc="upper left", frameon=False, fontsize=4.8, handlelength=1.8, handletextpad=0.3,
                   borderaxespad=0.2, labelcolor=INK2)
    label(fig, x0 - 2, y0 - 5.5, "Tail calibration, each statistic alone", fontsize=6)


def line_checks(cfg):
    """The strings checked exactly near the phenome-wide line: `x13_line` (via `x13_summary_v3/line.parquet`: binary
    share sum; continuous share and rank sums) and `x23_line_continuous` (continuous share sum, a wider band), which
    replaces the 3 continuous share-sum strings of `x13_line` (the same strings, drawn again)."""
    S = Path(cfg["paths"]["S"])
    line_path = step_dir(cfg, "x13_summary_v3") / "line.parquet"
    wide = sorted(step_dir(cfg, "x23_line_continuous").glob("part*/runs/*.parquet"))
    d = pd.read_parquet(line_path)
    d = d[~((d.kind == "continuous") & (d.stat == "sum"))].assign(source="x13_line")
    w = pd.concat([pd.read_parquet(f) for f in wide], ignore_index=True)
    pe, cnt = exact_p(w["ge"].to_numpy(), w["le"].to_numpy(), w.z_exact.to_numpy(), w.B.to_numpy())
    w = w.assign(p_exact=pe, draws_beyond=cnt, measured=cnt >= MIN_DRAWS, source="x23_line_continuous")
    cols = ["run", "kind", "stat", "idx", "carriers", "p_spa", "p_exact", "draws_beyond", "measured", "source"]
    out = pd.concat([d[cols], w[cols]], ignore_index=True)
    out["ratio"] = out.p_spa / out.p_exact
    return out, [line_path] + wide


def line_limits(d):
    m = d[d.measured]
    return -np.log10(m.p_exact.max()) - 0.15, -np.log10(m.p_exact.min()) + 0.15


def panel_line(fig, d, kind, lim, x0, y0, w, h, title):
    """One kind: saddlepoint against exact -log10 p, equality line and the factor-of-2 band."""
    lo, hi = lim
    ax = axes_mm(fig, x0, y0, w, h)
    style(ax)
    g = d[d.measured & (d.kind == kind)]
    xs = np.array([lo, hi])
    ax.fill_between(xs, xs - np.log10(2), xs + np.log10(2), color=GRID, linewidth=0, zorder=0)
    ax.plot(xs, xs, color=INK2, linewidth=0.5, zorder=1)
    for stat, mk in (("sum", "o"), ("rank", "s")):
        t = g[g.stat == stat]
        if len(t):
            ax.scatter(-np.log10(t.p_exact), -np.log10(t.p_spa), s=5 if stat == "sum" else 4, marker=mk,
                       color=METHODS["spa"][1], linewidths=0, alpha=0.8, zorder=3, rasterized=True,
                       label=STATS[stat][0])
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=5, length=2)
    ax.grid(True, color=GRID, linewidth=0.4)
    ax.set_axisbelow(True)
    ax.set_xlabel("exact $-\\log_{10}p$ (4\u00d710$^9$ permutations)", fontsize=5.5, labelpad=1.5)
    ax.set_ylabel("saddlepoint $-\\log_{10}p$", fontsize=5.5, labelpad=1.5)
    if kind == "continuous":
        ax.legend(loc="upper left", frameon=False, fontsize=4.8, handletextpad=0.1, borderaxespad=0.2,
                  labelcolor=INK2)
    label(fig, x0 - 2, y0 - 5.5, f"{title} ({len(g)} strings)", fontsize=6)


def panel_ratio(fig, d, x0, y0, w, h):
    """The error of the saddlepoint at the line: its p over the exact p, for each kind and statistic."""
    ax = axes_mm(fig, x0, y0, w, h)
    style(ax)
    groups = (("binary", "sum", "binary,\nshare sum"), ("continuous", "sum", "continuous,\nshare sum"),
              ("continuous", "rank", "continuous,\nrank sum"))
    rng = np.random.default_rng(1)
    ax.axvspan(0.5, 2, color=GRID, linewidth=0, zorder=0)
    ax.axvline(1, color=INK2, linewidth=0.5, zorder=1)
    for i, (kind, stat, _) in enumerate(groups):
        t = d[d.measured & (d.kind == kind) & (d.stat == stat)]
        ax.scatter(t.ratio, i + rng.uniform(-0.28, 0.28, len(t)), s=3, color=METHODS["spa"][1], linewidths=0,
                   alpha=0.7, zorder=3, rasterized=True)
        med = t.ratio.median()
        ax.plot([med, med], [i - 0.38, i + 0.38], color=INK, linewidth=0.9, zorder=4)
        ax.text(2.75, i, f"median {med:.2f}\nmax {t.ratio.max():.2f}", ha="left", va="center", fontsize=4.4,
                color=INK2, linespacing=1.1)
    ax.set_xscale("log")
    ax.set_xlim(0.4, 2.5)
    ax.set_xticks([0.5, 1, 2])
    ax.set_xticklabels(["0.5", "1", "2"])
    ax.minorticks_off()
    ax.set_ylim(len(groups) - 0.5, -0.6)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([g[2] for g in groups], fontsize=4.8)
    ax.tick_params(axis="y", length=0, pad=1.5)
    ax.tick_params(axis="x", labelsize=5, length=2)
    ax.set_xlabel("saddlepoint p / exact p", fontsize=5.5, labelpad=1.5)
    label(fig, x0 - 2, y0 - 5.5, "Error at the threshold", fontsize=6)


# ----------------------------------------------------------------------------------------------------- main
def main():
    cfg = load_config()
    S = Path(cfg["paths"]["S"])
    OUT.mkdir(parents=True, exist_ok=True)
    rules_path = step_dir(cfg, "x12_null_rules") / "null.parquet"
    x12_path = step_dir(cfg, "x12_phewas") / "null.parquet"
    counts_path = step_dir(cfg, "x12_labels") / "counts.tsv"
    labels = pd.read_csv(counts_path, sep="\t").query("floor_pass")
    null, null_x12 = pd.read_parquet(rules_path), pd.read_parquet(x12_path)
    H, strings, share_inputs = shares(cfg, S)
    rep = representative(H, strings)
    b = bars(null)
    r = ratios(S, labels, null_x12)
    line, line_inputs = line_checks(cfg)

    plt.rcParams.update({"font.family": "Arial", "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "axes.unicode_minus": True, "pdf.fonttype": 42,
                         "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                         "mathtext.bf": "Arial:bold"})
    fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
    top, h = 10, 38
    letter(fig, 0, 0, "a")
    panel_a(fig, H, rep, 9, top, h)
    letter(fig, 72, 0, "b")
    panel_b(fig, b, 81, top, 33, h)
    letter(fig, 120, 0, "c")
    panel_c(fig, r, 129, top, 15, h, 2.5)
    lim = line_limits(line)
    letter(fig, 0, 58, "d")
    panel_line(fig, line, "binary", lim, 9, 68, 42, 42, "Binary traits at the phenome-wide threshold")
    letter(fig, 72, 58, "e")
    panel_line(fig, line, "continuous", lim, 81, 68, 42, 42, "Continuous traits at the phenome-wide threshold")
    letter(fig, 133, 58, "f")
    panel_ratio(fig, line, 142, 68, 26, 42)

    pdf, png = OUT / f"{NAME}.pdf", OUT / f"{NAME}.png"
    fig.savefig(pdf, dpi=600)
    fig.savefig(png, dpi=300)
    plt.close(fig)

    zero = (H == 0).mean(0)
    hist, edges = np.histogram(1 - zero, bins=A_EDGES(H.shape[0]))
    src_path = OUT / f"{NAME}-source-data.tsv"
    with open(src_path, "w") as f:
        f.write("# Figure 2a (left): strings by fraction of patients carrying them (share > 0)\n")
        pd.DataFrame({"carrier_fraction_from": edges[:-1], "carrier_fraction_to": edges[1:], "strings": hist}).to_csv(
            f, sep="\t", index=False, float_format="%.6g")
        f.write("\n# Figure 2a (right): the three strings\n")
        rep.drop(columns="col").to_csv(f, sep="\t", index=False, float_format="%.6g")
        f.write("\n# Figure 2b: null scans with any Bonferroni call (drawn: binary 'sum', continuous and survival "
                "'both')\n")
        b.to_csv(f, sep="\t", index=False, float_format="%.6g")
        f.write("\n# Figure 2c: observed / expected count of null p below the threshold\n")
        r.to_csv(f, sep="\t", index=False, float_format="%.6g")
        f.write("\n# Figure 2d: strings checked exactly near the phenome-wide line (4e9 permutations); drawn: measured\n")
        line.to_csv(f, sep="\t", index=False, float_format="%.6g")
    inputs = share_inputs + [rules_path, x12_path, counts_path] + \
        sorted((S / "x12_phewas" / "null_hist").glob("*.npz")) + line_inputs
    extra = {"step": "Figure 2 (a-e)", "strings_a": rep.string.tolist()}
    for path in (pdf, png, src_path):
        write_provenance(path, inputs, extra)
    summary = {"strings": int(H.shape[1]), "patients": int(H.shape[0]), "median_zero_fraction": float(np.median(zero)),
               "representative": rep.drop(columns="col").to_dict(orient="records"),
               "line_checks": {k: {"strings": int(len(g)), "median_ratio": float(g.ratio.median()),
                                   "within_2x": int(((g.ratio > 0.5) & (g.ratio < 2)).sum()),
                                   "min_ratio": float(g.ratio.min())}
                               for k, g in line[line.measured].groupby("kind")},
               "bars_drawn": b[b.rule == b.kind.map(RULE_OF)].to_dict(orient="records")}
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
