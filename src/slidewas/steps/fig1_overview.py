"""Figure 1: SlideWAS codes tiles once and scans any trait.

a  The method on real data. Top: one TCGA-BRCA slide, four of its tiles, their CONCH v1.5 embeddings and their 3-byte
   strings. Bottom: the patient's string composition, one string tested against ER, and every string of every trait
   (the phenome-wide plot of the 43 traits, most significant first).
b  Storage per tile, for TCGA-BRCA and for an archive of 25 million slides at TCGA-BRCA's tiles per slide.
c  Compute against the number of traits: the saddlepoint scan (CPU-hours), the exact permutation test at the draws a
   phenome-wide call needs (GPU-hours), and the two baselines, mean pooling (CPU-hours, one core) and ABMIL
   (GPU-hours), each as a band from the leanest out-of-fold recipe (LEAN_FITS, one fit per fold) to the 40-fit
   recipe of the AUROC comparison, from the measured costs.

The example is fixed by rule, not by eye: the ER-enriched string with the largest |z| among phenome-wide calls; the
ER-positive carrier (at least 3 tiles of it) whose share is the median of such carriers; that patient's slide with the
most tiles of the string; one random tile of the string and three random tiles of the slide in other tested strings
(seeded).

Reads slides (openslide, h5py), so it runs with the Aim 1 interpreter:

    $D/envs/aim1/bin/python -m slidewas.steps.fig1_overview
"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Rectangle

from aim1 import seeds
from slidewas.data import load_cohort
from slidewas.io import REPO, load_config, step_dir, write_provenance
from slidewas.steps.x13_runs import DUPLICATES, SUMMARY, by_significance
from slidewas.words import string_shares, to_base64

OUT = REPO / "paper" / "figures"
NAME = "fig1-overview"
STRING_CODE = "m3"
GRID_DIR = "20x_512px_0px_overlap"
TRAIT = "T2"                       # ER status: the cohort's labels and the name of the example's seeds
SCAN_RUN = DUPLICATES[TRAIT]       # the scan's ER run (ER_ihc, the same label on every patient)
ARCHIVE_SLIDES = 25_000_000
ABMIL_FITS = 40                    # fits per trait in the ABMIL recipe
MEAN_FITS = 40                     # fits per trait in the mean pooling recipe (the same A0 recipe)
LEAN_FITS = 5                      # the fewest fits with an out-of-fold score: one per fold, fixed settings, one seed
MEAN_STEP = "x12_mean_cpu"         # mean pooling fits timed on one CPU core
ALPHA = 0.05
N_TILES = 4

# palette, light mode; blue/orange/aqua validated all-pairs, blue/red as diverging poles
INK, INK2, MUTED, GRID, RULE = "#0b0b0b", "#52514e", "#a3a29c", "#e6e5e1", "#c3c2b7"
POS, NEG = "#2a78d6", "#e34948"    # higher / lower with the trait
SCAN, ABMIL, EXACT = "#2a78d6", "#eb6834", "#1baf7a"
MEANPOOL = "#52514e"               # mean pooling: neutral, as in Fig. 5; darker than EMBED to stay apart from EXACT
EMBED = "#898781"                  # the embedding (neutral)
SURFACE = "#ffffff"
MM = 1 / 25.4
W_MM, H_MM = 183, 174


# ----------------------------------------------------------------------------------------------------- data
def cost_model(cfg, S: Path):
    """Measured costs (x12_summary) and the cost of each method at L traits."""
    c = json.loads((S / "x12_summary" / "summary.json").read_text())["cost"]
    runs = pd.read_csv(S / SUMMARY / "runs.tsv", sep="\t")
    summ = json.loads((S / SUMMARY / "summary.json").read_text())
    tests_per_trait = summ["M"] / len(runs)                                  # 474,643 tests over 43 traits
    deep = [r["gpu_wall_s"] * 1e8 / r["B"] for r in c["exact_1e8_deep"]]    # GPU-s per 1e8 draws, tail strings
    log = (S / "logs" / "x4_strings.log").read_text()
    code_s = float(re.search(r"M=3: PQ in (\d+) s", log).group(1))
    threads = json.loads((S / "x4_strings" / STRING_CODE / "codes.npy.provenance.json").read_text())["extra"]["threads"]
    mp = json.loads((S / MEAN_STEP / "summary.json").read_text())
    m = {
        "scan_cpu_s_per_trait": c["saddlepoint_cpu_s_median_all"],
        "scan_cpu_s_range": [min(v["min"] for v in c["saddlepoint_cpu_s_per_label"].values()),
                             max(v["max"] for v in c["saddlepoint_cpu_s_per_label"].values())],
        "abmil_gpu_s_per_fit": c["abmil_fit_gpu_s"]["median"],
        "abmil_fits_per_trait": ABMIL_FITS,
        "mean_cpu_s_per_fit": mp["process_cpu_s_per_fit_median"],
        "mean_fits_per_trait": MEAN_FITS,
        "mean_bag_means_cpu_h_at_most": mp["means_wall_s"] / 3600,     # one thread: wall time bounds CPU time
        "exact_1e6_gpu_s_per_trait": c["exact_1e6_gpu_s_per_label_median"],
        "exact_tail_gpu_s_per_1e8": float(np.median(deep)),
        "tests_per_trait": tests_per_trait,
        "coding_wall_s": code_s, "coding_threads": threads,
        "coding_cpu_h_at_most": code_s * threads / 3600,
    }
    return m


def method_hours(m, L):
    """Hours for L traits: scan (CPU), exact test (GPU), ABMIL (GPU), mean pooling (CPU). The one-time costs (coding,
    bag means) are added by the caller."""
    L = np.asarray(L, dtype=float)
    draws = 2 * m["tests_per_trait"] * L / ALPHA          # the fewest draws at which two-sided p can reach alpha/N, N = tests_per_trait * L
    exact_per = m["exact_1e6_gpu_s_per_trait"] + m["exact_tail_gpu_s_per_1e8"] * np.maximum(draws - 1e6, 0) / 1e8
    return {"scan": L * m["scan_cpu_s_per_trait"] / 3600,
            "exact": L * exact_per / 3600,
            "abmil": L * m["abmil_fits_per_trait"] * m["abmil_gpu_s_per_fit"] / 3600,
            "mean": L * m["mean_fits_per_trait"] * m["mean_cpu_s_per_fit"] / 3600,
            "abmil_lean": L * LEAN_FITS * m["abmil_gpu_s_per_fit"] / 3600,
            "mean_lean": L * LEAN_FITS * m["mean_cpu_s_per_fit"] / 3600,
            "draws": draws}


def break_even(m, fits):
    """The number of traits up to which mean pooling with `fits` fits per trait (plus the bag means) costs less CPU
    than coding plus the scan."""
    gap = fits * m["mean_cpu_s_per_fit"] - m["scan_cpu_s_per_trait"]
    once = (m["coding_cpu_h_at_most"] - m["mean_bag_means_cpu_h_at_most"]) * 3600
    return float(once / gap) if gap > 0 else float("inf")


def example(cfg, S: Path, W: Path):
    """The worked example of panel a (see the module docstring for the rule)."""
    import h5py                       # the Aim 1 interpreter has these; the tests do not need them
    import openslide
    src = S / "x4_strings" / STRING_CODE
    strings = pd.read_csv(src / "strings.tsv", sep="\t")
    codes = np.load(src / "codes.npy", mmap_mode="r")
    sid = np.load(src / "string_id.npy")
    centroids = np.load(src / "centroids.npy")
    co = load_cohort({**cfg, "task": TRAIT})
    H, kept = string_shares(sid.astype(np.int64), co.tile_patient, len(co.patients), cfg["scan"]["min_carriers"])
    if not (kept == strings.string_id.to_numpy()).all():
        raise ValueError("The shares do not reproduce strings.tsv.")
    calls = pd.read_parquet(S / SUMMARY / "calls" / f"{SCAN_RUN}.parquet").merge(
        strings[["idx", "string", "code", "tiles"]], on="idx", validate="one_to_one")
    pos = calls[calls.called_phenome & (calls.z_sum > 0)]
    s = pos.loc[pos.z_sum.idxmax()]
    col = int(s.idx)
    string_id = int(strings.string_id.iloc[col])

    y = co.patients.y.to_numpy()
    n_str_tiles = np.bincount(co.tile_patient[sid == string_id], minlength=len(co.patients))
    cand = np.flatnonzero((y == 1) & (n_str_tiles >= 3))
    sh = H[cand, col]
    patient = int(cand[np.argsort(sh, kind="stable")[len(sh) // 2]])

    index = pd.read_csv(cfg["paths"]["index"], sep="\t")
    bags = pd.read_csv(cfg["paths"]["bags"], sep="\t")[["bag", "slide"]]
    index = index.merge(bags, on="slide", how="left", validate="one_to_one")
    pid = co.patients.patient_id.iloc[patient]
    slides = index[index.bag == pid]
    counts = [(sid[r.start:r.stop] == string_id).sum() for r in slides.itertuples()]
    sl = slides.iloc[int(np.argmax(counts))]
    rows = np.arange(sl.start, sl.stop)

    rng = seeds.rng("slidewas_fig1_tiles", cohort=cfg["cohort"], arm=TRAIT, draw=patient)
    col_of = np.full(int(sid.max()) + 1, -1, dtype=np.int64)
    col_of[strings.string_id.to_numpy()] = np.arange(len(strings))
    row_col = col_of[sid[rows]]
    first = int(rng.choice(rows[row_col == col]))
    pool = rows[(row_col >= 0) & (row_col != col)]           # tiles of the slide in other tested strings
    tiles = [first] + [int(t) for t in rng.choice(pool, N_TILES - 1, replace=False)]
    others = [int(col_of[sid[t]]) for t in tiles[1:]]

    emb = np.load(cfg["paths"]["embeddings"], mmap_mode="r")
    x = np.asarray(emb[tiles], dtype=np.float32)
    M, K, d = centroids.shape
    for t, v in zip(tiles, x):        # the drawn quantization is the stored one
        nearest = [int(((centroids[j] - v[j * d:(j + 1) * d]) ** 2).sum(1).argmin()) for j in range(M)]
        if nearest != list(codes[t]):
            raise ValueError(f"tile {t}: nearest codewords {nearest} differ from the stored code {list(codes[t])}")

    manifest = pd.read_csv(W / "manifests" / "v1" / "tcga_brca.tsv", sep="\t").set_index("slide_id")
    h5 = W / "trident" / "v3" / sl.job_dir / GRID_DIR / f"features_{cfg['encoder']}" / f"{sl.slide}.h5"
    with h5py.File(h5) as h:
        xy = h["coords"][:]
        size = int(h["coords"].attrs["patch_size_level0"])
    with openslide.OpenSlide(manifest.loc[sl.slide, "path"]) as osl:
        thumb = osl.get_thumbnail((900, 900)).convert("RGB")
        scale = thumb.size[0] / osl.dimensions[0]
        ims = [osl.read_region(tuple(int(v) for v in xy[t - sl.start]), 0, (size, size)).convert("RGB").resize((256, 256))
               for t in tiles]
    mpp = float(manifest.loc[sl.slide, "mpp_x"])

    return {
        "co": co, "H": H, "strings": strings, "calls": calls, "col": col, "string": s, "patient": patient,
        "patient_id": pid, "slide": sl.slide, "tiles": tiles, "x": x, "codes": np.asarray(codes[tiles]),
        "tile_cols": [col] + others, "thumb": thumb, "scale": scale, "xy": xy[np.array(tiles) - sl.start],
        "all_xy": xy, "size": size, "ims": ims, "um_per_tile": mpp * size, "centroids_shape": centroids.shape,
        "n_tiles_patient": int((co.tile_patient == patient).sum()),
        "inputs": [src / "strings.tsv", src / "codes.npy", src / "string_id.npy", src / "centroids.npy",
                   S / SUMMARY / "calls" / f"{SCAN_RUN}.parquet", cfg["paths"]["embeddings_provenance"],
                   cfg["paths"]["index"], cfg["paths"]["bags"], cfg["paths"]["folds"], cfg["paths"]["labels"]],
    }


# ----------------------------------------------------------------------------------------------------- drawing
def axes_mm(fig, x, y, w, h):
    """Axes at x, y (mm from the top-left corner), w x h mm."""
    return fig.add_axes([x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM])


def fig_xy(x, y):
    return x / W_MM, 1 - y / H_MM


def arrow(fig, x0, x1, y, text=None, dy=1.4, color=INK2):
    fig.patches.append(FancyArrowPatch(fig_xy(x0, y), fig_xy(x1, y), transform=fig.transFigure,
                                       arrowstyle="-|>,head_length=2.2,head_width=1.3", color=color, lw=0.7,
                                       shrinkA=0, shrinkB=0))
    if text:
        fig.text(*fig_xy((x0 + x1) / 2, y - dy), text, ha="center", va="bottom", fontsize=5.3, color=INK2,
                 linespacing=1.1)


def letter(fig, x, y, s):
    fig.text(*fig_xy(x, y), s, ha="left", va="top", fontsize=8, fontweight="bold", color=INK)


def label(fig, x, y, s, **kw):
    kw = {"ha": "left", "va": "top", "fontsize": 6, "color": INK, **kw}
    fig.text(*fig_xy(x, y), s, **kw)


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(RULE)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelsize=5.5, width=0.6, length=2.2, pad=1.5)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def panel_a_coding(fig, ex, y0):
    """Slide -> tiles -> embeddings -> strings."""
    thumb = ex["thumb"]
    tw, th = thumb.size
    box_w, box_h = 37, 41
    s = min(box_w / tw, box_h / th)
    w, h = tw * s, th * s
    ax = axes_mm(fig, 2 + (box_w - w) / 2, y0 + (box_h - h) / 2, w, h)
    ax.imshow(thumb)
    ax.set_axis_off()
    sc, size = ex["scale"], ex["size"]
    for k, (x, y) in enumerate(ex["xy"]):
        ax.add_patch(Rectangle((x * sc, y * sc), size * sc, size * sc, fill=False, ec=INK, lw=0.8))
        ax.text(x * sc + size * sc * 0.5, y * sc - 6, str(k + 1), ha="center", va="bottom", fontsize=5.5,
                color=INK, fontweight="bold",
                bbox={"fc": "white", "ec": "none", "pad": 0.3, "alpha": 0.85})
    label(fig, 2, y0 - 4.2, "Whole-slide image", fontsize=6, color=INK)
    label(fig, 2, y0 - 1.8, f"{ex['patient_id']}, ER-positive", fontsize=5.3, color=INK2)

    # tiles
    tile_x, tile_mm, gap = 47, 8.8, 1.6
    ys = [y0 + 0.6 + k * (tile_mm + gap) for k in range(N_TILES)]
    for k, (im, yy) in enumerate(zip(ex["ims"], ys)):
        a = axes_mm(fig, tile_x, yy, tile_mm, tile_mm)
        a.imshow(im)
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_color(POS if k == 0 else INK2)
            sp.set_linewidth(1.0 if k == 0 else 0.4)
        fig.text(*fig_xy(tile_x - 1.0, yy + tile_mm / 2), str(k + 1), ha="right", va="center", fontsize=5.5,
                 fontweight="bold", color=INK)
    label(fig, tile_x - 2.5, y0 - 4.2, "Tiles", fontsize=6)
    label(fig, tile_x - 2.5, y0 - 1.8, f"{ex['um_per_tile']:.0f} µm, 20×", fontsize=5.3, color=INK2)
    arrow(fig, 39.5, 45.0, y0 + 20.5)

    # embeddings: 768 numbers in 3 parts of 256
    ex_x, ex_w = 64, 56
    M, K, d = ex["centroids_shape"]
    v = ex["x"]
    lim = np.quantile(np.abs(v), 0.98)
    part_gap = 1.4
    pw = (ex_w - (M - 1) * part_gap) / M
    for k, yy in enumerate(ys):
        for j in range(M):
            a = axes_mm(fig, ex_x + j * (pw + part_gap), yy + 2.4, pw, 4.0)
            a.imshow(v[k, j * d:(j + 1) * d][None, :], aspect="auto", cmap="Greys", vmin=-lim, vmax=lim,
                     interpolation="nearest")
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_color(RULE)
                sp.set_linewidth(0.4)
            if k == 0:
                fig.text(*fig_xy(ex_x + j * (pw + part_gap) + pw / 2, yy + 1.8), f"part {j + 1} ({d} numbers)",
                         ha="center", va="bottom", fontsize=5.0, color=INK2)
    label(fig, ex_x, y0 - 4.2, "CONCH v1.5 embedding", fontsize=6)
    label(fig, ex_x, y0 - 1.8, f"{M * d} floats, {M * d * 4:,} bytes", fontsize=5.3, color=INK2)
    arrow(fig, tile_x + tile_mm + 1.2, ex_x - 1.5, y0 + 20.5, "encoder")

    # strings: one byte per part (the index of its nearest codeword), written in base64
    st_x = 142
    for k, yy in enumerate(ys):
        b = ex["codes"][k]
        s = to_base64(b[None, :])[0]
        yc = yy + 4.4
        for j, c in enumerate(b):
            fig.text(*fig_xy(st_x + 4.6 * (j + 1), yc), f"{int(c)}", ha="right", va="center", fontsize=6,
                     color=INK2)
        fig.text(*fig_xy(st_x + 18.2, yc), "→", ha="center", va="center", fontsize=6, color=INK2)
        fig.text(*fig_xy(st_x + 21.5, yc), s, ha="left", va="center", fontsize=7.5, family="DejaVu Sans Mono",
                 fontweight="bold", color=POS if k == 0 else INK)
    label(fig, st_x, y0 - 4.2, "3-byte string", fontsize=6)
    label(fig, st_x, y0 - 1.8, "1 byte per part, in base64", fontsize=5.3, color=INK2)
    arrow(fig, ex_x + ex_w + 1.5, st_x - 0.5, y0 + 20.5, "nearest of 256\ncodewords\nin each part", dy=1.0)
    label(fig, ex_x, y0 + 43.6,
          f"Codebook of {M} parts × {K} codewords, fitted once on all {ex['co'].n_tiles:,} TCGA-BRCA tiles, "
          f"with no label. {ex['n_strings_eff']:,} effective strings.", fontsize=5.3, color=INK2)


def panel_a_scan(fig, ex, runs, calls_dir, threshold, y0, rng):
    """Composition -> one string against ER -> every string of every trait."""
    H, strings, patient, col = ex["H"], ex["strings"], ex["patient"], ex["col"]

    # composition of the patient
    ax = axes_mm(fig, 10, y0 + 4, 46, 26)
    style(ax)
    h = H[patient]
    order = np.argsort(-h, kind="stable")
    n_top = 8
    top = list(order[:n_top])
    extra = [c for c in dict.fromkeys(ex["tile_cols"]) if c not in top]
    shown = top + extra
    xs = np.r_[np.arange(len(top)), len(top) + 0.8 + np.arange(len(extra))]
    vals = h[shown] * 100
    colors = [POS if c == col else (INK2 if c in ex["tile_cols"] else MUTED) for c in shown]
    ax.bar(xs, vals, width=0.72, color=colors, linewidth=0)
    ax.set_xticks(xs)
    ax.set_xticklabels(strings.string.iloc[shown], rotation=90, fontsize=4.8, family="DejaVu Sans Mono")
    for t, c in zip(ax.get_xticklabels(), shown):
        t.set_color(POS if c == col else INK2)
    if extra:
        ax.text(len(top) - 0.1, 0.02, "…", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=6, color=INK2)
    for k, c in enumerate(ex["tile_cols"]):
        i = shown.index(c)
        ax.text(xs[i], vals[i] + vals.max() * 0.03, str(k + 1), ha="center", va="bottom", fontsize=5,
                fontweight="bold", color=INK)
    n_carried = int((h > 0).sum())
    covered = h.sum() * 100
    
    ax.set_ylabel("share of the patient's tiles (%)", fontsize=5.5)
    ax.set_xlim(-0.6, xs[-1] + 0.6)
    ax.set_ylim(0, vals.max() * 1.45)
    ax.grid(axis="y", color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    label(fig, 3, y0 - 1.0, "Patient composition", fontsize=6)

    # one string against ER
    co, s = ex["co"], ex["string"]
    y = co.patients.y.to_numpy()
    ax = axes_mm(fig, 74, y0 + 4, 30, 26)
    style(ax)
    share = H[:, col] * 100
    for g, (val, name) in enumerate(((0, "ER−"), (1, "ER+"))):
        v = share[y == val]
        jit = rng.uniform(-0.28, 0.28, len(v))
        ax.scatter(g + jit, v, s=1.2, color=POS if val == 1 else MUTED, linewidths=0, alpha=0.7, rasterized=True)
        ax.text(g, -0.07, f"{name}\nn = {len(v)}\n{(v == 0).mean() * 100:.0f} % at 0", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=5, color=INK2, linespacing=1.1)
        ax.hlines(v.mean(), g - 0.36, g + 0.36, color=INK, lw=0.9, zorder=4)
    ax.set_xticks([])
    ax.set_xlim(-0.6, 1.6)
    top_y = np.quantile(share[~np.isnan(y)], 0.995)
    ax.set_ylim(-top_y * 0.03, top_y * 1.05)
    ax.set_ylabel(f"share of {s.string} (%)", fontsize=5.5)
    mant, ex10 = f"{s.p:.0e}".split("e")
    #ax.text(0.5, 1.02, f"z = {s.z_sum:.1f}, p = {mant} × 10$^{{{int(ex10)}}}$", transform=ax.transAxes,
    #        ha="center", va="bottom", fontsize=5.3, color=INK)
    label(fig, 66, y0 - 1.0, "One string, one trait", fontsize=6)

    # every string of every trait
    ax = axes_mm(fig, 125, y0 + 4, 56, 26)
    style(ax)
    cap = 25
    for i, r in enumerate(runs.itertuples()):
        t = pd.read_parquet(calls_dir / f"{r.run}.parquet", columns=["p", "z_sum", "called_phenome"])
        yy = -np.log10(np.clip(t.p.to_numpy(), 10.0 ** -cap, 1))
        xx = i + rng.uniform(-0.32, 0.32, len(t))
        c = t.called_phenome.to_numpy()
        z = t.z_sum.to_numpy()
        ax.scatter(xx[~c], yy[~c], s=0.25, color=MUTED, alpha=0.35, linewidths=0, rasterized=True)
        ax.scatter(xx[c & (z > 0)], yy[c & (z > 0)], s=0.6, color=POS, linewidths=0, rasterized=True)
        ax.scatter(xx[c & (z < 0)], yy[c & (z < 0)], s=0.6, color=NEG, linewidths=0, rasterized=True)
    ax.axhline(-np.log10(threshold), color=INK2, lw=0.6, ls="--")
    # key, in the header row above the plot
    kx, ky = 152, y0 - 1.6
    fig.lines.append(plt.Line2D([kx / W_MM, (kx + 4) / W_MM], [1 - ky / H_MM] * 2, transform=fig.transFigure,
                                color=INK2, lw=0.6, ls="--"))
    fig.text(*fig_xy(kx + 5, ky), "phenome-wide threshold", ha="left", va="center", fontsize=4.8, color=INK2)
    for j, (c, t) in enumerate(((POS, "enriched"), (NEG, "depleted"))):
        xx = kx + j * 15
        fig.patches.append(plt.Circle(fig_xy(xx + 2, ky + 2.6), 0.5 / W_MM, transform=fig.transFigure, color=c))
        fig.text(*fig_xy(xx + 3.3, ky + 2.6), t, ha="left", va="center", fontsize=4.8, color=INK2)
    ax.set_xlim(-0.8, len(runs) - 0.2)
    ax.set_ylim(0, cap + 0.5)
    ax.set_xticks([])
    ax.set_xlabel(f"{len(runs)} traits, most significant first", fontsize=5.5, labelpad=2)
    ax.set_ylabel(f"−log$_{{10}}$ p (capped at {cap})", fontsize=5.5)
    label(fig, 118, y0 - 1.0, "Every string, every trait", fontsize=6)
    arrow(fig, 57.5, 64.5, y0 + 17, "test each\nstring", dy=1.2)
    arrow(fig, 106, 113, y0 + 17, "repeat for\nany trait", dy=1.2)


def panel_b(fig, x0, y0, w, h, n_tiles, n_slides, cb_bytes):
    ax = axes_mm(fig, x0, y0, w, h)
    style(ax)
    per_slide = n_tiles / n_slides
    rows = [("One tile", 1.0),
            (f"TCGA-BRCA\n{n_tiles / 1e6:.2f}M tiles", float(n_tiles)),
            (f"Archive, {ARCHIVE_SLIDES / 1e6:.0f}M slides\n{ARCHIVE_SLIDES * per_slide:.1e} tiles"
             .replace("e+10", " × 10$^{10}$"), ARCHIVE_SLIDES * per_slide)]
    out = []
    for i, (name, n) in enumerate(rows):
        yi = len(rows) - 1 - i
        a, b = n * 768 * 4, n * 3
        ax.plot([b, a], [yi, yi], color=RULE, lw=1.2, zorder=1, solid_capstyle="butt")
        ax.scatter([a], [yi], s=18, color=EMBED, zorder=3, linewidths=0.8, edgecolors="white")
        ax.scatter([b], [yi], s=18, color=SCAN, zorder=3, linewidths=0.8, edgecolors="white")
        ax.text(a, yi + 0.16, human(a), ha="center", va="bottom", fontsize=5.3, color=INK2)
        ax.text(b, yi + 0.16, human(b), ha="center", va="bottom", fontsize=5.3, color=INK2)
        if i == 0:
            ax.text(np.sqrt(a * b), yi - 0.14, f"{a / b:,.0f}× smaller", ha="center", va="top", fontsize=4.8,
                    color=INK2)
        out.append({"scale": name.replace("\n", " ").replace("$^{10}$", "^10"), "tiles": n, "embedding_bytes": a,
                    "string_bytes": b})
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=5.3, linespacing=1.1)
    ax.set_xscale("log")
    ax.set_xlim(0.3, 5e15)
    ax.set_ylim(-0.6, len(rows) - 0.45)
    ax.set_xticks([1, 1e3, 1e6, 1e9, 1e12, 1e15])
    ax.set_xticklabels(["1 B", "1 kB", "1 MB", "1 GB", "1 TB", "1 PB"])
    ax.minorticks_off()
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("storage", fontsize=5.5, labelpad=1.5)
    ax.grid(axis="x", color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    ax.scatter([], [], s=18, color=EMBED, label="CONCH v1.5")
    ax.scatter([], [], s=18, color=SCAN, label="3-byte string")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=5.0, handletextpad=0.2,
              borderaxespad=0.2, ncol=2, columnspacing=1.0)
    ax.text(1.0, -0.2, f"codebook, stored once, {human(cb_bytes)}", transform=ax.transAxes, fontsize=5,
            color=INK2, va="top", ha="right")
    return out


def human(b):
    for unit, f in (("PB", 1e15), ("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if b >= f:
            v = b / f
            return f"{v:.3g} {unit}" if v < 100 else f"{v:,.0f} {unit}"
    return f"{b:.0f} B"


N_GENES = 17172            # genes of the transcriptome scan (x22_expression): the largest trait count shown


def panel_c(fig, m, x0, y0, w, h, n_runs, n_tiles):
    ax = axes_mm(fig, x0, y0, w, h)
    style(ax)
    L = np.unique(np.round(np.logspace(0, np.log10(N_GENES), 200)))
    hr = method_hours(m, L)
    # label offsets (factor on the y value) keep the two GPU labels apart where their lines meet
    spec = [("scan", SCAN, "-", "Coding + saddlepoint scan\n(CPU-hours)", 0.55),
            ("exact", EXACT, (0, (3.2, 1.6)), "Exact permutation test\n(GPU-hours)", 2.2),
            ("abmil", ABMIL, (0, (3.2, 1.6)), "ABMIL\n(GPU-hours)", 1 / 2.2),
            ("mean", MEANPOOL, "-", "Mean pooling\n(CPU-hours)", 1.9)]
    c = m["coding_cpu_h_at_most"]
    hr["scan"] = hr["scan"] + c            # the scan starts from the one-time coding of all tiles
    for k in ("mean", "mean_lean"):        # mean pooling starts from every bag's mean, once
        hr[k] = hr[k] + m["mean_bag_means_cpu_h_at_most"]
    for key, color, ls, name, off in spec:
        lean = hr.get(f"{key}_lean")
        if lean is not None:               # a band from the leanest recipe to the 40-fit recipe
            ax.fill_between(L, lean, hr[key], color=color, alpha=0.16, lw=0)
            ax.plot(L, lean, color=color, lw=0.7, ls=ls, solid_capstyle="round", dash_capstyle="round")
        z = 5 if key == "scan" else 2      # the scan on top, where it meets the mean pooling band
        ax.plot(L, hr[key], color=color, lw=1.3, ls=ls, solid_capstyle="round", dash_capstyle="round", zorder=z)
        v = hr[key][-1]
        at = v if lean is None else float(np.sqrt(v * lean[-1]))
        text = fmt_h(v) if lean is None else f"{fmt_h(lean[-1])[:-2]}\u2013{fmt_h(v)}"
        ax.scatter([L[-1]] * (1 if lean is None else 2), [v] if lean is None else [lean[-1], v], s=10, color=color,
                   zorder=z + 2, linewidths=0.7, edgecolors="white", clip_on=False)
        ax.annotate(f"{name}, {text}", (L[-1], at), xytext=(L[-1] * 1.5, at * off), ha="left", va="center",
                    fontsize=5.3, color=INK, linespacing=1.15, annotation_clip=False,
                    arrowprops={"arrowstyle": "-", "color": RULE, "lw": 0.5, "shrinkA": 0, "shrinkB": 2})
    ax.axvline(n_runs, color=RULE, lw=0.6)
    #ax.text(n_runs * 1.12, 1e5, f"this study\n({n_runs} traits)", ha="left", a="top", fontsize=5, color=INK2, linespacing=1.1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, N_GENES)
    ax.set_ylim(1e-3, 1.5e5)
    ax.set_xticks([1, 10, 100, 1000, 10000])
    ax.set_xticklabels(["1", "10", "100", "1,000", "10,000"])
    ax.set_yticks([1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3, 1e4])
    ax.set_yticklabels(["0.001", "0.01", "0.1", "1", "10", "100", "1,000", "10,000"])
    ax.minorticks_off()
    ax.set_xlabel("number of traits", fontsize=5.5, labelpad=1.5)
    ax.set_ylabel("compute (hours)", fontsize=5.5)
    ax.grid(color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    return hr


def fmt_h(v):
    return f"{v:,.0f} h" if v >= 10 else f"{v:.2g} h"


def main():
    cfg = load_config()
    S, W = Path(cfg["paths"]["S"]), Path(cfg["paths"]["W"])
    OUT.mkdir(parents=True, exist_ok=True)
    m = cost_model(cfg, S)
    ex = example(cfg, S, W)
    sm = step_dir(cfg, SUMMARY)
    runs = by_significance(pd.read_csv(sm / "runs.tsv", sep="\t"))
    summ = json.loads((sm / "summary.json").read_text())
    counts = np.bincount(np.load(S / "x4_strings" / STRING_CODE / "string_id.npy"))
    p = counts[counts > 0] / counts.sum()
    ex["n_strings_eff"] = int(round(np.exp(-(p * np.log(p)).sum())))
    index = pd.read_csv(cfg["paths"]["index"], sep="\t")

    plt.rcParams.update({"font.family": "Arial", "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "axes.unicode_minus": True, "pdf.fonttype": 42,
                         "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                         "mathtext.bf": "Arial:bold"})
    fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
    rng = seeds.rng("slidewas_fig1_jitter", cohort=cfg["cohort"], arm=TRAIT, draw=0)

    letter(fig, 0, 0, "a")
    fig.text(*fig_xy(6, 0.3), "Coded once, with no label", ha="left", va="top", fontsize=6.5, color=INK,
             fontweight="bold")
    panel_a_coding(fig, ex, 10)
    fig.lines.append(plt.Line2D([0, 1], [1 - 59.5 / H_MM] * 2, transform=fig.transFigure, color=GRID, lw=0.6))
    fig.text(*fig_xy(6, 61.5), "Scanned for any trait", ha="left", va="top", fontsize=6.5, color=INK,
             fontweight="bold")
    panel_a_scan(fig, ex, runs, sm / "calls", summ["threshold"], 68, rng)

    letter(fig, 0, 110, "b")
    cb_bytes = int(np.prod(ex["centroids_shape"])) * 4
    storage = panel_b(fig, 21, 121, 45, 38, cfg["n_tiles"], len(index), cb_bytes)
    letter(fig, 76, 110, "c")
    panel_c(fig, m, 88, 115, 52, 50, len(runs), cfg["n_tiles"])

    pdf, png = OUT / f"{NAME}.pdf", OUT / f"{NAME}.png"
    fig.savefig(pdf, dpi=600)
    fig.savefig(png, dpi=300)
    plt.close(fig)

    # source data: the cost model at chosen trait counts, and the storage rows
    Ls = np.array([1, 10, len(runs), 100, 1000, 10000, N_GENES])
    h2 = method_hours(m, Ls)
    src = pd.DataFrame({"traits": Ls, "scan_cpu_hours": h2["scan"], "coding_plus_scan_cpu_hours": h2["scan"] + m["coding_cpu_h_at_most"], "exact_gpu_hours": h2["exact"],
                        "abmil_gpu_hours": h2["abmil"], "abmil_lean_gpu_hours": h2["abmil_lean"],
                        "mean_pooling_cpu_hours": h2["mean"],
                        "bag_means_plus_mean_pooling_cpu_hours": h2["mean"] + m["mean_bag_means_cpu_h_at_most"],
                        "bag_means_plus_mean_pooling_lean_cpu_hours": h2["mean_lean"] + m["mean_bag_means_cpu_h_at_most"],
                        "exact_draws_needed": h2["draws"]})
    src_path = OUT / f"{NAME}-source-data.tsv"
    with open(src_path, "w") as f:
        f.write("# Figure 1c: compute per method against the number of traits\n")
        src.to_csv(f, sep="\t", index=False, float_format="%.6g")
        f.write("\n# Figure 1b: storage\n")
        pd.DataFrame(storage).to_csv(f, sep="\t", index=False, float_format="%.6g")
        f.write(f"\n# Figure 1a, bottom middle: share of string {ex['string'].string} by ER status (share in % of the patient's tiles)\n")
        yv = ex["co"].patients.y.to_numpy()
        sh = ex["H"][:, ex["col"]] * 100
        rows = []
        for val, name in ((0, "ER-negative"), (1, "ER-positive")):
            v = sh[yv == val]
            c = v[v > 0]
            rows.append({"group": name, "patients": len(v), "carriers": len(c), "percent_zero": 100 * (v == 0).mean(),
                         "median_share_carriers": np.median(c), "mean_share_all": v.mean()})
        pd.DataFrame(rows).to_csv(f, sep="\t", index=False, float_format="%.6g")
        f.write("\n# Measured inputs of the cost model\n")
        for k, v in m.items():
            f.write(f"{k}\t{v}\n")
        f.write(f"lean_fits_per_trait\t{LEAN_FITS}\n")
        f.write(f"break_even_traits_mean_pooling_40_fits\t{break_even(m, MEAN_FITS):.6g}\n")
        f.write(f"break_even_traits_mean_pooling_lean\t{break_even(m, LEAN_FITS):.6g}\n")
    inputs = ex["inputs"] + [S / "x12_summary" / "summary.json", S / MEAN_STEP / "summary.json", sm / "runs.tsv",
                             sm / "summary.json", S / "logs" / "x4_strings.log"]
    extra = {"step": "Figure 1", "patient": ex["patient_id"], "slide": ex["slide"], "tiles": ex["tiles"],
             "string": ex["string"].string, "cost_model": m}
    for path in (pdf, png, src_path):
        write_provenance(path, inputs, extra)
    print(json.dumps({"example": {k: extra[k] for k in ("patient", "slide", "tiles", "string")},
                      "hours_at": src.to_dict(orient="records"), "cost_model": m,
                      "break_even_traits": {"mean_pooling_40_fits": break_even(m, MEAN_FITS),
                                            "mean_pooling_lean": break_even(m, LEAN_FITS)}},
                     indent=1, default=float))


if __name__ == "__main__":
    main()
