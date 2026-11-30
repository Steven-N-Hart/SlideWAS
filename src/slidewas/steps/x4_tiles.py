"""X4.4: tile sheets of the top whole-tile strings, for a person to name.

Runs with the Aim 1 interpreter (openslide, h5py); it only reads slides and coordinates.
For each of the N_ROWS most consistent enriched and depleted strings (FDR in all 5 folds,
then smallest median p), N_TILES tiles from N_TILES different patients drawn at random
(seeded): first the patients among the carriers, then one tile of each. Each row has a
100 um scale bar from the slide's microns per pixel.

    $D/envs/aim1/bin/python -m slidewas.steps.x4_tiles 2         # X4: 2-byte PQ strings
    $D/envs/aim1/bin/python -m slidewas.steps.x4_tiles opq_b7    # OPQ strings, 2 parts x 7 bits
    $D/envs/aim1/bin/python -m slidewas.steps.x4_tiles x9_m3     # X9.4: 3-byte strings, exact share test
"""
import sys
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openslide
import pandas as pd

from aim1 import seeds
from slidewas.data import load_cohort
from slidewas.io import REPO, load_config, write_provenance

N_ROWS, N_TILES, THUMB, BAR_UM = 6, 8, 192, 100
INK, INK2, SURFACE, POS, NEG = "#0b0b0b", "#52514e", "#fcfcfb", "#2a78d6", "#e34948"
GRID_DIR = "20x_512px_0px_overlap"


def target(S: Path, tag: str):
    """The string set of a tag: the directory of its strings, the directory of its top hits (and the sheet), the
    seed arm of the tile draw, the figure name and title."""
    if tag.isdigit():
        M = int(tag)
        d = S / "x4_strings" / f"m{M}"
        return (d, d, f"m{M}", f"x4_tiles_m{M}", f"Top whole-tile PQ strings ({M} bytes; q < 0.05 in all 5 folds)")
    if tag.startswith("x9_m"):                     # X9.4: x9_m3, x9_m2
        M = int(tag[4:])
        return (S / "x4_strings" / f"m{M}", S / "x9_permtest_v3" / f"m{M}", tag, f"x9_tiles_m{M}",
                f"Top PQ strings by the exact share test ({M} bytes; Bonferroni 5 %, share and rank sums)")
    d = S / "x7_opq_strings" / tag
    return (d, d, tag, f"x7_tiles_{tag}",
            f"Top whole-tile OPQ strings ({tag}: 2 parts x 7 bits; q < 0.05 in all 5 folds)")


def main(tag: str):
    cfg = load_config()
    S, W = Path(cfg["paths"]["S"]), Path(cfg["paths"]["W"])
    src, d, arm, name, title = target(S, tag)
    sid = np.load(src / "string_id.npy")
    strings = pd.read_csv(src / "strings.tsv", sep="\t").set_index("idx")
    top = pd.read_csv(d / "top_hits.tsv", sep="\t")
    if "folds_hit" in top:                         # X4 and OPQ: the strings that pass in all folds; X9: as ordered
        top = top[top.folds_hit == cfg["n_folds"]]
    co = load_cohort(cfg)
    pat = co.patients
    index = pd.read_csv(cfg["paths"]["index"], sep="\t")
    manifest = pd.read_csv(W / "manifests" / "v1" / "tcga_brca.tsv", sep="\t").set_index("slide_id")
    slide_of_row = np.repeat(np.arange(len(index)), (index.stop - index.start).to_numpy())
    labelled = co.labelled()[co.tile_patient]

    rows = []
    for sign in (1, -1):
        for r in top[np.sign(top.slope_sd) == sign].head(N_ROWS).itertuples():
            s = strings.loc[int(r.idx)]
            t = np.flatnonzero((sid == s.string_id) & labelled)
            rng = seeds.rng("slidewas_x4_tiles", cohort=cfg["cohort"], arm=arm, draw=int(s.string_id))
            carriers = np.unique(co.tile_patient[t])
            chosen = rng.choice(carriers, min(N_TILES, len(carriers)), replace=False)
            pick = [int(rng.choice(t[co.tile_patient[t] == p])) for p in chosen]
            rows.append({"idx": int(r.idx), "string": s.string, "code": s.code, "sign": sign,
                         "enrichment": r.enrichment, "median_p": r.median_p, "share_tiles": s.tiles / len(sid),
                         "carriers": int(s.patients), "tiles": pick})

    images = {}
    for row in rows:
        for t in row["tiles"]:
            i = slide_of_row[t]
            sl = index.slide.iloc[i]
            with h5py.File(W / "trident" / "v3" / index.job_dir.iloc[i] / GRID_DIR / f"features_{cfg['encoder']}" / f"{sl}.h5") as h:
                x, y = h["coords"][t - index.start.iloc[i]]
                size = int(h["coords"].attrs["patch_size_level0"])
            with openslide.OpenSlide(manifest.loc[sl, "path"]) as s:
                im = s.read_region((int(x), int(y)), 0, (size, size)).convert("RGB")
            um_per_thumb_px = float(manifest.loc[sl, "mpp_x"]) * size / THUMB
            images[t] = (im.resize((THUMB, THUMB)), pat.y.iloc[co.tile_patient[t]], pat.site.iloc[co.tile_patient[t]],
                         um_per_thumb_px)

    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": SURFACE})
    fig = plt.figure(figsize=(2 * N_TILES * 0.95 + 3.2, N_ROWS * 1.25 + 1.2))
    gs = fig.add_gridspec(N_ROWS, 2 * N_TILES + 3, width_ratios=[2.2] + [1] * N_TILES + [0.35, 2.2] + [1] * N_TILES,
                          wspace=0.05, hspace=0.32)
    for block, sign in enumerate((1, -1)):
        sub = [r for r in rows if r["sign"] == sign]
        c0 = 0 if block == 0 else N_TILES + 2
        for i, row in enumerate(sub):
            ax = fig.add_subplot(gs[i, c0])
            ax.axis("off")
            ax.add_patch(plt.Rectangle((0.0, 0.1), 0.05, 0.8, color=POS if sign > 0 else NEG, transform=ax.transAxes))
            ax.text(0.12, 0.5, f"\"{row['string']}\"\n{row['enrichment']:.2f}× in ER+\n"
                    f"{row['share_tiles']:.2%} of tiles\n{row['carriers']} patients", transform=ax.transAxes,
                    va="center", fontsize=7.5, color=INK)
            for j, t in enumerate(row["tiles"]):
                ax = fig.add_subplot(gs[i, c0 + 1 + j])
                im, y, site, um_px = images[t]
                ax.imshow(im)
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                ax.set_title(f"{'ER+' if y == 1 else 'ER−'} · {site}", fontsize=6.5, color=INK2, pad=2)
                if j == 0:
                    L = BAR_UM / um_px
                    ax.plot([8, 8 + L], [THUMB - 12] * 2, color="white", lw=4, solid_capstyle="butt")
                    ax.plot([8, 8 + L], [THUMB - 12] * 2, color=INK, lw=2, solid_capstyle="butt")
                    ax.text(8 + L / 2, THUMB - 20, f"{BAR_UM} µm", ha="center", va="bottom", fontsize=5.5,
                            color=INK, bbox={"fc": "white", "ec": "none", "pad": 0.5, "alpha": 0.8})
        fig.text((c0 + 0.5 * (N_TILES + 1)) / (2 * N_TILES + 3) + 0.04, 0.985,
                 "Enriched in ER-positive patients" if sign > 0 else "Depleted in ER-positive patients",
                 ha="center", va="top", fontsize=11, fontweight="bold", color=POS if sign > 0 else NEG)
    fig.suptitle(f"{title}: 8 random patients per string, "
                 "one random tile each · 512 px at 20×", y=1.03, fontsize=10, color=INK)
    out = REPO / "reports" / "figures" / f"{name}.png"
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    fig.savefig(d / "tiles.png", dpi=160, bbox_inches="tight", facecolor=SURFACE)
    pd.DataFrame(rows).to_csv(d / "tiles.tsv", sep="\t", index=False)
    step = "X4.4" if tag.isdigit() else ("X9.4" if tag.startswith("x9_") else "X7")
    write_provenance(d / "tiles.png", [src / "string_id.npy", d / "top_hits.tsv"], {"step": step, "tag": tag})
    print(out)


if __name__ == "__main__":
    main(sys.argv[1])
