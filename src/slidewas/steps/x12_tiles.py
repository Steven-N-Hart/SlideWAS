"""X12.4 tile sheets: for each of stage III-IV, age, PFI and prospective collection that has
phenome-wide calls, the 3 calls with the largest |z| (share sum) in each direction; 8 tested carrier patients per
string drawn at random (seeded), one random tile of each, as in X4.4. A look, not a reading.

    $D/envs/aim1/bin/python -m slidewas.steps.x12_tiles        (openslide, h5py live in the aim1 environment)
"""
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
from slidewas.io import REPO, load_config, step_dir, write_provenance
from slidewas.steps.x4_tiles import BAR_UM, GRID_DIR, INK, INK2, NEG, POS, SURFACE, THUMB

LABELS = ("stage_III_IV", "age", "PFI", "prospective")
N_ROWS, N_TILES = 3, 8
TEXT = {"stage_III_IV": ("Higher in stage III-IV", "Lower in stage III-IV"),
        "age": ("Higher with age", "Lower with age"),
        "PFI": ("Higher with progression", "Lower with progression"),
        "prospective": ("Higher in prospective collection", "Lower in prospective collection")}


def tag(label, labels, p):
    """The text above a tile: the patient's value of the label, and its site."""
    if label == "age":
        v = f"{labels.loc[p, 'age']:.0f} y"
    elif label == "PFI":
        e, t = labels.loc[p, "PFI_event"], labels.loc[p, "PFI_time"]
        v = f"{'event' if e == 1 else 'censored'} {t / 365.25:.1f} y"
    elif label == "stage_III_IV":
        v = "III-IV" if labels.loc[p, label] == 1 else "I-II"
    else:
        v = "prosp." if labels.loc[p, label] == 1 else "retro."
    return f"{v} · {labels.loc[p, 'site']}"


def main():
    cfg = load_config()
    S, W = Path(cfg["paths"]["S"]), Path(cfg["paths"]["W"])
    sm = step_dir(cfg, "x12_summary")
    labels = pd.read_parquet(step_dir(cfg, "x12_labels") / "labels.parquet").set_index("patient_id")
    src = S / "x4_strings" / "m3"
    sid = np.load(src / "string_id.npy")
    strings = pd.read_csv(src / "strings.tsv", sep="\t").set_index("idx")
    co = load_cohort({**cfg, "task": "T2"})
    pid = co.patients.patient_id.to_numpy()
    index = pd.read_csv(cfg["paths"]["index"], sep="\t")
    manifest = pd.read_csv(W / "manifests" / "v1" / "tcga_brca.tsv", sep="\t").set_index("slide_id")
    slide_of_row = np.repeat(np.arange(len(index)), (index.stop - index.start).to_numpy())

    made = []
    for label in LABELS:
        t = pd.read_parquet(sm / f"phewas_{label}.parquet")
        t = t[t.called_phenome]
        if t.empty:
            print(label, "no phenome-wide call: no sheet")
            continue
        tested = labels[f"{label}_tested"].to_numpy()
        rows = []
        for sign in (1, -1):
            sub = t[np.sign(t.z_sum) == sign]
            for r in sub.reindex(sub.z_sum.abs().sort_values(ascending=False).index).head(N_ROWS).itertuples():
                s = strings.loc[int(r.idx)]
                tiles = np.flatnonzero((sid == s.string_id) & tested[co.tile_patient])
                rng = seeds.rng("slidewas_x12_tiles", cohort=cfg["cohort"], arm=label, draw=int(s.string_id))
                carriers = np.unique(co.tile_patient[tiles])
                chosen = rng.choice(carriers, min(N_TILES, len(carriers)), replace=False)
                pick = [int(rng.choice(tiles[co.tile_patient[tiles] == p])) for p in chosen]
                rows.append({"label": label, "idx": int(r.idx), "string": s.string, "sign": sign, "z": r.z_sum,
                             "p_sum": r.p_two_sum, "carriers": int(r.carriers), "tiles": pick})
        images = {}
        for row in rows:
            for tt in row["tiles"]:
                i = slide_of_row[tt]
                sl = index.slide.iloc[i]
                with h5py.File(W / "trident" / "v3" / index.job_dir.iloc[i] / GRID_DIR /
                               f"features_{cfg['encoder']}" / f"{sl}.h5") as h:
                    x, y = h["coords"][tt - index.start.iloc[i]]
                    size = int(h["coords"].attrs["patch_size_level0"])
                with openslide.OpenSlide(manifest.loc[sl, "path"]) as osl:
                    im = osl.read_region((int(x), int(y)), 0, (size, size)).convert("RGB")
                images[tt] = (im.resize((THUMB, THUMB)), tag(label, labels, pid[co.tile_patient[tt]]),
                              float(manifest.loc[sl, "mpp_x"]) * size / THUMB)
        n_rows = max(sum(r["sign"] == 1 for r in rows), sum(r["sign"] == -1 for r in rows))
        plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": SURFACE})
        fig = plt.figure(figsize=(2 * N_TILES * 0.95 + 3.2, n_rows * 1.25 + 1.2))
        gs = fig.add_gridspec(n_rows, 2 * N_TILES + 3, width_ratios=[2.2] + [1] * N_TILES + [0.35, 2.2] + [1] * N_TILES,
                              wspace=0.05, hspace=0.36)
        for block, sign in enumerate((1, -1)):
            sub = [r for r in rows if r["sign"] == sign]
            c0 = 0 if block == 0 else N_TILES + 2
            for i, row in enumerate(sub):
                ax = fig.add_subplot(gs[i, c0])
                ax.axis("off")
                ax.add_patch(plt.Rectangle((0.0, 0.1), 0.05, 0.8, color=POS if sign > 0 else NEG, transform=ax.transAxes))
                ax.text(0.12, 0.5, f"\"{row['string']}\"\nz = {row['z']:.1f}\np = {row['p_sum']:.1e}\n"
                        f"{row['carriers']} carriers", transform=ax.transAxes, va="center", fontsize=7.5, color=INK)
                for j, tt in enumerate(row["tiles"]):
                    ax = fig.add_subplot(gs[i, c0 + 1 + j])
                    im, txt, um_px = images[tt]
                    ax.imshow(im)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for sp in ax.spines.values():
                        sp.set_visible(False)
                    ax.set_title(txt, fontsize=6.2, color=INK2, pad=2)
                    if j == 0:
                        L = BAR_UM / um_px
                        ax.plot([8, 8 + L], [THUMB - 12] * 2, color="white", lw=4, solid_capstyle="butt")
                        ax.plot([8, 8 + L], [THUMB - 12] * 2, color=INK, lw=2, solid_capstyle="butt")
                        ax.text(8 + L / 2, THUMB - 20, f"{BAR_UM} µm", ha="center", va="bottom", fontsize=5.5,
                                color=INK, bbox={"fc": "white", "ec": "none", "pad": 0.5, "alpha": 0.8})
            fig.text((c0 + 0.5 * (N_TILES + 1)) / (2 * N_TILES + 3) + 0.04, 0.99, TEXT[label][block], ha="center",
                     va="top", fontsize=11, fontweight="bold", color=POS if sign > 0 else NEG)
        fig.suptitle(f"X12 phenome-wide calls for {label}: 8 random tested carriers per string, one random tile each"
                     " · 512 px at 20×", y=1.05, fontsize=10, color=INK)
        out = REPO / "reports" / "figures" / f"x12_tiles_{label}.png"
        fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=SURFACE)
        plt.close(fig)
        pd.DataFrame(rows).to_csv(sm / f"tiles_{label}.tsv", sep="\t", index=False)
        write_provenance(out, [src / "string_id.npy", sm / f"phewas_{label}.parquet"], {"step": "X12.4 tiles"})
        made.append(str(out))
    print(made)


if __name__ == "__main__":
    main()
