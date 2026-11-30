"""Figure 5: strings recover known histology and expose site effects.

a  Tile sheet, ER: the ROWS_A phenome-wide ER calls with the largest |z| in each direction (z and p: the share sum
   and its saddlepoint p, as the scan reports them). ACROSS ER-labelled carriers per string, at random, and one
   random tile of each: the first ACROSS of the 8 random draws of the ER tile sheet already on disk
   ($S/x9_permtest_v3/m3/tiles.tsv), whose strings are checked to be these.
b  Tile sheet, age: the phenome-wide age calls (both sums, one sign) with the largest share-sum |z| (up to ROWS_B in
   each direction; 1 rises with age): the first ACROSS tiles of $S/x12_summary/tiles_age.tsv, checked the same way.
c  The tissue-edge string /AkJ (a phenome-wide ER call that marks site in every fold): one tile from each of the
   SITES_E sites with the most ER-labelled carriers, one random carrier per site (seeded), ACROSS to a row.
d  Site in each method's score on unseen sites: partial R^2 of site for the ranked test score, given the label, with
   95 % patient-bootstrap intervals, against each method's null 95th percentile (site permuted within label and fold)
   ($S/x11_site/score_site.tsv).

The site audit of each SlideWAS score is Extended Data Fig. 4 (`ed_site`).

Layout: a across the page, each direction in two blocks of DOWN strings; b in one row under it; c and d side by
side at the bottom, with the runs of d along the x axis.

Reads slides (openslide, h5py), so it runs with the Aim 1 interpreter:

    $D/envs/aim1/bin/python -m slidewas.steps.fig5_histology
"""
import ast
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aim1 import seeds
from slidewas.data import load_cohort
from slidewas.io import REPO, load_config, step_dir, write_provenance
from slidewas.steps.ed_site import RUNS, tick_name
from slidewas.steps.fig1_overview import ABMIL, EMBED, GRID, INK, INK2, MM, NEG, POS, SURFACE, style
from slidewas.steps.x4_tiles import BAR_UM, GRID_DIR, THUMB
from slidewas.steps.x13_runs import DUPLICATES, SUMMARY

OUT = REPO / "paper" / "figures"
NAME = "fig5-histology"
STRING_CODE = "m3"
ER_RUN = DUPLICATES["T2"]
ROWS_A, ROWS_B, ACROSS = 6, 3, 3          # strings per direction (a, b); tiles across every sheet (a, b, c)
DOWN = 3                                  # strings down a block of sheet a
EDGE = "/AkJ"
SITES_E = 9
METHODS = {"slidewas": ("SlideWAS", POS, "o"), "abmil": ("ABMIL", ABMIL, "D"), "mean": ("mean pooling", EMBED, "s")}
W_MM, H_MM = 183, 132
TILE, GAP, TAG = 9.4, 0.55, 2.3           # tile side, gap between tiles, height of the tag above a tile (mm)
LABEL_W, BLOCK_GAP = 14, 2.2              # the text column of a sheet; the space between sheets (mm)
ROW_H = TILE + TAG + 1.2
SHEET_W = ACROSS * (TILE + GAP) - GAP     # the tiles of one sheet row
BLOCK_W = LABEL_W + ACROSS * (TILE + GAP) + BLOCK_GAP


def axes_mm(fig, x, y, w, h):
    return fig.add_axes([x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM])


def fig_xy(x, y):
    return x / W_MM, 1 - y / H_MM


def letter(fig, x, y, s):
    fig.text(*fig_xy(x, y), s, ha="left", va="top", fontsize=8, fontweight="bold", color=INK)


def label(fig, x, y, s, **kw):
    fig.text(*fig_xy(x, y), s, **{"ha": "left", "va": "top", "fontsize": 6, "color": INK, **kw})


# ----------------------------------------------------------------------------------------------------- data
def top_calls(calls: pd.DataFrame, n: int) -> pd.DataFrame:
    """The phenome-wide calls with the largest |z| (share sum), up to n in each direction, enriched first."""
    c = calls[calls.called_phenome]
    parts = []
    for sign in (1, -1):
        s = c[np.sign(c.z_sum) == sign]
        parts.append(s.reindex(s.z_sum.abs().sort_values(ascending=False).index).head(n).assign(sign=sign))
    return pd.concat(parts)


def sheet(S: Path, strings: pd.DataFrame, run: str, n: int, saved: Path) -> pd.DataFrame:
    """The rows of a tile sheet: the top calls of a run with the tiles saved for them."""
    calls = pd.read_parquet(S / SUMMARY / "calls" / f"{run}.parquet").merge(
        strings[["idx", "string"]], on="idx", validate="one_to_one")
    top = top_calls(calls, n)
    tiles = pd.read_csv(saved, sep="\t")
    tiles = tiles[tiles.string.isin(top.string)]
    if list(tiles.string) != list(top.string) or list(tiles.sign) != list(top.sign):
        raise ValueError(f"{saved}: its strings {list(tiles.string)} are not the top calls {list(top.string)}.")
    out = top[["idx", "string", "sign", "z_sum", "p", "carriers"]].reset_index(drop=True)
    out["tiles"] = [ast.literal_eval(t)[:ACROSS] for t in tiles.tiles]
    return out


def edge_tiles(cfg, co, sid, strings, string: str):
    """One tile of the string from each of the SITES_E sites with the most ER-labelled carriers (ties: site code)."""
    sid_of = int(strings.set_index("string").loc[string, "string_id"])
    labelled = co.labelled()
    t = np.flatnonzero((sid == sid_of) & labelled[co.tile_patient])
    pat = co.patients
    carriers = np.unique(co.tile_patient[t])
    by_site = pd.Series(pat.site.to_numpy()[carriers]).value_counts()
    by_site = by_site.rename_axis("site").reset_index(name="n").sort_values(["n", "site"], ascending=[False, True])
    rng = seeds.rng("slidewas_fig5_edge", cohort=cfg["cohort"], arm="T2", draw=sid_of)
    picks = []
    for site in by_site.site.head(SITES_E):
        ps = carriers[pat.site.to_numpy()[carriers] == site]
        p = int(rng.choice(ps))
        picks.append(int(rng.choice(t[co.tile_patient[t] == p])))
    sites_total = int(pat.site[labelled].nunique())
    return picks, by_site, sites_total


def read_tiles(cfg, rows):
    """Tile images (THUMB px) and microns per thumbnail pixel, by packed row."""
    import h5py                       # the Aim 1 interpreter has these
    import openslide
    W = Path(cfg["paths"]["W"])
    index = pd.read_csv(cfg["paths"]["index"], sep="\t")
    manifest = pd.read_csv(W / "manifests" / "v1" / "tcga_brca.tsv", sep="\t").set_index("slide_id")
    slide_of_row = np.repeat(np.arange(len(index)), (index.stop - index.start).to_numpy())
    out = {}
    for t in sorted(set(rows)):
        i = slide_of_row[t]
        sl = index.slide.iloc[i]
        with h5py.File(W / "trident" / "v3" / index.job_dir.iloc[i] / GRID_DIR / f"features_{cfg['encoder']}" /
                       f"{sl}.h5") as h:
            x, y = h["coords"][t - index.start.iloc[i]]
            size = int(h["coords"].attrs["patch_size_level0"])
        with openslide.OpenSlide(manifest.loc[sl, "path"]) as osl:
            im = osl.read_region((int(x), int(y)), 0, (size, size)).convert("RGB").resize((THUMB, THUMB))
        out[t] = (im, float(manifest.loc[sl, "mpp_x"]) * size / THUMB)
    return out, [cfg["paths"]["index"], W / "manifests" / "v1" / "tcga_brca.tsv"]


# ----------------------------------------------------------------------------------------------------- drawing
def tile(fig, x, y, im, tag, bar=None):
    ax = axes_mm(fig, x, y, TILE, TILE)
    ax.imshow(im, interpolation="none")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.text(*fig_xy(x + TILE / 2, y - 0.4), tag, ha="center", va="bottom", fontsize=4.2, color=INK2)
    if bar:                                              # 100 µm scale bar, bottom left
        L = BAR_UM / bar
        yb = THUMB - 10
        ax.plot([7, 7 + L], [yb, yb], color="white", lw=2.6, solid_capstyle="butt")
        ax.plot([7, 7 + L], [yb, yb], color=INK, lw=1.3, solid_capstyle="butt")
        ax.text(7 + L / 2, yb - 7, f"{BAR_UM} µm", ha="center", va="bottom", fontsize=3.8, color=INK,
                bbox={"fc": "white", "ec": "none", "pad": 0.3, "alpha": 0.8})


def sheet_row(fig, x0, y, row, images, tags, text):
    col = POS if row.sign > 0 else NEG
    fig.patches.append(plt.Rectangle(fig_xy(x0, y + TILE), 0.7 / W_MM, TILE / H_MM, transform=fig.transFigure,
                                     color=col, lw=0))
    label(fig, x0 + 1.6, y + 0.3, text, fontsize=4.8, linespacing=1.25)
    for j, t in enumerate(row.tiles):
        im, um = images[t]
        tile(fig, x0 + LABEL_W + j * (TILE + GAP), y, im, tags[t], bar=um if j == 0 else None)


def stats_text(r):
    return f"{r.string}\nz = {r.z_sum:.1f}\np = {sci(r.p)}\n{int(r.carriers)} carriers"


def sci(p):
    m, e = f"{p:.1e}".split("e")
    return f"{m}×10$^{{{int(e)}}}$"


def panel_a(fig, rows, images, tags, x0, y0):
    """Each direction in blocks of DOWN strings, side by side, the largest |z| first (down, then across)."""
    b = 0
    for sign, txt in ((1, "Enriched in ER-positive"), (-1, "Depleted in ER-positive")):
        label(fig, x0 + b * BLOCK_W + 1.6, y0 - 5.2, txt, fontsize=6, color=POS if sign > 0 else NEG, fontweight="bold")
        part = rows[rows.sign == sign]
        for i, r in enumerate(part.itertuples()):
            sheet_row(fig, x0 + (b + i // DOWN) * BLOCK_W, y0 + TAG + (i % DOWN) * ROW_H, r, images, tags,
                      stats_text(r))
        b += -(-len(part) // DOWN)
    return b


def panel_b(fig, rows, images, tags, x0, y0):
    """One row: the strings that rise with age, then those that fall."""
    b = 0
    for sign, txt in ((1, "Higher with age"), (-1, "Lower with age")):
        part = rows[rows.sign == sign]
        if len(part):
            label(fig, x0 + b * BLOCK_W + 1.6, y0 - 5.2, txt, fontsize=6, color=POS if sign > 0 else NEG,
                  fontweight="bold")
        for r in part.itertuples():
            sheet_row(fig, x0 + b * BLOCK_W, y0 + TAG, r, images, tags, stats_text(r))
            b += 1
    return b


def panel_c(fig, picks, images, tags, edge, by_site, sites_total, x0, y0):
    label(fig, 4, y0 - 4.5, f"{edge.string}, tissue edge", fontsize=6, fontweight="bold")
    for k, t in enumerate(picks):
        i, j = divmod(k, ACROSS)
        im, um = images[t]
        tile(fig, x0 + j * (TILE + GAP), y0 + TAG + i * ROW_H, im, tags[t], bar=um if j == 0 else None)
    rows = -(-len(picks) // ACROSS)
    return y0 + TAG + rows * ROW_H - 1.2                # the bottom of the last row of tiles (mm)


def panel_d(fig, site, x0, y0, w, h):
    """The runs along the x axis, the three methods side by side in each."""
    n = len(RUNS)
    x = np.arange(n, dtype=float)
    s = site.loc[list(RUNS)]
    ax = axes_mm(fig, x0, y0, w, h)
    style(ax)
    ax.grid(True, axis="y", color=GRID, linewidth=0.4)
    ax.set_axisbelow(True)
    for k, (m, (name, col, mk)) in enumerate(METHODS.items()):
        xx = x + (k - 1) * 0.26
        ax.vlines(xx, s[f"r2_{m}_lo"], s[f"r2_{m}_hi"], color=col, linewidth=0.7, zorder=2)
        ax.plot(xx, s[f"r2_{m}"], mk, color=col, markersize=3 if mk != "D" else 2.7, markeredgewidth=0, zorder=3,
                label=name)
        ax.plot(xx, s[f"null_{m}_q95"], "_", color=INK2, markersize=4.2, markeredgewidth=0.8, zorder=4,
                label="null, 95th percentile" if k == 2 else None)
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([tick_name(v) for v in RUNS.values()], fontsize=5, linespacing=1.1)
    ax.tick_params(axis="x", length=0, pad=2)
    top = max(0.23, 1.02 * max(s[f"r2_{m}_hi"].max() for m in METHODS))
    ax.set_ylim(0, top)
    ax.set_yticks([0, 0.05, 0.10, 0.15, 0.20])
    ax.set_yticklabels(["0", "0.05", "0.10", "0.15", "0.20"])
    ax.set_ylabel("partial $R^2$ of site for the ranked\ntest score, given the label", fontsize=5.5, labelpad=2,
                  linespacing=1.15)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=5, handletextpad=0.1,
              borderaxespad=0.1, labelcolor=INK2, ncol=4, columnspacing=1.2)


# ----------------------------------------------------------------------------------------------------- main
def main():
    cfg = load_config()
    S = Path(cfg["paths"]["S"])
    OUT.mkdir(parents=True, exist_ok=True)
    src = S / "x4_strings" / STRING_CODE
    strings = pd.read_csv(src / "strings.tsv", sep="\t")
    sid = np.load(src / "string_id.npy")
    co = load_cohort({**cfg, "task": "T2"})
    pid = co.patients.patient_id.to_numpy()
    site_of = co.patients.site.to_numpy()
    er = co.patients.y.to_numpy()
    labels = pd.read_parquet(step_dir(cfg, "x12_labels") / "labels.parquet").set_index("patient_id")

    er_saved = S / "x9_permtest_v3" / STRING_CODE / "tiles.tsv"
    age_saved = step_dir(cfg, "x12_summary") / "tiles_age.tsv"
    a = sheet(S, strings, ER_RUN, ROWS_A, er_saved)
    b = sheet(S, strings, "age", ROWS_B, age_saved)

    er_calls = pd.read_parquet(S / SUMMARY / "calls" / f"{ER_RUN}.parquet").merge(
        strings[["idx", "string", "string_id"]], on="idx", validate="one_to_one")
    edge = er_calls.set_index("string").loc[EDGE]
    if not edge.called_phenome:
        raise ValueError(f"{EDGE} is not a phenome-wide ER call.")
    scan_path = S / "x10_tasks" / "T2" / "scan.parquet"
    scan = pd.read_parquet(scan_path)
    edge["site_folds"] = int(scan[scan.idx == edge.idx].site_fdr_pass.sum())
    edge["string"] = EDGE
    picks, by_site, sites_total = edge_tiles(cfg, co, sid, strings, EDGE)

    site_path = S / "x11_site" / "score_site.tsv"
    site = pd.read_csv(site_path, sep="\t").set_index("run")

    all_tiles = [t for r in a.tiles for t in r] + [t for r in b.tiles for t in r] + picks
    images, img_inputs = read_tiles(cfg, all_tiles)
    tp = co.tile_patient

    def er_tag(t):
        return f"{'ER+' if er[tp[t]] == 1 else 'ER−'} · {site_of[tp[t]]}"

    def age_tag(t):
        return f"{labels.loc[pid[tp[t]], 'age']:.0f} y · {site_of[tp[t]]}"

    tags = {**{t: er_tag(t) for r in a.tiles for t in r}, **{t: er_tag(t) for t in picks}}
    age_tags = {t: age_tag(t) for r in b.tiles for t in r}

    plt.rcParams.update({"font.family": "Arial", "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "axes.unicode_minus": True, "pdf.fonttype": 42,
                         "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                         "mathtext.bf": "Arial:bold"})
    fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
    x0, y0 = 0.5, 8
    letter(fig, 0, 0, "a")
    blocks = panel_a(fig, a, images, tags, x0, y0)
    yb = y0 + TAG + DOWN * ROW_H + 10.5             # b: one row of sheets under a
    letter(fig, 0, yb - 8, "b")
    blocks = max(blocks, panel_b(fig, b, images, age_tags, x0, yb))
    yt = yb + TAG + ROW_H + 2.5                     # c and d share the bottom of the page; yt: their titles
    yc = yt + 4.5                                   # the top of the tags of c
    letter(fig, 0, yt, "c")
    bottom_c = panel_c(fig, picks, images, tags, edge, by_site, sites_total, x0, yc)
    xd = x0 + SHEET_W + 7
    letter(fig, xd, yt, "d")
    label(fig, xd + 4, yt, "Site in each method's score, sites unseen in training", fontsize=6,
          fontweight="bold")
    yd = yt + 7.5                                   # the axis of d, under its title and key
    panel_d(fig, site, xd + 14.5, yd, W_MM - 1.5 - (xd + 14.5), yc + TAG + 3 * ROW_H - 1.2 - yd)
    if x0 + blocks * BLOCK_W - BLOCK_GAP > W_MM or bottom_c > H_MM:
        raise ValueError("Figure 5: the panels do not fit the page.")

    pdf, png = OUT / f"{NAME}.pdf", OUT / f"{NAME}.png"
    fig.savefig(pdf, dpi=600)
    fig.savefig(png, dpi=300)
    plt.close(fig)

    def tile_rows(rows, tagf, panel):
        return pd.DataFrame([{"panel": panel, "string": r.string, "sign": r.sign, "z": r.z_sum, "p": r.p,
                              "carriers": r.carriers, "position": j + 1, "packed_row": t, "patient_id": pid[tp[t]],
                              "site": site_of[tp[t]], "tag": tagf(t)}
                             for r in rows.itertuples() for j, t in enumerate(r.tiles)])

    above = {m: int((site[f"r2_{m}"] > site[f"null_{m}_q95"]).sum()) for m in METHODS}
    src_path = OUT / f"{NAME}-source-data.tsv"
    with open(src_path, "w") as f:
        f.write("# Figure 5a, b: tile sheets (packed rows of the TCGA-BRCA tile array)\n")
        pd.concat([tile_rows(a, er_tag, "a"), tile_rows(b, age_tag, "b")]).to_csv(f, sep="\t", index=False,
                                                                                    float_format="%.6g")
        f.write(f"\n# Figure 5c: {EDGE}, one tile per site; carriers by site (ER-labelled patients)\n")
        pd.DataFrame({"packed_row": picks, "patient_id": pid[tp[picks]], "site": site_of[tp[picks]],
                      "tag": [er_tag(t) for t in picks]}).to_csv(f, sep="\t", index=False)
        by_site.to_csv(f, sep="\t", index=False)
        f.write("\n# Figure 5d: partial R^2 of site for the ranked test score, given the label\n")
        site.loc[list(RUNS)].reset_index().to_csv(f, sep="\t", index=False, float_format="%.6g")
    inputs = [src / "strings.tsv", src / "string_id.npy", er_saved, age_saved, S / SUMMARY / "calls" / f"{ER_RUN}.parquet",
              S / SUMMARY / "calls" / "age.parquet", scan_path, site_path,
              step_dir(cfg, "x12_labels") / "labels.parquet", cfg["paths"]["folds"], cfg["paths"]["labels"]] + img_inputs
    extra = {"step": "Figure 5", "edge_string": EDGE, "edge_sites": by_site.site.head(SITES_E).tolist()}
    for path in (pdf, png, src_path):
        write_provenance(path, inputs, extra)
    print(json.dumps({"a": a[["string", "sign", "z_sum"]].to_dict(orient="records"),
                      "b": b[["string", "sign", "z_sum"]].to_dict(orient="records"),
                      "edge": {"z": float(edge.z_sum), "carriers": int(edge.carriers), "site_folds": edge.site_folds,
                               "carrier_sites": len(by_site), "sites": sites_total},
                      "runs_above_null": above}, indent=1, default=float))


if __name__ == "__main__":
    main()
