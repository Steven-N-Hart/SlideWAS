"""X17: does a string survive a rotation of its tile?

    $PY -m slidewas.steps.x17_agree [--step x17_agree] [--embed x17_embed]

Codes every embedding of x17_embed with the primary 3-byte TCGA codebook ($S/x4_strings/m3/centroids.npy), by the
nearest codeword in each part, as FAISS does. The stored embeddings are coded the same way and must give the saved
primary codes (a check of the coding). Writes agree.tsv, one row per comparison with the identity string, and
agree.json, which also holds the mean number of distinct strings per tile.

Tracking of rotation: codes.npy (tiles x 8 x 3), embedding.json
(variance within a tile, per principal axis; drift against the quantization error; the systematic part of each
shift), codewords.tsv (each codeword's stability and most common destination), margin.tsv (flip rate by decile of
the margin between nearest and second-nearest codeword) and frequency.tsv (stability by quartile of string count).
"""
import argparse

import numpy as np
import pandas as pd

from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance
from slidewas.steps.x17_embed import SYMMETRIES, cosine
from slidewas.words import tile_strings

CODEBOOK = ("x4_strings", "m3")
ROTATIONS = [0, 1, 2, 3]       # positions in SYMMETRIES of r0, r90, r180, r270
N_AXES, N_BINS = 20, 10


def assign(x: np.ndarray, centroids: np.ndarray, chunk: int = 50_000) -> np.ndarray:
    """(n, M) uint8: the nearest codeword of each part (centroids: (M, k, d))."""
    M, _, d = centroids.shape
    out = np.empty((len(x), M), dtype=np.uint8)
    cn = (centroids.astype(np.float64) ** 2).sum(2)
    for a in range(0, len(x), chunk):
        xx = np.asarray(x[a:a + chunk], dtype=np.float64)
        for m in range(M):
            out[a:a + chunk, m] = np.argmin(cn[m][None] - 2 * xx[:, m * d:(m + 1) * d] @ centroids[m].T, 1)
    return out


def rescaled_mean(e: np.ndarray) -> np.ndarray:
    """Mean over axis 1 of (n, g, d), rescaled to the mean norm of its g members."""
    mu = e.mean(1)
    return mu * (np.linalg.norm(e, axis=2).mean(1) / np.linalg.norm(mu, axis=1))[:, None]


def agreement(a: np.ndarray, b: np.ndarray) -> dict:
    """Share of tiles with the same whole string, and per byte."""
    same = a == b
    return {"same_string": float(same.all(1).mean()), **{f"same_byte{m}": float(same[:, m].mean()) for m in range(a.shape[1])}}


def readout(emb: np.ndarray, stored: np.ndarray, centroids: np.ndarray) -> tuple[pd.DataFrame, dict, np.ndarray]:
    """The rows of agree.tsv, the summary and the codes (n, 8, M), from (n, 8, d) embeddings and the stored ones."""
    codes = np.stack([assign(emb[:, g], centroids) for g in range(emb.shape[1])], 1)     # (n, 8, M)
    ident = codes[:, 0]
    rows = []
    for g, (name, _, _) in enumerate(SYMMETRIES[1:], start=1):
        c = cosine(emb[:, 0], emb[:, g])
        rows.append({"comparison": name, **agreement(codes[:, g], ident),
                     "cosine_median": float(np.median(c)), "cosine_p05": float(np.percentile(c, 5))})
    for name, members in (("mean_rotations", ROTATIONS), ("mean_all8", list(range(emb.shape[1])))):
        avg = rescaled_mean(emb[:, members])
        c = cosine(emb[:, 0], avg)
        rows.append({"comparison": name, **agreement(assign(avg, centroids), ident),
                     "cosine_median": float(np.median(c)), "cosine_p05": float(np.percentile(c, 5))})
    c = cosine(emb[:, 0], stored)
    rows.append({"comparison": "stored (noise floor)", **agreement(assign(stored, centroids), ident),
                 "cosine_median": float(np.median(c)), "cosine_p05": float(np.percentile(c, 5))})
    flat = codes.reshape(len(codes), codes.shape[1], -1)
    distinct = np.array([len({bytes(r) for r in t}) for t in flat])
    summary = {"tiles": int(len(emb)), "same_under_all8": float((codes == ident[:, None]).all((1, 2)).mean()),
               "same_under_rotations": float((codes[:, ROTATIONS] == ident[:, None]).all((1, 2)).mean()),
               "distinct_strings_per_tile_mean": float(distinct.mean()),
               "distinct_strings_per_tile_counts": {int(k): int(v) for k, v in zip(*np.unique(distinct, return_counts=True))}}
    return pd.DataFrame(rows), summary, codes


def margins(x: np.ndarray, centroids: np.ndarray, chunk: int = 50_000) -> np.ndarray:
    """(n, M): squared distance to the second-nearest codeword minus that to the nearest, per part."""
    M, _, d = centroids.shape
    out = np.empty((len(x), M))
    cn = (centroids.astype(np.float64) ** 2).sum(2)
    for a in range(0, len(x), chunk):
        xx = np.asarray(x[a:a + chunk], dtype=np.float64)
        for m in range(M):
            s = xx[:, m * d:(m + 1) * d]
            dist = cn[m][None] - 2 * s @ centroids[m].T + (s ** 2).sum(1, keepdims=True)
            two = np.partition(dist, 1, axis=1)[:, :2]
            out[a:a + chunk, m] = two[:, 1] - two[:, 0]
    return out


def quant_error(x: np.ndarray, codes: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """(n,): squared distance of each row to its reconstruction from codes."""
    rec = np.concatenate([centroids[m][codes[:, m]] for m in range(codes.shape[1])], 1)
    return ((np.asarray(x, dtype=np.float64) - rec) ** 2).sum(1)


def embedding_effects(emb: np.ndarray, codes: np.ndarray, centroids: np.ndarray, n_axes: int = N_AXES) -> dict:
    """How the 8 views of a tile spread in CONCH: variance within a tile (overall, per principal axis of the identity
    embeddings), drift against the quantization error, and the systematic part of each symmetry's shift."""
    flat = emb.reshape(-1, emb.shape[2]).astype(np.float64)
    total = ((flat - flat.mean(0)) ** 2).sum(1).mean()
    within = ((emb - emb.mean(1, keepdims=True)) ** 2).sum(2).mean()
    e0 = emb[:, 0].astype(np.float64)
    w, V = np.linalg.eigh(np.cov(e0.T))
    order = np.argsort(w)[::-1][:n_axes]
    z = emb.astype(np.float64) @ V[:, order]                                         # (n, 8, k)
    z_tot = ((z - z.reshape(-1, z.shape[2]).mean(0)) ** 2).mean((0, 1))
    z_in = ((z - z.mean(1, keepdims=True)) ** 2).mean((0, 1))
    axes = [{"axis": i + 1, "identity_variance_share": float(w[o] / w.sum()), "within_tile_share": float(z_in[i] / z_tot[i])}
            for i, o in enumerate(order)]
    qerr = quant_error(e0, codes[:, 0], centroids)
    per_sym = []
    for g, (name, _, _) in enumerate(SYMMETRIES[1:], start=1):
        shift = emb[:, g].astype(np.float64) - e0
        moved = (shift ** 2).sum(1)
        step = np.sqrt(moved).mean()
        per_sym.append({"symmetry": name, "drift_over_qerr_median": float(np.median(moved / qerr)),
                        "drift_over_qerr_p95": float(np.percentile(moved / qerr, 95)),
                        "systematic_share": float(np.linalg.norm(shift.mean(0)) / step) if step > 0 else float("nan")})
    return {"within_tile_variance_share": float(within / total), "axes": axes, "symmetries": per_sym,
            "quantization_error_median": float(np.median(qerr))}


def codeword_table(codes: np.ndarray) -> pd.DataFrame:
    """Per part and identity codeword: tiles, share keeping it under all 8 symmetries, mean share keeping it per
    symmetry, and the codeword its tiles move to most often (with that destination's share of all moves)."""
    rows = []
    for m in range(codes.shape[2]):
        c0, views = codes[:, 0, m], codes[:, 1:, m]
        for c in np.unique(c0):
            sel = views[c0 == c]
            moved = sel[sel != c]
            dest, share = (-1, float("nan"))
            if len(moved):
                v, n = np.unique(moved, return_counts=True)
                dest, share = int(v[n.argmax()]), float(n.max() / len(moved))
            rows.append({"part": m, "codeword": int(c), "tiles": int(len(sel)), "keep_all8": float((sel == c).all(1).mean()),
                         "keep_per_symmetry": float((sel == c).mean()), "top_destination": dest, "top_destination_share": share})
    return pd.DataFrame(rows)


def flip_by_margin(codes: np.ndarray, marg: np.ndarray, n_bins: int = N_BINS) -> pd.DataFrame:
    """Per part and decile of the identity margin: the share of tiles whose codeword changes under any symmetry."""
    rows = []
    for m in range(codes.shape[2]):
        flip = (codes[:, 1:, m] != codes[:, :1, m]).any(1)
        edges = np.quantile(marg[:, m], np.linspace(0, 1, n_bins + 1))
        b = np.clip(np.searchsorted(edges, marg[:, m], side="right") - 1, 0, n_bins - 1)
        for k in range(n_bins):
            rows.append({"part": m, "decile": k + 1, "margin_lo": float(edges[k]), "margin_hi": float(edges[k + 1]),
                         "tiles": int((b == k).sum()), "flip_any": float(flip[b == k].mean())})
    return pd.DataFrame(rows)


def stability_by_frequency(codes: np.ndarray, count: np.ndarray) -> pd.DataFrame:
    """By quartile of the identity string's tile count in TCGA: the share of tiles with one string under all 8."""
    same = (codes == codes[:, :1]).all((1, 2))
    q = pd.qcut(count, 4, labels=False, duplicates="drop")
    return pd.DataFrame([{"quartile": int(k) + 1, "count_lo": int(count[q == k].min()), "count_hi": int(count[q == k].max()),
                          "tiles": int((q == k).sum()), "same_under_all8": float(same[q == k].mean())} for k in np.unique(q)])


def main(step="x17_agree", embed="x17_embed"):
    cfg = load_config()
    src = step_dir(cfg, embed)
    rows, emb = np.load(src / "rows.npy"), np.load(src / "emb.npy")
    stored = np.asarray(np.load(cfg["paths"]["embeddings"], mmap_mode="r")[rows], dtype=np.float32)
    cb = step_dir(cfg, CODEBOOK[0]) / CODEBOOK[1]
    centroids = np.load(cb / "centroids.npy")
    saved = np.load(cb / "codes.npy", mmap_mode="r")[rows]
    mismatch = float((assign(stored, centroids) != saved).any(1).mean())
    if mismatch > 0:
        raise SystemExit(f"Coding check failed: {mismatch:.4%} of stored tiles do not get their saved code. Stop.")
    out = out_dir(cfg, step)
    df, summary, codes = readout(emb, stored, centroids)
    summary["coding_check_mismatch"] = mismatch
    inputs = [src / "rows.npy", src / "emb.npy", cb / "centroids.npy", cb / "codes.npy"]
    extra = {"step": "X17.3"}
    np.save(out / "codes.npy", codes)
    write_provenance(out / "codes.npy", inputs, extra)
    ids, _ = tile_strings(np.load(cb / "codes.npy"))
    count = np.bincount(ids)[ids[rows]]
    tables = {"agree": df, "codewords": codeword_table(codes), "margin": flip_by_margin(codes, margins(emb[:, 0], centroids)),
              "frequency": stability_by_frequency(codes, count)}
    for name, t in tables.items():
        t.to_csv(out / f"{name}.tsv", sep="\t", index=False)
        write_provenance(out / f"{name}.tsv", inputs, extra)
    write_json(out / "agree.json", summary, inputs, extra)
    effects = embedding_effects(emb, codes, centroids)
    write_json(out / "embedding.json", effects, inputs, extra)
    print(df.to_string(index=False))
    print(summary)
    print(f"within-tile share of CONCH variance {effects['within_tile_variance_share']:.4f}")
    print(pd.DataFrame(effects["symmetries"]).to_string(index=False))
    print(pd.DataFrame(effects["axes"]).head(10).to_string(index=False))
    print(tables["margin"].groupby("decile").flip_any.mean().to_string())
    print(tables["frequency"].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="x17_agree")
    ap.add_argument("--embed", default="x17_embed")
    a = ap.parse_args()
    main(a.step, a.embed)
