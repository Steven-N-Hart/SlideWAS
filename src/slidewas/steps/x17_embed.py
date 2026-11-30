"""X17: re-embed a sample of TCGA tiles with CONCH v1.5 under the 8 symmetries of the square.

    CUDA_VISIBLE_DEVICES=0 $D/envs/aim1/bin/python -m slidewas.steps.x17_embed [--step x17_embed]
                                                    [--slides N --tiles N]   (smaller sizes: smoke tests only)

Runs in the Aim 1 environment (torch, Trident at its pinned commit, CONCH v1.5 from the shared cache, offline).
200 slides at random, 100 tiles at random from each (seed purpose slidewas_x17_sample). Each tile is read with
Trident's own patcher at its stored coordinates. It goes through the encoder's evaluation transforms after each of the
8 symmetries in SYMMETRIES, under the encoder's autocast precision, as in WSI.extract_patch_features.
Writes rows.npy (rows of the packed array), emb.npy (n, 8, 768) float32, check.json and timing.json. The check:
the identity re-embedding must reproduce the stored embedding (median cosine >= CHECK_MIN). It is made after the
first slide and again at the end, and the step stops if it fails.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from aim1 import seeds
from slidewas.io import load_config, out_dir, write_json, write_provenance

N_SLIDES, N_TILES = 200, 100
CHECK_MIN = 0.999
GRID = "20x_512px_0px_overlap"
BATCH = 256
T = Image.Transpose
# (name, mirror first, rotation counter-clockwise): the dihedral group of the square; index 0 is the identity.
SYMMETRIES = [("r0", False, None), ("r90", False, T.ROTATE_90), ("r180", False, T.ROTATE_180), ("r270", False, T.ROTATE_270),
              ("m0", True, None), ("m90", True, T.ROTATE_90), ("m180", True, T.ROTATE_180), ("m270", True, T.ROTATE_270)]


def symmetries(img: Image.Image) -> list[Image.Image]:
    """The 8 images of SYMMETRIES, in its order."""
    out = []
    for _, mirror, rot in SYMMETRIES:
        im = img.transpose(T.FLIP_LEFT_RIGHT) if mirror else img
        out.append(im.transpose(rot) if rot is not None else im.copy())
    return out


def sample(index: pd.DataFrame, rng, n_slides=N_SLIDES, n_tiles=N_TILES) -> list[tuple[int, np.ndarray]]:
    """[(row of index, sorted local tile positions)] for n_slides slides and up to n_tiles tiles of each."""
    picked = np.sort(rng.choice(len(index), n_slides, replace=False))
    out = []
    for i in picked:
        n = int(index.stop.iloc[i] - index.start.iloc[i])
        out.append((int(i), np.sort(rng.choice(n, min(n, n_tiles), replace=False))))
    return out


def cosine(a, b):
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


def main(step="x17_embed", n_slides=N_SLIDES, n_tiles=N_TILES):
    import h5py
    import torch
    from trident import load_wsi
    from trident.patch_encoder_models.load import encoder_factory

    cfg = load_config()
    out = out_dir(cfg, step)
    index = pd.read_csv(cfg["paths"]["index"], sep="\t")
    stored = np.load(cfg["paths"]["embeddings"], mmap_mode="r")
    trident_root = Path(cfg["paths"]["W"]) / "trident" / "v3"
    manifest = pd.read_csv(Path(cfg["paths"]["W"]) / "manifests" / "v1" / "tcga_brca.tsv", sep="\t").set_index("slide_id")
    mpps = pd.read_csv(trident_root / "tcga_brca" / "slide_lists" / "tcga_brca.csv").set_index("wsi")["mpp"]
    plan = sample(index, seeds.rng("slidewas_x17_sample", cohort=cfg["cohort"]), n_slides, n_tiles)

    enc = encoder_factory("conch_v15").to("cuda:0").eval()
    precision = getattr(enc, "precision", torch.float32)
    tf = enc.eval_transforms
    rows, embs, t_read, t_enc, n_done = [], [], 0.0, 0.0, 0
    for j, (i, local) in enumerate(plan):
        r = index.iloc[i]
        t0 = time.time()
        with h5py.File(trident_root / r.job_dir / GRID / "features_conch_v15" / f"{r.slide}.h5") as f:
            attrs, coords = dict(f["coords"].attrs), f["coords"][:][local]
        path = manifest.loc[r.slide, "path"]
        mpp = mpps.get(Path(path).name, np.nan)
        wsi = load_wsi(slide_path=path, lazy_init=False, mpp=None if pd.isna(mpp) else float(mpp))
        patcher = wsi.create_patcher(patch_size=int(attrs["patch_size"]), src_mag=int(attrs["level0_magnification"]),
                                     dst_mag=float(attrs["target_magnification"]), custom_coords=coords,
                                     coords_only=False, pil=True)
        batch = []
        for k in range(len(patcher)):
            tile, x, y = patcher[k]
            assert (int(x), int(y)) == tuple(int(c) for c in coords[k]), (r.slide, k, x, y, coords[k])
            batch += [tf(s) for s in symmetries(tile.convert("RGB"))]
        wsi.release()
        t1 = time.time()
        imgs = torch.stack(batch)
        feats = []
        with torch.inference_mode():
            for a in range(0, len(imgs), BATCH):
                with torch.autocast(device_type="cuda", dtype=precision, enabled=(precision != torch.float32)):
                    feats.append(enc(imgs[a:a + BATCH].to("cuda:0")).float().cpu().numpy())
        torch.cuda.synchronize()
        t_read, t_enc = t_read + (t1 - t0), t_enc + (time.time() - t1)
        e = np.concatenate(feats).reshape(len(local), len(SYMMETRIES), -1)
        rows.append(int(r.start) + local)
        embs.append(e)
        n_done += len(local)
        if j == 0:
            c = cosine(e[:, 0], np.asarray(stored[int(r.start) + local]))
            print(f"first slide: median cosine of identity to stored {np.median(c):.6f}", flush=True)
            if np.median(c) < CHECK_MIN:
                write_json(out / "check.json", {"stage": "first slide", "median_cosine": float(np.median(c)),
                                                "min_cosine": float(c.min()), "pass": False}, [], {"step": "X17.2"})
                raise SystemExit("Check failed on the first slide: the reading differs from the pipeline. Stop.")
        if (j + 1) % 20 == 0:
            print(f"{j + 1}/{len(plan)} slides, {n_done} tiles, read {t_read:.0f} s, encode {t_enc:.0f} s", flush=True)
    rows, emb = np.concatenate(rows), np.concatenate(embs).astype(np.float32)
    c = cosine(emb[:, 0], np.asarray(stored[rows]))
    check = {"stage": "all tiles", "median_cosine": float(np.median(c)), "min_cosine": float(c.min()),
             "p01_cosine": float(np.percentile(c, 1)), "pass": bool(np.median(c) >= CHECK_MIN), "check_min": CHECK_MIN}
    inputs = [cfg["paths"]["embeddings_provenance"], cfg["paths"]["index"]]
    extra = {"step": "X17.2", "symmetries": [s[0] for s in SYMMETRIES], "seed_purpose": "slidewas_x17_sample",
             "n_slides": n_slides, "n_tiles": n_tiles, "precision": str(precision), "torch": torch.__version__}
    write_json(out / "check.json", check, inputs, extra)
    if not check["pass"]:
        raise SystemExit(f"Check failed: median cosine {check['median_cosine']:.6f} < {CHECK_MIN}. Stop.")
    for name, arr in (("rows", rows), ("emb", emb)):
        np.save(out / f"{name}.npy", arr)
        write_provenance(out / f"{name}.npy", inputs, extra)
    write_json(out / "timing.json", {"tiles": int(len(rows)), "images": int(len(rows) * len(SYMMETRIES)),
                                     "read_seconds": t_read, "encode_seconds": t_enc,
                                     "encode_images_per_second": len(rows) * len(SYMMETRIES) / t_enc,
                                     "gpu": torch.cuda.get_device_name(0)}, inputs, extra)
    print(check, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="x17_embed")
    ap.add_argument("--slides", type=int, default=N_SLIDES)
    ap.add_argument("--tiles", type=int, default=N_TILES)
    a = ap.parse_args()
    main(a.step, a.slides, a.tiles)
