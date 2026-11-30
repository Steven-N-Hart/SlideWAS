"""X18: CONCH v1.5 embeddings of every TCGA tile under the 8 symmetries of the square; R8 and R4.

    $PY -m slidewas.steps.x18_embed prepare
    CUDA_VISIBLE_DEVICES=K $D/envs/aim1/bin/python -m slidewas.steps.x18_embed work [--limit N]   (one per GPU)
    $PY -m slidewas.steps.x18_embed finish

prepare: creates, in out_dir(cfg, "x18_embed"), views.npy (n, 8, 768) float16, r8.npy and r4.npy (n, 768) float32 as
memmaps, and the folders claims/ and done/.
work: takes slides one at a time, in index order. A slide is claimed by creating claims/<i> exclusively; a claim
whose process has ended (same host) is taken over. Each slide is read with Trident's patcher through a DataLoader
and the encoder's evaluation transforms, as in WSI.extract_patch_features. The 8 symmetries of x17_embed.SYMMETRIES
are applied on the GPU to the transformed batch (gpu_views), under the encoder's autocast precision. The slide's rows
are written, then done/<i>.json with check 1: the median cosine of the identity view to the stored embedding. A
slide below CHECK_MIN stops the worker.
finish: every slide done and passed; writes check.json and timing.json.
"""
import argparse
import json
import os
import socket
import time
from pathlib import Path

import numpy as np
import pandas as pd

from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance
from slidewas.steps.x17_agree import rescaled_mean
from slidewas.steps.x17_embed import CHECK_MIN, GRID, SYMMETRIES, cosine

STEP = "x18_embed"
TILE_BATCH = 32            # tiles per forward pass (x 8 views = 256 images)
LOADER_WORKERS = 16
ROTATIONS = [0, 1, 2, 3]


def gpu_views(x):
    """The 8 symmetries of SYMMETRIES applied to a (B, C, H, W) batch, in its order: turns are counter-clockwise
    (PIL ROTATE_90 = torch.rot90 over (H, W)); mirrors flip W first, then turn."""
    import torch
    m = torch.flip(x, dims=[3])
    return [x, torch.rot90(x, 1, (2, 3)), torch.rot90(x, 2, (2, 3)), torch.rot90(x, 3, (2, 3)),
            m, torch.rot90(m, 1, (2, 3)), torch.rot90(m, 2, (2, 3)), torch.rot90(m, 3, (2, 3))]


def claim(path: Path) -> bool:
    """Create the claim file exclusively. A claim left by an ended process on this host is taken over once."""
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            host, _, pid = path.read_text().partition(":")
            if host == socket.gethostname() and pid.isdigit() and not Path(f"/proc/{pid}").exists():
                path.unlink(missing_ok=True)
                continue
            return False
        os.write(fd, f"{socket.gethostname()}:{os.getpid()}".encode())
        os.close(fd)
        return True
    return False


def prepare(cfg):
    out = out_dir(cfg, STEP)
    n, d = cfg["n_tiles"], cfg["dim"]
    for name, shape, dtype in (("views", (n, len(SYMMETRIES), d), np.float16), ("r8", (n, d), np.float32),
                               ("r4", (n, d), np.float32)):
        np.lib.format.open_memmap(out / f"{name}.npy", mode="w+", dtype=dtype, shape=shape).flush()
    (out / "claims").mkdir()
    (out / "done").mkdir()
    print(f"prepared {out}")


def encode_slide(r, enc, tf, precision, paths, torch):
    """(views (n, 8, d) float32, seconds reading, seconds encoding) for one slide row r of the index."""
    import h5py
    from torch.utils.data import DataLoader
    from trident import load_wsi
    from trident.wsi_objects.WSIPatcherDataset import WSIPatcherDataset

    with h5py.File(paths["trident"] / r.job_dir / GRID / "features_conch_v15" / f"{r.slide}.h5") as f:
        attrs, coords = dict(f["coords"].attrs), f["coords"][:]
    path = paths["manifest"].loc[r.slide, "path"]
    mpp = paths["mpps"].get(Path(path).name, np.nan)
    wsi = load_wsi(slide_path=path, lazy_init=False, mpp=None if pd.isna(mpp) else float(mpp))
    patcher = wsi.create_patcher(patch_size=int(attrs["patch_size"]), src_mag=int(attrs["level0_magnification"]),
                                 dst_mag=float(attrs["target_magnification"]), custom_coords=coords,
                                 coords_only=False, pil=True)
    loader = DataLoader(WSIPatcherDataset(patcher, tf), batch_size=TILE_BATCH, num_workers=LOADER_WORKERS,
                        pin_memory=True)
    feats, xy, t_read, t_enc, t0 = [], [], 0.0, 0.0, time.time()
    with torch.inference_mode():
        for imgs, (x, y) in loader:
            t1 = time.time()
            t_read += t1 - t0
            b = imgs.to("cuda:0", non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=precision, enabled=(precision != torch.float32)):
                e = enc(torch.cat(gpu_views(b)))
            feats.append(e.float().reshape(len(SYMMETRIES), len(b), -1).permute(1, 0, 2).cpu().numpy())
            xy.append(np.stack([x.numpy(), y.numpy()], 1))
            t0 = time.time()
            t_enc += t0 - t1
    wsi.release()
    xy = np.concatenate(xy)
    assert np.array_equal(xy, coords.astype(xy.dtype)), f"{r.slide}: tiles came back in another order"
    return np.concatenate(feats), t_read, t_enc


def work(cfg, limit=None):
    import torch
    from trident.patch_encoder_models.load import encoder_factory

    out = step_dir(cfg, STEP)
    index = pd.read_csv(cfg["paths"]["index"], sep="\t")
    stored = np.load(cfg["paths"]["embeddings"], mmap_mode="r")
    W = Path(cfg["paths"]["W"])
    paths = {"trident": W / "trident" / "v3",
             "manifest": pd.read_csv(W / "manifests" / "v1" / "tcga_brca.tsv", sep="\t").set_index("slide_id"),
             "mpps": pd.read_csv(W / "trident" / "v3" / "tcga_brca" / "slide_lists" / "tcga_brca.csv").set_index("wsi")["mpp"]}
    mm = {name: np.load(out / f"{name}.npy", mmap_mode="r+") for name in ("views", "r8", "r4")}
    enc = encoder_factory("conch_v15").to("cuda:0").eval()
    precision = getattr(enc, "precision", torch.float32)
    gpu, n_done, t_start = os.environ.get("CUDA_VISIBLE_DEVICES", "?"), 0, time.time()
    for i, r in index.iterrows():
        if limit is not None and n_done >= limit:
            break
        if (out / "done" / f"{i}.json").exists() or not claim(out / "claims" / str(i)):
            continue
        t0 = time.time()
        v, t_read, t_enc = encode_slide(r, enc, enc.eval_transforms, precision, paths, torch)
        a, b = int(r.start), int(r.stop)
        assert len(v) == b - a, (r.slide, len(v), b - a)
        mm["views"][a:b] = v.astype(np.float16)
        mm["r8"][a:b] = rescaled_mean(v)
        mm["r4"][a:b] = rescaled_mean(v[:, ROTATIONS])
        for m in mm.values():
            m.flush()
        c = cosine(v[:, 0], np.asarray(stored[a:b]))
        rec = {"slide": r.slide, "row": int(i), "tiles": b - a, "median_cosine": float(np.median(c)),
               "min_cosine": float(c.min()), "pass": bool(np.median(c) >= CHECK_MIN), "read_seconds": t_read,
               "encode_seconds": t_enc, "seconds": time.time() - t0, "gpu": gpu, "pid": os.getpid()}
        if not rec["pass"]:
            (out / "done" / f"{i}.failed.json").write_text(json.dumps(rec, indent=1))
            raise SystemExit(f"Check 1 failed on {r.slide}: median cosine {rec['median_cosine']:.6f}. Stop.")
        (out / "done" / f"{i}.json").write_text(json.dumps(rec, indent=1))
        n_done += 1
        el = time.time() - t_start
        print(f"gpu {gpu}: slide {i} ({b - a} tiles) {rec['seconds']:.0f} s, read {t_read:.0f} s, encode {t_enc:.0f} s; "
              f"{n_done} slides by this worker in {el / 3600:.2f} h", flush=True)


def finish(cfg):
    out = step_dir(cfg, STEP)
    index = pd.read_csv(cfg["paths"]["index"], sep="\t")
    recs = [json.loads((out / "done" / f"{i}.json").read_text()) for i in range(len(index))
            if (out / "done" / f"{i}.json").exists()]
    missing = len(index) - len(recs)
    if missing or not all(r["pass"] for r in recs):
        raise SystemExit(f"{missing} slides not done, {sum(not r['pass'] for r in recs)} failed. Not finished.")
    df = pd.DataFrame(recs)
    inputs = [cfg["paths"]["embeddings_provenance"], cfg["paths"]["index"]]
    extra = {"step": "X18.2", "symmetries": [s[0] for s in SYMMETRIES], "tile_batch": TILE_BATCH,
             "loader_workers": LOADER_WORKERS}
    write_json(out / "check.json", {"slides": len(df), "tiles": int(df.tiles.sum()),
                                    "worst_slide_median_cosine": float(df.median_cosine.min()),
                                    "min_cosine": float(df.min_cosine.min()), "check_min": CHECK_MIN, "pass": True},
               inputs, extra)
    per_gpu = df.groupby("gpu").agg(tiles=("tiles", "sum"), seconds=("seconds", "sum"), read=("read_seconds", "sum"),
                                    encode=("encode_seconds", "sum"))
    per_gpu["tiles_per_second"] = per_gpu.tiles / per_gpu.seconds
    write_json(out / "timing.json", {"per_gpu": per_gpu.reset_index().to_dict("records"),
                                     "images_per_tile": len(SYMMETRIES)}, inputs, extra)
    for name in ("views", "r8", "r4"):
        write_provenance(out / f"{name}.npy", inputs, extra)
    print(per_gpu.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("prepare", "work", "finish"))
    ap.add_argument("--limit", type=int, help="slides for this worker (smoke tests)")
    a = ap.parse_args()
    cfg = load_config()
    {"prepare": lambda: prepare(cfg), "work": lambda: work(cfg, a.limit), "finish": lambda: finish(cfg)}[a.mode]()
