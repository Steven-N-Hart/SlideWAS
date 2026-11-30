"""X18: check 2, then the PQ codebooks of the averaged embeddings (R8 at 2, 3, 4 bytes; R4 at 3 bytes).

    $PY -m slidewas.steps.x18_codes [--step x18_codes] [--embed x18_embed]

Check 2: on the X17 sample, each of the 8 views of x18_embed (GPU symmetries, stored as float16) matches the X17 view
of the same symmetry (PIL symmetries): median cosine at least CHECK_MIN for every symmetry. The step stops otherwise.
Codebooks: faiss.ProductQuantizer(768, M, 8) with the X4 settings (every tile, niter from the config), seed purpose
slidewas_x18_pq. Writes <arm>/codes.npy and <arm>/centroids.npy for each arm in ARMS, and check2.json.
"""
import argparse
import time

import faiss
import numpy as np

from aim1 import seeds
from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance
from slidewas.steps.x17_embed import CHECK_MIN, SYMMETRIES, cosine

THREADS, NBITS = 24, 8
ARMS = {"r8_m2": ("r8", 2), "r8_m3": ("r8", 3), "r8_m4": ("r8", 4), "r4_m3": ("r4", 3)}     # arm -> (array, M)
PURPOSE = "slidewas_x18_pq"


def check2(views: np.ndarray, x17: np.ndarray) -> dict:
    """Per symmetry, the median and minimum cosine between the X18 and X17 views of the same tiles."""
    per = {}
    for g, (name, _, _) in enumerate(SYMMETRIES):
        c = cosine(views[:, g].astype(np.float32), x17[:, g])
        per[name] = {"median": float(np.median(c)), "min": float(c.min())}
    return {"per_symmetry": per, "check_min": CHECK_MIN, "pass": all(v["median"] >= CHECK_MIN for v in per.values())}


def main(step="x18_codes", embed="x18_embed"):
    faiss.omp_set_num_threads(THREADS)
    cfg = load_config()
    src, x17 = step_dir(cfg, embed), step_dir(cfg, "x17_embed")
    rows = np.load(x17 / "rows.npy")
    views = np.load(src / "views.npy", mmap_mode="r")
    chk = check2(np.asarray(views[rows]), np.load(x17 / "emb.npy"))
    out = out_dir(cfg, step)
    inputs = [src / "views.npy", x17 / "emb.npy", x17 / "rows.npy"]
    write_json(out / "check2.json", chk, inputs, {"step": "X18.3"})
    print(chk, flush=True)
    if not chk["pass"]:
        raise SystemExit("Check 2 failed: the GPU symmetries do not match the X17 views. Stop.")
    for arr_name in dict.fromkeys(a for a, _ in ARMS.values()):
        x = np.load(src / f"{arr_name}.npy")
        for arm, (a, M) in ARMS.items():
            if a != arr_name:
                continue
            t0 = time.time()
            seed = seeds.seed(PURPOSE, cohort=cfg["cohort"], arm=arm)
            pq = faiss.ProductQuantizer(cfg["dim"], M, NBITS)
            pq.cp.niter, pq.cp.seed = cfg["pq"]["niter"], seed % (2 ** 31)
            pq.cp.max_points_per_centroid = 1_000_000_000      # every tile is used
            pq.train(x)
            codes = pq.compute_codes(x)
            centroids = faiss.vector_to_array(pq.centroids).reshape(M, 1 << NBITS, cfg["dim"] // M)
            d = out / arm
            d.mkdir()
            extra = {"step": "X18.3", "arm": arm, "array": arr_name, "M": M, "nbits": NBITS, "seed": seed,
                     "faiss": faiss.__version__, "threads": THREADS}
            for name, v in (("codes", codes), ("centroids", centroids)):
                np.save(d / f"{name}.npy", v)
                write_provenance(d / f"{name}.npy", [src / f"{arr_name}.npy"], extra)
            print(f"{arm}: PQ in {time.time() - t0:.0f} s", flush=True)
        del x


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="x18_codes")
    ap.add_argument("--embed", default="x18_embed")
    a = ap.parse_args()
    main(a.step, a.embed)
