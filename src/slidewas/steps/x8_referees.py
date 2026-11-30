"""X8.2, first part: one referee embedding per CONCH tile.

The embedding of a CONCH tile is the mean of the referee tiles whose centre lies inside it (same slide,
level-0 coordinates of the Trident h5 files). Streamed slide by slide: the packed referee arrays
(98-212 GB) are never loaded whole. Written as float16 memory maps, with the number of referee tiles
inside each CONCH tile (0: no referee embedding).

    $D/envs/aim1/bin/python -m slidewas.steps.x8_referees      (h5py lives in the aim1 environment)
"""
import json
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from slidewas.io import load_config, out_dir, write_provenance
from slidewas.referee import group_mean, owner_rows

REFEREES = {"gigapath": "20x_256px_0px_overlap", "virchow2": "20x_224px_0px_overlap",
            "uni_v2": "20x_256px_0px_overlap", "ctranspath": "10x_256px_0px_overlap"}
CONCH = ("20x_512px_0px_overlap", "conch_v15")
JOBS, F16_MAX = 16, 60000.0


def h5_coords(W, job_dir, grid, enc, slide):
    with h5py.File(W / "trident" / "v3" / job_dir / grid / f"features_{enc}" / f"{slide}.h5") as h:
        return h["coords"][:], int(h["coords"].attrs["patch_size_level0"])


def slide_job(W, job_dir, slide, c0, c1, r0, r1, ref, ref_file, out_file, nsub_file):
    cxy, size = h5_coords(W, job_dir, *CONCH, slide)
    if len(cxy) != c1 - c0:
        raise ValueError(f"{slide}: {len(cxy)} CONCH coords, {c1 - c0} packed rows")
    if r0 < 0:
        return {"slide": slide, "conch": c1 - c0, "with_ref": 0, "ref": 0, "ref_outside": 0, "max_abs": 0.0}
    rxy, rsize = h5_coords(W, job_dir, REFEREES[ref], ref, slide)
    if len(rxy) != r1 - r0:
        raise ValueError(f"{slide}: {len(rxy)} {ref} coords, {r1 - r0} packed rows")
    owner = owner_rows(cxy, size, rxy, rsize)
    x = np.load(ref_file, mmap_mode="r")[r0:r1]
    mean, cnt = group_mean(x, owner, c1 - c0)
    out = np.load(out_file, mmap_mode="r+")
    out[c0:c1] = mean.astype(np.float16)
    out.flush()
    ns = np.load(nsub_file, mmap_mode="r+")
    ns[c0:c1] = np.minimum(cnt, 255).astype(np.uint8)
    ns.flush()
    return {"slide": slide, "conch": c1 - c0, "with_ref": int((cnt > 0).sum()), "ref": r1 - r0,
            "ref_outside": int((owner < 0).sum()), "max_abs": float(np.abs(mean).max()) if len(mean) else 0.0}


def main():
    cfg = load_config()
    W = Path(cfg["paths"]["W"])
    out = out_dir(cfg, "x8_referees")
    index = pd.read_csv(cfg["paths"]["index"], sep="\t")
    packed = W / "packed" / "v1" / cfg["cohort"]
    summary = {}
    for ref in REFEREES:
        t0 = time.time()
        ref_file = packed / f"{ref}.npy"
        dim = np.load(ref_file, mmap_mode="r").shape[1]
        rindex = pd.read_csv(packed / f"{ref}_index.tsv", sep="\t").set_index("slide")
        out_file, nsub_file = out / f"{ref}.npy", out / f"{ref}_nsub.npy"
        np.lib.format.open_memmap(out_file, "w+", np.float16, (cfg["n_tiles"], dim)).flush()
        np.lib.format.open_memmap(nsub_file, "w+", np.uint8, (cfg["n_tiles"],)).flush()
        order = (index.stop - index.start).sort_values(ascending=False).index
        jobs = []
        for i in order:
            r = index.loc[i]
            r0, r1 = (int(rindex.loc[r.slide, "start"]), int(rindex.loc[r.slide, "stop"])) \
                if r.slide in rindex.index else (-1, -1)
            jobs.append(delayed(slide_job)(W, r.job_dir, r.slide, int(r.start), int(r.stop), r0, r1, ref,
                                           ref_file, out_file, nsub_file))
        res = pd.DataFrame(Parallel(n_jobs=JOBS, verbose=2)(jobs))
        if res.max_abs.max() > F16_MAX:
            raise ValueError(f"{ref}: |value| {res.max_abs.max()} does not fit float16.")
        nsub = np.load(nsub_file, mmap_mode="r")
        summary[ref] = {"dim": int(dim), "grid": REFEREES[ref], "slides_without_ref": int((res.ref == 0).sum()),
                        "conch_tiles_with_ref": float(res.with_ref.sum() / res.conch.sum()),
                        "ref_tiles_outside_conch": float(res.ref_outside.sum() / max(res.ref.sum(), 1)),
                        "mean_ref_tiles_per_conch_tile": float(nsub[nsub > 0].mean()),
                        "max_abs": float(res.max_abs.max()), "seconds": time.time() - t0}
        print(ref, json.dumps(summary[ref]), flush=True)
        write_provenance(out_file, [ref_file.with_name(ref_file.name + ".provenance.json"), cfg["paths"]["index"]],
                         {"step": "X8.2", "referee": ref, **summary[ref]})
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_provenance(out / "summary.json", [], {"step": "X8.2"})


if __name__ == "__main__":
    main()
