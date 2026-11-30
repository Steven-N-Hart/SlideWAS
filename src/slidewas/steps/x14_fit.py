"""X14: fit an external PQ codebook on each subset of the five studies and code TCGA with it.

    $PY -m slidewas.steps.x14_fit <b04|full> [--step NAME] [--only STUDY_OR_SUBSET] [--M M --nbits B]

Outputs per fit, in out_dir(cfg, step or "x14_fit_<budget>"): codes_<name>.npy (TCGA tiles),
centroids_<name>.npy, report_<name>.json. --only takes one subset, e.g. bcnb or bcnb+herohe.
--M and --nbits give a codebook of another size; its name gets a suffix (all5__full__m4b8).
"""
import argparse
import resource
import time

import faiss
import numpy as np

from aim1 import seeds
from slidewas.io import load_config, out_dir, write_json, write_provenance
from slidewas.transfer import (STUDIES, code_tiles, fit_name, fit_pq, quantization_error,
                               sample_rows, study_slides, subsets)

NBITS = 8
M = 3
X16_PURPOSE = "slidewas_x16_pq"       # seed purpose of the fits of another size
THREADS = 24
QERR_ROWS = 200_000


def _rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def sized(name: str, m: int, nbits: int) -> tuple[str, str]:
    """(fit name, seed purpose): the X14 ones at 3 bytes, else a size suffix and X16_PURPOSE."""
    if (m, nbits) == (M, NBITS):
        return name, "slidewas_x14_pq"
    return f"{name}__m{m}b{nbits}", X16_PURPOSE


def main(budget: str, step: str | None = None, only: str | None = None, m: int = M, nbits: int = NBITS):
    assert budget in ("b04", "full"), budget
    faiss.omp_set_num_threads(THREADS)
    cfg = load_config()
    tcfg = cfg["transfer"]
    chosen = subsets()
    if only is not None:
        want = tuple(only.split("+"))
        chosen = [s for s in chosen if set(s) == set(want)]
        assert len(chosen) == 1, f"--only {only!r} is not a subset of {list(STUDIES)}"
    out = out_dir(cfg, step or f"x14_fit_{budget}")
    tcga = np.load(cfg["paths"]["embeddings"])
    assert len(tcga) == cfg["n_tiles"], (len(tcga), cfg["n_tiles"])
    qrows = np.random.default_rng(seeds.seed("slidewas_x14_qerr", cohort=cfg["cohort"])).choice(
        len(tcga), QERR_ROWS, replace=False)
    base_inputs = [cfg["paths"]["embeddings"], cfg["paths"]["embeddings_provenance"]]
    for subset in chosen:
        name, purpose = sized(fit_name(subset, budget), m, nbits)
        t0 = time.time()
        seed = seeds.seed(purpose, cohort=cfg["cohort"], arm=name)
        arrays = {s: np.load(tcfg["studies"][s]["path"], mmap_mode="r") for s in subset}
        inputs = base_inputs + [tcfg["studies"][s]["path"] for s in subset] + [tcfg["studies"][s]["index"] for s in subset]
        if budget == "full":
            x = np.concatenate([np.asarray(arrays[s]) for s in subset])
            sample_report = {"requested": len(x), "got": len(x), "per_study": {s: len(arrays[s]) for s in subset}, "shortfall": 0}
        else:
            slides = {s: study_slides(cfg, s) for s in subset}
            strata = {s: tcfg["studies"][s]["stratum"] for s in subset}
            rng = np.random.default_rng(seeds.seed("slidewas_x14_sample", cohort=cfg["cohort"], arm=fit_name(subset, budget)))
            rows, sample_report = sample_rows(slides, strata, tcfg["budget"], tcfg["slide_cap"], rng)
            x = np.concatenate([np.asarray(arrays[s][rows[s]]) for s in subset])
        pq = fit_pq(x, m, nbits, seed, cfg["pq"]["niter"])
        del x
        codes = code_tiles(pq, tcga)
        assert len(codes) == cfg["n_tiles"]
        centroids = faiss.vector_to_array(pq.centroids).reshape(m, 1 << nbits, cfg["dim"] // m)
        qerr = quantization_error(pq, tcga, qrows)
        secs = time.time() - t0
        extra = {"step": "X16.5" if purpose == X16_PURPOSE else ("X14.1" if budget == "b04" else "X14.3"), "fit": name, "M": m, "nbits": nbits, "seed": seed, "budget": budget,
                 "slide_cap": tcfg["slide_cap"], "faiss": faiss.__version__, "threads": THREADS}
        for tag, arr in (("codes", codes), ("centroids", centroids)):
            np.save(out / f"{tag}_{name}.npy", arr)
            write_provenance(out / f"{tag}_{name}.npy", inputs, extra)
        write_json(out / f"report_{name}.json",
                   {"name": name, "subset": list(subset), "sample": sample_report, "seed": seed,
                    "tiles": int(len(codes)), "quantization_error": qerr, "seconds": secs,
                    "peak_rss_gb": _rss_gb()}, inputs, extra)
        print(f"{name}: {secs:.0f} s, qerr {qerr:.4f}, peak RSS {_rss_gb():.1f} GB", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("budget", choices=("b04", "full"))
    ap.add_argument("--step")
    ap.add_argument("--only")
    ap.add_argument("--M", type=int, default=M)
    ap.add_argument("--nbits", type=int, default=NBITS)
    a = ap.parse_args()
    main(a.budget, a.step, a.only, a.M, a.nbits)
