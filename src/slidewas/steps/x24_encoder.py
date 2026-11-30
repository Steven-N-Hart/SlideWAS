"""Dependence on the encoder (an Extended Data Table): the 3-byte strings of other encoders' TCGA embeddings.

    $PY -m slidewas.steps.x24_encoder codes ENC       codebook on a 400k-tile subsample, every tile coded
    $PY -m slidewas.steps.x24_encoder tasks ENC [--predictions DIR]    the X10 chain (scan, null, replication, score) for T1 and T2
    $D/envs/aim1/bin/python -m slidewas.steps.x24_encoder exact ENC [--device cuda:K]     the exact test (torch)
    $PY -m slidewas.steps.x24_encoder table           encoder.tsv from all of the above

ENC is one of ENCODERS. conch_v15 is the CONCH v1.5 control at the same subsample; conch_v15_full is the primary
strings on disk (a codebook on every tile; `codes` and `tasks` do not apply to it).

Embeddings: CONCH v1.5 is the packed TCGA array. The others are the X8.2 embeddings per CONCH tile (the mean of the
encoder's tiles whose centre lies in it; float16, `x8_referees`), so every encoder's strings sit on the same tiles,
patients and folds. A tile with no encoder tile inside (at most 0.2 %) is coded from a zero vector; it is left out of the
codebook fit. A dimension not divisible by M (Virchow2, 2,560) is padded with zero columns, which changes no distance.
The codebook is faiss.ProductQuantizer(d, 3, 8) with the X4 settings (25 iterations) on SUBSAMPLE tiles drawn at random
(seed purpose slidewas_x24_sample), as the TCGA refits of X14.

T1 is lobular against ductal and T2 is ER, as in X10; the readouts are those of X15: calls (exact test, B = 10^6,
Bonferroni 5 % on twice the one-sided p), AUROC (association score with its 95 % bootstrap interval), the share of FDR
calls that keep their direction in the held-out fold, and coverage.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from aim1 import seeds
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance
from slidewas.referee import carriers_by_fold, covered, effective_strings, patient_mean, tile_fold
from slidewas.steps.x8_coverage import BAR
from slidewas.words import tile_strings

ENCODERS = ("conch_v15", "virchow2", "gigapath", "uni_v2", "ctranspath")
BASELINE = "conch_v15_full"
TASKS = ("T1", "T2")
M, NBITS, SUBSAMPLE, THREADS, CHUNK = 3, 8, 400_000, 24, 250_000
SAMPLE_PURPOSE, PQ_PURPOSE = "slidewas_x24_sample", "slidewas_x24_pq"
STEP = "x24_encoder"


def tag(enc: str) -> str:
    """The X15-style tag of an arm's task runs (a plain word)."""
    return "X24" + enc.replace("_", "")


def embedding(cfg: dict, enc: str):
    """(memmap n_tiles x d, bool mask of tiles that carry an embedding, input files)."""
    if enc == "conch_v15":
        x = np.load(cfg["paths"]["embeddings"], mmap_mode="r")
        return x, np.ones(len(x), dtype=bool), [Path(cfg["paths"]["embeddings"])]
    ref = step_dir(cfg, "x8_referees")
    x = np.load(ref / f"{enc}.npy", mmap_mode="r")
    return x, np.load(ref / f"{enc}_nsub.npy") > 0, [ref / f"{enc}.npy", ref / f"{enc}_nsub.npy"]


def padded(a: np.ndarray, d_pad: int) -> np.ndarray:
    """float32 rows with zero columns up to d_pad."""
    a = np.asarray(a, dtype=np.float32)
    if a.shape[1] == d_pad:
        return np.ascontiguousarray(a)
    return np.ascontiguousarray(np.pad(a, ((0, 0), (0, d_pad - a.shape[1]))))


def coverage(ids: np.ndarray, co, cfg: dict) -> float:
    """X8 coverage: each labelled patient once, as a test patient of its own fold; a test tile is covered if its string
    has >= BAR labelled carriers in the training folds of its fold."""
    pf, lab, nf = co.patients.outer_fold.to_numpy(), co.labelled(), cfg["n_folds"]
    tf = tile_fold(co.tile_patient, pf, lab)
    car = carriers_by_fold(ids, co.tile_patient, pf, lab, nf)
    cov = covered(ids, tf, car, BAR, nf)
    per_patient = patient_mean(cov.astype(float), tf >= 0, co.tile_patient, len(co.patients))
    return float(np.nanmean(per_patient[lab]))


def fit_codes(cfg: dict, enc: str):
    import faiss
    faiss.omp_set_num_threads(THREADS)
    x, has, inputs = embedding(cfg, enc)
    d = x.shape[1]
    d_pad = -(-d // M) * M
    rng = seeds.rng(SAMPLE_PURPOSE, cohort=cfg["cohort"], arm=enc)
    rows = np.sort(rng.choice(np.flatnonzero(has), SUBSAMPLE, replace=False))
    seed = seeds.seed(PQ_PURPOSE, cohort=cfg["cohort"], arm=enc)
    t0 = time.time()
    pq = faiss.ProductQuantizer(d_pad, M, NBITS)
    pq.cp.niter, pq.cp.seed, pq.cp.max_points_per_centroid = cfg["pq"]["niter"], seed % (2 ** 31), 1_000_000
    pq.train(padded(x[rows], d_pad))
    t_fit = time.time() - t0
    codes = np.empty((len(x), M), dtype=np.uint8)
    for i in range(0, len(x), CHUNK):
        codes[i:i + CHUNK] = pq.compute_codes(padded(x[i:i + CHUNK], d_pad))
    return codes, inputs, {"dim": d, "dim_padded": d_pad, "n_fit": len(rows), "tiles_without_embedding": int((~has).sum()),
                           "seed": seed, "fit_seconds": round(t_fit), "seconds": round(time.time() - t0),
                           "faiss": faiss.__version__}


def cmd_codes(enc: str):
    cfg = load_config()
    out = out_dir(cfg, f"{STEP}/{enc}")
    co = load_cohort(cfg)
    codes, inputs, info = fit_codes(cfg, enc)
    if len(codes) != len(co.tile_patient):
        raise ValueError(f"{len(codes)} codes for {len(co.tile_patient)} tiles.")
    ids, _ = tile_strings(codes)
    info.update({"arm": enc, "M": M, "nbits": NBITS, "strings": int(ids.max()) + 1,
                 "effective_strings": effective_strings(ids), "coverage": coverage(ids, co, cfg)})
    np.save(out / "codes.npy", codes)
    write_provenance(out / "codes.npy", inputs, info)
    write_json(out / "fit.json", info, inputs, {"step": "X24 codes"})
    print(json.dumps(info, indent=2), flush=True)


def cmd_tasks(enc: str, predictions: str | None):
    from slidewas.steps import x10_tasks
    cfg = load_config()
    if predictions:       # the A0 predictions of T1 and T2 copied to a local disk: listing the shared directory
        cfg = {**cfg, "paths": {**cfg["paths"], "predictions": predictions}}      # (144k files) stalls on a mounted volume
        x10_tasks.load_config = lambda: cfg
    codes = step_dir(cfg, f"{STEP}/{enc}") / "codes.npy"
    for run in TASKS:
        t0 = time.time()
        x10_tasks.main(run, str(codes), tag(enc))
        print(f"{enc} {run}: {time.time() - t0:.0f} s", flush=True)


def cmd_exact(enc: str, device: str):
    from slidewas.steps import x9_permtest, x10_summary
    x9_permtest.DEV = device                      # x9 fixes cuda:1; the choice is the caller's
    cfg = load_config()
    codes = None if enc == BASELINE else np.load(step_dir(cfg, f"{STEP}/{enc}") / "codes.npy")
    rows = [x10_summary.exact(cfg, run, codes) for run in TASKS]
    d = step_dir(cfg, STEP) / f"exact_{enc}.tsv"
    pd.DataFrame(rows).to_csv(d, sep="\t", index=False)
    write_provenance(d, [] if codes is None else [step_dir(cfg, f"{STEP}/{enc}") / "codes.npy"],
                     {"step": "X24 exact", "arm": enc, "B": 1_000_000})
    print(pd.DataFrame(rows).to_string(index=False))


def arm_rows(cfg: dict, enc: str) -> list[dict]:
    S = Path(cfg["paths"]["S"])
    base = enc == BASELINE
    tasks_dir = S / ("x10_tasks" if base else f"x15_tasks_{tag(enc)}")
    exact = pd.read_csv(S / STEP / f"exact_{enc}.tsv", sep="\t").set_index("run")
    if base:
        cov = coverage(np.load(S / "x4_strings" / "m3" / "string_id.npy").astype(np.int64), load_cohort(cfg), cfg)
        eff = np.nan
    else:
        fit = json.loads((S / STEP / enc / "fit.json").read_text())
        cov, eff = fit["coverage"], fit["effective_strings"]
    rows = []
    for run in TASKS:
        s = json.loads((tasks_dir / run / "summary.json").read_text())
        a = s["association_score"]
        rows.append({"encoder": enc, "task": run, "coverage": cov, "effective_strings": eff,
                     "calls": int(exact.calls_sum[run]), "strings_tested": int(exact.strings_tested[run]),
                     "same_direction": s["pooled_replication"]["share_same_direction"],
                     "fdr_calls": s["pooled_replication"]["n_hits"],
                     "auroc": a["auroc"], "auroc_lo": a["ci95"][0], "auroc_hi": a["ci95"][1],
                     "auroc_mean_pooling": a["auroc_mean"], "auroc_abmil": a["auroc_abmil"]})
    return rows


def cmd_table():
    cfg = load_config()
    out = step_dir(cfg, STEP)
    df = pd.DataFrame([r for enc in (BASELINE, *ENCODERS) for r in arm_rows(cfg, enc)])
    df.to_csv(out / "encoder.tsv", sep="\t", index=False)
    write_provenance(out / "encoder.tsv", [], {"step": "X24 table"})
    pd.set_option("display.width", 250)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["codes", "tasks", "exact", "table"])
    ap.add_argument("enc", nargs="?", choices=[*ENCODERS, BASELINE])
    ap.add_argument("--device", default="cuda:1", help="GPU of the exact test")
    ap.add_argument("--predictions", help="directory with the A0 predictions of T1 and T2 (same file names)")
    a = ap.parse_args()
    if a.what == "table":
        cmd_table()
    else:
        if a.enc is None or (a.what in ("codes", "tasks") and a.enc == BASELINE):
            raise SystemExit(f"{a.what} needs an encoder of {ENCODERS}.")
        cmd_exact(a.enc, a.device) if a.what == "exact" else cmd_codes(a.enc) if a.what == "codes" else cmd_tasks(a.enc, a.predictions)
