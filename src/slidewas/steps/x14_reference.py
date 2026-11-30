"""X14: TCGA reference fits for the transfer verdict, same per-fold arithmetic as X8.4.

    $PY -m slidewas.steps.x14_reference [--step NAME] [--folds 0 1 ...]
    $PY -m slidewas.steps.x14_reference --chance [--step NAME]     (writes $S/x14_chance by default)

Per outer fold k the codebook is fitted on tiles of the four other folds, every tile is coded, and only
fold k's test tiles are scored (GigaPath and Virchow2), then folds are concatenated:
  tcga_b04_refit   fit on a 0.4M random subsample of those tiles (the external fits' budget)
  tcga_seed2_refit fit on all of those tiles, a second seed (spread of the X8.4 reference itself)
  tcga_refit       the X8.4 row pq_m3b8 of $S/x8_checks/refit.tsv, copied
Writes reference.tsv. --folds restricts the folds (smoke tests only; the result is then not a reference).

--chance: the chance level of agreement. The TCGA strings of the CAMELYON16 fit (all tiles) are permuted across
tiles, which keeps the number and sizes of strings but assigns them at random, and scored by the arithmetic of
the external fits (transfer.evaluate_codes). Writes chance.tsv: the fit as scored in X14.4, and shuffled.
"""
import argparse
import json
import time

import faiss
import numpy as np
import pandas as pd

from aim1 import seeds
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, step_dir, write_provenance
from slidewas.referee import (carriers_by_fold, covered, effective_strings, fold_sums, patient_mean, purity_scores, tile_fold)
from slidewas.steps.x5_capq import peak_gb
from slidewas.steps.x8_checks import refit_ids
from slidewas.steps.x8_coverage import BAR
from slidewas.transfer import DECIDING, evaluate_codes

THREADS, M, NBITS = 24, 3, 8
SUBSAMPLE = 400_000
REFEREES = DECIDING
X8_ROW = "pq_m3b8"
TOL = 0.0005
CHANCE_FIT = "camelyon16__full"


def check_x8_row(refit: pd.DataFrame, cfg: dict) -> pd.Series:
    """The X8.4 reference row, after checking it reads the values of cfg["transfer"]["reference"] (+-TOL)."""
    row = refit.set_index("code").loc[X8_ROW]
    exp = cfg["transfer"]["reference"]
    got = {"coverage": row.coverage_refit, "gigapath": row.purity_refit_gigapath, "virchow2": row.purity_refit_virchow2}
    if any(abs(got[k] - exp[k]) > TOL for k in got):
        raise ValueError(f"X8.4 row {X8_ROW} reads " + ", ".join(f"{k} {got[k]:.5f}" for k in got) + "; expected "
                         + ", ".join(f"{k} {exp[k]}" for k in got) + " (configs/pilot.yaml, transfer.reference).")
    return row


def score_fold(ids, k, co, pf, lab, tf, nf, ref_dir):
    """Coverage and purities, per patient over all patients, of fold k's test tiles under string ids."""
    car = carriers_by_fold(ids, co.tile_patient, pf, lab, nf)
    test = tf == k
    cov = covered(ids, tf, car, BAR, nf) & test
    n_pat = len(co.patients)
    res = {"cov": patient_mean(cov.astype(float), test, co.tile_patient, n_pat)}
    for ref in REFEREES:
        Em = np.load(ref_dir / f"{ref}.npy", mmap_mode="r")
        h = np.load(ref_dir / f"{ref}_nsub.npy") > 0
        sums, cnt = fold_sums(Em, ids, tf, h, int(ids.max()) + 1, nf)
        s = purity_scores(Em, ids, tf, cov, h, sums, cnt, nf)
        res[ref] = patient_mean(np.nan_to_num(s), ~np.isnan(s), co.tile_patient, n_pat)
    return res


def pooled_row(arm: str, per_fold: list[dict], pf: np.ndarray, lab: np.ndarray) -> dict:
    """One row over the folds: each labelled patient once, as a test patient of its own fold."""
    test_pat = {r["k"]: (pf == r["k"]) & lab for r in per_fold}
    row = {"fit": arm, "folds": ",".join(str(r["k"]) for r in per_fold),
           "coverage": float(np.nanmean(np.concatenate([r["cov"][test_pat[r["k"]]] for r in per_fold])))}
    for ref in REFEREES:
        row[f"purity_{ref}"] = float(np.nanmean(np.concatenate([r[ref][test_pat[r["k"]]] for r in per_fold])))
    row["effective_strings"] = float(np.mean([r["eff"] for r in per_fold]))
    return row


def main(step: str = "x14_reference", folds=None):
    faiss.omp_set_num_threads(THREADS)
    cfg = load_config()
    x8 = step_dir(cfg, "x8_checks")
    x8_row = check_x8_row(pd.read_csv(x8 / "refit.tsv", sep="\t"), cfg)     # fast sanity check first
    ref_dir = step_dir(cfg, "x8_referees")
    out = out_dir(cfg, step)
    co = load_cohort(cfg)
    pf, lab, nf = co.patients.outer_fold.to_numpy(), co.labelled(), cfg["n_folds"]
    tf = tile_fold(co.tile_patient, pf, lab)
    folds = list(range(nf)) if folds is None else list(folds)
    x = np.load(cfg["paths"]["embeddings"])
    t0 = time.time()
    arms = {"tcga_b04_refit": "slidewas_x14_ref_b04", "tcga_seed2_refit": "slidewas_x14_ref_seed2"}
    per_fold = {a: [] for a in arms}
    for k in folds:
        outside = np.flatnonzero(pf[co.tile_patient] != k)
        for arm, purpose in arms.items():
            fit_rows = outside
            if arm == "tcga_b04_refit":
                rng = seeds.rng(purpose, cohort=cfg["cohort"], arm="sample", draw=k)
                fit_rows = np.sort(rng.choice(outside, min(SUBSAMPLE, len(outside)), replace=False))
            seed = seeds.seed(purpose, cohort=cfg["cohort"], draw=k)
            ids = refit_ids(x, "pq", M, NBITS, fit_rows, seed, cfg["pq"]["niter"])
            res = score_fold(ids, k, co, pf, lab, tf, nf, ref_dir)
            res["k"], res["eff"] = k, effective_strings(ids)
            per_fold[arm].append(res)
            print("ref", arm, k, len(fit_rows), round(time.time() - t0), f"{peak_gb():.1f} GB", flush=True)
    rows = [pooled_row(arm, rs, pf, lab) for arm, rs in per_fold.items()]
    rows.append({"fit": "tcga_refit", "folds": "0,1,2,3,4", "coverage": float(x8_row.coverage_refit),
                 "purity_gigapath": float(x8_row.purity_refit_gigapath),
                 "purity_virchow2": float(x8_row.purity_refit_virchow2), "effective_strings": np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(out / "reference.tsv", sep="\t", index=False)
    write_provenance(out / "reference.tsv", [cfg["paths"]["embeddings_provenance"], x8 / "refit.tsv"],
                     {"step": "X14.2", "M": M, "nbits": NBITS, "subsample": SUBSAMPLE, "folds": folds,
                      "seed_purposes": list(arms.values()), "x8_row": X8_ROW, "faiss": faiss.__version__})
    print(df.to_string(index=False))


def shuffled(codes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The code rows permuted across tiles: the same strings, of the same sizes, assigned at random."""
    return codes[rng.permutation(len(codes))]


def chance_rows(fitted: dict, scored: dict, fit: str) -> list[dict]:
    """chance.tsv: the fit as scored in X14.4, and its shuffled strings."""
    keys = ["coverage", *(f"purity_{r}" for r in REFEREES), "effective_strings"]
    return [{"fit": fit, "strings": "fitted", **{k: float(fitted[k]) for k in keys}},
            {"fit": fit, "strings": "shuffled", **{k: float(scored[k]) for k in keys}}]


def chance(step: str = "x14_chance", fits_step: str = "x14_fit_full", verdict_step: str = "x14_verdict",
           fit: str = CHANCE_FIT):
    cfg = load_config()
    codes_path = step_dir(cfg, fits_step) / f"codes_{fit}.npy"
    fit_json = step_dir(cfg, verdict_step) / f"fit_{fit}.json"
    fitted = json.loads(fit_json.read_text())
    rng = seeds.rng("slidewas_x14_chance", cohort=cfg["cohort"], arm=fit)
    out = out_dir(cfg, step)
    co = load_cohort(cfg)
    t0 = time.time()
    codes = shuffled(np.load(codes_path), rng)
    scored = evaluate_codes(codes, cfg, co, step_dir(cfg, "x8_referees"), referees=REFEREES)
    df = pd.DataFrame(chance_rows(fitted, scored, fit))
    df.to_csv(out / "chance.tsv", sep="\t", index=False)
    write_provenance(out / "chance.tsv", [codes_path, fit_json],
                     {"step": "X14 chance level", "fit": fit, "seed_purpose": "slidewas_x14_chance",
                      "seconds": round(time.time() - t0)})
    print(df.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step")
    ap.add_argument("--folds", type=int, nargs="+")
    ap.add_argument("--chance", action="store_true", help="score the shuffled CAMELYON16 strings (chance level)")
    a = ap.parse_args()
    if a.chance:
        chance(a.step or "x14_chance")
    else:
        main(a.step or "x14_reference", a.folds)
