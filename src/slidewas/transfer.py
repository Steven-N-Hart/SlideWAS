"""Codebook transfer across studies (X14): the study table and the tile sampler."""
from __future__ import annotations

import itertools

import faiss
import numpy as np
import pandas as pd

STUDIES = {
    "bcnb": "breast",
    "cptac_brca": "breast",
    "herohe": "breast",
    "camelyon16": "lymph_node",
    "camelyon17": "lymph_node",
}


def subsets() -> list[tuple[str, ...]]:
    """The 31 non-empty subsets of STUDIES, by size, then in STUDIES order."""
    names = list(STUDIES)
    return [c for k in range(1, len(names) + 1) for c in itertools.combinations(names, k)]


def study_slides(cfg: dict, study: str) -> pd.DataFrame:
    """Columns slide, start, stop: the rows of each slide in the study's packed array."""
    idx = pd.read_csv(cfg["transfer"]["studies"][study]["index"], sep="\t")
    return idx[["slide", "start", "stop"]].reset_index(drop=True)


def _waterfill(avail: np.ndarray, total: int) -> np.ndarray:
    """Split `total` as equally as possible, no part above its availability.
    The result sums to min(total, avail.sum()); integer remainders go to the first parts with room."""
    avail = np.asarray(avail, dtype=np.int64)
    out = np.zeros(len(avail), dtype=np.int64)
    left = int(min(total, avail.sum()))
    order = np.argsort(avail, kind="stable")
    for i, j in enumerate(order):
        out[j] = min(avail[j], left // (len(order) - i))
        left -= out[j]
    for j in range(len(out)):
        if left == 0:
            break
        if out[j] < avail[j]:
            out[j] += 1
            left -= 1
    return out


def sample_rows(slides: dict[str, pd.DataFrame], strata: dict[str, str], budget: int, cap: int, rng):
    """Draw `budget` tile rows: equal across the strata present, equal across the studies of
    a stratum, equal across the slides of a study (each slide at most `cap`). A study or slide
    short of its share hands the rest to the others of its group; a stratum short in total
    leaves a shortfall. Returns {study: sorted row indices}, report."""
    studies = list(slides)
    avail = {s: np.minimum(slides[s]["stop"].to_numpy() - slides[s]["start"].to_numpy(), cap) for s in studies}
    present = list(dict.fromkeys(strata[s] for s in studies))
    stratum_budget = _waterfill(np.full(len(present), budget), budget)
    per_study = {}
    for st, b in zip(present, stratum_budget):
        members = [s for s in studies if strata[s] == st]
        take = _waterfill(np.array([avail[s].sum() for s in members]), int(b))
        per_study.update(zip(members, take.tolist()))
    rows = {}
    for s in studies:
        sl = slides[s]
        n_per_slide = _waterfill(avail[s], per_study[s])
        parts = [
            rng.choice(np.arange(a, b), size=n, replace=False)
            for a, b, n in zip(sl["start"].to_numpy(), sl["stop"].to_numpy(), n_per_slide)
            if n > 0
        ]
        rows[s] = np.sort(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)
    got = int(sum(len(r) for r in rows.values()))
    return rows, {
        "requested": int(budget),
        "got": got,
        "per_study": {s: len(rows[s]) for s in studies},
        "shortfall": int(budget) - got,
    }


def fit_name(subset: tuple[str, ...], budget: str) -> str:
    """Name of a fit: 'bcnb+herohe__b04'; the five-study subset is 'all5'."""
    base = "all5" if set(subset) == set(STUDIES) else "+".join(subset)
    return f"{base}__{budget}"


def fit_pq(x: np.ndarray, M: int, nbits: int, seed: int, niter: int) -> faiss.ProductQuantizer:
    """FAISS PQ trained on every row of x (settings of x4_strings.main)."""
    pq = faiss.ProductQuantizer(x.shape[1], M, nbits)
    pq.cp.niter = niter
    pq.cp.seed = seed % (2 ** 31)
    pq.cp.max_points_per_centroid = 1_000_000_000      # every tile is used
    pq.train(np.ascontiguousarray(x, dtype=np.float32))
    return pq


def code_tiles(pq, x: np.ndarray, chunk: int = 500_000) -> np.ndarray:
    """PQ codes of x, (n, M) uint8 (code_size = M for 8 bits), in chunks so a large array is never copied whole."""
    out = np.empty((len(x), pq.code_size), dtype=np.uint8)
    for a in range(0, len(x), chunk):
        out[a:a + chunk] = pq.compute_codes(np.ascontiguousarray(x[a:a + chunk], dtype=np.float32))
    return out


def quantization_error(pq, x: np.ndarray, rows: np.ndarray) -> float:
    """Mean squared reconstruction error (summed over dimensions) of x[rows]."""
    v = np.ascontiguousarray(x[np.sort(rows)], dtype=np.float32)
    r = pq.decode(pq.compute_codes(v))
    return float(((v - r) ** 2).sum(1).mean())


REFEREES = ("gigapath", "virchow2", "uni_v2", "ctranspath")
DECIDING = ("gigapath", "virchow2")      # the two referees the pass rule reads
JUDGED = "all5__full"                    # the fit the pass rule is applied to


def evaluate_codes(codes: np.ndarray, cfg: dict, co, ref_dir, referees: tuple[str, ...] = REFEREES) -> dict:
    """Coverage and referee purities of a TCGA codes array, by the arithmetic of X8.1 and X8.2.

    codes: (n_tiles, M) uint8. ref_dir holds {ref}.npy and {ref}_nsub.npy for each referee; only `referees` are scored.
    Per-patient arrays run over the labelled patients, in cohort order."""
    from pathlib import Path

    from slidewas.referee import (carriers_by_fold, covered, effective_strings, patient_mean,
                                  tile_fold)
    from slidewas.steps.x8_coverage import BAR
    from slidewas.steps.x8_purity import code_scores
    from slidewas.words import tile_strings

    if len(codes) != co.n_tiles:
        raise ValueError(f"{len(codes)} codes for {co.n_tiles} tiles.")
    ref_dir = Path(ref_dir)
    nf, n_pat = cfg["n_folds"], len(co.patients)
    lab, pf = co.labelled(), co.patients.outer_fold.to_numpy()
    ids, _ = tile_strings(codes)
    tf = tile_fold(co.tile_patient, pf, lab)
    cov = covered(ids, tf, carriers_by_fold(ids, co.tile_patient, pf, lab, nf), BAR, nf)
    cov_pat = patient_mean(cov.astype(float), tf >= 0, co.tile_patient, n_pat)[lab]
    out = {"effective_strings": effective_strings(ids), "strings_in_use": int(ids.max()) + 1,
           "coverage": float(np.mean(cov_pat)), "coverage_by_patient": cov_pat}
    for ref in referees:
        score, _ = code_scores(codes, ref_dir / f"{ref}.npy", ref_dir / f"{ref}_nsub.npy",
                               co.tile_patient, pf, lab, nf)
        per = patient_mean(np.nan_to_num(score), ~np.isnan(score), co.tile_patient, n_pat)[lab]
        out[f"purity_by_patient_{ref}"] = per
        out[f"purity_{ref}"] = float("nan") if np.isnan(per).all() else float(np.nanmean(per))
    return out


def verdict(external: dict, reference: dict, floor: float, margin: float) -> dict:
    """The pass rule: coverage at or above the floor and neither referee's purity more than
    `margin` below the reference (1e-12 tolerance so a drop of exactly the margin passes)."""
    drops = {ref: reference[f"purity_{ref}"] - external[f"purity_{ref}"] for ref in DECIDING}
    ok = {ref: bool(d <= margin + 1e-12) for ref, d in drops.items()}
    cov_ok = bool(external["coverage"] >= floor)
    return {"coverage_ok": cov_ok, "gigapath_ok": ok["gigapath"], "virchow2_ok": ok["virchow2"],
            "pass": cov_ok and ok["gigapath"] and ok["virchow2"],
            "drops": {"coverage_below_floor": floor - external["coverage"], **{f"purity_{r}": d for r, d in drops.items()}}}
