"""X8.3: how to read the choice. Runs after verdict.json of X8.2 exists; changes nothing in it.

  ceiling  k-means in each referee's own space (GigaPath, Virchow2, UNI v2), at each candidate's effective
           number of strings: fitted on a 1M-tile sample (embeddings centred on the sample mean and scaled to
           unit length, so that k-means follows the cosine), then every tile assigned to its nearest centroid
           and scored exactly as the codes are (coverage bar, held-out string means, all tiles).
  stain    on the same sample: purity with the colour histogram (8 x 8 x 8 bins, read at about 4x
           downsampling) as the referee, and GigaPath and Virchow2 purity before and after removing the linear
           colour component (one least-squares fit on the sample). String means come from sampled tiles only.
  rare     from the X8.2 scores: for each code and referee, the mean score of each string over its covered
           test tiles, then the mean over strings in each quartile of carriers (each string weighs the same).

    $D/envs/aim1/bin/python -m slidewas.steps.x8_controls      (openslide and torch live in the aim1 environment)
"""
import json
import time
from pathlib import Path

import numpy as np
import openslide
import pandas as pd
import torch
from joblib import Parallel, delayed

from aim1 import seeds
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, step_dir, write_provenance
from slidewas.referee import (carriers_by_fold, covered, effective_strings, fold_sums, patient_mean,
                              purity_scores, tile_fold)
from slidewas.steps.x8_coverage import BAR
from slidewas.steps.x8_referees import CONCH, h5_coords
from slidewas.words import tile_strings

N_SAMPLE, BINS, JOBS, NITER = 1_000_000, 8, 24, 25
CEILING = ("gigapath", "virchow2", "uni_v2")
STAIN = ("gigapath", "virchow2")
DEV = "cuda:0"


def slide_colour(W, job_dir, slide, path, c0, tiles):
    """Normalized RGB histogram of each sampled CONCH tile of one slide, read near 256 px."""
    cxy, size = h5_coords(W, job_dir, *CONCH, slide)
    out = np.zeros((len(tiles), BINS ** 3), dtype=np.float32)
    with openslide.OpenSlide(path) as s:
        lvl = s.get_best_level_for_downsample(size / 256 * 1.01)
        side = int(round(size / s.level_downsamples[lvl]))
        for j, t in enumerate(tiles):
            x, y = (int(v) for v in cxy[t - c0])
            im = np.asarray(s.read_region((x, y), lvl, (side, side)).convert("RGB")).reshape(-1, 3)
            h = np.histogramdd(im, bins=BINS, range=[(0, 256)] * 3)[0].ravel()
            out[j] = h / h.sum()
    return tiles, out


def colour_histograms(cfg, sample):
    W = Path(cfg["paths"]["W"])
    index = pd.read_csv(cfg["paths"]["index"], sep="\t")
    manifest = pd.read_csv(W / "manifests" / "v1" / f"{cfg['cohort']}.tsv", sep="\t").set_index("slide_id")
    slide_of_row = np.repeat(np.arange(len(index)), (index.stop - index.start).to_numpy())
    groups = pd.Series(sample).groupby(slide_of_row[sample]).apply(np.asarray)
    jobs = [delayed(slide_colour)(W, index.job_dir.iloc[i], index.slide.iloc[i],
                                  manifest.loc[index.slide.iloc[i], "path"], int(index.start.iloc[i]), ts)
            for i, ts in groups.items()]
    pos = {t: j for j, t in enumerate(sample)}
    C = np.zeros((len(sample), BINS ** 3), dtype=np.float32)
    for ts, h in Parallel(n_jobs=JOBS, verbose=2)(jobs):
        C[[pos[t] for t in ts]] = h
    return C


def remove_linear(E, Cc, has, chunk=100_000, ridge=1e-6):
    """E minus its least-squares fit on the centred colour histograms Cc (fitted on rows with `has`).
    The bins of a histogram sum to 1, so a small ridge makes the normal equations solvable."""
    mu = E[has].mean(0, dtype=np.float64)
    G = np.zeros((Cc.shape[1],) * 2)
    H = np.zeros((Cc.shape[1], E.shape[1]))
    for i in range(0, len(E), chunk):
        m = has[i:i + chunk]
        c = Cc[i:i + chunk][m].astype(np.float64)
        G += c.T @ c
        H += c.T @ (E[i:i + chunk][m] - mu)
    B = np.linalg.solve(G + ridge * np.trace(G) / len(G) * np.eye(len(G)), H)
    R = np.empty_like(E)
    for i in range(0, len(E), chunk):
        R[i:i + chunk] = E[i:i + chunk] - Cc[i:i + chunk].astype(np.float64) @ B
    return R


def unit(x, mu):
    x = x - mu
    return x / x.norm(dim=1, keepdim=True).clamp(min=1e-12)


def nearest(x, C, chunk=65536):
    cc = (C * C).sum(1)
    return torch.cat([(cc - 2 * x[i:i + chunk] @ C.T).argmin(1) for i in range(0, len(x), chunk)])


def kmeans(X, k, seed):
    g = torch.Generator().manual_seed(seed % (2 ** 63))
    C = X[torch.randperm(len(X), generator=g)[:k].to(X.device)].clone()
    for _ in range(NITER):
        a = nearest(X, C)
        sums = torch.zeros_like(C).index_add_(0, a, X)
        cnt = torch.bincount(a, minlength=k).float()
        C = torch.where(cnt[:, None] > 0, sums / cnt.clamp(min=1)[:, None], C)
    return C


def assign_all(E, has, mu, C, chunk=200_000):
    ids = np.zeros(len(E), dtype=np.int64)
    for i in range(0, len(E), chunk):
        x = unit(torch.from_numpy(np.asarray(E[i:i + chunk], dtype=np.float32)).to(DEV), mu)
        ids[i:i + chunk] = nearest(x, C).cpu().numpy()
    ids[~has] = 0
    return ids


def purity_of(ids, E, has, co, pf, lab, nf, sub=None):
    """Coverage and purity of a partition, as in X8.1-X8.2. sub: score only these tiles (the sample);
    string means then come from the sampled training tiles only. E is indexed like `sub` when given."""
    tf = tile_fold(co.tile_patient, pf, lab)
    car = carriers_by_fold(ids, co.tile_patient, pf, lab, nf)
    cov = covered(ids, tf, car, BAR, nf)
    tp = co.tile_patient
    if sub is not None:
        ids, tf, cov, has, tp = ids[sub], tf[sub], cov[sub], has[sub], tp[sub]
    sums, cnt = fold_sums(E, ids, tf, has, int(ids.max()) + 1, nf)
    s = purity_scores(E, ids, tf, cov, has, sums, cnt, nf)
    per_pat = patient_mean(np.nan_to_num(s), ~np.isnan(s), tp, len(co.patients))[lab]
    per_cov = patient_mean(cov.astype(float), tf >= 0, tp, len(co.patients))[lab]
    return float(np.nanmean(per_cov)), float(np.nanmean(per_pat))


def rare_table(cfg, co, pur_dir, codes):
    """Mean string score by quartile of the string's labelled carriers, each string weighed the same."""
    pf, lab, nf = co.patients.outer_fold.to_numpy(), co.labelled(), cfg["n_folds"]
    cand = json.loads((step_dir(cfg, "x8_coverage") / "candidates.json").read_text())
    rows = []
    id_cache = {c: tile_strings(np.load(cand["files"][c]))[0] for c in codes}
    for ref in ("gigapath", "virchow2", "uni_v2", "ctranspath"):
        scores = np.load(pur_dir / f"scores_{ref}.npy", mmap_mode="r")
        for j, c in enumerate(codes):
            ids = id_cache[c]
            s = np.asarray(scores[j])
            m = ~np.isnan(s)
            ns = int(ids.max()) + 1
            n = np.bincount(ids[m], minlength=ns)
            mean = np.bincount(ids[m], weights=s[m], minlength=ns) / np.maximum(n, 1)
            carriers = carriers_by_fold(ids, co.tile_patient, pf, lab, nf).sum(1)
            keep = n > 0
            q = pd.qcut(carriers[keep], 4, labels=False, duplicates="drop")
            for qi in np.unique(q):
                sel = q == qi
                rows.append({"referee": ref, "code": c, "quartile": int(qi) + 1, "strings": int(sel.sum()),
                             "carriers_min": int(carriers[keep][sel].min()),
                             "carriers_max": int(carriers[keep][sel].max()),
                             "mean_string_score": float(mean[keep][sel].mean())})
    return pd.DataFrame(rows)


def main():
    cfg = load_config()
    pur_dir, ref_dir = step_dir(cfg, "x8_purity"), step_dir(cfg, "x8_referees")
    if not (pur_dir / "verdict.json").exists():
        raise FileNotFoundError("verdict.json of X8.2 must exist before X8.3 runs.")
    out = out_dir(cfg, "x8_controls")
    co = load_cohort(cfg)
    pf, lab, nf = co.patients.outer_fold.to_numpy(), co.labelled(), cfg["n_folds"]
    cand = json.loads((step_dir(cfg, "x8_coverage") / "candidates.json").read_text())
    coverage = pd.read_csv(step_dir(cfg, "x8_coverage") / "coverage.tsv", sep="\t").set_index("code")
    codes = cand["candidates"]
    t0 = time.time()

    rare = rare_table(cfg, co, pur_dir, codes + ["pq_b8_seed2"])
    rare.to_csv(out / "rare.tsv", sep="\t", index=False)
    write_provenance(out / "rare.tsv", [pur_dir / f"scores_{r}.npy" for r in ("gigapath", "virchow2")], {"step": "X8.3"})
    print("rare", time.time() - t0, flush=True)

    tf = tile_fold(co.tile_patient, pf, lab)
    rng = seeds.rng("slidewas_x8_sample", cohort=cfg["cohort"], budget=seeds.budget(count=N_SAMPLE))
    sample = np.sort(rng.choice(np.flatnonzero(tf >= 0), N_SAMPLE, replace=False))
    np.save(out / "sample.npy", sample)
    C = colour_histograms(cfg, sample)
    np.save(out / "colour.npy", C)
    write_provenance(out / "colour.npy", [out / "sample.npy"], {"step": "X8.3", "bins": BINS})
    print("colour", time.time() - t0, flush=True)

    rows = []
    has_all = {r: np.load(ref_dir / f"{r}_nsub.npy") > 0 for r in CEILING}
    ids_cache = {c: tile_strings(np.load(cand["files"][c]))[0] for c in codes}
    Cc = C - C.mean(0)
    for ref in ("colour",) + STAIN:
        if ref == "colour":
            variants = {"colour": (C, np.ones(len(sample), dtype=bool))}
        else:
            E = np.asarray(np.load(ref_dir / f"{ref}.npy", mmap_mode="r")[sample], dtype=np.float32)
            has = has_all[ref][sample]
            variants = {f"{ref}_raw": (E, has), f"{ref}_minus_colour": (remove_linear(E, Cc, has), has)}
        for name, (X, has_s) in variants.items():
            has_full = np.zeros(co.n_tiles, dtype=bool)
            has_full[sample] = has_s
            for c in codes:
                cov_, pur = purity_of(ids_cache[c], X, has_full, co, pf, lab, nf, sub=sample)
                rows.append({"measure": name, "code": c, "effective_strings": coverage.loc[c, "effective_strings"],
                             "purity_sample": pur})
            print(name, time.time() - t0, flush=True)
    stain = pd.DataFrame(rows)
    stain.to_csv(out / "stain.tsv", sep="\t", index=False)
    write_provenance(out / "stain.tsv", [out / "colour.npy"], {"step": "X8.3"})

    rows = []
    for ref in CEILING:
        Em = np.load(ref_dir / f"{ref}.npy", mmap_mode="r")
        has = has_all[ref]
        S = sample[has[sample]]
        X = torch.from_numpy(np.asarray(Em[S], dtype=np.float32)).to(DEV)
        mu = X.mean(0)
        X = unit(X, mu)
        for c in codes:
            k = int(round(coverage.loc[c, "effective_strings"]))
            Ck = kmeans(X, k, seeds.seed("slidewas_x8_ceiling", cohort=cfg["cohort"], arm=f"{ref}_k{k}"))
            ids = assign_all(Em, has, mu, Ck)
            cov_, pur = purity_of(ids, Em, has, co, pf, lab, nf)
            rows.append({"referee": ref, "matched_code": c, "k": k, "effective_strings": effective_strings(ids[has]),
                         "coverage": cov_, "purity": pur})
            print(ref, c, k, round(cov_, 4), round(pur, 4), round(time.time() - t0), flush=True)
        del X
        torch.cuda.empty_cache()
    ceil = pd.DataFrame(rows)
    ceil.to_csv(out / "ceiling.tsv", sep="\t", index=False)
    write_provenance(out / "ceiling.tsv", [out / "sample.npy"], {"step": "X8.3", "niter": NITER})
    print(stain.to_string(index=False))
    print(ceil.to_string(index=False))


if __name__ == "__main__":
    main()
