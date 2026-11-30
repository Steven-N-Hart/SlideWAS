"""X1: what do the label-free PQ codes cost? Also holds `pq_features`, the patient codeword shares and mean
reconstructions that later steps use.

Same pipeline for every representation: a patient feature vector, an L2-penalized logistic
regression fitted on the 3 training folds of each outer fold, C chosen on the mean
inner-validation AUROC over the 5 outer folds, readout on the pooled test folds.

  raw_mean   mean of the raw CONCH embeddings of the patient's tiles   (24,576 bits per tile)
  pq_mean    mean of the PQ-reconstructed embeddings                   (128 bits per tile)
  pq_hist    shares of each of the 16 x 256 codewords (no remap)       (128 bits per tile)

pq_mean is a linear map of pq_hist (the mean of the reconstructions = shares @ centroids).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from aim1 import seeds
from pathlib import Path
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, write_json, write_provenance
from slidewas.refs import raw_predictions
from slidewas.stats import auroc, bootstrap_auroc

C_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0]


def raw_means(cfg, co) -> np.ndarray:
    x = np.load(cfg["paths"]["embeddings"], mmap_mode="r")
    sums = np.zeros((len(co.patients), cfg["dim"]))
    step = 200_000
    for s in range(0, len(x), step):
        tp = co.tile_patient[s:s + step]
        starts = np.flatnonzero(np.r_[True, tp[1:] != tp[:-1]])   # runs of one patient
        run_sums = np.add.reduceat(np.asarray(x[s:s + step], dtype=np.float64), starts, axis=0)
        np.add.at(sums, tp[starts], run_sums)
    return sums / np.bincount(co.tile_patient, minlength=len(co.patients))[:, None]


def pq_features(codes, centroids, co) -> tuple[np.ndarray, np.ndarray]:
    n_p = len(co.patients)
    M, K, dsub = centroids.shape
    hist = np.zeros((n_p, M, K))
    tp = co.tile_patient.astype(np.int64)
    for j in range(M):
        hist[:, j, :] = np.bincount(tp * K + codes[:, j], minlength=n_p * K).reshape(n_p, K)
    hist /= hist[:, 0, :].sum(1)[:, None, None]
    mean = np.einsum("pjk,jkd->pjd", hist, centroids).reshape(n_p, M * dsub)
    return mean, hist.reshape(n_p, M * K)


def fit_eval(F, co, y, n_folds):
    """Inner-val AUROC per (fold, C); test scores of the chosen C."""
    grid, models = [], {}
    for k in range(n_folds):
        tr, va = co.train_mask(k, n_folds), co.val_mask(k, n_folds)
        sc = StandardScaler().fit(F[tr])
        for C in C_GRID:
            m = LogisticRegression(C=C, max_iter=10000).fit(sc.transform(F[tr]), y[tr])
            grid.append({"fold": k, "C": C, "val_auroc": auroc(y[va], m.decision_function(sc.transform(F[va])))})
            models[(k, C)] = (sc, m)
    grid = pd.DataFrame(grid)
    mean = grid.groupby("C").val_auroc.mean()
    C = float(mean.idxmax())
    parts = []
    for k in range(n_folds):
        te = np.flatnonzero(co.test_mask(k))
        sc, m = models[(k, C)]
        parts.append(pd.DataFrame({"patient_id": co.patients.patient_id.to_numpy()[te], "fold": k,
                                   "y": y[te].astype(int), "score": m.decision_function(sc.transform(F[te]))}))
    return grid, C, float(mean.max()), pd.concat(parts, ignore_index=True)


def main():
    cfg = load_config()
    out = out_dir(cfg, "x1_bits")
    co = load_cohort(cfg)
    y = co.patients.y.to_numpy()
    w1 = Path(cfg["paths"]["codebook_dir"])
    codes, centroids = np.load(w1 / "codes.npy"), np.load(w1 / "centroids.npy")

    feats = {"raw_mean": raw_means(cfg, co)}
    feats["pq_mean"], feats["pq_hist"] = pq_features(codes, centroids, co)
    print({k: v.shape for k, v in feats.items()}, flush=True)

    refs = {agg: raw_predictions(cfg, agg)[0] for agg in ("abmil", "mean")}
    scores, results = {}, {}
    for name, F in feats.items():
        grid, C, val, sc = fit_eval(F, co, y, cfg["n_folds"])
        grid.to_csv(out / f"val_grid_{name}.tsv", sep="\t", index=False)
        sc.to_csv(out / f"scores_{name}.tsv", sep="\t", index=False)
        scores[name] = sc.set_index("patient_id")
        results[name] = {"C": C, "mean_val_auroc": val,
                         "per_fold_auroc": [auroc(g.y, g.score) for _, g in sc.groupby("fold")]}
        print(name, results[name], flush=True)

    ids = scores["raw_mean"].index
    yv = scores["raw_mean"].y.to_numpy()
    pilot = pd.read_csv(Path(cfg["paths"]["S"]) / "w7" / "scores_primary.tsv", sep="\t").set_index("patient_id")
    comparators = {"abmil": refs["abmil"].loc[ids].drop(columns="y").to_numpy(),
                   "mean": refs["mean"].loc[ids].drop(columns="y").to_numpy(),
                   "raw_mean_lr": scores["raw_mean"].score.to_numpy()[:, None]}
    for name in feats:
        s = scores[name].loc[ids].score.to_numpy()
        comp = {k: v for k, v in comparators.items() if not (name == "raw_mean" and k == "raw_mean_lr")}
        rng = seeds.rng(cfg["bootstrap"]["purpose"], cohort=cfg["cohort"], arm=f"x1_{name}")
        results[name].update(bootstrap_auroc(yv, s, comp, cfg["bootstrap"]["n"], rng))
    rng = seeds.rng(cfg["bootstrap"]["purpose"], cohort=cfg["cohort"], arm="x1_pilot")
    results["pilot_PQ-RMe0"] = bootstrap_auroc(yv, pilot.loc[ids].score.to_numpy(),
                                               {"raw_mean_lr": comparators["raw_mean_lr"]}, cfg["bootstrap"]["n"], rng)
    write_json(out / "results.json", results,
               [cfg["paths"]["embeddings_provenance"], w1 / "codes.npy", w1 / "centroids.npy"],
               {"step": "X1", "C_grid": C_GRID})
    for name, r in results.items():
        print(name, {k: (np.round(v, 4) if not isinstance(v, str) else v) for k, v in r.items()
                     if k.startswith(("auroc", "ci95", "diff"))})


if __name__ == "__main__":
    main()
