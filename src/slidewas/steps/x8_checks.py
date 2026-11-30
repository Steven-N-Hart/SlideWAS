"""X8.4: checks at the chosen code. Runs after verdict.json of X8.2 exists.

  mixing  GigaPath. For each covered string and outer fold k: spherical 2-means on (up to 1,000) training
          tiles, centred on the training mean and scaled to unit length; the held-out gain is the mean, over
          (up to 1,000) test tiles, of the cosine to the nearer of the 2 sub-centroids minus the cosine to the
          string's centroid. A large gain means the string still holds two kinds of tile. Measured for the
          chosen code and for the candidates around it, so the gains can be compared.
  refit   the chosen code and 2-byte PQ, codebooks (and the OPQ rotation) refitted on the tiles of the 4
          folds other than k, every tile coded with them; coverage and purity of fold k's test tiles.

    $PY -m slidewas.steps.x8_checks
"""
import json
import time

import faiss
import numpy as np
import pandas as pd

from aim1 import seeds
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, step_dir, write_provenance
from slidewas.referee import (carriers_by_fold, covered, fold_sums, patient_mean, purity_scores, tile_fold,
                              train_count)
from slidewas.steps.x5_capq import peak_gb
from slidewas.steps.x8_coverage import BAR, FLOOR
from slidewas.words import tile_strings

MIX_CODES = ("pq_b7", "pq_b8", "opq_b6", "opq_b7", "pq_m3b8")
MAX_TILES, MIN_TRAIN, MIN_TEST, NITER2 = 1000, 40, 10, 10
THREADS, ALL = 24, 1_000_000_000
PAIR = "pq_b8"


def two_means_gain(tr, te, rng):
    c0 = tr.mean(0)
    c0 /= np.linalg.norm(c0)
    first = tr[rng.integers(len(tr))]
    C = np.stack([first, tr[np.argmin(tr @ first)]])
    for _ in range(NITER2):
        a = (tr @ C.T).argmax(1)
        for j in (0, 1):
            if (a == j).any():
                C[j] = tr[a == j].mean(0)
        C /= np.linalg.norm(C, axis=1, keepdims=True)
    return float(((te @ C.T).max(1) - te @ c0).mean())


def mixing(ids, E, has, tf, car, nf, rng):
    """Held-out 2-means gain of each covered string, over the five folds."""
    rows = []
    order = np.argsort(ids, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(ids, minlength=int(ids.max()) + 1))]
    for k in range(nf):
        train_f = [f for f in range(nf) if f not in (k, (k + 1) % nf)]
        trm = np.isin(tf, train_f) & has
        mu = np.zeros(E.shape[1])
        for i in range(0, len(E), 200_000):
            mu += np.asarray(E[i:i + 200_000][trm[i:i + 200_000]], dtype=np.float64).sum(0)
        mu /= trm.sum()
        ok = np.flatnonzero(train_count(car, np.arange(len(car)), np.full(len(car), k), nf) >= BAR)
        for s in ok:
            t = order[bounds[s]:bounds[s + 1]]
            tr, te = t[trm[t]], t[(tf[t] == k) & has[t]]
            if len(tr) < MIN_TRAIN or len(te) < MIN_TEST:
                continue
            tr = rng.choice(tr, min(MAX_TILES, len(tr)), replace=False)
            te = rng.choice(te, min(MAX_TILES, len(te)), replace=False)
            u = lambda r: (lambda x: x / np.linalg.norm(x, axis=1, keepdims=True))(
                np.asarray(E[np.sort(r)], dtype=np.float32) - mu.astype(np.float32))
            rows.append({"fold": k, "string_id": int(s), "test_tiles": int((tf[t] == k).sum()),
                         "gain": two_means_gain(u(tr), u(te), rng)})
    return pd.DataFrame(rows)


def refit_ids(x, kind, M, nbits, fit_rows, seed, niter):
    """Codebook (and for OPQ the rotation, fitted for 8 bits as in X5) on fit_rows; every tile coded."""
    xt = x[fit_rows]
    if kind == "opq":
        opq = faiss.OPQMatrix(x.shape[1], M)
        opq.max_train_points = len(xt)
        opq.train(xt)
        xt, x = opq.apply(xt), opq.apply(x)
    pq = faiss.ProductQuantizer(x.shape[1], M, nbits)
    pq.cp.niter, pq.cp.seed, pq.cp.max_points_per_centroid = niter, seed % (2 ** 31), ALL
    pq.train(xt)
    del xt
    return tile_strings(pq.compute_codes(x))[0]


def code_spec(name):
    """(kind, M, nbits) of a code name of X8.1."""
    if name.startswith("pq_m"):
        return "pq", int(name[4]), 8
    kind, b = name.split("_b")
    return kind, 2, int(b)


def main():
    faiss.omp_set_num_threads(THREADS)
    cfg = load_config()
    pur_dir, ref_dir, cov_dir = step_dir(cfg, "x8_purity"), step_dir(cfg, "x8_referees"), step_dir(cfg, "x8_coverage")
    verdict = json.loads((pur_dir / "verdict.json").read_text())
    out = out_dir(cfg, "x8_checks")
    co = load_cohort(cfg)
    pf, lab, nf = co.patients.outer_fold.to_numpy(), co.labelled(), cfg["n_folds"]
    tf = tile_fold(co.tile_patient, pf, lab)
    cand = json.loads((cov_dir / "candidates.json").read_text())
    chosen = verdict["chosen"]
    t0 = time.time()

    E = np.asarray(np.load(ref_dir / "gigapath.npy", mmap_mode="r"))
    has = np.load(ref_dir / "gigapath_nsub.npy") > 0
    rows = []
    for c in dict.fromkeys(MIX_CODES + (chosen,)):
        if c not in cand["candidates"]:
            continue
        ids = tile_strings(np.load(cand["files"][c]))[0]
        car = carriers_by_fold(ids, co.tile_patient, pf, lab, nf)
        df = mixing(ids, E, has, tf, car, nf, seeds.rng("slidewas_x8_mixing", cohort=cfg["cohort"], arm=c))
        df.insert(0, "code", c)
        rows.append(df)
        print("mixing", c, len(df), round(df.gain.mean(), 4), round(time.time() - t0), flush=True)
    mix = pd.concat(rows)
    mix.to_csv(out / "mixing.tsv", sep="\t", index=False)
    write_provenance(out / "mixing.tsv", [pur_dir / "verdict.json"], {"step": "X8.4", "max_tiles": MAX_TILES})
    del E

    x = np.load(cfg["paths"]["embeddings"])
    purity = pd.read_csv(pur_dir / "purity.tsv", sep="\t").set_index(["referee", "code"])
    coverage = pd.read_csv(cov_dir / "coverage.tsv", sep="\t").set_index("code")
    rows = []
    for c in dict.fromkeys((chosen, PAIR)):
        kind, M, nbits = code_spec(c)
        per_fold = []
        for k in range(nf):
            fit_rows = np.flatnonzero(pf[co.tile_patient] != k)
            seed = seeds.seed("slidewas_x8_refit", cohort=cfg["cohort"], arm=c, draw=k)
            ids = refit_ids(x, kind, M, nbits, fit_rows, seed, cfg["pq"]["niter"])
            car = carriers_by_fold(ids, co.tile_patient, pf, lab, nf)
            cov = covered(ids, tf, car, BAR, nf) & (tf == k)
            test = tf == k
            res = {"k": k, "cov": patient_mean(cov.astype(float), test, co.tile_patient, len(co.patients))}
            for ref in ("gigapath", "virchow2"):
                Em = np.load(ref_dir / f"{ref}.npy", mmap_mode="r")
                h = np.load(ref_dir / f"{ref}_nsub.npy") > 0
                sums, cnt = fold_sums(Em, ids, tf, h, int(ids.max()) + 1, nf)
                s = purity_scores(Em, ids, tf, cov, h, sums, cnt, nf)
                res[ref] = patient_mean(np.nan_to_num(s), ~np.isnan(s), co.tile_patient, len(co.patients))
            per_fold.append(res)
            print("refit", c, k, round(time.time() - t0), f"{peak_gb():.1f} GB", flush=True)
        test_pat = {r["k"]: (pf == r["k"]) & lab for r in per_fold}
        cov_p = np.concatenate([r["cov"][test_pat[r["k"]]] for r in per_fold])
        row = {"code": c, "coverage_refit": float(np.nanmean(cov_p)),
               "coverage_in_sample": float(coverage.loc[c, f"coverage_ge{BAR}"])}
        for ref in ("gigapath", "virchow2"):
            p = np.concatenate([r[ref][test_pat[r["k"]]] for r in per_fold])
            row[f"purity_refit_{ref}"] = float(np.nanmean(p))
            row[f"purity_in_sample_{ref}"] = float(purity.loc[(ref, c), "purity"])
        rows.append(row)
    refit = pd.DataFrame(rows)
    if chosen != PAIR:
        r = refit.set_index("code")
        flags = {"fails_floor": bool(r.loc[chosen, "coverage_refit"] < FLOOR),
                 "loses_edge": {ref: bool(r.loc[chosen, f"purity_refit_{ref}"] <= r.loc[PAIR, f"purity_refit_{ref}"])
                                for ref in ("gigapath", "virchow2")}}
    else:
        flags = {"fails_floor": bool(refit.coverage_refit.iloc[0] < FLOOR), "loses_edge": None}
    refit.to_csv(out / "refit.tsv", sep="\t", index=False)
    write_provenance(out / "refit.tsv", [cfg["paths"]["embeddings_provenance"]], {"step": "X8.4", "flags": flags})
    (out / "refit_flags.json").write_text(json.dumps(flags, indent=2) + "\n")
    print(mix.groupby("code").gain.describe().to_string())
    print(refit.to_string(index=False))
    print(json.dumps(flags, indent=2))


if __name__ == "__main__":
    main()
