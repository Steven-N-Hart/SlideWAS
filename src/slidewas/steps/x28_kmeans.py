"""X28: k-means vocabularies against the product quantizer.

Would plain k-means clusters of the whole embedding, tested the same way, give the results of the 3-byte PQ strings?
Each arm labels every TCGA tile; the readouts are the same for every arm and computed by the same code here.

ARMS
  pq          the strings of the main analysis (x4_strings/m3, faiss.ProductQuantizer(768, 3, 8) on every tile)
  km16384     k-means with 16,384 centroids on every tile, the X4 settings (25 iterations), one seed
              (slidewas_x28_kmeans), by the algorithm of faiss.Kmeans (`kmeans_gpu`: Lloyd iterations from centroids
              drawn at random among the tiles, empty clusters split as faiss does) on a GPU in PyTorch, since the
              faiss build here has no GPU and its CPU fit took about 1,000 s per iteration on a shared machine
  km65536     the same with 65,536 centroids
The two sizes bracket the 13,286 PQ strings with >= 20 carriers. A k-means code is the cluster id as 2 bytes, so
`words.tile_strings` and every share builder read it like a PQ code.

    $D/envs/aim1/bin/python -m slidewas.steps.x28_kmeans codes C --device cuda:K
                                                             fit and code on a GPU (C in CENTROIDS); codes.npy,
                                                             centroids.npy (without --device: faiss on the CPU)
    $PY -m slidewas.steps.x28_kmeans traits ARM [--jobs N]   out-of-fold score of the 43 traits (x26.score_traits)
    $PY -m slidewas.steps.x28_kmeans scan ARM [--jobs N]     the 43-trait saddlepoint scan, phenome-wide line over the
                                                             arm's tests (x13 rules), replication of binary traits in
                                                             unseen folds (x22.replicate)
    $PY -m slidewas.steps.x28_kmeans agree ARM               coverage and agreement of GigaPath and Virchow2 (X8)
    $PY -m slidewas.steps.x28_kmeans rotation ARM            the label of the x17 sample under the 8 symmetries
    $PY -m slidewas.steps.x28_kmeans timing                  coding time per tile on one thread, every arm
    $PY -m slidewas.steps.x28_kmeans table                   $S/x28_kmeans/table: arms.tsv, change.tsv, traits.tsv

Outputs: $S/x28_kmeans/{codes_C, traits_ARM, scan_ARM, agree_ARM, rotation_ARM, timing, table}.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from aim1 import seeds
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance
from slidewas.permtest import site_ranks
from slidewas.referee import effective_strings
from slidewas.words import string_shares, tile_strings

STEP = "x28_kmeans"
CENTROIDS = (16384, 65536)
REFERENCE = "pq"
ARMS = (REFERENCE, *(f"km{c}" for c in CENTROIDS))
KMEANS_PURPOSE = "slidewas_x28_kmeans"
TIMING_TILES, TIMING_PURPOSE = 20_000, "slidewas_x28_timing"
ARCHIVE_TILES = 25_000_000 * 3_597          # Fig. 1b: 25 million slides at TCGA-BRCA's mean tiles per slide
REFEREES = ("gigapath", "virchow2")
CHUNK = 250_000
ROTATION_THREADS = 24
SPLIT_EPS = 1 / 1024                         # faiss Clustering: the perturbation of a split centroid
GPU_CHUNK = 8192                             # tiles per distance block on the GPU


# ----------------------------------------------------------------------------------------------------- codes
def id_bytes(ids: np.ndarray) -> np.ndarray:
    """(n, 2) uint8: a cluster id below 65,536 as two bytes, high byte first (so byte order sorts like the id)."""
    ids = np.asarray(ids, dtype=np.int64)
    if ids.min() < 0 or ids.max() >= 2 ** 16:
        raise ValueError("A cluster id does not fit in 2 bytes.")
    return np.stack([ids >> 8, ids & 255], 1).astype(np.uint8)


def arm_codes(cfg: dict, arm: str) -> Path | None:
    """The codes of an arm (n_tiles x bytes, uint8); None for pq (x4_strings, read by `x10_tasks.shares`)."""
    if arm == REFERENCE:
        return None
    if arm.startswith("km") and int(arm[2:]) in CENTROIDS:
        return step_dir(cfg, f"{STEP}/codes_{arm[2:]}") / "codes.npy"
    raise ValueError(f"unknown arm {arm!r}: one of {ARMS}")


def arm_ids(cfg: dict, arm: str) -> np.ndarray:
    """The string (or cluster) id of every tile."""
    p = arm_codes(cfg, arm)
    if p is None:
        return np.load(step_dir(cfg, "x4_strings") / "m3" / "string_id.npy").astype(np.int64)
    return tile_strings(np.load(p))[0]


def assign(index, x: np.ndarray, k: int = 1, chunk: int = CHUNK):
    """Squared distances and ids of the k nearest centroids of every row of x (a faiss index of the centroids)."""
    D = np.empty((len(x), k), dtype=np.float32)
    I = np.empty((len(x), k), dtype=np.int64)
    for a in range(0, len(x), chunk):
        D[a:a + chunk], I[a:a + chunk] = index.search(np.ascontiguousarray(x[a:a + chunk], dtype=np.float32), k)
    return D, I


def split_empty(cent: np.ndarray, counts: np.ndarray, rng: np.random.Generator) -> int:
    """faiss Clustering's handling of empty clusters, in place: each empty centroid copies a centroid drawn with
    probability proportional to (its count - 1), the two are pushed apart by (1 +- SPLIT_EPS) on alternating
    dimensions, and the count is shared. Returns the number of splits."""
    n, k = counts.sum(), len(counts)
    splits = 0
    for ci in np.flatnonzero(counts == 0):
        while True:
            cj = 0
            r = rng.uniform() * (n - k)
            while r >= counts[cj] - 1:
                r -= counts[cj] - 1
                cj += 1
            if counts[cj] > 1:
                break
        cent[ci] = cent[cj]
        sign = np.where(np.arange(cent.shape[1]) % 2 == 0, 1.0, -1.0).astype(cent.dtype)
        cent[ci] *= 1 + sign * SPLIT_EPS
        cent[cj] *= 1 - sign * SPLIT_EPS
        counts[ci] = counts[cj] // 2
        counts[cj] -= counts[ci]
        splits += 1
    return splits


def nearest_gpu(X, cent, k: int = 1, chunk: int = GPU_CHUNK):
    """Squared distances and ids of the k nearest centroids of every row of X (torch tensors on one device), in fp32
    with TF32 off, as faiss's exhaustive search."""
    import torch
    cn = (cent * cent).sum(1)
    D = torch.empty((len(X), k), dtype=torch.float32, device=X.device)
    I = torch.empty((len(X), k), dtype=torch.int64, device=X.device)
    for a in range(0, len(X), chunk):
        x = X[a:a + chunk]
        d = cn[None, :] - 2.0 * (x @ cent.T) + (x * x).sum(1, keepdim=True)
        v, i = torch.topk(d, k, dim=1, largest=False)
        D[a:a + chunk], I[a:a + chunk] = v, i
    return D, I


def kmeans_gpu(x: np.ndarray, c: int, niter: int, seed: int, device: str):
    """faiss.Kmeans(d, c, niter, seed) on every row of x, on a GPU: centroids start at c rows drawn at random, then
    niter rounds of assignment and centroid means (sums in float64), with empty clusters split as faiss does.
    Returns the centroids (c, d) float32 and one record per iteration."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = np.random.default_rng(seed)
    X = torch.from_numpy(x).to(device)
    cent = X[torch.from_numpy(rng.choice(len(x), c, replace=False)).to(device)].clone()
    log = []
    for it in range(niter):
        torch.cuda.synchronize(device)
        t0 = time.time()
        D, I = nearest_gpu(X, cent)
        a = I[:, 0]
        sums = torch.zeros((c, X.shape[1]), dtype=torch.float64, device=device)
        for s0 in range(0, len(X), 1 << 20):
            sums.index_add_(0, a[s0:s0 + (1 << 20)], X[s0:s0 + (1 << 20)].double())
        counts = torch.bincount(a, minlength=c)
        new = (sums / counts.clamp(min=1)[:, None]).float()
        cn, kn = new.cpu().numpy(), counts.cpu().numpy().astype(np.int64)
        splits = split_empty(cn, kn, rng)
        cent = torch.from_numpy(cn).to(device)
        torch.cuda.synchronize(device)
        log.append({"iteration": it, "objective": float(D[:, 0].double().sum()), "empty_split": splits,
                    "imbalance": float((kn.astype(float) ** 2).sum() * c / kn.sum() ** 2),
                    "seconds": time.time() - t0})
        print(f"iteration {it}: objective {log[-1]['objective']:.6g}, splits {splits}, "
              f"{log[-1]['seconds']:.1f} s", flush=True)
    return cent.cpu().numpy(), log


def cmd_codes_gpu(c: int, device: str):
    import torch
    from slidewas.steps.x24_encoder import coverage
    cfg = load_config()
    out = out_dir(cfg, f"{STEP}/codes_{c}")
    co = load_cohort(cfg)
    t0 = time.time()
    x = np.ascontiguousarray(np.load(cfg["paths"]["embeddings"]), dtype=np.float32)
    t_read = time.time() - t0
    if len(x) != len(co.tile_patient):
        raise ValueError(f"{len(x)} embeddings for {len(co.tile_patient)} tiles.")
    seed = seeds.seed(KMEANS_PURPOSE, cohort=cfg["cohort"], arm=f"km{c}") % (2 ** 31)
    t1 = time.time()
    cent, log = kmeans_gpu(x, c, cfg["pq"]["niter"], seed, device)
    t_fit = time.time() - t1
    t2 = time.time()
    X, C = torch.from_numpy(x).to(device), torch.from_numpy(cent).to(device)
    D, I = nearest_gpu(X, C)
    torch.cuda.synchronize(device)
    t_code = time.time() - t2
    D, I = D.cpu().numpy(), I.cpu().numpy()
    codes = id_bytes(I[:, 0])
    ids, _ = tile_strings(codes)
    info = {"centroids": c, "n_fit": len(x), "niter": cfg["pq"]["niter"], "seed": seed, "backend": "torch",
            "device": torch.cuda.get_device_name(device), "torch": torch.__version__, "tf32": False,
            "read_seconds": round(t_read), "fit_seconds": round(t_fit, 1), "code_seconds": round(t_code, 1),
            "clusters_in_use": int(ids.max()) + 1, "effective_strings": effective_strings(ids),
            "coverage": coverage(ids, co, cfg), "mean_squared_error": float(D[:, 0].mean()),
            "empty_splits": int(sum(r["empty_split"] for r in log))}
    inputs = [cfg["paths"]["embeddings_provenance"]]
    np.save(out / "codes.npy", codes)
    write_provenance(out / "codes.npy", inputs, info)
    np.save(out / "centroids.npy", cent)
    write_provenance(out / "centroids.npy", inputs, info)
    pd.DataFrame(log).to_csv(out / "iterations.tsv", sep="\t", index=False)
    write_provenance(out / "iterations.tsv", inputs, info)
    write_json(out / "fit.json", info, inputs, {"step": "X28 codes"})
    print(json.dumps(info, indent=2), flush=True)


def cmd_codes(c: int, threads: int):
    import faiss
    from slidewas.steps.x24_encoder import coverage
    faiss.omp_set_num_threads(threads)
    cfg = load_config()
    out = out_dir(cfg, f"{STEP}/codes_{c}")
    co = load_cohort(cfg)
    t0 = time.time()
    x = np.ascontiguousarray(np.load(cfg["paths"]["embeddings"]), dtype=np.float32)
    t_read = time.time() - t0
    if len(x) != len(co.tile_patient):
        raise ValueError(f"{len(x)} embeddings for {len(co.tile_patient)} tiles.")
    seed = seeds.seed(KMEANS_PURPOSE, cohort=cfg["cohort"], arm=f"km{c}") % (2 ** 31)
    km = faiss.Kmeans(x.shape[1], c, niter=cfg["pq"]["niter"], seed=seed, max_points_per_centroid=len(x),
                      verbose=True)
    with threadpool_limits(threads):       # the module caps BLAS at 1 thread on import; faiss distances run in BLAS
        t1, c1 = time.time(), time.process_time()
        km.train(x)
        t_fit, cpu_fit = time.time() - t1, time.process_time() - c1
        t2, c2 = time.time(), time.process_time()
        D, I = assign(km.index, x)
        t_code, cpu_code = time.time() - t2, time.process_time() - c2
    codes = id_bytes(I[:, 0])
    ids, _ = tile_strings(codes)
    info = {"centroids": c, "n_fit": len(x), "niter": cfg["pq"]["niter"], "seed": seed, "threads": threads,
            "read_seconds": round(t_read), "fit_seconds": round(t_fit), "fit_cpu_seconds": round(cpu_fit),
            "code_seconds": round(t_code), "code_cpu_seconds": round(cpu_code), "faiss": faiss.__version__,
            "clusters_in_use": int(ids.max()) + 1, "effective_strings": effective_strings(ids),
            "coverage": coverage(ids, co, cfg), "mean_squared_error": float(D[:, 0].mean())}
    inputs = [cfg["paths"]["embeddings_provenance"]]
    np.save(out / "codes.npy", codes)
    write_provenance(out / "codes.npy", inputs, info)
    np.save(out / "centroids.npy", km.centroids)
    write_provenance(out / "centroids.npy", inputs, info)
    write_json(out / "fit.json", info, inputs, {"step": "X28 codes"})
    print(json.dumps(info, indent=2), flush=True)


# ----------------------------------------------------------------------------------------------------- traits
def cmd_traits(arm: str, jobs: int):
    from slidewas.steps import x26_subsample as x26
    cfg = load_config()
    out = out_dir(cfg, f"{STEP}/traits_{arm}")
    x26.score_traits(cfg, arm_codes(cfg, arm), out, arm, None, jobs, "X28 traits")


# ----------------------------------------------------------------------------------------------------- scan
def trait_inputs(cfg: dict, co, labels: pd.DataFrame, run: str, kind: str):
    """(rows, values, y over every patient for replication or None): the tested patients of a trait, as the
    phenome-wide scan takes them (x12_phewas.one_run for the X10 runs, x12_phewas.label_inputs for the labels)."""
    from slidewas.steps import x9_permtest as x9
    from slidewas.steps.x10_tasks import cohort_for, names
    from slidewas.steps.x12_phewas import label_inputs
    if run in names():
        c = cohort_for(cfg, run)
        if not (c.patients.patient_id.to_numpy() == co.patients.patient_id.to_numpy()).all():
            raise ValueError(f"{run}: the patients differ from the base cohort's.")
        y, site = c.patients.y.to_numpy(), c.patients.site.to_numpy()
        rows = x9.tested(y, site, np.flatnonzero(c.labelled()))
        yy = np.full(len(y), np.nan)
        yy[rows] = y[rows]
        return rows, {"y": y[rows].astype(float)}, yy
    row = pd.Series({"label": run, "kind": kind})
    rows, v = label_inputs(labels, row)
    yy = None
    if kind == "binary":
        yy = np.full(len(labels), np.nan)
        yy[rows] = v["y"]
    return rows, v, yy


def scan_trait(H, site, fold, run, kind, rows, v, yy):
    """One trait: z and p of both sums on its strings (x12 tables), and for a binary trait the X22 replication."""
    from slidewas.steps.x12_phewas import columns, scan_both
    from slidewas.steps.x22_expression import replicate
    with threadpool_limits(1), np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        cols = columns(H, rows)
        X = H[np.ix_(rows, cols)]
        s = site[rows]
        a, b = scan_both(X, site_ranks(X, s), X == 0, kind, s, v)
        tab = pd.DataFrame({"run": run, "idx": cols, "z_sum": a["z"], "p_two_sum": a["p_two"], "z_rank": b["z"],
                            "p_two_rank": b["p_two"]})
        rep = None
        if yy is not None:
            folds, strs = replicate(H, site, fold, yy, run)
            rep = pd.concat(strs, ignore_index=True) if strs else pd.DataFrame()
    return tab, rep


def phenome_calls(kind: str, t: pd.DataFrame, thr: float) -> pd.Series:
    """Phenome-wide associations by the x13 rules: binary, the share sum; continuous, both sums with one sign;
    survival, none at the phenome-wide line (the exact test decides within the trait)."""
    if kind == "binary":
        return t.p_two_sum <= thr
    if kind == "continuous":
        return (t.p_two_sum <= thr) & (t.p_two_rank <= thr) & (np.sign(t.z_sum) == np.sign(t.z_rank))
    return pd.Series(False, index=t.index)


def cmd_scan(arm: str, jobs: int):
    cfg = load_config()
    out = out_dir(cfg, f"{STEP}/scan_{arm}")
    codes = arm_codes(cfg, arm)
    scan_ids(cfg, arm_ids(cfg, arm), out, arm, [codes] if codes else [], jobs, "X28 scan")


def scan_ids(cfg: dict, ids: np.ndarray, out: Path, arm: str, code_inputs: list, jobs: int, step: str):
    """The 43-trait scan of tile labels `ids` (one per tile), written to out: tables.parquet, traits.tsv,
    replication.parquet and summary.json."""
    from slidewas.steps.x12_phewas import MIN_CARRIERS
    from slidewas.steps.x26_subsample import trait_list
    co = load_cohort({**cfg, "task": "T2"})
    labels = pd.read_parquet(step_dir(cfg, "x12_labels") / "labels.parquet")
    if not (co.patients.patient_id.to_numpy() == labels.patient_id.to_numpy()).all():
        raise ValueError("The label table and the cohort list the patients in another order.")
    site, fold = co.patients.site.to_numpy(), co.patients.outer_fold.to_numpy()
    H, _ = string_shares(ids, co.tile_patient, len(co.patients), MIN_CARRIERS)
    plan = trait_list(cfg)
    inp = {r.run: trait_inputs(cfg, co, labels, r.run, r.kind) for r in plan.itertuples()}
    t0 = time.time()
    res = Parallel(n_jobs=jobs, verbose=5)(delayed(scan_trait)(H, site, fold, r.run, r.kind, *inp[r.run])
                                           for r in plan.itertuples())
    tabs = {r.run: t for r, (t, _) in zip(plan.itertuples(), res)}
    M = int(sum(len(t) for t in tabs.values()))
    thr = 0.05 / M
    rows, reps = [], []
    for r, (t, rep) in zip(plan.itertuples(), res):
        called = phenome_calls(r.kind, t, thr)
        row = {"run": r.run, "kind": r.kind, "category": r.category, "patients": len(inp[r.run][0]),
               "strings": len(t), "associations": int(called.sum()),
               "enriched": int((called & (t.z_sum > 0)).sum()), "min_p": float(t.p_two_sum.min())}
        if rep is not None:
            row.update(rep_checked=len(rep), rep_same=int(rep.same_direction.sum()) if len(rep) else 0,
                       rep_p05=int(rep.replicated.sum()) if len(rep) else 0)
            if len(rep):
                reps.append(rep)
        rows.append(row)
    traits = pd.DataFrame(rows)
    pd.concat(tabs.values(), ignore_index=True).to_parquet(out / "tables.parquet", index=False)
    traits.to_csv(out / "traits.tsv", sep="\t", index=False)
    if reps:
        pd.concat(reps, ignore_index=True).to_parquet(out / "replication.parquet", index=False)
    bt = traits[traits.kind == "binary"]
    summ = {"arm": arm, "strings_tested_any": int(H.shape[1]), "tests": M, "threshold": thr,
            "associations": int(traits.associations.sum()), "traits_with_association": int((traits.associations > 0).sum()),
            "strings_associated": int(pd.concat([t[phenome_calls(k, t, thr)] for k, t in
                                                 zip(plan.kind, tabs.values())]).idx.nunique()),
            "binary_replication": {"checked": int(bt.rep_checked.sum()), "same_direction": int(bt.rep_same.sum()),
                                   "p05": int(bt.rep_p05.sum())},
            "seconds": round(time.time() - t0)}
    inputs = [step_dir(cfg, "x12_labels") / "labels.parquet"] + list(code_inputs)
    for f in ("tables.parquet", "traits.tsv", *(["replication.parquet"] if reps else [])):
        write_provenance(out / f, inputs, {"step": step, "arm": arm})
    write_json(out / "summary.json", summ, inputs, {"step": step, "arm": arm})
    pd.set_option("display.width", 250)
    print(traits.to_string(index=False))
    print(json.dumps(summ, indent=1))


# ----------------------------------------------------------------------------------------------------- agreement
def arm_code_array(cfg: dict, arm: str) -> np.ndarray:
    p = arm_codes(cfg, arm)
    return np.load(step_dir(cfg, "x4_strings") / "m3" / "codes.npy") if p is None else np.load(p)


def cmd_agree(arm: str):
    from slidewas.transfer import evaluate_codes
    cfg = load_config()
    out = out_dir(cfg, f"{STEP}/agree_{arm}")
    co = load_cohort(cfg)
    ref_dir = step_dir(cfg, "x8_referees")
    r = evaluate_codes(arm_code_array(cfg, arm), cfg, co, ref_dir, REFEREES)
    keep = {k: v for k, v in r.items() if not k.endswith("by_patient") and "by_patient_" not in k}
    per = pd.DataFrame({"patient_id": co.patients.patient_id[co.labelled()].to_numpy(),
                        "coverage": r["coverage_by_patient"],
                        **{ref: r[f"purity_by_patient_{ref}"] for ref in REFEREES}})
    per.to_csv(out / "patients.tsv", sep="\t", index=False)
    inputs = [ref_dir / f"{ref}.npy" for ref in REFEREES]
    write_provenance(out / "patients.tsv", inputs, {"step": "X28 agree", "arm": arm})
    write_json(out / "agree.json", {"arm": arm, **keep}, inputs, {"step": "X28 agree", "arm": arm})
    print(json.dumps({"arm": arm, **keep}, indent=1, default=float))


# ----------------------------------------------------------------------------------------------------- rotation
def rotation_labels(cfg: dict, arm: str, emb: np.ndarray):
    """(n, 8) labels of the x17 sample under the 8 symmetries, and (n,) the margin of the identity view: for pq the
    smallest margin of its 3 parts (x17_agree.margins), for k-means the second-nearest minus the nearest distance."""
    from slidewas.steps import x17_agree as x17
    n, g, d = emb.shape
    flat = emb.reshape(n * g, d)
    if arm == REFERENCE:
        cen = np.load(step_dir(cfg, "x4_strings") / "m3" / "centroids.npy")
        codes = x17.assign(flat, cen)
        marg = x17.margins(emb[:, 0], cen).min(1)
        lab = codes.view(np.dtype((np.void, codes.shape[1]))).ravel()
        _, lab = np.unique(lab, return_inverse=True)
        return lab.reshape(n, g), marg
    import faiss
    cen = np.load(step_dir(cfg, f"{STEP}/codes_{arm[2:]}") / "centroids.npy")
    index = faiss.IndexFlatL2(cen.shape[1])
    index.add(cen)
    faiss.omp_set_num_threads(ROTATION_THREADS)
    with threadpool_limits(ROTATION_THREADS):
        _, I = assign(index, flat)
        D0, _ = assign(index, emb[:, 0], k=2)
    return I[:, 0].reshape(n, g), D0[:, 1] - D0[:, 0]


def rotation_tables(lab: np.ndarray, marg: np.ndarray, count: np.ndarray, names: list[str], n_bins: int = 10):
    """Per symmetry, the share of tiles keeping the identity label; the share keeping it under all 8 and the mean
    number of distinct labels per tile; the flip rate by decile of the margin; stability by quartile of label count."""
    same = lab[:, 1:] == lab[:, :1]
    per = pd.DataFrame({"comparison": names[1:], "same_label": same.mean(0)})
    flip = ~same.all(1)
    edges = np.quantile(marg, np.linspace(0, 1, n_bins + 1))
    b = np.clip(np.searchsorted(edges, marg, side="right") - 1, 0, n_bins - 1)
    by_margin = pd.DataFrame([{"decile": k + 1, "margin_lo": float(edges[k]), "margin_hi": float(edges[k + 1]),
                               "tiles": int((b == k).sum()), "flip_any": float(flip[b == k].mean())}
                              for k in range(n_bins)])
    q = pd.qcut(count, 4, labels=False, duplicates="drop")
    by_freq = pd.DataFrame([{"quartile": int(k) + 1, "count_lo": int(count[q == k].min()),
                             "count_hi": int(count[q == k].max()), "tiles": int((q == k).sum()),
                             "same_under_all8": float(same.all(1)[q == k].mean())} for k in np.unique(q)])
    summ = {"same_under_all8": float(same.all(1).mean()),
            "distinct_per_tile": float(np.mean([len(np.unique(r)) for r in lab])),
            "same_quarter_turn": float(per.same_label[per.comparison.isin(["r90", "r270"])].mean())}
    return per, by_margin, by_freq, summ


def cmd_rotation(arm: str):
    from slidewas.steps.x17_embed import SYMMETRIES
    cfg = load_config()
    out = out_dir(cfg, f"{STEP}/rotation_{arm}")
    ed = step_dir(cfg, "x17_embed")
    emb = np.load(ed / "emb.npy").astype(np.float32)
    rows = np.load(ed / "rows.npy")
    lab, marg = rotation_labels(cfg, arm, emb)
    ids = arm_ids(cfg, arm)
    stored = ids[rows]
    count = np.bincount(ids)[stored]
    names = [s[0] for s in SYMMETRIES]
    per, by_margin, by_freq, summ = rotation_tables(lab, marg, count, names)
    ident_ok = float((np.unique(np.c_[lab[:, 0], stored], axis=0).shape[0] == len(np.unique(stored))))
    summ.update({"arm": arm, "tiles": len(rows), "identity_matches_stored_partition": bool(ident_ok)})
    for name, t in (("agree.tsv", per), ("margin.tsv", by_margin), ("frequency.tsv", by_freq)):
        t.to_csv(out / name, sep="\t", index=False)
        write_provenance(out / name, [ed / "emb.npy", ed / "rows.npy"], {"step": "X28 rotation", "arm": arm})
    np.save(out / "labels.npy", lab)
    write_provenance(out / "labels.npy", [ed / "emb.npy"], {"step": "X28 rotation", "arm": arm})
    write_json(out / "rotation.json", summ, [ed / "emb.npy", ed / "rows.npy"], {"step": "X28 rotation", "arm": arm})
    print(per.round(3).to_string(index=False))
    print(json.dumps(summ, indent=1))


# ----------------------------------------------------------------------------------------------------- timing
def cmd_timing():
    """Coding time on one thread for TIMING_TILES random tiles (process time), per arm, and the projection to the
    archive of Fig. 1b. pq codes with faiss.ProductQuantizer.compute_codes, k-means by faiss.IndexFlatL2.search."""
    import faiss
    from slidewas.transfer import code_tiles
    faiss.omp_set_num_threads(1)
    cfg = load_config()
    out = out_dir(cfg, f"{STEP}/timing")
    x = np.load(cfg["paths"]["embeddings"], mmap_mode="r")
    rows = np.sort(seeds.rng(TIMING_PURPOSE, cohort=cfg["cohort"]).choice(len(x), TIMING_TILES, replace=False))
    v = np.ascontiguousarray(x[rows], dtype=np.float32)
    cen = np.load(step_dir(cfg, "x4_strings") / "m3" / "centroids.npy").astype(np.float32)
    pq = faiss.ProductQuantizer(v.shape[1], cen.shape[0], 8)
    faiss.copy_array_to_vector(cen.ravel(), pq.centroids)
    stored = np.load(step_dir(cfg, "x4_strings") / "m3" / "codes.npy", mmap_mode="r")[rows]
    recs = []
    t0 = time.process_time()
    codes = code_tiles(pq, v)
    recs.append({"arm": REFERENCE, "cpu_s": time.process_time() - t0, "matches_stored": bool((codes == stored).all())})
    for c in CENTROIDS:
        cen_k = np.load(step_dir(cfg, f"{STEP}/codes_{c}") / "centroids.npy")
        index = faiss.IndexFlatL2(cen_k.shape[1])
        index.add(cen_k)
        t0 = time.process_time()
        _, I = assign(index, v, chunk=5_000)
        cpu = time.process_time() - t0
        stored_k = np.load(step_dir(cfg, f"{STEP}/codes_{c}") / "codes.npy", mmap_mode="r")[rows]
        recs.append({"arm": f"km{c}", "cpu_s": cpu, "matches_stored": float((id_bytes(I[:, 0]) == stored_k).all(1).mean())})
    t = pd.DataFrame(recs)
    t["us_per_tile"] = t.cpu_s / TIMING_TILES * 1e6
    t["archive_cpu_hours"] = t.us_per_tile * 1e-6 * ARCHIVE_TILES / 3600
    t["relative_to_pq"] = t.us_per_tile / float(t.us_per_tile[t.arm == REFERENCE].iloc[0])
    t.to_csv(out / "timing.tsv", sep="\t", index=False)
    write_provenance(out / "timing.tsv", [cfg["paths"]["embeddings_provenance"]],
                     {"step": "X28 timing", "tiles": TIMING_TILES, "archive_tiles": ARCHIVE_TILES, "threads": 1})
    print(t.round(3).to_string(index=False))


# ----------------------------------------------------------------------------------------------------- table
def cmd_table():
    from slidewas.steps import x26_subsample as x26
    cfg = load_config()
    S = step_dir(cfg, STEP)
    out = out_dir(cfg, f"{STEP}/table")
    scores = {a: pd.read_parquet(S / f"traits_{a}" / "scores.parquet") for a in ARMS}
    traits = {a: pd.read_csv(S / f"traits_{a}" / "traits.tsv", sep="\t") for a in ARMS}
    plan = traits[REFERENCE][["run", "kind", "category"]]
    res = Parallel(n_jobs=16)(delayed(x26.change_rows)(r.run, r.kind, {a: scores[a][scores[a].run == r.run] for a in ARMS},
                                                       cfg["cohort"], reference=REFERENCE) for r in plan.itertuples())
    change = pd.DataFrame([row for rows in res for row in rows])
    scan = {a: pd.read_csv(S / f"scan_{a}" / "traits.tsv", sep="\t") for a in ARMS}
    per_trait = pd.concat([scan[a].assign(arm=a) for a in ARMS]).merge(change, on=["arm", "run", "kind"], how="left")
    rows = []
    timing = pd.read_csv(S / "timing" / "timing.tsv", sep="\t").set_index("arm")
    for a in ARMS:
        sm = json.loads((S / f"scan_{a}" / "summary.json").read_text())
        ag = json.loads((S / f"agree_{a}" / "agree.json").read_text())
        ro = json.loads((S / f"rotation_{a}" / "rotation.json").read_text())
        ch = change[change.arm == a]
        rep = sm["binary_replication"]
        row = {"arm": a, "labels_in_use": ag["strings_in_use"], "effective_labels": ag["effective_strings"],
               "labels_tested": sm["strings_tested_any"], "coverage": ag["coverage"],
               **{f"agreement_{r}": ag[f"purity_{r}"] for r in REFEREES},
               "tests": sm["tests"], "threshold": sm["threshold"], "associations": sm["associations"],
               "traits_with_association": sm["traits_with_association"],
               "labels_associated": sm["strings_associated"],
               "replication_same_direction": rep["same_direction"] / max(rep["checked"], 1),
               "replication_checked": rep["checked"],
               "median_change_c": float(ch.change.median()), "traits_lower": int((ch.change_hi < 0).sum()),
               "traits_higher": int((ch.change_lo > 0).sum()),
               "same_label_quarter_turn": ro["same_quarter_turn"], "same_label_all8": ro["same_under_all8"],
               "us_per_tile": float(timing.us_per_tile[a]), "archive_cpu_hours": float(timing.archive_cpu_hours[a])}
        if a != REFERENCE:
            fit = json.loads((S / f"codes_{a[2:]}" / "fit.json").read_text())
            row.update(fit_seconds=fit["fit_seconds"], fit_device=fit.get("device", f"{fit.get('threads')} threads"),
                       code_seconds_all_tiles=fit["code_seconds"], mean_squared_error=fit["mean_squared_error"])
        rows.append(row)
    arms = pd.DataFrame(rows)
    inputs = [S / f"{k}_{a}" / f for a in ARMS for k, f in (("traits", "scores.parquet"), ("scan", "summary.json"),
                                                           ("agree", "agree.json"), ("rotation", "rotation.json"))]
    for name, t in (("arms.tsv", arms), ("change.tsv", change), ("traits.tsv", per_trait)):
        t.to_csv(out / name, sep="\t", index=False)
        write_provenance(out / name, inputs, {"step": "X28 table", "arms": list(ARMS)})
    pd.set_option("display.width", 250)
    print(arms.T.to_string())
    print(per_trait.pivot(index="run", columns="arm", values="associations")[list(ARMS)].to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["codes", "traits", "scan", "agree", "rotation", "timing", "table"])
    ap.add_argument("arg", nargs="?", help="C for codes, ARM otherwise")
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--device", help="codes: fit on this GPU (torch) in place of faiss on the CPU")
    a = ap.parse_args()
    if a.what == "codes":
        if a.arg is None or int(a.arg) not in CENTROIDS:
            raise SystemExit(f"codes needs C, one of {CENTROIDS}.")
        cmd_codes_gpu(int(a.arg), a.device) if a.device else cmd_codes(int(a.arg), a.threads)
    elif a.what in ("timing", "table"):
        {"timing": cmd_timing, "table": cmd_table}[a.what]()
    else:
        if a.arg not in ARMS:
            raise SystemExit(f"{a.what} needs ARM, one of {ARMS}.")
        {"traits": lambda: cmd_traits(a.arg, a.jobs), "scan": lambda: cmd_scan(a.arg, a.jobs),
         "agree": lambda: cmd_agree(a.arg), "rotation": lambda: cmd_rotation(a.arg)}[a.what]()
