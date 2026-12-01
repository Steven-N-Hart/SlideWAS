"""X30: a vocabulary and analysis in the manner of Histomorphological Phenotype Learning (HPL; Claudio Quiros et al.,
Nat Commun 15:4596, 2024), against the 3-byte strings.

HPL groups tiles into a few dozen clusters (Leiden on a nearest-neighbour graph of a tile sample), describes each
patient by their share of tiles in each cluster, and relates the centred log-ratio of those shares to traits by
Spearman correlation over all patients, with Benjamini-Hochberg control. Site enters only the choice of the number of
clusters. This step rebuilds that pipeline on the CONCH v1.5 embeddings, so that the encoder is the same as for the
strings, and reads the clusters in two ways: HPL's statistics, and the SlideWAS scan.

CLUSTERS (`codes`)
  200,000 tiles drawn at random (slidewas_x30_sample); their K = 250 nearest neighbours (squared L2, faiss flat)
  give an unweighted, undirected graph; Leiden (RBConfiguration, the modularity of HPL's Equation 3 with resolution
  gamma, seed slidewas_x30_leiden) is run on a grid of gamma, and the gamma whose cluster count is nearest HPL's 46 is
  kept. HPL picks gamma by the elbow of a compactness-institution score, which has no fixed rule, so the count is
  matched instead; the average institution presence (HPL Equation 5) of every gamma is recorded. Every other tile
  takes the majority cluster of its K nearest sampled tiles, as HPL assigns new tiles. HPL's first pass, which
  removes background and artefact clusters, is left out, since the Trident tiles are already tissue.
HPL STATISTICS (`hpl`)
  Shares over each patient's tiles, multiplicative replacement of zeros (delta 1 / C^2) and the centred log-ratio
  (HPL Equations 7-8). For each binary or continuous trait of the 43 (survival traits are left out: HPL uses Cox
  models for them), the Spearman correlation of each cluster with the trait over its tested patients, all sites
  pooled, two-sided t p. Benjamini-Hochberg 5 % within the trait and over all tests. Null: 20 scans per trait with the
  label permuted within site, and 20 with it permuted over all tested patients, each read by HPL's test (any BH call
  within the trait) and by the SlideWAS rule on the same clusters (any Bonferroni call within the trait). Under a
  global null BH controls the chance of any call at 5 %. Replication of binary traits in unseen sites as
  `x22_expression.replicate`, with Spearman and BH in place of the saddlepoint and Bonferroni.
SLIDEWAS ON THE CLUSTERS (`scan`, `traits`, `agree`)
  The 43-trait scan, phenome-wide line and replication of `x28_kmeans.scan_ids`; the out-of-fold score of
  `x26_subsample.score_traits`; coverage and agreement of GigaPath and Virchow2 (`transfer.evaluate_codes`).

igraph 1.0.0 and leidenalg 0.12.0 are needed for `codes` only and are not in requirements.lock:

    pip install igraph==1.0.0 leidenalg==0.12.0
    $PY -m slidewas.steps.x30_hpl codes
    $PY -m slidewas.steps.x30_hpl hpl [--jobs N]
    $PY -m slidewas.steps.x30_hpl scan [--jobs N]
    $PY -m slidewas.steps.x30_hpl traits [--jobs N]
    $PY -m slidewas.steps.x30_hpl agree
    $PY -m slidewas.steps.x30_hpl table          the HPL clusters beside the strings (x28_kmeans arm pq)

Outputs: $S/x30_hpl/{codes, hpl, scan, traits, agree, table}.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats as st
from threadpoolctl import threadpool_limits

from aim1 import seeds
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance

STEP = "x30_hpl"
N_SAMPLE, K = 200_000, 250
HPL_CLUSTERS = 46                              # HPL's lung adenocarcinoma atlas
GAMMAS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
N_NULL, FDR = 20, 0.05
THREADS = 96
CHUNK = 100_000


# ----------------------------------------------------------------------------------------------------- HPL pieces
def knn_edges(nbr: np.ndarray) -> np.ndarray:
    """(E, 2) undirected edges i < j of a K-nearest-neighbour table (n, K), each edge once, self pairs dropped."""
    n, k = nbr.shape
    a = np.repeat(np.arange(n), k)
    b = nbr.ravel()
    keep = (b >= 0) & (b != a)
    e = np.sort(np.c_[a[keep], b[keep]], 1)
    return np.unique(e, axis=0)


def majority(labels: np.ndarray, nbr: np.ndarray, n_clusters: int) -> np.ndarray:
    """The most common label among each row's neighbours (ties to the smaller label)."""
    flat = np.repeat(np.arange(len(nbr)), nbr.shape[1]) * n_clusters + labels[nbr].ravel()
    return np.bincount(flat, minlength=len(nbr) * n_clusters).reshape(len(nbr), n_clusters).argmax(1)


def institution_presence(labels: np.ndarray, site: np.ndarray) -> float:
    """HPL Equation 5: the mean over clusters of (relative size) x (share of all institutions present)."""
    n_sites = len(np.unique(site))
    cl, size = np.unique(labels, return_counts=True)
    present = np.array([len(np.unique(site[labels == c])) for c in cl])
    return float(np.mean(size / len(labels) * present / n_sites))


def clr(H: np.ndarray) -> np.ndarray:
    """HPL Equations 7-8: shares closed to 1, zeros replaced by delta = 1 / C^2 (multiplicative replacement), and
    the centred log-ratio."""
    W = H / H.sum(1, keepdims=True)
    c = W.shape[1]
    delta = 1.0 / c ** 2
    zero = W == 0
    R = np.where(zero, delta, W * (1 - delta * zero.sum(1, keepdims=True)))
    L = np.log(R)
    return L - L.mean(1, keepdims=True)


def spearman_cols(X: np.ndarray, y: np.ndarray):
    """Spearman rho of each column of X with y and the two-sided p of scipy.stats.spearmanr (t with n - 2 df)."""
    n = len(y)
    rx = st.rankdata(X, axis=0)
    ry = st.rankdata(y)
    rx = rx - rx.mean(0)
    ry = ry - ry.mean()
    den = np.sqrt((rx ** 2).sum(0) * (ry ** 2).sum())
    rho = np.where(den > 0, (rx * ry[:, None]).sum(0) / np.where(den > 0, den, 1), 0.0)
    rho = np.clip(rho, -1, 1)
    with np.errstate(divide="ignore"):
        t = rho * np.sqrt((n - 2) / np.maximum(1 - rho ** 2, 1e-300))
    return rho, 2 * st.t.sf(np.abs(t), n - 2)


def bh(p: np.ndarray, q: float = FDR) -> np.ndarray:
    """Benjamini-Hochberg calls at level q."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    if not m:
        return np.zeros(0, dtype=bool)
    o = np.argsort(p)
    ok = p[o] <= q * np.arange(1, m + 1) / m
    calls = np.zeros(m, dtype=bool)
    if ok.any():
        calls[o[:np.flatnonzero(ok).max() + 1]] = True
    return calls


# ----------------------------------------------------------------------------------------------------- codes
def knn(index, x: np.ndarray, k: int, chunk: int = CHUNK):
    I = np.empty((len(x), k), dtype=np.int64)
    for a in range(0, len(x), chunk):
        I[a:a + chunk] = index.search(np.ascontiguousarray(x[a:a + chunk], dtype=np.float32), k)[1]
    return I


def cmd_codes():
    import faiss
    import igraph as ig
    import leidenalg as la
    from slidewas.referee import effective_strings
    from slidewas.steps.x24_encoder import coverage
    from slidewas.steps.x28_kmeans import id_bytes
    from slidewas.words import tile_strings
    faiss.omp_set_num_threads(THREADS)
    cfg = load_config()
    out = out_dir(cfg, f"{STEP}/codes")
    co = load_cohort(cfg)
    x = np.load(cfg["paths"]["embeddings"], mmap_mode="r")
    if len(x) != len(co.tile_patient):
        raise ValueError(f"{len(x)} embeddings for {len(co.tile_patient)} tiles.")
    rows = np.sort(seeds.rng("slidewas_x30_sample", cohort=cfg["cohort"]).choice(len(x), N_SAMPLE, replace=False))
    ref = np.ascontiguousarray(x[rows], dtype=np.float32)
    index = faiss.IndexFlatL2(ref.shape[1])
    index.add(ref)
    t0 = time.time()
    with threadpool_limits(THREADS):
        nbr = knn(index, ref, K + 1)                       # each sampled tile finds itself first
    edges = knn_edges(nbr)
    g = ig.Graph(n=N_SAMPLE, edges=edges, directed=False)
    t_graph = time.time() - t0
    tile_site = co.patients.site.to_numpy()[co.tile_patient]
    grid, parts = [], {}
    seed = seeds.seed("slidewas_x30_leiden", cohort=cfg["cohort"]) % (2 ** 31)
    for gamma in GAMMAS:
        t1 = time.time()
        p = la.find_partition(g, la.RBConfigurationVertexPartition, resolution_parameter=gamma, seed=seed)
        lab = np.asarray(p.membership, dtype=np.int64)
        parts[gamma] = lab
        grid.append({"gamma": gamma, "clusters": int(lab.max()) + 1, "quality": float(p.quality()),
                     "modularity": float(g.modularity(lab.tolist())),
                     "institution_presence": institution_presence(lab, tile_site[rows]),
                     "seconds": round(time.time() - t1, 1)})
        print(grid[-1], flush=True)
    grid = pd.DataFrame(grid)
    best = float(grid.loc[(grid.clusters - HPL_CLUSTERS).abs().idxmin(), "gamma"])
    lab = parts[best]
    c = int(lab.max()) + 1
    t2 = time.time()
    ids = np.empty(len(x), dtype=np.int64)
    with threadpool_limits(THREADS):
        for a in range(0, len(x), CHUNK):
            ids[a:a + CHUNK] = majority(lab, knn(index, x[a:a + CHUNK], K), c)
    ids[rows] = lab                                        # sampled tiles keep their Leiden cluster
    t_assign = time.time() - t2
    codes = id_bytes(ids)
    sid, _ = tile_strings(codes)
    info = {"sample": N_SAMPLE, "k": K, "edges": int(len(edges)), "gamma": best, "clusters": c,
            "target_clusters": HPL_CLUSTERS, "leiden_seed": seed, "graph_seconds": round(t_graph),
            "assign_seconds": round(t_assign), "faiss": faiss.__version__, "igraph": ig.__version__,
            "leidenalg": la.version, "effective_strings": effective_strings(sid), "coverage": coverage(sid, co, cfg),
            "institution_presence": float(grid.set_index("gamma").institution_presence[best]),
            "sample_majority_agrees": float((majority(lab, nbr[:, 1:], c) == lab).mean())}
    inputs = [cfg["paths"]["embeddings_provenance"]]
    np.save(out / "codes.npy", codes)
    np.save(out / "sample_rows.npy", rows)
    np.save(out / "sample_labels.npy", lab)
    grid.to_csv(out / "gamma.tsv", sep="\t", index=False)
    for f in ("codes.npy", "sample_rows.npy", "sample_labels.npy", "gamma.tsv"):
        write_provenance(out / f, inputs, info)
    write_json(out / "fit.json", info, inputs, {"step": "X30 codes"})
    print(grid.to_string(index=False))
    print(json.dumps(info, indent=1), flush=True)


def codes_path(cfg: dict):
    return step_dir(cfg, f"{STEP}/codes") / "codes.npy"


def cluster_ids(cfg: dict) -> np.ndarray:
    from slidewas.words import tile_strings
    return tile_strings(np.load(codes_path(cfg)))[0]


# ----------------------------------------------------------------------------------------------------- hpl
def hpl_trait(L, H, site, fold, run, kind, rows, v, yy, cohort):
    """One trait: HPL's Spearman table, its null scans and those of the SlideWAS rule on the same clusters, and the
    replication of a binary trait in unseen sites."""
    from slidewas.permtest import site_ranks
    from slidewas.steps.x12_phewas import ALPHA, MIN_CARRIERS, permuted_index, scan_both
    from slidewas.steps.x20_mutations import N_FOLDS, tested_rows
    from slidewas.steps.x28_kmeans import phenome_calls
    with threadpool_limits(1), np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        y, s = v["y"].astype(float), site[rows]
        X = L[rows]
        rho, p = spearman_cols(X, y)
        tab = pd.DataFrame({"run": run, "idx": np.arange(L.shape[1]), "rho": rho, "p": p, "bh_trait": bh(p)})
        cols = np.flatnonzero((H[rows] > 0).sum(0) >= MIN_CARRIERS)
        Xs = H[np.ix_(rows, cols)]
        R, base = site_ranks(Xs, s), Xs == 0
        m = Xs.shape[1]
        nulls = []
        for scheme in ("site", "global"):
            for d in range(N_NULL):
                rng = seeds.rng(f"slidewas_x30_null_{scheme}", cohort=cohort, arm=run, draw=d)
                idx = permuted_index(s, rng) if scheme == "site" else rng.permutation(len(y))
                yp = y[idx]
                _, pp = spearman_cols(X, yp)
                a, b = scan_both(Xs, R, base, kind, s, {"y": yp})
                t = pd.DataFrame({"p_two_sum": a["p_two"], "p_two_rank": b["p_two"], "z_sum": a["z"], "z_rank": b["z"]})
                nulls.append({"run": run, "kind": kind, "scheme": scheme, "draw": d,
                              "hpl_calls": int(bh(pp).sum()),
                              "slidewas_calls": int(phenome_calls(kind, t, ALPHA / m).sum())})
        rep = []
        if yy is not None:
            for k in range(N_FOLDS):
                train = np.isin(fold, [f for f in range(N_FOLDS) if f not in (k, (k + 1) % N_FOLDS)])
                tr, te = tested_rows(site, yy, train), tested_rows(site, yy, fold == k)
                if min(np.nansum(yy[tr]), np.nansum(1 - yy[tr])) < 5 or len(te) < 3:
                    continue
                r_tr, p_tr = spearman_cols(L[tr], yy[tr])
                hits = np.flatnonzero(bh(p_tr))
                if not len(hits):
                    continue
                r_te, p_te = spearman_cols(L[np.ix_(te, hits)], yy[te])
                same = np.sign(r_te) == np.sign(r_tr[hits])
                rep.append(pd.DataFrame({"run": run, "fold": k, "idx": hits, "rho": r_tr[hits], "test_rho": r_te,
                                         "same_direction": same, "replicated": same & (p_te / 2 < ALPHA)}))
    return tab, nulls, (pd.concat(rep, ignore_index=True) if rep else None)


def cmd_hpl(jobs: int):
    from slidewas.steps.x26_subsample import trait_list
    from slidewas.steps.x28_kmeans import trait_inputs
    from slidewas.words import string_shares
    cfg = load_config()
    out = out_dir(cfg, f"{STEP}/hpl")
    co = load_cohort({**cfg, "task": "T2"})
    labels = pd.read_parquet(step_dir(cfg, "x12_labels") / "labels.parquet")
    if not (co.patients.patient_id.to_numpy() == labels.patient_id.to_numpy()).all():
        raise ValueError("The label table and the cohort list the patients in another order.")
    site, fold = co.patients.site.to_numpy(), co.patients.outer_fold.to_numpy()
    ids = cluster_ids(cfg)
    H, kept = string_shares(ids, co.tile_patient, len(co.patients), 1)
    if len(kept) != ids.max() + 1:
        raise ValueError("A cluster has no tile.")
    L = clr(H)
    plan = trait_list(cfg)
    plan = plan[plan.kind != "survival"].reset_index(drop=True)
    inp = {r.run: trait_inputs(cfg, co, labels, r.run, r.kind) for r in plan.itertuples()}
    t0 = time.time()
    res = Parallel(n_jobs=jobs, verbose=5)(delayed(hpl_trait)(L, H, site, fold, r.run, r.kind, *inp[r.run],
                                                              cfg["cohort"]) for r in plan.itertuples())
    tabs = pd.concat([r[0] for r in res], ignore_index=True)
    tabs["bh_all"] = bh(tabs.p.to_numpy())
    nulls = pd.DataFrame([n for r in res for n in r[1]])
    reps = [r[2] for r in res if r[2] is not None]
    rep = pd.concat(reps, ignore_index=True) if reps else pd.DataFrame()
    per = (tabs.groupby("run").agg(clusters=("idx", "size"), bh_trait=("bh_trait", "sum"), bh_all=("bh_all", "sum"))
           .reset_index().merge(plan, on="run"))
    nsum = (nulls.assign(hpl_any=nulls.hpl_calls > 0, slidewas_any=nulls.slidewas_calls > 0)
            .groupby(["scheme", "kind"])[["hpl_any", "slidewas_any"]].agg(["mean", "sum", "size"]))
    bin_runs = set(plan.run[plan.kind == "binary"])
    summ = {"clusters": int(L.shape[1]), "traits": int(len(plan)), "tests": int(len(tabs)),
            "bh_all_calls": int(tabs.bh_all.sum()), "traits_with_bh_all": int((per.bh_all > 0).sum()),
            "null_any": {f"{s}_{k}": {"hpl": float(nsum.loc[(s, k), ("hpl_any", "mean")]),
                                      "slidewas": float(nsum.loc[(s, k), ("slidewas_any", "mean")]),
                                      "scans": int(nsum.loc[(s, k), ("hpl_any", "size")])}
                         for s, k in nsum.index},
            "replication_binary": {"checked": int(len(rep)), "same_direction": int(rep.same_direction.sum()) if len(rep) else 0,
                                   "p05": int(rep.replicated.sum()) if len(rep) else 0,
                                   "runs": sorted(set(rep.run) & bin_runs) if len(rep) else []},
            "seconds": round(time.time() - t0)}
    inputs = [codes_path(cfg), step_dir(cfg, "x12_labels") / "labels.parquet"]
    tabs.to_parquet(out / "tables.parquet", index=False)
    nulls.to_parquet(out / "null.parquet", index=False)
    per.to_csv(out / "traits.tsv", sep="\t", index=False)
    files = ["tables.parquet", "null.parquet", "traits.tsv"]
    if len(rep):
        rep.to_parquet(out / "replication.parquet", index=False)
        files.append("replication.parquet")
    for f in files:
        write_provenance(out / f, inputs, {"step": "X30 hpl"})
    write_json(out / "summary.json", summ, inputs, {"step": "X30 hpl"})
    pd.set_option("display.width", 250)
    print(per.to_string(index=False))
    print(nsum.to_string())
    print(json.dumps(summ, indent=1))


# ----------------------------------------------------------------------------------------------------- SlideWAS
def cmd_scan(jobs: int):
    from slidewas.steps.x28_kmeans import scan_ids
    cfg = load_config()
    out = out_dir(cfg, f"{STEP}/scan")
    scan_ids(cfg, cluster_ids(cfg), out, "hpl", [codes_path(cfg)], jobs, "X30 scan")


def cmd_traits(jobs: int):
    from slidewas.steps import x26_subsample as x26
    cfg = load_config()
    out = out_dir(cfg, f"{STEP}/traits")
    x26.score_traits(cfg, codes_path(cfg), out, "hpl", None, jobs, "X30 traits")


def cmd_agree():
    from slidewas.steps.x28_kmeans import REFEREES
    from slidewas.transfer import evaluate_codes
    cfg = load_config()
    out = out_dir(cfg, f"{STEP}/agree")
    co = load_cohort(cfg)
    ref_dir = step_dir(cfg, "x8_referees")
    r = evaluate_codes(np.load(codes_path(cfg)), cfg, co, ref_dir, REFEREES)
    keep = {k: v for k, v in r.items() if not k.endswith("by_patient") and "by_patient_" not in k}
    write_json(out / "agree.json", {"arm": "hpl", **keep}, [ref_dir / f"{ref}.npy" for ref in REFEREES] + [codes_path(cfg)],
               {"step": "X30 agree"})
    print(json.dumps(keep, indent=1, default=float))


# ----------------------------------------------------------------------------------------------------- table
def cmd_table():
    from slidewas.steps import x26_subsample as x26
    from slidewas.steps.x28_kmeans import REFEREES, REFERENCE
    cfg = load_config()
    S, K28 = step_dir(cfg, STEP), step_dir(cfg, "x28_kmeans")
    out = out_dir(cfg, f"{STEP}/table")
    src = {"pq": {"scan": K28 / f"scan_{REFERENCE}", "traits": K28 / f"traits_{REFERENCE}", "agree": K28 / f"agree_{REFERENCE}"},
           "hpl": {"scan": S / "scan", "traits": S / "traits", "agree": S / "agree"}}
    scores = {a: pd.read_parquet(d["traits"] / "scores.parquet") for a, d in src.items()}
    plan = pd.read_csv(src["pq"]["traits"] / "traits.tsv", sep="\t")[["run", "kind", "category"]]
    res = Parallel(n_jobs=16)(delayed(x26.change_rows)(r.run, r.kind, {a: scores[a][scores[a].run == r.run] for a in src},
                                                       cfg["cohort"], reference="pq") for r in plan.itertuples())
    change = pd.DataFrame([row for rows in res for row in rows])
    hs = json.loads((S / "hpl" / "summary.json").read_text())
    fit = json.loads((S / "codes" / "fit.json").read_text())
    rows = []
    for a, d in src.items():
        sm = json.loads((d["scan"] / "summary.json").read_text())
        ag = json.loads((d["agree"] / "agree.json").read_text())
        ch = change[change.arm == a]
        rep = sm["binary_replication"]
        rows.append({"arm": a, "labels_in_use": ag["strings_in_use"], "effective_labels": ag["effective_strings"],
                     "coverage": ag["coverage"], **{f"agreement_{r}": ag[f"purity_{r}"] for r in REFEREES},
                     "tests": sm["tests"], "threshold": sm["threshold"], "associations": sm["associations"],
                     "traits_with_association": sm["traits_with_association"], "labels_associated": sm["strings_associated"],
                     "replication_same_direction": rep["same_direction"] / max(rep["checked"], 1),
                     "replication_checked": rep["checked"], "median_change_c": float(ch.change.median()),
                     "traits_lower": int((ch.change_hi < 0).sum()), "traits_higher": int((ch.change_lo > 0).sum())})
    arms = pd.DataFrame(rows)
    null = pd.read_parquet(S / "hpl" / "null.parquet")
    nul = (null.assign(hpl=null.hpl_calls > 0, slidewas=null.slidewas_calls > 0)
           .groupby(["scheme", "kind"])[["hpl", "slidewas"]].agg(["mean", "sum", "size"]))
    nul.columns = ["_".join(c) for c in nul.columns]
    nul = nul.reset_index()
    per_trait = pd.read_csv(S / "hpl" / "traits.tsv", sep="\t").merge(
        pd.read_csv(S / "scan" / "traits.tsv", sep="\t")[["run", "associations"]].rename(
            columns={"associations": "slidewas_phenome"}), on="run", how="right")
    extra = {"step": "X30 table", "gamma": fit["gamma"], "clusters": fit["clusters"],
             "hpl_bh_all_calls": hs["bh_all_calls"], "hpl_replication": hs["replication_binary"]}
    inputs = [d[k] / f for d in src.values() for k, f in (("scan", "summary.json"), ("traits", "scores.parquet"),
                                                         ("agree", "agree.json"))] + [S / "hpl" / "summary.json"]
    for name, t in (("arms.tsv", arms), ("change.tsv", change), ("null.tsv", nul), ("traits.tsv", per_trait)):
        t.to_csv(out / name, sep="\t", index=False)
        write_provenance(out / name, inputs, extra)
    pd.set_option("display.width", 250)
    print(arms.T.to_string())
    print(nul.to_string(index=False))
    print(per_trait.to_string(index=False))
    print(json.dumps(extra, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["codes", "hpl", "scan", "traits", "agree", "table"])
    ap.add_argument("--jobs", type=int, default=24)
    a = ap.parse_args()
    {"codes": cmd_codes, "hpl": lambda: cmd_hpl(a.jobs), "scan": lambda: cmd_scan(a.jobs),
     "traits": lambda: cmd_traits(a.jobs), "agree": cmd_agree, "table": cmd_table}[a.what]()
