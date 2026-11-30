"""Codebook fit size (X26): 3-byte codebooks fitted on 1 to 50 % of the TCGA tiles, scored on the 43 traits.

    $PY -m slidewas.steps.x26_subsample codes PCT                           codebook on PCT % of the tiles, every tile coded
    $PY -m slidewas.steps.x26_subsample traits ARM [--runs R ...] [--jobs N]   out-of-fold score of each trait
    $PY -m slidewas.steps.x26_subsample table [--arms A ...]                 change.tsv: each arm against `full`

PCT is one of PERCENTS. The draws are nested: one random order of all tiles (seed purpose slidewas_x26_sample), and the
PCT % codebook is fitted on its first round(PCT % x n_tiles) tiles with the X4 settings (faiss.ProductQuantizer(768, 3, 8),
niter from the config, every row of the draw used; `transfer.fit_pq`) and a PQ seed per budget (slidewas_x26_pq).

ARM is `full` (the strings of the main analysis, x4_strings/m3, fitted on every tile), `seed2` (a second seed on every
tile, x15_seed2), `x24` (CONCH v1.5 fitted on another random 400,000 tiles, x24_encoder/conch_v15), or pPCT.

The traits are the 43 of the phenome-wide scan (`x13_runs.runs`): 11 Aim 1 runs and 32 PheWAS labels (x12_labels, on
their tested patients). The score of a trait is the X10 association score on each of the 5 outer folds: the scan on the
three training folds, the p threshold chosen on the inner-validation fold (mean over the folds), and on the test fold the
sum of effect x share over the strings below it. Binary traits use the X2 fold (y ~ site + share against y ~ site,
logistic likelihood ratio; the scan of `x2_codeword_swas.run_fold`), so `full` gives the AUROC of x10_tasks.
Continuous traits use y ~ site + share by least squares with y Blom-transformed on the training patients (t test);
survival traits a Cox model of the share stratified by site (Breslow ties; likelihood ratio). The effect is the slope or
the log hazard ratio per unit share.

The metric is Harrell's C on the pooled test folds, which is the AUROC for a binary trait. Continuous: the share of
patient pairs with different values that the score orders the same way. Survival: the share of comparable pairs (the
shorter time is an event) in which the shorter time has the higher score. Ties in score count one half.

table: per trait and arm, C with its 95 % patient-bootstrap interval, the change from `full` with its paired 95 %
interval (2,000 resamples, the same resamples for every arm), and whether C falls below the lower end of the interval of
`full` (the X15 rule).

`x28_kmeans` scores its arms with `trait_list`, `score_traits` and `change_rows` from this module.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats as st
from sklearn.metrics import roc_auc_score

from aim1 import seeds
from slidewas import spa
from slidewas.data import Cohort, load_cohort
from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance
from slidewas.referee import effective_strings
from slidewas.stats import logistic_scan_site
from slidewas.steps import x2_codeword_swas as x2
from slidewas.steps import x10_tasks
from slidewas.steps.x13_runs import DUPLICATES, runs as phenome_runs
from slidewas.words import tile_strings

STEP = "x26_subsample"
PERCENTS = (1, 5, 10, 20, 50)
M, NBITS, THREADS = 3, 8, 24
SAMPLE_PURPOSE, PQ_PURPOSE, BOOT_PURPOSE = "slidewas_x26_sample", "slidewas_x26_pq", "slidewas_x26_bootstrap"
REFERENCE = "full"
ARMS = (REFERENCE, "seed2", "x24", *(f"p{p}" for p in PERCENTS))
N_BOOT = 2000


# --- codebooks ---------------------------------------------------------------------------------------------------------

def draw(n: int, pct: int, cohort: str) -> np.ndarray:
    """The sorted tile rows of the PCT % draw: the first round(PCT % x n) of one random order (nested over PCT)."""
    order = seeds.rng(SAMPLE_PURPOSE, cohort=cohort).permutation(n)
    return np.sort(order[:int(round(pct / 100 * n))])


def cmd_codes(pct: int):
    import faiss
    from slidewas.steps.x24_encoder import coverage
    from slidewas.transfer import code_tiles, fit_pq
    faiss.omp_set_num_threads(THREADS)
    cfg = load_config()
    out = out_dir(cfg, f"{STEP}/codes_p{pct}")
    co = load_cohort(cfg)
    x = np.load(cfg["paths"]["embeddings"], mmap_mode="r")
    if len(x) != len(co.tile_patient):
        raise ValueError(f"{len(x)} embeddings for {len(co.tile_patient)} tiles.")
    rows = draw(len(x), pct, cfg["cohort"])
    seed = seeds.seed(PQ_PURPOSE, cohort=cfg["cohort"], budget=seeds.budget(fraction=pct / 100))
    t0 = time.time()
    fit = np.ascontiguousarray(x[rows], dtype=np.float32)
    t_read = time.time() - t0
    pq = fit_pq(fit, M, NBITS, seed, cfg["pq"]["niter"])
    t_fit = time.time() - t0 - t_read
    del fit
    codes = code_tiles(pq, x)
    ids, _ = tile_strings(codes)
    info = {"percent": pct, "n_fit": len(rows), "n_tiles": len(x), "M": M, "nbits": NBITS, "seed": seed,
            "read_seconds": round(t_read), "fit_seconds": round(t_fit), "seconds": round(time.time() - t0),
            "faiss": faiss.__version__, "strings": int(ids.max()) + 1, "effective_strings": effective_strings(ids),
            "coverage": coverage(ids, co, cfg)}
    np.save(out / "codes.npy", codes)
    write_provenance(out / "codes.npy", [cfg["paths"]["embeddings_provenance"]], info)
    np.save(out / "centroids.npy", faiss.vector_to_array(pq.centroids).reshape(M, 2 ** NBITS, -1))
    write_provenance(out / "centroids.npy", [cfg["paths"]["embeddings_provenance"]], info)
    write_json(out / "fit.json", info, [cfg["paths"]["embeddings_provenance"]], {"step": "X26 codes"})
    print(json.dumps(info, indent=2), flush=True)


def arm_codes(cfg: dict, arm: str) -> Path | None:
    """The codes array of an arm (n_tiles x 3 uint8, packed order); None for `full` (x4_strings, read by `shares`)."""
    if arm == REFERENCE:
        return None
    if arm == "seed2":
        return step_dir(cfg, "x15_seed2") / "codes_tcga_seed2.npy"
    if arm == "x24":
        return step_dir(cfg, "x24_encoder") / "conch_v15" / "codes.npy"
    if arm.startswith("p") and int(arm[1:]) in PERCENTS:
        return step_dir(cfg, f"{STEP}/codes_p{int(arm[1:])}") / "codes.npy"
    raise ValueError(f"unknown arm {arm!r}: one of {ARMS}")


# --- scans of one training set -----------------------------------------------------------------------------------------

def linear_scan_site(X: np.ndarray, y: np.ndarray, site: np.ndarray) -> dict:
    """For each column x of X: y ~ site + x by least squares, with y Blom-transformed. Slope (per unit of x) and the
    two-sided t-test p on n - S - 1 df (S sites). A column constant within every site gets slope 0, p 1, not converged."""
    sidx = spa.site_codes(site)
    n, S = len(y), int(sidx.max()) + 1
    g = spa.blom(np.asarray(y, dtype=np.float64))
    ry = spa.centre(g[:, None], sidx)[:, 0]
    RX = spa.centre(np.asarray(X, dtype=np.float64), sidx)
    sxx, sxy = (RX * RX).sum(0), RX.T @ ry
    ok = sxx > 1e-12 * np.maximum((np.asarray(X) ** 2).sum(0), 1e-300)
    slope = np.where(ok, sxy / np.where(ok, sxx, 1.0), 0.0)
    df = n - S - 1
    rss = np.maximum((ry * ry).sum() - slope * sxy, 0.0)
    se = np.sqrt(rss / max(df, 1) / np.where(ok, sxx, 1.0))
    p = np.where(ok & (se > 0), 2 * st.t.sf(np.abs(slope / np.where(se > 0, se, 1.0)), max(df, 1)), 1.0)
    return {"slope": slope, "p": np.nan_to_num(p, nan=1.0), "converged": ok & (df > 0)}


def _risk_bounds(time: np.ndarray, sidx: np.ndarray):
    """Rows sorted by site, then time descending; for each sorted row, the first row of its site and the last row of its
    site whose time is at least its time (the end of its risk set, ties included)."""
    order = np.lexsort((-time, sidx))
    t, s = time[order], sidx[order]
    start, end = np.empty(len(t), dtype=np.int64), np.empty(len(t), dtype=np.int64)
    bounds = np.flatnonzero(np.r_[True, s[1:] != s[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        start[a:b] = a
        end[a:b] = a + np.searchsorted(-t[a:b], -t[a:b], side="right") - 1
    return order, start, end


def cox_scan_site(X: np.ndarray, time: np.ndarray, event: np.ndarray, site: np.ndarray, max_iter: int = 50,
                  tol: float = 1e-8, max_step: float = 5.0) -> dict:
    """For each column x of X: the Cox model of x stratified by site (Breslow ties) against no x, by likelihood ratio
    (1 df). Newton on all columns at once, with x standardised. Slope: log hazard ratio per unit of x."""
    X = np.asarray(X, dtype=np.float64)
    W = X.shape[1]
    out = {"slope": np.zeros(W), "p": np.ones(W), "converged": np.zeros(W, dtype=bool)}
    event = np.asarray(event) > 0
    if W == 0 or not event.any():
        return out
    order, start, end = _risk_bounds(np.asarray(time, dtype=np.float64), spa.site_codes(site))
    X, d = X[order], event[order]
    mu, sd = X.mean(0), X.std(0)
    ok = sd > 0
    Z = (X - mu) / np.where(ok, sd, 1.0)
    ev = np.flatnonzero(d)
    s_ev, e_ev = start[ev], end[ev]

    def risk_sums(A):
        """Sum of the rows of A over each event's risk set."""
        C = np.cumsum(A, axis=0)
        return C[e_ev] - np.where((s_ev > 0)[:, None], C[np.maximum(s_ev - 1, 0)], 0.0)

    def loglik(beta):
        eta = Z * beta
        m = eta.max(0)
        E = np.exp(eta - m)
        return (eta[ev] - np.log(risk_sums(E)) - m).sum(0), E

    ll0 = float(-np.log((e_ev - s_ev + 1).astype(np.float64)).sum())
    beta = np.zeros(W)
    conv = np.zeros(W, dtype=bool)
    for _ in range(max_iter):
        eta = Z * beta
        E = np.exp(eta - eta.max(0))
        S0, S1, S2 = risk_sums(E), risk_sums(E * Z), risk_sums(E * Z * Z)
        r1 = S1 / S0
        grad = (Z[ev] - r1).sum(0)
        info = (S2 / S0 - r1 * r1).sum(0)
        db = np.where(info > 0, np.clip(grad / np.where(info > 0, info, 1.0), -max_step, max_step), 0.0)
        beta = beta + db
        conv = (np.abs(db) < tol) & (info > 0)
        if conv.all():
            break
    ll1, _ = loglik(beta)
    out["slope"] = np.where(ok, beta / np.where(ok, sd, 1.0), 0.0)
    out["p"] = np.nan_to_num(np.where(ok, st.chi2.sf(np.maximum(2 * (ll1 - ll0), 0.0), 1), 1.0), nan=1.0)
    out["converged"] = conv & ok & np.isfinite(beta)
    return out


# --- concordance -------------------------------------------------------------------------------------------------------

def harrell_c(kind: str, y: np.ndarray, s: np.ndarray, event: np.ndarray | None = None) -> float:
    """Harrell's C of score s: the AUROC (binary), the pairs with different y ordered as s orders them (continuous), or
    the comparable pairs (the shorter time an event) in which the shorter time has the higher s (survival). Ties in s
    count one half."""
    y, s = np.asarray(y, dtype=np.float64), np.asarray(s, dtype=np.float64)
    if kind == "binary":
        return float(roc_auc_score(y.astype(int), s))
    comp = y[:, None] < y[None, :]
    if kind == "continuous":
        right = s[:, None] < s[None, :]
    elif kind == "survival":
        comp &= (np.asarray(event) > 0)[:, None]
        right = s[:, None] > s[None, :]
    else:
        raise ValueError(f"unknown kind {kind!r}")
    tie = s[:, None] == s[None, :]
    n = comp.sum()
    return float(((right & comp).sum() + 0.5 * (tie & comp).sum()) / n) if n else np.nan


def defined(kind: str, y: np.ndarray, event: np.ndarray | None = None) -> bool:
    """Whether C is defined on a resample."""
    if kind == "survival":
        return bool((np.asarray(event) > 0).any() and np.unique(y).size > 1)
    return np.unique(y).size > 1


# --- traits ------------------------------------------------------------------------------------------------------------

def trait_list(cfg: dict) -> pd.DataFrame:
    """The 43 traits of the phenome-wide scan: run, kind, category."""
    tab = phenome_runs(cfg)[["run", "kind", "category"]]
    if len(tab) != 43:
        raise ValueError(f"{len(tab)} traits; the phenome-wide scan has 43.")
    return tab.reset_index(drop=True)


def trait_cohort(cfg: dict, base: Cohort, labels: pd.DataFrame, run: str, kind: str):
    """(Cohort with y = the trait on its tested patients and NaN elsewhere, event or None). The tiles are left out
    (the folds need the patients only). Aim 1 runs: `x10_tasks.cohort_for`; PheWAS labels: x12_labels."""
    light = lambda p: Cohort(patients=p, tile_patient=np.zeros(0, dtype=np.int32), n_tiles=base.n_tiles)
    if run in x10_tasks.names():
        co = x10_tasks.cohort_for(cfg, run)
        if not (co.patients.patient_id.to_numpy() == base.patients.patient_id.to_numpy()).all():
            raise ValueError(f"{run}: the patients differ from the base cohort's.")
        return light(co.patients[["patient_id", "site", "outer_fold", "y"]].copy()), None
    lab = base.patients[["patient_id", "site", "outer_fold"]].merge(
        labels, on="patient_id", how="left", validate="one_to_one", suffixes=("", "_lab"))
    tested = lab[f"{run}_tested"].fillna(False).to_numpy(dtype=bool)
    if (lab.site[tested] != lab.site_lab[tested]).any() or (lab.outer_fold[tested] != lab.outer_fold_lab[tested]).any():
        raise ValueError(f"{run}: site or fold of x12_labels differs from the folds file.")
    value = lab[f"{run}_time" if kind == "survival" else run].to_numpy(dtype=np.float64)
    y = np.where(tested, value, np.nan)
    if np.isnan(y[tested]).any():
        raise ValueError(f"{run}: a tested patient has no value.")
    patients = base.patients[["patient_id", "site", "outer_fold"]].assign(y=y)
    event = lab[f"{run}_event"].to_numpy(dtype=np.float64) if kind == "survival" else None
    return light(patients), event


def fold_scan(cfg: dict, co: Cohort, event, H: np.ndarray, k: int, kind: str):
    """The training scan of outer fold k (idx, slope, p, converged) and the inner-validation C per p threshold (NaN
    where C is undefined on the validation fold, e.g. a fold without tested patients). Binary: the scan of
    `x2_codeword_swas.run_fold` (its site control, replication and null do not enter the score and are left out)."""
    sc, nf, thresholds = cfg["scan"], cfg["n_folds"], cfg["score"]["p_thresholds"]
    y, site = co.patients.y.to_numpy(), co.patients.site.to_numpy()
    tr, va = np.flatnonzero(co.train_mask(k, nf)), np.flatnonzero(co.val_mask(k, nf))
    idx = np.flatnonzero((H[tr] > 0).sum(0) >= sc["min_carriers"])
    X = H[np.ix_(tr, idx)]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if kind == "binary":
            fit = logistic_scan_site(X, y[tr].astype(int), site[tr], sc["max_iter"], sc["tol"])
        elif kind == "continuous":
            fit = linear_scan_site(X, y[tr], site[tr])
        else:
            fit = cox_scan_site(X, y[tr], event[tr], site[tr], sc["max_iter"], sc["tol"])
    scan = pd.DataFrame({"fold": k, "idx": idx, "slope": fit["slope"], "p": fit["p"], "converged": fit["converged"]})
    ev = None if event is None else event[va]
    ok = defined(kind, y[va], ev)
    val = pd.DataFrame([{"fold": k, "p_threshold": t,
                         "val_c": harrell_c(kind, y[va], x2.score(H, va, scan, t), ev) if ok else np.nan}
                        for t in thresholds])
    return scan, val


def trait_scores(cfg: dict, co: Cohort, event, H: np.ndarray, kind: str, run: str, folds: list) -> tuple:
    """Scores of the pooled test folds and the trait's row of traits.tsv, from its fold scans."""
    val = pd.concat([f[1] for f in folds], ignore_index=True)
    mv = val.groupby("p_threshold").val_c.mean()
    t_star = float(mv.idxmax())
    parts, selected = [], []
    for k, (scan, _) in enumerate(folds):
        te = np.flatnonzero(co.test_mask(k))
        selected.append(int(((scan.p < t_star) & scan.converged).sum()))
        parts.append(pd.DataFrame({"run": run, "patient_id": co.patients.patient_id.to_numpy()[te], "fold": k,
                                   "y": co.patients.y.to_numpy()[te],
                                   "event": np.nan if event is None else event[te],
                                   "score": x2.score(H, te, scan, t_star)}))
    sc = pd.concat(parts, ignore_index=True)
    ev = None if event is None else sc.event.to_numpy()
    row = {"run": run, "kind": kind, "n": len(sc), "events": np.nan if event is None else int((sc.event > 0).sum()),
           "p_threshold": t_star, "mean_val_c": float(mv.max()), "c": harrell_c(kind, sc.y.to_numpy(), sc.score.to_numpy(), ev),
           "strings_tested": float(np.mean([len(f[0]) for f in folds])), "strings_selected": float(np.mean(selected)),
           "val_by_threshold": json.dumps({f"{t:g}": float(v) for t, v in mv.items()})}
    return sc, row


def cmd_traits(arm: str, only=None, jobs: int = 40):
    cfg = load_config()
    out = out_dir(cfg, f"{STEP}/traits_{arm}" if only is None else f"{STEP}/traits_{arm}_partial")
    score_traits(cfg, arm_codes(cfg, arm), out, arm, only, jobs, "X26 traits")


def score_traits(cfg: dict, codes_path: Path | None, out: Path, arm: str, only=None, jobs: int = 40,
                 step: str = "X26 traits"):
    """The out-of-fold score of each of the 43 traits on the strings of `codes_path` (None: x4_strings), written to
    out/scores.parquet and out/traits.tsv."""
    base = load_cohort(cfg)
    H, inputs = x10_tasks.shares(cfg, base, None if codes_path is None else np.load(codes_path))
    if codes_path is not None:
        inputs = [codes_path]
    plan = trait_list(cfg)
    if only:
        plan = plan[plan.run.isin(only)].reset_index(drop=True)
    labels_path = step_dir(cfg, "x12_labels") / "labels.parquet"
    labels = pd.read_parquet(labels_path)
    data = {r.run: trait_cohort(cfg, base, labels, r.run, r.kind) for r in plan.itertuples()}
    t0 = time.time()
    tasks = [(r.run, r.kind, k) for r in plan.itertuples() for k in range(cfg["n_folds"])]
    res = Parallel(n_jobs=jobs, verbose=5)(delayed(fold_scan)(cfg, data[run][0], data[run][1], H, k, kind)
                                           for run, kind, k in tasks)
    by_run = {}
    for (run, _, k), r in zip(tasks, res):
        by_run.setdefault(run, [None] * cfg["n_folds"])[k] = r
    scores, rows = [], []
    for r in plan.itertuples():
        sc, row = trait_scores(cfg, data[r.run][0], data[r.run][1], H, r.kind, r.run, by_run[r.run])
        scores.append(sc)
        rows.append({**row, "category": r.category})
    scores = pd.concat(scores, ignore_index=True)
    tab = pd.DataFrame(rows)
    extra = {"step": step, "arm": arm, "strings": int(H.shape[1]), "seconds": round(time.time() - t0),
             "runs": list(plan.run)}
    scores.to_parquet(out / "scores.parquet", index=False)
    write_provenance(out / "scores.parquet", [*inputs, labels_path], extra)
    tab.to_csv(out / "traits.tsv", sep="\t", index=False)
    write_provenance(out / "traits.tsv", [out / "scores.parquet"], extra)
    pd.set_option("display.width", 250)
    print(tab.drop(columns="val_by_threshold").round(4).to_string(index=False))
    print(f"{arm}: {H.shape[1]} strings, {time.time() - t0:.0f} s", flush=True)


# --- table -------------------------------------------------------------------------------------------------------------

def resamples(kind: str, y: np.ndarray, event, n: int, rng: np.random.Generator) -> list:
    """n patient resamples on which C is defined."""
    out = []
    while len(out) < n:
        idx = rng.integers(0, len(y), len(y))
        if defined(kind, y[idx], None if event is None else event[idx]):
            out.append(idx)
    return out


def change_rows(run: str, kind: str, arms: dict, cohort: str, n_boot: int = N_BOOT,
                reference: str = REFERENCE) -> list[dict]:
    """One row per arm: C, its interval, and the paired change from the reference arm on the same resamples.
    arms: {arm: scores of the trait (patient_id, y, event, score)}, the reference first."""
    ref = arms[reference].sort_values("patient_id").reset_index(drop=True)
    y = ref.y.to_numpy()
    event = ref.event.to_numpy() if kind == "survival" else None
    draws = resamples(kind, y, event, n_boot, seeds.rng(BOOT_PURPOSE, cohort=cohort, arm=run))

    def c_of(s, idx=None):
        if idx is None:
            return harrell_c(kind, y, s, event)
        return harrell_c(kind, y[idx], s[idx], None if event is None else event[idx])

    s_ref = ref.score.to_numpy()
    b_ref = np.array([c_of(s_ref, i) for i in draws])
    c_ref = c_of(s_ref)
    lo_ref = float(np.quantile(b_ref, 0.025))
    rows = []
    for arm, sc in arms.items():
        sc = sc.sort_values("patient_id").reset_index(drop=True)
        if not (sc.patient_id.to_numpy() == ref.patient_id.to_numpy()).all() or not np.allclose(sc.y, ref.y, equal_nan=True):
            raise ValueError(f"{run}: {arm} scores other patients or labels than {reference}.")
        s = sc.score.to_numpy()
        b = b_ref if arm == reference else np.array([c_of(s, i) for i in draws])
        c, d = c_of(s), b - b_ref
        rows.append({"arm": arm, "run": run, "kind": kind, "n": len(y), "c": c,
                     "c_lo": float(np.quantile(b, 0.025)), "c_hi": float(np.quantile(b, 0.975)),
                     "change": c - c_ref, "change_lo": float(np.quantile(d, 0.025)),
                     "change_hi": float(np.quantile(d, 0.975)), "below_reference_lo": bool(c < lo_ref)})
    return rows


def arm_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per arm: the median and range of the change, and the traits whose paired interval excludes 0 or whose C falls
    below the reference's interval."""
    g = df.groupby("arm", sort=False)
    return pd.DataFrame({"traits": g.size(), "median_change": g.change.median(), "mean_change": g.change.mean(),
                         "min_change": g.change.min(), "max_change": g.change.max(),
                         "lower": g.apply(lambda t: int((t.change_hi < 0).sum())),
                         "higher": g.apply(lambda t: int((t.change_lo > 0).sum())),
                         "below_reference_lo": g.below_reference_lo.sum()}).reset_index()


def reference_check(cfg: dict, ref_traits: pd.DataFrame) -> pd.DataFrame:
    """C of `full` against the AUROC of x10_tasks for the Aim 1 runs among the 43 traits (same patients, so the same
    value). T2, T3 and T11 are scanned as ER_ihc, PR_ihc and pN_positive on the PheWAS tested patients (ER_ihc: 987 of
    T2's 1,011), so their C differs from x10_tasks and they are left out."""
    rows = []
    c = ref_traits.set_index("run").c
    for run in x10_tasks.names():
        if run in DUPLICATES:
            continue
        a = json.loads((step_dir(cfg, "x10_tasks") / run / "summary.json").read_text())["association_score"]["auroc"]
        rows.append({"run": run, "auroc_x10": a, "c_full": float(c[run]), "diff": float(c[run]) - a})
    return pd.DataFrame(rows)


def codebook_rows(cfg: dict, arms) -> pd.DataFrame:
    """Fit size, strings, effective strings and coverage of each arm's codebook (where recorded)."""
    rows = []
    for arm in arms:
        if arm.startswith("p"):
            f = json.loads((step_dir(cfg, f"{STEP}/codes_{arm}") / "fit.json").read_text())
            rows.append({"arm": arm, "n_fit": f["n_fit"], "strings": f["strings"],
                         "effective_strings": f["effective_strings"], "coverage": f["coverage"]})
        elif arm == "x24":
            f = json.loads((step_dir(cfg, "x24_encoder") / "conch_v15" / "fit.json").read_text())
            rows.append({"arm": arm, "n_fit": f["n_fit"], "strings": f["strings"],
                         "effective_strings": f["effective_strings"], "coverage": f["coverage"]})
        else:
            rows.append({"arm": arm, "n_fit": cfg["n_tiles"]})
    return pd.DataFrame(rows)


def cmd_table(arms=None, jobs: int = 16):
    cfg = load_config()
    S = step_dir(cfg, STEP)
    arms = [a for a in (arms or ARMS) if (S / f"traits_{a}").is_dir()]
    if REFERENCE not in arms:
        raise SystemExit(f"traits_{REFERENCE} is missing.")
    arms = [REFERENCE, *[a for a in arms if a != REFERENCE]]
    out = out_dir(cfg, f"{STEP}/change")
    scores = {a: pd.read_parquet(S / f"traits_{a}" / "scores.parquet") for a in arms}
    traits = {a: pd.read_csv(S / f"traits_{a}" / "traits.tsv", sep="\t") for a in arms}
    plan = traits[REFERENCE][["run", "kind", "category"]]
    for a in arms:
        if set(traits[a].run) != set(plan.run):
            raise ValueError(f"{a} scores other traits than {REFERENCE}.")
    res = Parallel(n_jobs=jobs, verbose=5)(
        delayed(change_rows)(r.run, r.kind, {a: scores[a][scores[a].run == r.run] for a in arms}, cfg["cohort"])
        for r in plan.itertuples())
    df = pd.DataFrame([row for rows in res for row in rows]).merge(plan[["run", "category"]], on="run")
    extra = pd.concat([traits[a].assign(arm=a)[["arm", "run", "p_threshold", "strings_tested", "strings_selected"]]
                       for a in arms])
    df = df.merge(extra, on=["arm", "run"], how="left")
    summ = arm_summary(df).merge(codebook_rows(cfg, arms), on="arm", how="left")
    check = reference_check(cfg, traits[REFERENCE])
    inputs = [S / f"traits_{a}" / "scores.parquet" for a in arms]
    meta = {"step": "X26 table", "arms": arms, "n_boot": N_BOOT, "bootstrap_purpose": BOOT_PURPOSE}
    for name, tab in (("change.tsv", df), ("arms.tsv", summ), ("reference_check.tsv", check)):
        tab.to_csv(out / name, sep="\t", index=False)
        write_provenance(out / name, inputs, meta)
    pd.set_option("display.width", 250)
    print(check.round(4).to_string(index=False))
    print(summ.round(4).to_string(index=False))
    wide = df.pivot(index="run", columns="arm", values="change")[arms[1:]].loc[plan.run]
    print(wide.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["codes", "traits", "table"])
    ap.add_argument("arg", nargs="?", help="PCT for codes, ARM for traits")
    ap.add_argument("--runs", nargs="+", help="traits: only these traits (writes traits_<ARM>_partial)")
    ap.add_argument("--arms", nargs="+", help="table: these arms (default: every arm with a traits directory)")
    ap.add_argument("--jobs", type=int, default=40)
    a = ap.parse_args()
    if a.what == "codes":
        if a.arg is None or int(a.arg) not in PERCENTS:
            raise SystemExit(f"codes needs PCT, one of {PERCENTS}.")
        cmd_codes(int(a.arg))
    elif a.what == "traits":
        if a.arg not in ARMS:
            raise SystemExit(f"traits needs ARM, one of {ARMS}.")
        cmd_traits(a.arg, a.runs, a.jobs)
    else:
        cmd_table(a.arms, min(a.jobs, 16))
