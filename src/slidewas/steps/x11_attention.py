"""X11.2: does ABMIL attention vary between runs, and do SlideWAS tile scores?

For the 10 binary tasks: the raw attention of every tile from the 25 A0 ABMIL models (5 folds x 5 seeds, the selected
setting of each fold), and the SlideWAS tile score (-log10 p of the tile's 3-byte string in the X10 scan of each fold).
Within each patient, the Spearman correlation of two tile scores over the tiles whose string is scanned in all 5
folds: (A) seed pairs within a fold, on its test patients (ABMIL only; with the top-10 % overlap); (B) fold pairs, on
all labelled patients (ABMIL, same seed; SlideWAS). Also saved for X11.3: each model's pooled slide embedding, and
the mean raw embedding of each patient.

    $D/envs/aim1/bin/python -m slidewas.steps.x11_attention        (torch lives in the aim1 environment)
"""
import glob
import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from aim1.train.aggregators import build
from slidewas.agree import group_pearson, group_ranks, top_share
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance

TASKS = ["T1", "T2", "T3", "T4", "T6", "T7", "T8", "T9", "T10", "T11"]
SEEDS = range(5)
MIN_TILES = 50
CHUNK = 1 << 18
DEV = "cuda:0"


def model_paths(cfg, task, k):
    """The models of fold k: the setting re-run with seeds 1-4 (the selected one), seeds 0-4."""
    runs = Path(cfg["paths"]["W"]) / "runs" / "v2"
    base = f"{task}__{cfg['encoder']}__abmil__A0__all__none__fold{k}"
    hs = {re.search(r"__(h\d+)\.pt$", f).group(1) for f in glob.glob(str(runs / "models" / f"{base}__seed[1-4]__h*.pt"))}
    if len(hs) != 1:
        raise ValueError(f"{base}: not one selected setting: {hs}")
    h = hs.pop()
    keys = [f"{base}__seed{s}__{h}" for s in SEEDS]
    return [runs / "models" / f"{key}.pt" for key in keys], runs / "attention" / keys[0] / f"{cfg['cohort']}.npy"


def load_model(path):
    saved = torch.load(path, map_location=DEV, weights_only=False)
    sd = saved["state_dict"]
    hidden, dim = sd["fc.0.weight"].shape
    model = build("abmil", dim, sd["head.weight"].shape[0],
                  {"hidden": hidden, "attention": sd["v.weight"].shape[0], "dropout": 0.0}).to(DEV)
    model.load_state_dict(sd)
    return model.eval()


@torch.no_grad()
def attend(model, X, tp, n_patients):
    """Raw attention of every tile, and the pooled embedding (softmax over the patient's tiles) of each patient."""
    n = X.shape[0]
    a = torch.empty(n, device=DEV)
    for i in range(0, n, CHUNK):
        h = model.fc(X[i:i + CHUNK])
        a[i:i + CHUNK] = model.w(torch.tanh(model.v(h)) * torch.sigmoid(model.u(h))).squeeze(-1)
    amax = torch.full((n_patients,), -torch.inf, device=DEV).scatter_reduce(0, tp, a, "amax")
    Z = torch.zeros(n_patients, model.head.in_features, device=DEV)
    den = torch.zeros(n_patients, device=DEV)
    for i in range(0, n, CHUNK):
        h = model.fc(X[i:i + CHUNK])
        e = torch.exp(a[i:i + CHUNK] - amax[tp[i:i + CHUNK]])
        Z.index_add_(0, tp[i:i + CHUNK], e[:, None] * h)
        den.index_add_(0, tp[i:i + CHUNK], e)
    return a.cpu().numpy(), (Z / den[:, None]).cpu().numpy()


def tile_string_idx(cfg):
    """The column (strings.tsv idx) of each tile's 3-byte string; -1 for strings below the carrier bar."""
    src = step_dir(cfg, "x4_strings") / "m3"
    strings = pd.read_csv(src / "strings.tsv", sep="\t")
    sid = np.load(src / "string_id.npy").astype(np.int64)
    lut = np.full(sid.max() + 1, -1, dtype=np.int64)
    lut[strings.string_id.to_numpy()] = strings.idx.to_numpy()
    return lut[sid], len(strings), [src / "strings.tsv", src / "string_id.npy"]


def slidewas_scores(cfg, task, n_strings):
    """-log10 p of each string in the X10 scan of each fold (NaN where not scanned): (5, n_strings)."""
    scan = pd.read_parquet(step_dir(cfg, "x10_tasks") / task / "scan.parquet")
    out = np.full((cfg["n_folds"], n_strings), np.nan)
    for k, g in scan.groupby("fold"):
        out[k, g.idx.to_numpy()] = -np.log10(np.clip(g.p.to_numpy(), 1e-300, 1))
    return out, [step_dir(cfg, "x10_tasks") / task / "scan.parquet"]


def agreement(task, co, att, sw, tile_idx, keep_patients=None):
    """Per-patient agreement rows for one task. att: (5 folds, 5 seeds, tiles); sw: (5 folds, tiles)."""
    mask = (tile_idx >= 0) & ~np.isnan(sw).any(0)
    g_all = co.tile_patient[mask]
    P = len(co.patients)
    enough = np.bincount(g_all, minlength=P) >= MIN_TILES
    labelled = co.labelled() & enough
    fold = co.patients.outer_fold.to_numpy()
    R = {(k, s): group_ranks(att[k, s][mask], g_all) for k in range(5) for s in SEEDS}
    Rsw = {k: group_ranks(sw[k][mask], g_all) for k in range(5)}
    rows = []
    pid = co.patients.patient_id.to_numpy()
    for k in range(5):
        test = labelled & (fold == k)
        for s, t in itertools.combinations(SEEDS, 2):
            rho = group_pearson(R[k, s], R[k, t], g_all, P)
            top = top_share(R[k, s], R[k, t], g_all, P)
            for i in np.flatnonzero(test):
                rows.append((task, "A_seed", "abmil", k, k, s, t, pid[i], rho[i], top[i]))
    for k, l in itertools.combinations(range(5), 2):
        rho_ab = np.nanmean([group_pearson(R[k, s], R[l, s], g_all, P) for s in SEEDS], axis=0)
        rho_sw = group_pearson(Rsw[k], Rsw[l], g_all, P)
        for i in np.flatnonzero(labelled):
            rows.append((task, "B_fold", "abmil", k, l, -1, -1, pid[i], rho_ab[i], np.nan))
            rows.append((task, "B_fold", "slidewas", k, l, -1, -1, pid[i], rho_sw[i], np.nan))
    cols = ["task", "comparison", "method", "fold_a", "fold_b", "seed_a", "seed_b", "patient_id", "rho", "top10"]
    return pd.DataFrame(rows, columns=cols), int(mask.sum())


def classify(m):
    return "stable" if m > 0.95 else ("unstable" if m < 0.80 else "partly stable")


def main():
    cfg = load_config()
    out = out_dir(cfg, "x11_attention")
    co0 = load_cohort({**cfg, "task": "T2"})
    P = len(co0.patients)
    emb = np.load(cfg["paths"]["embeddings"], mmap_mode="r")
    X = torch.empty(emb.shape, dtype=torch.float32, device=DEV)
    for i in range(0, emb.shape[0], 1 << 20):
        X[i:i + (1 << 20)] = torch.from_numpy(np.ascontiguousarray(emb[i:i + (1 << 20)], dtype=np.float32)).to(DEV)
    tp = torch.from_numpy(co0.tile_patient.astype(np.int64)).to(DEV)
    raw = torch.zeros(P, X.shape[1], device=DEV).index_add_(0, tp, X)
    raw = (raw / torch.bincount(tp, minlength=P)[:, None]).cpu().numpy()
    np.save(out / "raw_mean.npy", raw)
    write_provenance(out / "raw_mean.npy", [cfg["paths"]["embeddings_provenance"]],
                     {"step": "X11.2 mean raw embedding per patient", "patients": co0.patients.patient_id.tolist()})
    tile_idx, n_strings, str_inputs = tile_string_idx(cfg)

    summary, checks = [], []
    for task in TASKS:
        co = load_cohort({**cfg, "task": task})
        if not (co.patients.patient_id.to_numpy() == co0.patients.patient_id.to_numpy()).all():
            raise ValueError(f"{task}: the patient order differs.")
        att = np.empty((5, 5, X.shape[0]), dtype=np.float32)
        pooled, inputs = [], []
        for k in range(5):
            paths, stored = model_paths(cfg, task, k)
            inputs += paths
            for s, p in enumerate(paths):
                att[k, s], z = attend(load_model(p), X, tp, P)
                pooled.append(z)
            ref = np.load(stored)
            ok = ~np.isnan(ref)
            checks.append({"task": task, "fold": k, "stored": str(stored), "tiles_compared": int(ok.sum()),
                           "max_abs_diff": float(np.abs(att[k, 0][ok] - ref[ok]).max())})
            print(checks[-1], flush=True)
        np.save(out / f"{task}_pooled.npy", np.stack(pooled).reshape(5, 5, P, -1))
        write_provenance(out / f"{task}_pooled.npy", inputs,
                         {"step": f"X11.2 {task} pooled embeddings (folds x seeds x patients x hidden)"})
        sw, sw_inputs = slidewas_scores(cfg, task, n_strings)
        sw_tiles = np.full((5, X.shape[0]), np.nan)
        sw_tiles[:, tile_idx >= 0] = sw[:, tile_idx[tile_idx >= 0]]
        rows, n_mask = agreement(task, co, att, sw_tiles, tile_idx)
        rows.to_parquet(out / f"{task}_agreement.parquet")
        write_provenance(out / f"{task}_agreement.parquet", inputs + sw_inputs + str_inputs,
                         {"step": f"X11.2 {task} agreement"})
        A = rows[rows.comparison == "A_seed"]
        B = rows[rows.comparison == "B_fold"]
        a_med = A.groupby(["fold_a", "seed_a", "seed_b"]).rho.median()
        a_top = A.groupby(["fold_a", "seed_a", "seed_b"]).top10.median()
        b_med = B.groupby(["method", "fold_a", "fold_b"]).rho.median()
        rec = {"task": task, "tiles_compared": n_mask, "tile_share": n_mask / X.shape[0],
               "A_patients": int(A.patient_id.nunique()), "A_rho_median": float(a_med.mean()),
               "A_rho_min": float(a_med.min()), "A_rho_max": float(a_med.max()), "A_top10_median": float(a_top.mean()),
               "B_patients": int(B.patient_id.nunique()), "B_abmil_rho_median": float(b_med["abmil"].mean()),
               "B_slidewas_rho_median": float(b_med["slidewas"].mean())}
        rec["A_reading"] = classify(rec["A_rho_median"])
        summary.append(rec)
        print(rec, flush=True)

    checks = pd.DataFrame(checks)
    checks.to_csv(out / "check_p10_6.tsv", sep="\t", index=False)
    write_provenance(out / "check_p10_6.tsv", [], {"step": "X11.2 check against the stored attention"})
    summary = pd.DataFrame(summary)
    summary.to_csv(out / "summary.tsv", sep="\t", index=False)
    write_provenance(out / "summary.tsv", [], {"step": "X11.2 summary"})
    write_json(out / "summary.json", {"check_max_abs_diff": float(checks.max_abs_diff.max()),
                                      "check_passes": bool(checks.max_abs_diff.max() < 1e-4),
                                      "readings": summary.A_reading.value_counts().to_dict()}, [],
               {"step": "X11.2 summary"})
    print(checks.to_string(index=False))
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
