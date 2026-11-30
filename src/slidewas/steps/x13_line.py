"""X13.2: the check of the saddlepoint at the phenome-wide line.

For each run whose phenome-wide calls rest on the saddlepoint (binary runs: the share sum; continuous labels: the
share and rank sums), the strings whose saddlepoint p lies within a factor 3 of 0.05 / M (`x13_runs`); at most 20 per
run and sum, drawn at random. T2, T3 and T11 are skipped (they repeat ER by IHC, PR by IHC and pN+). Each string gets
the exact test at B = 4e9 (the same patients, residuals and strings as X12; maxima of the draws not kept). The runs are
split into parts so that two GPUs share them; each part writes `$S/x13_line/part{k}`.

    $D/envs/aim1/bin/python -m slidewas.steps.x13_line --part 0 --parts 2 --device cuda:1
"""
import argparse
import time

import numpy as np
import pandas as pd

from aim1 import seeds
from slidewas import spa
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, step_dir, write_provenance
from slidewas.permtest import general_moments, perm_test, site_ranks
from slidewas.steps.x10_tasks import cohort_for, names as x10_names
from slidewas.steps.x12_phewas import MIN_CARRIERS, columns, label_inputs
from slidewas.steps.x13_runs import band, level, runs, tables
from slidewas.words import string_shares

B, CAP, BATCH = 4_000_000_000, 20, 50_000
SKIP = ("T2", "T3", "T11")
STATS = {"binary": ("sum",), "continuous": ("sum", "rank")}


def selection(cfg, tabs, info, thr) -> pd.DataFrame:
    """The band strings of every checked run and sum, and the ones drawn (seeded, the same in every part)."""
    out = []
    for r in info.itertuples():
        if r.run in SKIP or r.kind not in STATS:
            continue
        t = tabs[r.run]
        for stat in STATS[r.kind]:
            j = np.flatnonzero(band(t[f"p_two_{stat}"].to_numpy(), thr))
            if not len(j):
                continue
            rng = seeds.rng("slidewas_x13_line", cohort=cfg["cohort"], arm=f"{r.run}_{stat}", draw=0)
            pick = np.sort(rng.choice(j, min(CAP, len(j)), replace=False))
            out.append(pd.DataFrame({"run": r.run, "kind": r.kind, "stat": stat, "idx": t.idx.to_numpy()[j],
                                     "drawn": np.isin(j, pick), "z_spa": t[f"z_{stat}"].to_numpy()[j],
                                     "p_spa": t[f"p_two_{stat}"].to_numpy()[j],
                                     "carriers": t.carriers.to_numpy()[j]}))
    return pd.concat(out, ignore_index=True)


def inputs_of(cfg, run, kind, labels, site):
    """The run's tested patients, sites and residual, as in X12 (`x12_phewas.one_run`, `x12_exact`)."""
    if run in x10_names():
        from slidewas.steps import x9_permtest as x9
        co = cohort_for(cfg, run)
        y = co.patients.y.to_numpy()
        rows = x9.tested(y, site, np.flatnonzero(co.labelled()))
        return rows, site[rows], spa.residual_binary(y[rows].astype(float), site[rows])
    rows, v = label_inputs(labels, type("R", (), {"label": run, "kind": kind}))
    s = site[rows]
    return rows, s, spa.residual_binary(v["y"], s) if kind == "binary" else spa.residuals(kind, s, **v)


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--parts", type=int, required=True)
    ap.add_argument("--device", required=True)
    a = ap.parse_args()
    cfg = load_config()
    out = out_dir(cfg, f"x13_line/part{a.part}")
    (out / "runs").mkdir()
    info = runs(cfg)
    tabs = tables(cfg)
    M, thr = level(tabs)
    sel = selection(cfg, tabs, info, thr)
    todo = sorted(sel.run.unique(), key=list(info.run).index)[a.part::a.parts]
    sel[sel.run.isin(todo)].to_csv(out / "selection.tsv", sep="\t", index=False)
    labels = pd.read_parquet(step_dir(cfg, "x12_labels") / "labels.parquet")
    co = load_cohort({**cfg, "task": "T2"})
    src = step_dir(cfg, "x4_strings") / "m3" / "string_id.npy"
    H, _ = string_shares(np.load(src).astype(np.int64), co.tile_patient, len(co.patients), MIN_CARRIERS)
    site = co.patients.site.to_numpy()
    kinds = dict(zip(info.run, info.kind))
    timing = []
    for run in todo:
        rows, s, r = inputs_of(cfg, run, kinds[run], labels, site)
        if not np.array_equal(columns(H, rows), tabs[run].idx.to_numpy()):
            raise ValueError(f"{run}: the strings differ from the X12 table.")
        g = sel[(sel.run == run) & sel.drawn]
        blocks = []
        for stat, h in g.groupby("stat", sort=False):
            X = H[np.ix_(rows, h.idx.to_numpy())]
            blocks.append((h, X if stat == "sum" else site_ranks(X, s)))
        Mx = np.hstack([b for _, b in blocks])
        torch.cuda.synchronize(a.device)
        t0 = time.time()
        res = perm_test(Mx, r, s, B, seeds.seed("slidewas_x13_line_exact", cohort=cfg["cohort"], arm=run, draw=0),
                        device=a.device, batch=BATCH, moments=general_moments, keep_max=False)
        torch.cuda.synchronize(a.device)
        dt = time.time() - t0
        h = pd.concat([b for b, _ in blocks], ignore_index=True)
        h = h.assign(z_exact=res["z"], ge=res["ge"], le=res["le"], B=B)
        dz = float(np.max(np.abs(h.z_exact - h.z_spa)))
        if dz > 1e-9:
            raise ValueError(f"{run}: z differs from the X12 table by {dz:.2e}.")
        h.to_parquet(out / "runs" / f"{run}.parquet", index=False)
        timing.append({"run": run, "kind": kinds[run], "patients": len(rows), "strings": len(h), "B": B,
                       "gpu_wall_s": dt, "max_abs_dz": dz})
        pd.DataFrame(timing).to_csv(out / "timing.tsv", sep="\t", index=False)
        print(run, len(h), f"{dt:.0f}s", flush=True)
    write_provenance(out / "timing.tsv", [src],
                     {"step": "X13.2", "B": B, "M": M, "threshold": thr, "part": a.part, "parts": a.parts,
                      "device": a.device, "gpu": torch.cuda.get_device_name(a.device)})


if __name__ == "__main__":
    main()
