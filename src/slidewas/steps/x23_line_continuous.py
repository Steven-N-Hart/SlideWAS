"""The saddlepoint against the exact test at the phenome-wide line, for the share sum of continuous traits (Fig. 2d).

`x13_line` checked the strings within a factor 3 of the line: only 3 share-sum strings of continuous traits. Here the
band is a factor BAND (30) and the share sum only; at most CAP strings per run, drawn at random (seeded). Each gets the
exact test at B = 4e9 (the same patients, residuals and strings as `x13_line`; maxima of the draws not kept). The runs
are split into parts so that the GPUs share them; each part writes `$S/x23_line_continuous/part{k}`.

    $D/envs/aim1/bin/python -m slidewas.steps.x23_line_continuous --part 0 --parts 4 --device cuda:0
"""
import argparse
import time

import numpy as np
import pandas as pd

from aim1 import seeds
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, step_dir, write_provenance
from slidewas.permtest import general_moments, perm_test
from slidewas.steps.x12_phewas import MIN_CARRIERS, columns
from slidewas.steps.x13_line import B, BATCH, CAP, inputs_of
from slidewas.steps.x13_runs import band, level, runs, tables
from slidewas.words import string_shares

BAND = 30.0


def selection(cfg, tabs, info, thr) -> pd.DataFrame:
    """The band strings of every continuous run (share sum), and the ones drawn (seeded, the same in every part)."""
    out = []
    for r in info[info.kind == "continuous"].itertuples():
        t = tabs[r.run]
        j = np.flatnonzero(band(t["p_two_sum"].to_numpy(), thr, BAND))
        if not len(j):
            continue
        rng = seeds.rng("slidewas_x23_line_continuous", cohort=cfg["cohort"], arm=r.run, draw=0)
        pick = np.sort(rng.choice(j, min(CAP, len(j)), replace=False))
        out.append(pd.DataFrame({"run": r.run, "kind": r.kind, "stat": "sum", "idx": t.idx.to_numpy()[j],
                                 "drawn": np.isin(j, pick), "z_spa": t["z_sum"].to_numpy()[j],
                                 "p_spa": t["p_two_sum"].to_numpy()[j], "carriers": t.carriers.to_numpy()[j]}))
    return pd.concat(out, ignore_index=True)


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--parts", type=int, required=True)
    ap.add_argument("--device", required=True)
    a = ap.parse_args()
    cfg = load_config()
    out = out_dir(cfg, f"x23_line_continuous/part{a.part}")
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
        h = sel[(sel.run == run) & sel.drawn].reset_index(drop=True)
        X = H[np.ix_(rows, h.idx.to_numpy())]
        torch.cuda.synchronize(a.device)
        t0 = time.time()
        res = perm_test(X, r, s, B, seeds.seed("slidewas_x23_line_exact", cohort=cfg["cohort"], arm=run, draw=0),
                        device=a.device, batch=BATCH, moments=general_moments, keep_max=False)
        torch.cuda.synchronize(a.device)
        dt = time.time() - t0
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
                     {"step": "x23_line_continuous", "B": B, "M": M, "threshold": thr, "band": BAND,
                      "part": a.part, "parts": a.parts, "device": a.device,
                      "gpu": torch.cuda.get_device_name(a.device)})


if __name__ == "__main__":
    main()
