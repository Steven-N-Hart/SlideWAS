"""X12.3 (a) and X12.5: the exact test of every scanned label, B = 10^6, and B = 10^8 for four labels.

The same patients, strings and residuals as `x12_phewas`. The residual is permuted within site (`perm_test` with
`general_moments`; for a binary label this is X9's test). GPU seconds per label are timed. The deep run (B = 10^8)
takes the strings whose exact p (twice the one-sided p) is below 10^-3 at B = 10^6, for the share and the rank sum.

    $D/envs/aim1/bin/python -m slidewas.steps.x12_exact          (torch lives in the aim1 environment)
"""
import time

import numpy as np
import pandas as pd
import torch

from aim1 import seeds
from slidewas import spa
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance
from slidewas.permtest import general_moments, perm_test, site_ranks
from slidewas.steps.x12_phewas import MIN_CARRIERS, columns, label_inputs
from slidewas.words import string_shares

B_FULL, B_DEEP, DEEP_P = 1_000_000, 100_000_000, 1e-3
DEEP = ("ER_ihc", "stage_III_IV", "age", "PFI")
DEV = "cuda:1"


def residual(kind, s, v):
    return spa.residual_binary(v["y"], s) if kind == "binary" else spa.residuals(kind, s, **v)


def counts(res, W):
    """z, draws beyond in the upper and lower direction, of the share (first W columns) and rank sums."""
    return {"z_sum": res["z"][:W], "z_rank": res["z"][W:], "ge_sum": res["ge"][:W], "ge_rank": res["ge"][W:],
            "le_sum": res["le"][:W], "le_rank": res["le"][W:]}


def main():
    cfg = load_config()
    out = out_dir(cfg, "x12_exact")
    (out / "labels").mkdir()
    (out / "deep").mkdir()
    lab_dir = step_dir(cfg, "x12_labels")
    labels = pd.read_parquet(lab_dir / "labels.parquet")
    scanned = pd.read_csv(lab_dir / "counts.tsv", sep="\t").query("floor_pass").reset_index(drop=True)
    co = load_cohort({**cfg, "task": "T2"})
    src = step_dir(cfg, "x4_strings") / "m3" / "string_id.npy"
    H, _ = string_shares(np.load(src).astype(np.int64), co.tile_patient, len(co.patients), MIN_CARRIERS)
    site = co.patients.site.to_numpy()
    inputs = [src, lab_dir / "labels.parquet"]

    timing, data = [], {}
    for row in scanned.itertuples():
        rows, v = label_inputs(labels, row)
        cols = columns(H, rows)
        X = H[np.ix_(rows, cols)]
        s = site[rows]
        R = site_ranks(X, s)
        r = residual(row.kind, s, v)
        W = len(cols)
        torch.cuda.synchronize(DEV)
        t0 = time.time()
        res = perm_test(np.hstack([X, R]), r, s, B_FULL,
                        seeds.seed("slidewas_x12_exact", cohort=cfg["cohort"], arm=row.label, draw=0),
                        blocks=[slice(0, W), slice(W, 2 * W)], device=DEV, moments=general_moments)
        torch.cuda.synchronize(DEV)
        dt = time.time() - t0
        tab = pd.DataFrame({"idx": cols, **counts(res, W)})
        tab.to_parquet(out / "labels" / f"{row.label}.parquet", index=False)
        timing.append({"label": row.label, "kind": row.kind, "patients": len(rows), "strings": W, "B": B_FULL,
                       "gpu_wall_s": dt})
        data[row.label] = (X, R, r, s, cols, tab)
        print(row.label, W, f"{dt:.1f}s", flush=True)
    pd.DataFrame(timing).to_csv(out / "timing.tsv", sep="\t", index=False)
    write_provenance(out / "timing.tsv", inputs, {"step": "X12.3 (a)", "B": B_FULL, "device": DEV,
                                                  "gpu": torch.cuda.get_device_name(DEV)})

    deep_t = []
    for name in DEEP:
        X, R, r, s, cols, tab = data[name]
        p_sum = np.minimum(1, 2 * (1 + np.minimum(tab.ge_sum, tab.le_sum)) / (B_FULL + 1))
        p_rank = np.minimum(1, 2 * (1 + np.minimum(tab.ge_rank, tab.le_rank)) / (B_FULL + 1))
        js, jr = np.flatnonzero(p_sum < DEEP_P), np.flatnonzero(p_rank < DEEP_P)
        M = np.hstack([X[:, js], R[:, jr]])
        torch.cuda.synchronize(DEV)
        t0 = time.time()
        res = perm_test(M, r, s, B_DEEP, seeds.seed("slidewas_x12_deep", cohort=cfg["cohort"], arm=name, draw=0),
                        device=DEV, batch=10_000, moments=general_moments)
        torch.cuda.synchronize(DEV)
        dt = time.time() - t0
        n = len(js)
        deep = pd.concat([pd.DataFrame({"idx": cols[js], "stat": "sum", "z": res["z"][:n], "ge": res["ge"][:n],
                                        "le": res["le"][:n]}),
                          pd.DataFrame({"idx": cols[jr], "stat": "rank", "z": res["z"][n:], "ge": res["ge"][n:],
                                        "le": res["le"][n:]})], ignore_index=True)
        deep.to_parquet(out / "deep" / f"{name}.parquet", index=False)
        deep_t.append({"label": name, "strings_sum": n, "strings_rank": len(jr), "B": B_DEEP, "gpu_wall_s": dt})
        print("deep", name, n, len(jr), f"{dt:.0f}s", flush=True)
    write_json(out / "deep_timing.json", deep_t, inputs, {"step": "X12.3 (a), B = 10^8", "device": DEV})


if __name__ == "__main__":
    main()
