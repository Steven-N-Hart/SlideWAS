"""X20 (somatic mutations): the exact test against the saddlepoint on the strings that matter.

For each scanned gene, the strings whose saddlepoint p (share sum) is below P_SELECT are tested exactly: the label
residual permuted within site, B draws (the share sum only; `perm_test` with `general_moments`, as `x12_exact`). The
saddlepoint is accurate where its p lies within a factor of 2 of the exact p; the strings with at least 100 draws
beyond give the error e = log10(p_saddlepoint / p_exact).

    $D/envs/aim1/bin/python -m slidewas.steps.x20_exact          (torch lives in the aim1 environment)
"""
import time

import numpy as np
import pandas as pd
import torch

from aim1 import seeds
from slidewas import spa
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, step_dir, write_provenance
from slidewas.permtest import general_moments, perm_test
from slidewas.words import string_shares

B, P_SELECT, MIN_CARRIERS = 10_000_000, 1e-3, 20
DEV = "cuda:0"


def main():
    cfg = load_config()
    d = step_dir(cfg, "x20_mutations")
    out = out_dir(cfg, "x20_exact")
    labels = pd.read_parquet(d / "labels.parquet")
    genes = pd.read_csv(d / "genes.tsv", sep="\t").query("floor_pass")
    co = load_cohort({**cfg, "task": "T2"})
    src = step_dir(cfg, "x4_strings") / "m3" / "string_id.npy"
    H, _ = string_shares(np.load(src).astype(np.int64), co.tile_patient, len(co.patients), MIN_CARRIERS)
    site = co.patients.site.to_numpy()
    rows_out, timing = [], []
    for g in genes.gene:
        t = pd.read_parquet(d / "labels" / f"{g}.parquet")
        sel = t[t.p_two_sum < P_SELECT]
        if not len(sel):
            continue
        rows = np.flatnonzero(labels[f"{g}_tested"].to_numpy())
        y, s = labels[g].to_numpy()[rows], site[rows]
        torch.cuda.synchronize(DEV)
        t0 = time.time()
        res = perm_test(H[np.ix_(rows, sel.idx.to_numpy())], spa.residual_binary(y, s), s, B,
                        seeds.seed("slidewas_x20_exact", cohort=cfg["cohort"], arm=g, draw=0), device=DEV,
                        batch=10_000, moments=general_moments)
        torch.cuda.synchronize(DEV)
        dt = time.time() - t0
        rows_out.append(pd.DataFrame({"gene": g, "idx": sel.idx.to_numpy(), "z_spa": sel.z_sum.to_numpy(),
                                      "p_spa": sel.p_two_sum.to_numpy(), "z_exact": res["z"], "ge": res["ge"],
                                      "le": res["le"]}))
        timing.append({"gene": g, "strings": len(sel), "B": B, "gpu_wall_s": dt})
        print(g, len(sel), f"{dt:.1f}s", flush=True)
    pd.concat(rows_out, ignore_index=True).to_parquet(out / "exact.parquet", index=False)
    pd.DataFrame(timing).to_csv(out / "timing.tsv", sep="\t", index=False)
    for f in ("exact.parquet", "timing.tsv"):
        write_provenance(out / f, [d / "labels.parquet", src], {"step": "X20 exact", "B": B, "p_select": P_SELECT,
                                                                 "device": DEV})


if __name__ == "__main__":
    main()
