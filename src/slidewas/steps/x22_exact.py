"""The transcriptome-wide scan: the saddlepoint against the exact test at the line.

The strings whose share-sum saddlepoint p lies within a factor 3 of the line (`x22_summary`), in N_GENES genes drawn
at random among the genes with such strings, at most CAP strings per gene (drawn at random). Each gets the exact
test: the gene's label residual permuted within site, B draws (the same patients and strings as the scan;
`perm_test` with `general_moments`, as `x13_line`). The genes are split into parts so that two GPUs share them; each
part writes `$S/x22_exact/part{k}`.

`--summary` (no GPU) reads the parts and writes `$S/x22_exact/summary`: exact.tsv and summary.json. The exact p is
twice the one-sided Monte Carlo p in the observed direction (`x12_summary.exact_p`, as Fig. 2d). At B = 10^11 a p at
the line has about 15 draws beyond, so each string also gets the 95 % Poisson interval of its p (2 lambda / B for the
exact interval of lambda given its draws beyond), and the strings are pooled: the sum of their draws beyond against
the sum the saddlepoint p implies (p B / 2 each).

    $D/envs/aim1/bin/python -m slidewas.steps.x22_exact --part 0 --parts 2 --device cuda:0
    $PY -m slidewas.steps.x22_exact --summary
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import chi2

from aim1 import seeds
from slidewas import spa
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance
from slidewas.permtest import general_moments, perm_test
from slidewas.steps.x12_phewas import MIN_CARRIERS
from slidewas.steps.x12_summary import exact_p
from slidewas.steps.x13_runs import band
from slidewas.words import string_shares

B, N_GENES, CAP, BATCH = 100_000_000_000, 4, 20, 50_000


def selection(cfg, d, keys, thr) -> pd.DataFrame:
    """The band strings of every gene, the genes drawn, and the strings drawn in them (seeded)."""
    out = []
    for k in keys:
        t = pd.read_parquet(d / "tables" / f"{k}.parquet", columns=["idx", "carriers", "z", "p_two"])
        j = np.flatnonzero(band(t.p_two.to_numpy(), thr))
        if len(j):
            out.append(t.iloc[j].assign(key=k))
    sel = pd.concat(out, ignore_index=True)
    genes = np.array(sorted(sel.key.unique()))
    rng = seeds.rng("slidewas_x22_exact_genes", cohort=cfg["cohort"], arm="genes", draw=0)
    chosen = set(rng.choice(genes, min(N_GENES, len(genes)), replace=False))
    sel["gene_drawn"] = sel.key.isin(chosen)
    sel["drawn"] = False
    for k in sorted(chosen):
        j = np.flatnonzero(sel.key.to_numpy() == k)
        rng = seeds.rng("slidewas_x22_exact_strings", cohort=cfg["cohort"], arm=k, draw=0)
        sel.loc[sel.index[np.sort(rng.choice(j, min(CAP, len(j)), replace=False))], "drawn"] = True
    return sel


def poisson_interval(cnt, level=0.95):
    """The exact (Garwood) interval of a Poisson mean given the count."""
    cnt = np.asarray(cnt, dtype=float)
    lo = np.where(cnt > 0, chi2.ppf((1 - level) / 2, 2 * cnt) / 2, 0.0)
    return lo, chi2.ppf((1 + level) / 2, 2 * (cnt + 1)) / 2


def summarise(e: pd.DataFrame, thr: float) -> tuple[pd.DataFrame, dict]:
    """Each string's exact p, its interval and its ratio to the saddlepoint p; the readouts over the strings."""
    b = e["B"].to_numpy(dtype=float)
    pe, cnt = exact_p(e["ge"].to_numpy(), e["le"].to_numpy(), e["z_exact"].to_numpy(), b)
    lo, hi = poisson_interval(cnt)
    t = e.assign(p_exact=pe, draws_beyond=cnt, p_exact_lo=2 * lo / b, p_exact_hi=2 * hi / b, ratio=e.p_two / pe)
    t["in_interval"] = (t.p_two >= t.p_exact_lo) & (t.p_two <= t.p_exact_hi)
    observed, implied = int(cnt.sum()), float((t.p_two * b / 2).sum())
    plo, phi = poisson_interval([observed])
    called_spa, called_exact = t.p_two <= thr, t.p_exact <= thr
    s = {"threshold": thr, "strings": len(t), "genes": int(t.key.nunique()), "B": float(b.max()),
         "p_saddlepoint": [float(t.p_two.min()), float(t.p_two.max())],
         "draws_beyond": [int(cnt.min()), int(cnt.max())],
         "ratio_saddlepoint_to_exact": {"min": float(t.ratio.min()), "median": float(t.ratio.median()),
                                        "max": float(t.ratio.max())},
         "in_interval": int(t.in_interval.sum()),
         "pooled": {"draws_beyond": observed, "interval": [float(plo[0]), float(phi[0])],
                    "implied_by_saddlepoint": implied, "observed_over_implied": observed / implied},
         "called_saddlepoint": int(called_spa.sum()), "called_exact": int(called_exact.sum()),
         "called_both": int((called_spa & called_exact).sum())}
    return t, s


def write_summary(cfg):
    """Read the parts, check that every drawn string was tested, and write the readouts."""
    sm = step_dir(cfg, "x22_summary")
    thr = json.loads((sm / "summary.json").read_text())["threshold"]
    root = step_dir(cfg, "x22_exact")
    parts = sorted(root.glob("part*"))
    sel = pd.read_csv(parts[0] / "selection.tsv", sep="\t")
    e = pd.concat([pd.read_parquet(p / "exact.parquet") for p in parts], ignore_index=True)
    want = set(zip(sel.key[sel.drawn], sel.idx[sel.drawn]))
    if set(zip(e.key, e.idx)) != want or len(e) != len(want):
        raise ValueError(f"The exact check is incomplete: {len(e)} strings tested, {len(want)} drawn.")
    timing = pd.concat([pd.read_csv(p / "timing.tsv", sep="\t") for p in parts], ignore_index=True)
    t, s = summarise(e, thr)
    s["gpu_hours"] = float(timing.gpu_wall_s.sum() / 3600)
    s["strings_in_band"], s["genes_in_band"] = len(sel), int(sel.key.nunique())
    out = out_dir(cfg, "x22_exact/summary")
    inputs = [p / f for p in parts for f in ("exact.parquet", "timing.tsv", "selection.tsv")] + [sm / "summary.json"]
    extra = {"step": "transcriptome scan, exact check summary"}
    t.to_csv(out / "exact.tsv", sep="\t", index=False, float_format="%.6g")
    write_provenance(out / "exact.tsv", inputs, extra)
    write_json(out / "summary.json", s, inputs, extra)
    print(json.dumps(s, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--part", type=int)
    ap.add_argument("--parts", type=int)
    ap.add_argument("--device")
    ap.add_argument("--B", type=float, default=B)
    a = ap.parse_args()
    cfg = load_config()
    if a.summary:
        return write_summary(cfg)
    if a.part is None or a.parts is None or a.device is None:
        ap.error("--part, --parts and --device are needed unless --summary")
    import torch
    draws = int(a.B)
    d = step_dir(cfg, "x22_expression")
    sm = step_dir(cfg, "x22_summary")
    thr = json.loads((sm / "summary.json").read_text())["threshold"]
    out = out_dir(cfg, f"x22_exact/part{a.part}")
    genes = pd.read_csv(sm / "genes.tsv", sep="\t")
    sel = selection(cfg, d, genes.key, thr)
    todo = sorted(sel.key[sel.drawn].unique())[a.part::a.parts]
    sel.to_csv(out / "selection.tsv", sep="\t", index=False)
    lab = np.load(d / "labels.npz", allow_pickle=True)
    row = {k: i for i, k in enumerate(lab["keys"])}
    co = load_cohort({**cfg, "task": "T2"})
    src = step_dir(cfg, "x4_strings") / "m3" / "string_id.npy"
    H, _ = string_shares(np.load(src).astype(np.int64), co.tile_patient, len(co.patients), MIN_CARRIERS)
    site = co.patients.site.to_numpy()
    timing, parts = [], []
    for k in todo:
        y = lab["y"][row[k]].astype(np.float64)
        rows = np.flatnonzero(lab["tested"][row[k]])
        s = site[rows]
        h = sel[(sel.key == k) & sel.drawn]
        X = H[np.ix_(rows, h.idx.to_numpy())]
        torch.cuda.synchronize(a.device)
        t0 = time.time()
        res = perm_test(X, spa.residual_binary(y[rows], s), s, draws,
                        seeds.seed("slidewas_x22_exact", cohort=cfg["cohort"], arm=k, draw=0), device=a.device,
                        batch=BATCH, moments=general_moments, keep_max=False)
        torch.cuda.synchronize(a.device)
        dt = time.time() - t0
        h = h.assign(z_exact=res["z"], ge=res["ge"], le=res["le"], B=draws)
        dz = float(np.max(np.abs(h.z_exact - h.z)))
        if dz > 1e-6:
            raise ValueError(f"{k}: z differs from the scan by {dz:.2e}.")
        parts.append(h)
        pd.concat(parts, ignore_index=True).to_parquet(out / "exact.parquet", index=False)
        timing.append({"key": k, "patients": len(rows), "strings": len(h), "B": draws, "gpu_wall_s": dt,
                       "max_abs_dz": dz})
        pd.DataFrame(timing).to_csv(out / "timing.tsv", sep="\t", index=False)
        print(k, len(h), f"{dt:.0f}s", flush=True)
    for f in ("exact.parquet", "timing.tsv", "selection.tsv"):
        write_provenance(out / f, [src, d / "labels.npz", sm / "summary.json"],
                         {"step": "transcriptome scan, exact check", "B": draws, "threshold": thr,
                          "n_genes": N_GENES, "cap": CAP, "part": a.part, "parts": a.parts, "device": a.device,
                          "gpu": torch.cuda.get_device_name(a.device)})


if __name__ == "__main__":
    main()
