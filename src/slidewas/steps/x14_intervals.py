"""X14: 95 % bootstrap intervals beside the point estimates of two fits.

    $PY -m slidewas.steps.x14_intervals [--step x14_intervals] [--fit-full x14_fit_full] [--fit-b04 x14_fit_b04]
                                        [--n-boot 2000]

all5__full (all four referees) and all5__b04 (GigaPath, Virchow2): the codes are evaluated again
(transfer.evaluate_codes, about 20 and 13 minutes), then the labelled patients are resampled with replacement
(2,000 draws, seed purpose slidewas_x14_ci) and the 2.5 and 97.5 percentiles of the mean are taken for coverage
and for each purity; patients without a covered tile (NaN) are skipped. Writes intervals.tsv with columns
fit, metric, estimate, lo, hi, n_patients.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from aim1 import seeds
from slidewas.referee import paired_boot
from slidewas.io import load_config, out_dir, step_dir, write_provenance
from slidewas.transfer import DECIDING, JUDGED, REFEREES, evaluate_codes

N_BOOT = 2000
PLAN = {JUDGED: REFEREES, "all5__b04": DECIDING}     # fit name -> referees scored


def interval(v, seed_rng, n_boot=N_BOOT):
    """(estimate, lo, hi, n_patients) of the mean of v over patients: NaN patients are skipped, the rest are
    resampled with replacement n_boot times, 95 % percentile interval."""
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan"), 0
    boot = paired_boot(v[:, None], seed_rng, n_boot)[:, 0]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi), int(len(v))


def interval_rows(fit, res, referees, rng_factory, n_boot=N_BOOT):
    """One row per metric (coverage, then each referee's purity) from evaluate_codes' per-patient vectors."""
    rows = []
    for metric, key in [("coverage", "coverage_by_patient")] + [(f"purity_{r}", f"purity_by_patient_{r}") for r in referees]:
        est, lo, hi, n = interval(res[key], rng_factory(), n_boot)
        rows.append({"fit": fit, "metric": metric, "estimate": est, "lo": lo, "hi": hi, "n_patients": n})
    return rows


def main(step="x14_intervals", fit_dirs=None, n_boot=N_BOOT):
    from slidewas.data import load_cohort
    cfg = load_config()
    dirs = {JUDGED: "x14_fit_full", "all5__b04": "x14_fit_b04", **(fit_dirs or {})}
    inputs = {n: step_dir(cfg, dirs[n]) / f"codes_{n}.npy" for n in PLAN}     # fail before creating the output
    out = out_dir(cfg, step)
    co = load_cohort(cfg)
    ref_dir = step_dir(cfg, "x8_referees")
    rows = []
    for name, referees in PLAN.items():
        t0 = time.time()
        res = evaluate_codes(np.load(inputs[name]), cfg, co, ref_dir, referees=referees)
        rows += interval_rows(name, res, referees, lambda: seeds.rng("slidewas_x14_ci", cohort=cfg["cohort"]), n_boot)
        print(f"{name}: evaluated in {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "intervals.tsv", sep="\t", index=False)
    write_provenance(out / "intervals.tsv", list(inputs.values()),
                     {"step": "X14.4 intervals", "n_boot": n_boot, "seed_purpose": "slidewas_x14_ci",
                      "interval": "95 % percentile, patients resampled, NaN patients skipped"})
    print(df.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="x14_intervals")
    ap.add_argument("--fit-full", default="x14_fit_full")
    ap.add_argument("--fit-b04", default="x14_fit_b04")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    main(a.step, {JUDGED: a.fit_full, "all5__b04": a.fit_b04}, a.n_boot)
