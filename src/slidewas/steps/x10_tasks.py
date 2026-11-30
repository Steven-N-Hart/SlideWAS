"""X10.1: SlideWAS on the 3-byte PQ strings (the primary string) for one task of Aim 1.

The X4.3 chain (`analyze` of X2) with the task's labels: scan, 100 permutations within site, replication, site
control, association score, and the patient bootstrap against A0 mean pooling and ABMIL (CONCH v1.5).
T5 (PAM50) runs one scan per class against the rest; X10.2 (`x10_summary`) makes its macro AUROC.

    $PY -m slidewas.steps.x10_tasks T6

X15: `--codes PATH --tag TAG` runs the same chain on the strings of another codes array (n_tiles x M uint8, packed
order) and writes under `x15_tasks_<TAG>/<run>`. Without them it uses the X4 strings and writes under
`x10_tasks/<run>`.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from slidewas.data import Cohort, load_cohort
from slidewas.io import load_config, out_dir, step_dir
from slidewas.refs import raw_predictions
from slidewas.steps.x2_codeword_swas import analyze
from slidewas.words import string_shares, tile_strings

TASKS = [f"T{i}" for i in range(1, 12)]
T5_CLASSES = ("LumA", "LumB", "Basal", "HER2E")
CODE = "m3"


def names():
    """The runs of X10.1: each binary task, and each T5 class against the rest."""
    return [t for t in TASKS if t != "T5"] + [f"T5_{c}" for c in T5_CLASSES]


def tasks_step(tag=None):
    """The step directory holding the runs: x10_tasks (T), or x15_tasks_<tag> (X15 arms)."""
    if tag is None:
        return "x10_tasks"
    if not tag.isidentifier():
        raise ValueError(f"tag {tag!r} must be a plain word.")
    return f"x15_tasks_{tag}"


def shares(cfg, co, codes=None):
    """The patients x strings shares of the 3-byte strings, exactly as in X4 (checked against strings.tsv).
    With `codes` (n_tiles x M uint8, packed order) the strings are made from them by `tile_strings`, as X4 does."""
    if codes is not None:
        if len(codes) != len(co.tile_patient):
            raise ValueError(f"{len(codes)} codes for {len(co.tile_patient)} tiles.")
        ids, _ = tile_strings(codes)
        H, _ = string_shares(ids, co.tile_patient, len(co.patients), cfg["scan"]["min_carriers"])
        return H, []
    src = step_dir(cfg, "x4_strings") / CODE
    strings = pd.read_csv(src / "strings.tsv", sep="\t")
    H, kept = string_shares(np.load(src / "string_id.npy").astype(np.int64), co.tile_patient, len(co.patients),
                            cfg["scan"]["min_carriers"])
    if not (len(kept) == len(strings) and (kept == strings.string_id.to_numpy()).all()):
        raise ValueError("The shares do not reproduce X4's strings.tsv.")
    return H, [src / "string_id.npy"]


def cohort_for(cfg, name):
    """The cohort with y = the run's label: a binary task, or 1 for one T5 class and 0 for the other classes."""
    if not name.startswith("T5_"):
        return load_cohort({**cfg, "task": name})
    co = load_cohort({**cfg, "task": "T2"})                      # tiles, sites and folds; y is replaced
    t5 = co.patients[["patient_id"]].merge(pd.read_parquet(cfg["paths"]["labels"])[["patient_id", "T5"]],
                                           on="patient_id", how="left", validate="one_to_one").T5
    known = t5.notna().to_numpy()
    y = np.where(known, (t5.fillna("").to_numpy() == name[3:]).astype(float), np.nan)
    if np.isnan(co.patients.outer_fold.to_numpy(dtype=float)[known]).any():
        raise ValueError("A T5 patient has no fold.")
    return Cohort(patients=co.patients.assign(y=y), tile_patient=co.tile_patient, n_tiles=co.n_tiles)


def refs_for(cfg, name, co):
    """The A0 references of a run, checked to carry the same labels."""
    task, cls = (name[:2], name[3:]) if name.startswith("T5_") else (name, None)
    y = pd.Series(co.patients.y.to_numpy(), index=co.patients.patient_id)

    def fn(index):
        out = {}
        for agg in ("abmil", "mean"):
            w = raw_predictions(cfg, agg, task=task, score_col=f"score_{cls}" if cls else "score_1", positive=cls)[0]
            w = w.loc[index]
            if not (w.y.to_numpy() == y.loc[index].astype(int).to_numpy()).all():
                raise ValueError(f"{name}: the labels of the {agg} predictions differ from the cohort's.")
            out[agg] = w.drop(columns="y").to_numpy()
        return out
    return fn


def main(name, codes_path=None, tag=None):
    if name not in names():
        raise ValueError(f"{name} is not a run of X10.1: {names()}")
    if (codes_path is None) != (tag is None):
        raise ValueError("--codes and --tag go together.")
    cfg = load_config()
    step = tasks_step(tag)
    (Path(cfg["paths"]["S"]) / step).mkdir(exist_ok=True)
    out = out_dir(cfg, f"{step}/{name}")
    co = cohort_for(cfg, name)
    codes = None if codes_path is None else np.load(codes_path)
    H, inputs = shares(cfg, co, codes)
    if codes_path is not None:
        inputs = [codes_path]
    cfg_t = {**cfg, "task": name[:2] if name.startswith("T5_") else name}
    analyze(cfg_t, co, H, out, inputs, arm=f"x10_m3_{name}", per_part=H.shape[1] + 1,
            step=f"X10.1 {name}" if tag is None else f"X15 {tag} {name}", refs_fn=refs_for(cfg, name, co))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--codes")
    ap.add_argument("--tag")
    a = ap.parse_args()
    main(a.run, a.codes, a.tag)
