"""X13.1: the runs of the phenome-wide scan, their tables, and the phenome-wide level over all of them.

The X10 runs (binary; saddlepoint tables of `x12_phewas/x10_runs`) and the 32 PheWAS labels (tables of
`x12_summary`, which hold the saddlepoint and the exact p), each trait once: an X10 run whose label equals a PheWAS
label on every patient (`DUPLICATES`, checked by `x12_labels`) is left out, so 43 runs. M is the sum of the strings
tested over all runs.
"""
import numpy as np
import pandas as pd

from slidewas.io import step_dir
from slidewas.steps.x10_tasks import names as x10_names

ALPHA = 0.05
TASKS = "Aim 1 tasks"
SUMMARY = "x13_summary_v3"          # v3: each trait once; a kind conservative at the line keeps its phenome-wide
                                    # calls
# X10 run -> the PheWAS label with the same value on every patient (x12_labels/check.json: the same BCR column)
DUPLICATES = {"T2": "ER_ihc", "T3": "PR_ihc", "T11": "pN_positive"}


def runs(cfg) -> pd.DataFrame:
    """One row per run: run, kind, category, the path of its table."""
    ph = pd.read_csv(step_dir(cfg, "x12_summary") / "phewas.tsv", sep="\t")
    x10 = step_dir(cfg, "x12_phewas") / "x10_runs"
    sm = step_dir(cfg, "x12_summary")
    if not set(DUPLICATES.values()) <= set(ph.label):
        raise ValueError("A label that stands in for an X10 run is not among the PheWAS labels.")
    rows = [{"run": n, "kind": "binary", "category": TASKS, "path": x10 / f"{n}.parquet"}
            for n in x10_names() if n not in DUPLICATES]
    rows += [{"run": r.label, "kind": r.kind, "category": r.category, "path": sm / f"phewas_{r.label}.parquet"}
             for r in ph.itertuples()]
    return pd.DataFrame(rows)


def tables(cfg) -> dict:
    return {r.run: pd.read_parquet(r.path) for r in runs(cfg).itertuples()}


def level(tabs: dict) -> tuple:
    """M over all runs and the phenome-wide Bonferroni level."""
    M = int(sum(len(t) for t in tabs.values()))
    return M, ALPHA / M


def band(p: np.ndarray, thr: float, factor: float = 3.0) -> np.ndarray:
    """Saddlepoint p within a factor of the line (X13.2)."""
    return (p >= thr / factor) & (p <= thr * factor)


def by_significance(tab: pd.DataFrame) -> pd.DataFrame:
    """The runs of a phenome-wide plot, most significant first: by the smallest p of the run (`min_p`, uncapped),
    then by name. No grouping by source or category."""
    return tab.sort_values(["min_p", "run"], kind="stable").reset_index(drop=True)
