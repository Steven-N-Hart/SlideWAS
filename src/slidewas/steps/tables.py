"""Table 1 and the Extended Data tables of traits and cohorts: their source data, and their LaTeX rows.

Table 1             prediction on the 11 TCGA-BRCA tasks: SlideWAS against mean pooling and gated ABMIL
                    (x10_summary; PAM50 is the macro AUROC over its four classes).
Extended Data       calls and replication in unseen sites for every trait of the phenome-wide scan, in the order of
Table 1             its plot: smallest p first, with no grouping by where a label came from (x13_summary_v3).

Extended Data       the cohorts: slides and tiles counted from each cohort's tile index, patients and centers from
Table (cohorts)     the slide manifest, for the slides that have tiles.

The source data go to paper/tables, each with a provenance record. When the manuscript paper/main.tex is present
(it is not part of this repository), the LaTeX rows of each table are also written into it between the comment
lines `% rows: <name>` and `% end rows: <name>`.

    $PY -m slidewas.steps.tables
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from slidewas.io import DATA, REPO, load_config, step_dir, write_provenance
from slidewas.steps.x12_figure import SHORT
from slidewas.steps.x13_figure import TASK_NAME, THENNAVAN
from slidewas.steps.x13_runs import SUMMARY, by_significance

OUT = REPO / "paper" / "tables"
TEX = REPO / "paper" / "main.tex"
PREDICTION, TRAITS, COHORTS = "table1-prediction", "edtable1-traits", "edtable-cohorts"
PACK = DATA / "aim1" / "packed" / "v1"
MANIFEST = DATA / "aim1" / "manifests" / "v1"
LABELS = DATA / "aim1" / "labels" / "v1"
# (row label, cohort directory, use, specimen); the specimen is descriptive text, not a count
COHORT_ROWS = [("TCGA-BRCA", "tcga_brca", "discovery", "diagnostic FFPE sections"),
               ("BCNB", "bcnb", "replication", "core-needle biopsies"),
               ("CPTAC-BRCA", "cptac_brca", "replication", None),
               ("HEROHE", "herohe", "codebook only", None),
               ("CAMELYON16", "camelyon16", "codebook only", "lymph node sections"),
               ("CAMELYON17", "camelyon17", "codebook only", "lymph node sections")]
# Table 1 rows, in the order of the Methods' task list
TASKS = [("T1", "Lobular against ductal"), ("T2", "ER"), ("T3", "PR"), ("T4", "HER2"), ("T5", "PAM50 (macro)"),
         ("T6", "TP53"), ("T7", "PIK3CA"), ("T8", "CDH1"), ("T9", "HRD high"), ("T10", "Leukocyte fraction"),
         ("T11", "Nodal status")]
NA = "n.a."
# the group of each trait in Extended Data Table 1: the category recorded for it (x12_labels; the 11 tasks are
# x13_runs.TASKS), in words for a reader. Year of diagnosis, prospective collection and core-biopsy diagnosis are
# "record"; the side of the breast is the negative control.
GROUP = {"Aim 1 tasks": "tumor", "pathology": "pathology", "stage": "stage", "treatment": "treatment",
         "demographics": "demographics", "outcome": "outcome", "collection": "record", "negative control": "control"}


# ----------------------------------------------------------------------------------------------------- data
def prediction(S: Path) -> pd.DataFrame:
    """One row per task: patients scored, SlideWAS AUROC with its interval, the baselines, and the paired
    differences with their intervals."""
    sm = S / "x10_summary"
    sc = pd.read_csv(sm / "scores.tsv", sep="\t").set_index("run")
    t5 = json.loads((sm / "t5_macro.json").read_text())
    rows = []
    for task, name in TASKS:
        if task == "T5":
            r = {"n": t5["n"], "auroc": t5["auroc"], "lo": t5["ci95"][0], "hi": t5["ci95"][1],
                 "mean": t5["auroc_mean"], "abmil": t5["auroc_abmil"],
                 "diff_mean": t5["diff_mean"], "diff_mean_lo": t5["diff_mean_ci95"][0],
                 "diff_mean_hi": t5["diff_mean_ci95"][1], "diff_abmil": t5["diff_abmil"],
                 "diff_abmil_lo": t5["diff_abmil_ci95"][0], "diff_abmil_hi": t5["diff_abmil_ci95"][1]}
        else:
            s = sc.loc[task]
            n = len(pd.read_csv(S / "x10_tasks" / task / "scores.tsv", sep="\t"))
            r = {"n": n, **{k: s[k] for k in ("auroc", "lo", "hi", "mean", "abmil", "diff_mean", "diff_mean_lo",
                                               "diff_mean_hi", "diff_abmil", "diff_abmil_lo", "diff_abmil_hi")}}
        rows.append({"task": task, "name": name, **r})
    return pd.DataFrame(rows)


def traits(S: Path) -> pd.DataFrame:
    """One row per trait of the scan, smallest p first: patients, strings tested, calls in the trait and
    phenome-wide, and the calls tested in held-out sites with the share that keep their direction and the share
    that also reach one-sided p < 0.05 there."""
    runs = by_significance(pd.read_csv(S / SUMMARY / "runs.tsv", sep="\t"))
    n = pd.concat([pd.read_csv(S / "x12_phewas" / "x10_runs_timing.tsv", sep="\t").set_index("label").patients,
                   pd.read_csv(S / "x12_summary" / "phewas.tsv", sep="\t").set_index("label").tested])
    if not runs.run.isin(n.index).all():
        raise ValueError(f"No patient count for {sorted(set(runs.run) - set(n.index))}.")
    return pd.DataFrame({
        "run": runs.run, "name": [TASK_NAME.get(r, SHORT.get(r, r)) for r in runs.run],
        "group": runs.category.map(GROUP).to_numpy(), "kind": runs.kind,
        "patients": n.loc[runs.run].to_numpy(), "strings": runs.strings, "calls_trait": runs.calls_run,
        "calls_phenome": runs.calls_phenome, "heldout_calls": runs.rep_calls,
        "heldout_same_direction": runs.rep_same_direction, "heldout_lo": runs.rep_ci_lo,
        "heldout_hi": runs.rep_ci_hi, "heldout_p05": runs.rep_replicated_p05, "min_p": runs.min_p})


def cohorts() -> pd.DataFrame:
    """One row per cohort: slides and tiles from the tile index of the packed CONCH v1.5 embeddings, and the
    patients and centers of those slides from the slide manifest."""
    rows = []
    for name, d, use, specimen in COHORT_ROWS:
        idx = pd.read_csv(PACK / d / "conch_v15_index.tsv", sep="\t", dtype={"slide": str})
        man = pd.read_csv(MANIFEST / f"{d}.tsv", sep="\t", dtype={"slide_id": str, "patient_id": str, "site": str})
        m = man.drop_duplicates("slide_id").set_index("slide_id").reindex(idx.slide)
        if m.patient_id.isna().any():
            raise ValueError(f"{name}: slides of the tile index missing from the manifest.")
        rows.append({"cohort": name, "dir": d, "use": use, "patients": m.patient_id.nunique(),
                     "slides": idx.slide.nunique(), "tiles": int((idx.stop - idx.start).sum()),
                     "centers": m.site.nunique(), "specimen": specimen or ""})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------- rows
def _n(v) -> str:
    return f"{int(v):,}"


def _d(v) -> str:
    return f"${v:+.3f}$"


def prediction_rows(t: pd.DataFrame) -> list:
    """Two lines per task: the estimates, then their 95 % intervals below them (one line is too wide)."""
    out = []
    for r in t.itertuples():
        out.append(f"{r.name} & {_n(r.n)} & {r.auroc:.3f} & {r.mean:.3f} & {r.abmil:.3f} & {_d(r.diff_mean)} & "
                   f"{_d(r.diff_abmil)} \\\\")
        out.append(f" & & ({r.lo:.3f}--{r.hi:.3f}) & & & ({_d(r.diff_mean_lo)}, {_d(r.diff_mean_hi)}) & "
                   f"({_d(r.diff_abmil_lo)}, {_d(r.diff_abmil_hi)}) \\\\")
    return out


DAGGER = r"$^\dagger$"


def trait_rows(t: pd.DataFrame) -> list:
    out = []
    for r in t.itertuples():
        phen = NA if r.kind == "survival" else _n(r.calls_phenome)
        none = r.heldout_calls == 0 or np.isnan(r.heldout_same_direction)
        same = ("--" if none else
                f"{100 * r.heldout_same_direction:.0f} ({100 * r.heldout_lo:.0f}--{100 * r.heldout_hi:.0f})")
        p05 = "--" if none else f"{100 * r.heldout_p05:.0f}"
        out.append(f"{r.name}{DAGGER if r.run in THENNAVAN else ''} & {r.group} & {r.kind} & {_n(r.patients)} & {_n(r.strings)} & {_n(r.calls_trait)} & {phen} & "
                   f"{_n(r.heldout_calls)} & {same} & {p05} \\\\")
    return out


def cohort_rows(t: pd.DataFrame) -> list:
    return [f"{r.cohort} & {r.use} & {_n(r.patients)} & {_n(r.slides)} & {_n(r.tiles)} & {_n(r.centers)} & "
            f"{r.specimen if isinstance(r.specimen, str) and r.specimen else '--'} \\\\" for r in t.itertuples()]


def splice(tex: str, name: str, rows: list) -> str:
    """main.tex with the lines between `% rows: name` and `% end rows: name` replaced by the rows."""
    start, end = f"% rows: {name}\n", f"% end rows: {name}\n"
    if tex.count(start) != 1 or tex.count(end) != 1:
        raise ValueError(f"main.tex must hold the markers of {name} exactly once.")
    i, j = tex.index(start) + len(start), tex.index(end)
    if j < i:
        raise ValueError(f"The end marker of {name} comes before its start.")
    return tex[:i] + "".join(r + "\n" for r in rows) + tex[j:]


def block(tex: str, name: str) -> list:
    """The rows now between the markers of a table."""
    start, end = f"% rows: {name}\n", f"% end rows: {name}\n"
    return tex[tex.index(start) + len(start):tex.index(end)].splitlines()


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / f"{name}-source-data.tsv", sep="\t")


ROWS = {PREDICTION: prediction_rows, TRAITS: trait_rows, COHORTS: cohort_rows}


def main():
    cfg = load_config()
    S = Path(cfg["paths"]["S"])
    OUT.mkdir(parents=True, exist_ok=True)
    pred, tr, coh = prediction(S), traits(S), cohorts()
    summ = json.loads((step_dir(cfg, SUMMARY) / "summary.json").read_text())
    if tr.group.isna().any():
        raise ValueError(f"No group for {sorted(tr.run[tr.group.isna()])}.")
    if tr.strings.sum() != summ["M"]:
        raise ValueError(f"Strings tested sum to {tr.strings.sum()}, not the scan's M = {summ['M']}.")
    inputs = {PREDICTION: [S / "x10_summary" / "scores.tsv", S / "x10_summary" / "t5_macro.json"]
                          + [S / "x10_tasks" / t / "scores.tsv" for t, _ in TASKS if t != "T5"],
              TRAITS: [S / SUMMARY / "runs.tsv", S / SUMMARY / "summary.json",
                       S / "x12_phewas" / "x10_runs_timing.tsv", S / "x12_summary" / "phewas.tsv"],
              COHORTS: [p for _, d, _, _ in COHORT_ROWS for p in (PACK / d / "conch_v15_index.tsv", MANIFEST / f"{d}.tsv")]}
    tex = TEX.read_text() if TEX.is_file() else None
    for name, t in ((PREDICTION, pred), (TRAITS, tr), (COHORTS, coh)):
        path = OUT / f"{name}-source-data.tsv"
        t.to_csv(path, sep="\t", index=False, float_format="%.6g")
        write_provenance(path, inputs[name], {"step": name})
        if tex is not None:
            tex = splice(tex, name, ROWS[name](read(name)))      # rows from the file as written, as the test reads it
    if tex is not None:
        TEX.write_text(tex)
    print(pred.round(3).to_string(index=False))
    print(coh.to_string(index=False))
    print(tr.drop(columns="min_p").round(3).to_string(index=False))
    print(json.dumps({"patients_per_task": [int(pred.n.min()), int(pred.n.max())],
                      "phenome_wide_calls": int(tr.calls_phenome.sum()),
                      "traits_with_phenome_call": int((tr.calls_phenome > 0).sum())}))


if __name__ == "__main__":
    main()
