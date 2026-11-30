"""X12.1: the PheWAS labels from the TCGA-BRCA clinical tables, their counts and the floor.

Labels only: no string is read. For each label (slidewas.clinical.LABELS), over the 1,062 patients with tiles:
the patients labelled, the patients tested (labelled, in sites that can inform the label), cases and controls
(binary), events (survival), and whether the label passes the floor (clinical.FLOOR). Check: ER_ihc, PR_ihc and
pN_positive equal Aim 1's T2, T3 and T11 on every patient.

    $D/envs/aim1/bin/python -m slidewas.steps.x12_labels        (openpyxl lives in the aim1 environment)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from slidewas import clinical
from slidewas.data import load_cohort
from slidewas.io import DATA, REPO, load_config, out_dir, write_json, write_provenance

LABELS_DIR = DATA / "labels"
SAME_AS = {"ER_ihc": "T2", "PR_ihc": "T3", "pN_positive": "T11"}


def tested_mask(kind: str, lab: pd.DataFrame, site: np.ndarray) -> np.ndarray:
    """Binary: labelled patients of sites with both classes. Continuous: of sites with >= 2 labelled patients.
    Survival: of sites with >= 1 event and >= 2 labelled patients."""
    if kind == "survival":
        has = lab.event.notna().to_numpy() & lab.time.notna().to_numpy()
        v = lab.event.to_numpy()
    else:
        has = lab.y.notna().to_numpy()
        v = lab.y.to_numpy()
    keep = np.zeros(len(site), dtype=bool)
    for s in np.unique(site):
        m = has & (site == s)
        if m.sum() < 2:
            continue
        if kind == "binary" and not (0 < v[m].sum() < m.sum()):
            continue
        if kind == "survival" and v[m].sum() < 1:
            continue
        keep |= m
    return keep


def main():
    cfg = load_config()
    out = out_dir(cfg, "x12_labels")
    co = load_cohort({**cfg, "task": "T2"})
    pat = co.patients[["patient_id", "site", "outer_fold"]].reset_index(drop=True)
    tables = clinical.read_tables(LABELS_DIR)
    built = clinical.build_all(tables, pat.patient_id)
    site = pat.site.to_numpy()

    cols, rows = {}, []
    for lab in clinical.LABELS:
        d = built[lab.key].reset_index(drop=True)
        t = tested_mask(lab.kind, d, site)
        rec = {"label": lab.key, "category": lab.category, "kind": lab.kind, "source": lab.source, "rule": lab.rule,
               "labelled": int((d.event.notna() if lab.kind == "survival" else d.y.notna()).sum()),
               "tested": int(t.sum()), "sites_tested": int(len(np.unique(site[t])))}
        if lab.kind == "binary":
            rec["cases"], rec["controls"] = int(d.y[t].sum()), int((1 - d.y[t]).sum())
            rec["floor_pass"] = min(rec["cases"], rec["controls"]) >= clinical.FLOOR["binary"]
            cols[lab.key] = d.y.to_numpy()
        elif lab.kind == "continuous":
            rec["median"] = float(np.median(d.y[t])) if t.any() else np.nan
            rec["floor_pass"] = rec["tested"] >= clinical.FLOOR["continuous"]
            cols[lab.key] = d.y.to_numpy()
        else:
            rec["events"] = int(d.event[t].sum())
            rec["median_time_days"] = float(np.median(d.time[t])) if t.any() else np.nan
            rec["floor_pass"] = rec["events"] >= clinical.FLOOR["survival"]
            cols[f"{lab.key}_event"], cols[f"{lab.key}_time"] = d.event.to_numpy(), d.time.to_numpy()
        cols[f"{lab.key}_tested"] = t
        rows.append(rec)
    labels = pd.concat([pat, pd.DataFrame(cols)], axis=1)
    counts = pd.DataFrame(rows)

    aim1 = pd.read_parquet(cfg["paths"]["labels"]).set_index("patient_id").reindex(pat.patient_id)
    check = {}
    for k, task in SAME_AS.items():
        a = labels[k].to_numpy()
        b = aim1[task].astype("Float64").to_numpy(dtype=float, na_value=np.nan)
        same_na = np.array_equal(np.isnan(a), np.isnan(b))
        same = same_na and np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)])
        check[k] = {"aim1_task": task, "identical": bool(same), "labelled": int((~np.isnan(a)).sum()),
                    "aim1_labelled": int((~np.isnan(b)).sum()),
                    "differ": int(np.sum((np.isnan(a) != np.isnan(b)) | (~np.isnan(a) & ~np.isnan(b) & (a != b))))}

    src = [LABELS_DIR / clinical.BT_FILE, LABELS_DIR / clinical.CDR_FILE, Path(cfg["paths"]["labels"])]
    labels.to_parquet(out / "labels.parquet", index=False)
    write_provenance(out / "labels.parquet", src, {"step": "X12.1"})
    counts.to_csv(out / "counts.tsv", sep="\t", index=False)
    write_provenance(out / "counts.tsv", src, {"step": "X12.1", "floor": clinical.FLOOR})
    write_json(out / "check.json", check, src, {"step": "X12.1"})
    pd.set_option("display.width", 220)
    print(counts.drop(columns=["source", "rule"]).to_string(index=False))
    print(check)


if __name__ == "__main__":
    main()
