"""X12.1: the labels of the PheWAS, from the TCGA-BRCA clinical tables.

Sources (both already on disk, used by Aim 1):
  bt   the BCR clinical patient table, `nationwidechildrens.org_clinical_patient_brca.txt` (two header rows skipped);
  cdr  the TCGA Pan-Cancer Clinical Data Resource (Liu et al. 2018), `TCGA-CDR-SupplementalTableS1.xlsx`, sheet TCGA-CDR,
       for the survival end points (event and time in days).
Each label is binary (1 / 0), continuous, or survival (event, time). A value not listed in a rule is missing.
Histologic grade is not in either table (CDR: all "[Not Available]" for BRCA; bt: no grade field), so it has no label.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

BT_FILE = "nationwidechildrens.org_clinical_patient_brca.txt"
CDR_FILE = "TCGA-CDR-SupplementalTableS1.xlsx"


@dataclass(frozen=True)
class Label:
    key: str
    category: str
    kind: str           # binary, continuous, survival
    source: str         # the column(s) it is built from
    rule: str           # the coding, in words
    build: Callable[[pd.DataFrame], pd.DataFrame]   # patients x (y) or (event, time), index patient_id


def _map(col: str, ones, zeros) -> Callable[[pd.DataFrame], pd.DataFrame]:
    ones, zeros = set(ones), set(zeros)

    def f(t):
        v = t[col].astype(str).str.strip()
        y = np.where(v.isin(ones), 1.0, np.where(v.isin(zeros), 0.0, np.nan))
        return pd.DataFrame({"y": y}, index=t.index)
    return f


def _prefix(col: str, ones, zeros) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """1 if the value starts with a prefix in `ones`, 0 if with one in `zeros`."""
    def f(t):
        v = t[col].astype(str).str.strip()
        one = v.apply(lambda s: any(s.startswith(p) for p in ones))
        zero = v.apply(lambda s: any(s.startswith(p) for p in zeros))
        return pd.DataFrame({"y": np.where(one, 1.0, np.where(zero, 0.0, np.nan))}, index=t.index)
    return f


def _number(col: str) -> Callable[[pd.DataFrame], pd.DataFrame]:
    def f(t):
        return pd.DataFrame({"y": pd.to_numeric(t[col], errors="coerce").astype(float)}, index=t.index)
    return f


def _survival(end: str) -> Callable[[pd.DataFrame], pd.DataFrame]:
    def f(t):
        e = pd.to_numeric(t[f"cdr_{end}"], errors="coerce")
        tm = pd.to_numeric(t[f"cdr_{end}.time"], errors="coerce")
        ok = e.isin([0, 1]) & tm.notna() & (tm >= 0)
        return pd.DataFrame({"event": e.where(ok), "time": tm.where(ok)}, index=t.index)
    return f


STAGE = {"Stage I": 1, "Stage IA": 1, "Stage IB": 1, "Stage II": 2, "Stage IIA": 2, "Stage IIB": 2,
         "Stage III": 3, "Stage IIIA": 3, "Stage IIIB": 3, "Stage IIIC": 3, "Stage IV": 4}


def _stage_group(t):
    return t["ajcc_pathologic_tumor_stage"].astype(str).str.strip().map(STAGE).astype(float)


def _stage_iii_iv(t):
    s = _stage_group(t)
    return pd.DataFrame({"y": np.where(s.isna(), np.nan, (s >= 3).astype(float))}, index=t.index)


def _stage_ordinal(t):
    return pd.DataFrame({"y": _stage_group(t)}, index=t.index)


def _side(t):
    """Left (1) or right (0) from every part of anatomic_neoplasm_subdivision; both or neither: missing."""
    v = t["anatomic_neoplasm_subdivision"].astype(str)
    parts = v.str.split("|")
    left = parts.apply(lambda ps: all(p.strip().startswith("Left") for p in ps))
    right = parts.apply(lambda ps: all(p.strip().startswith("Right") for p in ps))
    return pd.DataFrame({"y": np.where(left, 1.0, np.where(right, 0.0, np.nan))}, index=t.index)


def _nodal(t):
    """Aim 1's T11 rule (aim1.labels.rules.nodal_status): N1-N3 against N0; NX and missing excluded."""
    v = t["ajcc_nodes_pathologic_pn"].astype(str).str.strip()
    y = np.where(v.str.startswith("N0"), 0.0, np.where(v.str[:2].isin(["N1", "N2", "N3"]), 1.0, np.nan))
    return pd.DataFrame({"y": y}, index=t.index)


def _n2_n3(t):
    v = t["ajcc_nodes_pathologic_pn"].astype(str).str.strip()
    y = np.where(v.str[:2].isin(["N2", "N3"]), 1.0, np.where(v.str[:2].isin(["N0", "N1"]), 0.0, np.nan))
    return pd.DataFrame({"y": y}, index=t.index)


MASTECTOMY = ("Modified Radical Mastectomy", "Simple Mastectomy")
ALND = ("Axillary lymph node dissection alone", "Sentinel lymph node biopsy plus axillary dissection")
STATUS1, STATUS0 = ("Positive",), ("Negative",)   # Aim 1's ihc_status: Not Evaluated and Indeterminate excluded

LABELS: list[Label] = [
    # stage and spread
    Label("stage_III_IV", "stage", "binary", "bt ajcc_pathologic_tumor_stage",
          "Stage III, IIIA-C or IV (1) against Stage I, IA, IB, II, IIA, IIB (0); Stage X, discrepancy, missing excluded",
          _stage_iii_iv),
    Label("stage_ordinal", "stage", "continuous", "bt ajcc_pathologic_tumor_stage",
          "Stage group I = 1, II = 2, III = 3, IV = 4 (sub-stages pooled)", _stage_ordinal),
    Label("pT3_T4", "stage", "binary", "bt ajcc_tumor_pathologic_pt",
          "T3* or T4* (1) against T1* or T2* (0); TX excluded", _prefix("ajcc_tumor_pathologic_pt", ("T3", "T4"), ("T1", "T2"))),
    Label("pT2_plus", "stage", "binary", "bt ajcc_tumor_pathologic_pt",
          "T2*, T3* or T4* (1) against T1* (0); TX excluded",
          _prefix("ajcc_tumor_pathologic_pt", ("T2", "T3", "T4"), ("T1",))),
    Label("pN_positive", "stage", "binary", "bt ajcc_nodes_pathologic_pn",
          "N1-N3 (1) against N0 (0), Aim 1's T11 rule; NX excluded (positive control: equals T11)", _nodal),
    Label("pN2_N3", "stage", "binary", "bt ajcc_nodes_pathologic_pn",
          "N2* or N3* (1) against N0* or N1* (0); NX excluded", _n2_n3),
    Label("pM1", "stage", "binary", "bt ajcc_metastasis_pathologic_pm",
          "M1 (1) against M0 or cM0 (i+) (0); MX excluded", _map("ajcc_metastasis_pathologic_pm", ("M1",), ("M0", "cM0 (i+)"))),
    Label("nodes_positive_he", "stage", "continuous", "bt lymph_nodes_examined_he_count",
          "Number of positive lymph nodes by H&E", _number("lymph_nodes_examined_he_count")),
    # age and demographics
    Label("age", "demographics", "continuous", "bt age_at_diagnosis", "Age at diagnosis, years", _number("age_at_diagnosis")),
    Label("postmenopausal", "demographics", "binary", "bt menopause_status",
          "Post (1) against Pre (0); peri, indeterminate, missing excluded",
          _prefix("menopause_status", ("Post",), ("Pre",))),
    Label("black_vs_white", "demographics", "binary", "bt race", "Black or African American (1) against White (0)",
          _map("race", ("BLACK OR AFRICAN AMERICAN",), ("WHITE",))),
    Label("asian_vs_white", "demographics", "binary", "bt race", "Asian (1) against White (0)",
          _map("race", ("ASIAN",), ("WHITE",))),
    Label("hispanic", "demographics", "binary", "bt ethnicity", "Hispanic or Latino (1) against not (0)",
          _map("ethnicity", ("HISPANIC OR LATINO",), ("NOT HISPANIC OR LATINO",))),
    Label("male", "demographics", "binary", "bt gender", "Male (1) against female (0)", _map("gender", ("MALE",), ("FEMALE",))),
    # outcome
    Label("OS", "outcome", "survival", "cdr OS, OS.time", "Overall survival: death from any cause, days", _survival("OS")),
    Label("PFI", "outcome", "survival", "cdr PFI, PFI.time", "Progression-free interval (CDR's recommended end point), days",
          _survival("PFI")),
    Label("DSS", "outcome", "survival", "cdr DSS, DSS.time", "Disease-specific survival, days", _survival("DSS")),
    Label("DFI", "outcome", "survival", "cdr DFI, DFI.time", "Disease-free interval, days", _survival("DFI")),
    Label("with_tumor", "outcome", "binary", "bt tumor_status", "With tumor (1) against tumor free (0) at last contact",
          _map("tumor_status", ("WITH TUMOR",), ("TUMOR FREE",))),
    Label("new_tumor_event", "outcome", "binary", "bt new_tumor_event_dx_indicator", "Yes (1) against no (0)",
          _map("new_tumor_event_dx_indicator", ("YES",), ("NO",))),
    # pathology (positive controls)
    Label("ER_ihc", "pathology", "binary", "bt er_status_by_ihc",
          "Positive (1) against negative (0), Aim 1's rule (positive control: equals T2)",
          _map("er_status_by_ihc", STATUS1, STATUS0)),
    Label("PR_ihc", "pathology", "binary", "bt pr_status_by_ihc",
          "Positive (1) against negative (0), Aim 1's rule (positive control: equals T3)",
          _map("pr_status_by_ihc", STATUS1, STATUS0)),
    Label("HER2_ihc", "pathology", "binary", "bt her2_status_by_ihc", "Positive (1) against negative (0); equivocal excluded",
          _map("her2_status_by_ihc", STATUS1, STATUS0)),
    Label("lobular_vs_ductal", "pathology", "binary", "bt histological_type",
          "Infiltrating lobular (1) against infiltrating ductal (0)",
          _map("histological_type", ("Infiltrating Lobular Carcinoma",), ("Infiltrating Ductal Carcinoma",))),
    Label("mucinous_vs_ductal", "pathology", "binary", "bt histological_type",
          "Mucinous (1) against infiltrating ductal (0)",
          _map("histological_type", ("Mucinous Carcinoma",), ("Infiltrating Ductal Carcinoma",))),
    Label("margin_positive", "pathology", "binary", "bt margin_status", "Positive or close (1) against negative (0)",
          _map("margin_status", ("Positive", "Close"), ("Negative",))),
    Label("other_malignancy", "pathology", "binary", "bt history_other_malignancy", "Yes (1) against no (0)",
          _map("history_other_malignancy", ("Yes",), ("No",))),
    # treatment and procedure
    Label("mastectomy", "treatment", "binary", "bt surgical_procedure_first",
          "Modified radical or simple mastectomy (1) against lumpectomy (0); other excluded",
          _map("surgical_procedure_first", MASTECTOMY, ("Lumpectomy",))),
    Label("axillary_dissection", "treatment", "binary", "bt axillary_staging_method",
          "Axillary dissection, alone or after sentinel biopsy (1) against sentinel biopsy alone (0)",
          _map("axillary_staging_method", ALND, ("Sentinel node biopsy alone",))),
    Label("radiation_adjuvant", "treatment", "binary", "bt radiation_treatment_adjuvant", "Yes (1) against no (0)",
          _map("radiation_treatment_adjuvant", ("YES",), ("NO",))),
    Label("pharma_adjuvant", "treatment", "binary", "bt pharmaceutical_tx_adjuvant", "Yes (1) against no (0)",
          _map("pharmaceutical_tx_adjuvant", ("YES",), ("NO",))),
    Label("neoadjuvant", "treatment", "binary", "bt history_neoadjuvant_treatment", "Yes (1) against no (0)",
          _map("history_neoadjuvant_treatment", ("Yes",), ("No",))),
    # collection
    Label("prospective", "collection", "binary", "bt prospective_collection", "Prospective (1) against retrospective (0)",
          _map("prospective_collection", ("YES",), ("NO",))),
    Label("dx_year", "collection", "continuous", "bt initial_pathologic_dx_year", "Year of the initial pathologic diagnosis",
          _number("initial_pathologic_dx_year")),
    Label("core_biopsy_dx", "collection", "binary", "bt method_initial_path_dx",
          "Core needle biopsy (1) against tumor resection, excisional or incisional biopsy (0); other methods excluded",
          _map("method_initial_path_dx", ("Core needle biopsy",),
               ("Tumor resection", "Excisional Biopsy", "Incisional Biopsy"))),
    # negative control
    Label("left_side", "negative control", "binary", "bt anatomic_neoplasm_subdivision",
          "Left (1) against right (0), every listed part on one side; both or missing excluded", _side),
]

FLOOR = {"binary": 20, "continuous": 200, "survival": 20}   # cases and controls / patients / events, among the tested


def read_tables(labels_dir) -> pd.DataFrame:
    """bt joined with the cdr survival columns (prefixed cdr_), index = patient barcode."""
    from pathlib import Path
    d = Path(labels_dir)
    bt = pd.read_csv(d / BT_FILE, sep="\t", skiprows=[1, 2], dtype=str).set_index("bcr_patient_barcode")
    cdr = pd.read_excel(d / CDR_FILE, sheet_name="TCGA-CDR")
    cdr = cdr[cdr["type"] == "BRCA"].set_index("bcr_patient_barcode")
    surv = cdr[[c for c in cdr.columns if c.split(".")[0] in ("OS", "PFI", "DSS", "DFI")]].add_prefix("cdr_")
    if not bt.index.is_unique or not surv.index.is_unique:
        raise ValueError("A patient appears twice in a clinical table.")
    return bt.join(surv, how="left")


def build_all(tables: pd.DataFrame, patients) -> dict[str, pd.DataFrame]:
    """Each label over `patients` (missing where a patient has no clinical row)."""
    t = tables.reindex(pd.Index(patients, name="patient_id"))
    return {lab.key: lab.build(t) for lab in LABELS}
