"""The transcriptome-wide scan: gene names, tertile labels, aliquot choice, and one gene's scan."""
import numpy as np
import pandas as pd
import pytest

from slidewas import spa
from slidewas.steps import x22_expression as x22


def test_gene_key_names_files_without_question_marks_or_bars():
    assert x22.gene_key("?|100130426") == "NA_100130426"
    assert x22.gene_key("SLC35E2|9906") == "SLC35E2_9906"
    assert x22.gene_key("HLA-A|3105") == "HLA-A_3105"
    assert x22.gene_key("A/B|1") == "A-B_1"


def test_tertile_label_takes_the_top_and_bottom_thirds():
    v = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, np.nan], dtype=float)
    y, lo, hi, s0, s1 = x22.tertile_label(v)
    assert list(y[:3]) == [0, 0, 0] and list(y[6:9]) == [1, 1, 1]
    assert np.isnan(y[3:6]).all() and np.isnan(y[9])
    assert lo < hi and s0 == pytest.approx(1 / 3) and s1 == pytest.approx(1 / 3)


def test_tertile_label_ties_at_a_cut_enlarge_the_group():
    v = np.r_[np.zeros(60), np.arange(1, 41)].astype(float)      # 60 % zeros
    y, lo, hi, s0, s1 = x22.tertile_label(v)
    assert lo == 0 and s0 == pytest.approx(0.6) and s0 > x22.MAX_GROUP


def test_tertile_label_with_equal_cuts_labels_nobody():
    y, lo, hi, s0, s1 = x22.tertile_label(np.r_[np.zeros(90), np.ones(10)])
    assert lo == hi and np.isnan(y).all() and s0 == 0 and s1 == 0


def test_aliquots_keep_primary_tumours_and_flag_do_not_use():
    header = pd.Index(["TCGA-AA-0001-01A-11R-X-07", "TCGA-AA-0001-11A-11R-X-07", "TCGA-AA-0002-01A-11R-X-07",
                       "TCGA-AA-0003-06A-11R-X-07", "TCGA-ZZ-9999-01A-11R-X-07"])
    q = pd.DataFrame({"aliquot_barcode": ["TCGA-AA-0002-01A-11R-X-07"], "platform": ["IlluminaHiSeq_RNASeqV2"],
                      "Do_not_use": ["True"]})
    a = x22.aliquots(np.array(["TCGA-AA-0001", "TCGA-AA-0002", "TCGA-AA-0003"]), header, q)
    assert list(a.patient_id) == ["TCGA-AA-0001", "TCGA-AA-0002"]           # normal (11) and metastasis (06) out
    assert list(a.do_not_use) == [False, True]


def test_aliquots_refuse_two_primary_aliquots_for_one_patient():
    header = pd.Index(["TCGA-AA-0001-01A-11R-X-07", "TCGA-AA-0001-01B-11R-X-07"])
    q = pd.DataFrame({"aliquot_barcode": [], "platform": [], "Do_not_use": []})
    with pytest.raises(ValueError):
        x22.aliquots(np.array(["TCGA-AA-0001"]), header, q)


def synthetic(n=150, w=40, sites=5, seed=0):
    rng = np.random.default_rng(seed)
    site = np.repeat(np.array([f"S{i}" for i in range(sites)]), n // sites)
    fold = np.repeat(np.arange(sites), n // sites)
    H = rng.dirichlet(np.ones(w) * 0.3, size=n)
    H[H < 0.01] = 0
    return H, site, fold, rng


def test_gene_labels_apply_the_cuts_and_the_floor():
    H, site, fold, rng = synthetic()
    E = np.vstack([rng.normal(size=150), np.r_[np.zeros(100), rng.normal(size=50)], rng.normal(size=150)])
    E[2, 30:] = np.nan                                            # 30 patients only: under the floor of 20 + 20
    Y, T, genes = x22.gene_labels(E, np.array(["A|1", "B|2", "C|3"]), site)
    assert list(genes.cuts_pass) == [True, False, True]
    assert list(genes.floor_pass) == [True, False, False]
    assert np.isnan(Y[1]).all() and not T[1].any()
    assert genes.cases[0] == 50 and genes.controls[0] == 50


def test_one_gene_scans_nulls_and_folds(tmp_path):
    H, site, fold, rng = synthetic()
    y, *_ = x22.tertile_label(H[:, 0] + rng.normal(scale=0.02, size=150))
    t = x22.tested_mask("binary", pd.DataFrame({"y": y}), site)
    timing, nulls, small, hist, folds, strs = x22.one_gene(H, site, fold, y, t, "G_1", "test", tmp_path)
    tab = pd.read_parquet(tmp_path / "G_1.parquet")
    rows = np.flatnonzero(t)
    X = H[np.ix_(rows, tab.idx.to_numpy())]
    ref = spa.scan(X, "binary", site[rows], X == 0, y=y[rows])
    np.testing.assert_allclose(tab.z, ref["z"])
    np.testing.assert_allclose(tab.p_two, ref["p_two"])
    assert timing["strings"] == len(tab) and timing["patients"] == len(rows)
    assert len(nulls) == x22.N_NULL_GENE and hist.sum() == x22.N_NULL_GENE * len(tab)
    assert len(folds) == x22.N_FOLDS
    again = x22.one_gene(H, site, fold, y, t, "G_1", "test", tmp_path)
    assert [n["min_p"] for n in again[1]] == [n["min_p"] for n in nulls]     # seeded nulls


def test_counts_below_from_p_and_from_the_histogram_agree():
    from slidewas.steps import x22_summary as sm
    from slidewas.steps.x12_phewas import BINS
    rng = np.random.default_rng(3)
    p = 10.0 ** -rng.uniform(0, 12, 50_000)
    hist = np.histogram(-np.log10(np.clip(p, 1e-30, 1)), BINS)[0]
    direct = sm.counts_below(p)
    via = sm.hist_counts_below(hist, BINS)
    assert direct[0] == len(p)
    assert np.abs(direct - via).max() <= 50          # bin-edge rounding only
    assert (np.diff(direct) <= 0).all()


def test_hist_counts_below_refuses_edges_off_the_bins():
    from slidewas.steps import x22_summary as sm
    from slidewas.steps.x12_phewas import BINS
    with pytest.raises(ValueError):
        sm.hist_counts_below(np.zeros(len(BINS) - 1, dtype=int), BINS, edges=np.array([0.05]))


def test_replicate_records_a_fold_with_no_tested_string():
    H, site, fold, rng = synthetic()
    H = np.where(rng.uniform(size=H.shape) < 0.02, H, 0.0)       # sparse: no string reaches 20 carriers in a fold
    y, *_ = x22.tertile_label(rng.normal(size=150))
    recs, strs = x22.replicate(H, site, fold, y, "G_1")
    assert len(recs) == x22.N_FOLDS and all(r["calls"] == 0 for r in recs)
    assert any(r.get("strings") == 0 and r["patients_train"] > 0 for r in recs) and strs == []
