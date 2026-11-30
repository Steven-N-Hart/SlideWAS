import numpy as np
import pandas as pd

import faiss

from slidewas.transfer import (STUDIES, subsets, study_slides, sample_rows, evaluate_codes,
                               fit_pq, code_tiles, quantization_error, fit_name, verdict)
from slidewas.io import load_config

STRATA = {"b": "breast", "n1": "lymph_node", "n2": "lymph_node"}


def make(sizes, n_slides=10):
    """A study of n_slides equal slides holding `sizes` tiles in total."""
    per = sizes // n_slides
    start = np.arange(n_slides) * per
    return pd.DataFrame({"slide": [f"s{i}" for i in range(n_slides)], "start": start, "stop": start + per})


def test_subsets_are_31_nonempty_and_unique():
    s = subsets()
    assert len(s) == 31 and len(set(s)) == 31 and () not in s
    assert [len(x) for x in s] == sorted(len(x) for x in s)


def test_config_agrees_with_studies():
    cfg = load_config()
    assert {k: v["stratum"] for k, v in cfg["transfer"]["studies"].items()} == STUDIES


def test_sample_splits_budget_by_stratum_then_study():
    slides = {"b": make(5000), "n1": make(5000), "n2": make(5000)}
    rows, rep = sample_rows(slides, STRATA, budget=1000, cap=10_000, rng=np.random.default_rng(0))
    assert rep["per_study"] == {"b": 500, "n1": 250, "n2": 250} and rep["shortfall"] == 0


def test_sample_redistributes_when_a_study_is_short():
    slides = {"b": make(5000), "n1": make(100), "n2": make(5000)}
    rows, rep = sample_rows(slides, STRATA, budget=1000, cap=10_000, rng=np.random.default_rng(0))
    assert rep["per_study"]["n1"] == 100 and rep["per_study"]["n2"] == 400


def test_sample_reports_shortfall():
    slides = {"b": make(100), "n1": make(100), "n2": make(100)}
    rows, rep = sample_rows(slides, STRATA, budget=10_000, cap=5, rng=np.random.default_rng(0))
    assert rep["got"] < rep["requested"] and rep["shortfall"] == rep["requested"] - rep["got"]


def test_sample_respects_slide_cap_and_is_deterministic():
    slides = {"b": make(5000), "n1": make(5000), "n2": make(5000)}
    a, _ = sample_rows(slides, STRATA, budget=1000, cap=30, rng=np.random.default_rng(7))
    b, _ = sample_rows(slides, STRATA, budget=1000, cap=30, rng=np.random.default_rng(7))
    for s, df in slides.items():
        assert np.array_equal(a[s], b[s]) and np.all(np.diff(a[s]) > 0)
        for st, sp in zip(df["start"], df["stop"]):
            assert ((a[s] >= st) & (a[s] < sp)).sum() <= 30


def test_study_slides_reads_index(tmp_path):
    p = tmp_path / "i.tsv"
    p.write_text("cohort\tjob_dir\tslide\tstart\tstop\nx\tx\t1\t0\t5\nx\tx\t2\t5\t9\n")
    cfg = {"transfer": {"studies": {"bcnb": {"index": str(p)}}}}
    df = study_slides(cfg, "bcnb")
    assert list(df.columns) == ["slide", "start", "stop"] and df["stop"].tolist() == [5, 9]


def toy(n=400, dim=12, seed=0):
    return np.random.default_rng(seed).standard_normal((n, dim)).astype(np.float32)


def test_fit_is_deterministic_for_a_seed():
    x = toy()
    a, b = fit_pq(x, 3, 4, seed=7, niter=5), fit_pq(x, 3, 4, seed=7, niter=5)
    assert (code_tiles(a, x) == code_tiles(b, x)).all()


def test_code_tiles_chunked_equals_unchunked():
    x = toy()
    pq = fit_pq(x, 3, 4, seed=1, niter=5)
    codes = code_tiles(pq, x, chunk=17)
    assert codes.dtype == np.uint8 and codes.shape == (400, pq.code_size)
    assert (codes == pq.compute_codes(x)).all()


def test_quantization_error_is_zero_when_codebook_is_exact():
    x = toy(16, 4, seed=3)
    pq = fit_pq(x, 1, 4, seed=1, niter=5)
    assert quantization_error(pq, x, np.arange(16)) < 1e-10


def test_fit_name():
    assert fit_name(("bcnb", "herohe"), "b04") == "bcnb+herohe__b04"
    assert fit_name(tuple(STUDIES), "full") == "all5__full"


# ---- evaluate_codes ----
import os
from pathlib import Path

import pytest

from slidewas.data import Cohort

REFS = ("gigapath", "virchow2", "uni_v2", "ctranspath")
N_PAT, TILES_PER = 50, 8


@pytest.fixture
def toy_cohort(tmp_path):
    rng = np.random.default_rng(0)
    pat = pd.DataFrame({"patient_id": [f"p{i}" for i in range(N_PAT)], "site": "A",
                        "outer_fold": np.arange(N_PAT) % 5, "y": rng.integers(0, 2, N_PAT).astype(float)})
    pat.loc[::7, "y"] = np.nan
    tp = np.repeat(np.arange(N_PAT, dtype=np.int32), TILES_PER)
    co = Cohort(patients=pat, tile_patient=tp, n_tiles=len(tp))
    for r in REFS:
        np.save(tmp_path / f"{r}.npy", rng.normal(size=(co.n_tiles, 4)).astype(np.float32))
        np.save(tmp_path / f"{r}_nsub.npy", np.ones(co.n_tiles, np.int32))
    return co, {"n_folds": 5}, tmp_path


def test_evaluate_rejects_wrong_length(toy_cohort):
    co, cfg, d = toy_cohort
    with pytest.raises(ValueError):
        evaluate_codes(np.zeros((co.n_tiles - 1, 3), np.uint8), cfg, co, d)


@pytest.mark.filterwarnings("ignore:invalid value encountered in divide:RuntimeWarning")  # one string: cosine against the mean is 0/0 by design
def test_evaluate_handles_few_strings(toy_cohort):
    co, cfg, d = toy_cohort
    r = evaluate_codes(np.zeros((co.n_tiles, 3), np.uint8), cfg, co, d)
    assert r["strings_in_use"] == 1 and 0.0 <= r["coverage"] <= 1.0
    assert r["effective_strings"] == pytest.approx(1.0)
    lab = co.labelled()
    assert len(r["coverage_by_patient"]) == lab.sum()
    for ref in REFS:
        assert f"purity_{ref}" in r and len(r[f"purity_by_patient_{ref}"]) == lab.sum()
        # one string equals the training mean, so its centred cosine is undefined: NaN, not an error
        assert np.isnan(r[f"purity_{ref}"])


def test_evaluate_scores_only_the_named_referees(toy_cohort):
    co, cfg, d = toy_cohort
    codes = np.random.default_rng(1).integers(0, 4, (co.n_tiles, 3)).astype(np.uint8)
    r = evaluate_codes(codes, cfg, co, d, referees=("gigapath", "virchow2"))
    assert "purity_gigapath" in r and "purity_virchow2" in r
    assert not any("uni_v2" in k or "ctranspath" in k for k in r)
    full = evaluate_codes(codes, cfg, co, d)
    assert all(f"purity_{ref}" in full for ref in REFS)
    assert full["purity_gigapath"] == pytest.approx(r["purity_gigapath"], nan_ok=True)


def test_verdict_boundaries():
    ref = {"coverage": 0.802, "purity_gigapath": 0.461, "purity_virchow2": 0.577}
    ext = lambda c, g, v: {"coverage": c, "purity_gigapath": g, "purity_virchow2": v}
    assert verdict(ext(0.80, 0.451, 0.567), ref, 0.80, 0.01)["pass"]          # exact floor, exact 0.01 drop
    assert not verdict(ext(0.7999, 0.461, 0.577), ref, 0.80, 0.01)["pass"]
    assert not verdict(ext(0.90, 0.4509, 0.577), ref, 0.80, 0.01)["pass"]     # GigaPath drop > 0.01
    assert verdict(ext(0.81, 0.50, 0.60), ref, 0.80, 0.01)["pass"]            # higher purity passes


def test_evaluate_unique_codes_cover_nothing(toy_cohort):
    co, cfg, d = toy_cohort
    codes = np.stack([np.arange(co.n_tiles) % 256, np.arange(co.n_tiles) // 256, np.zeros(co.n_tiles)], 1).astype(np.uint8)
    r = evaluate_codes(codes, cfg, co, d)
    assert r["coverage"] == 0.0


@pytest.mark.integration
def test_evaluate_matches_x8():
    from slidewas.data import load_cohort
    from slidewas.io import step_dir
    cfg = load_config()
    cov_dir, pur_dir = step_dir(cfg, "x8_coverage"), step_dir(cfg, "x8_purity")
    if not pur_dir.exists():
        pytest.skip("x8_purity absent")
    ref_dir = step_dir(cfg, "x8_referees")
    cov = pd.read_csv(cov_dir / "coverage.tsv", sep="\t").set_index("code")
    pur = pd.read_csv(pur_dir / "purity.tsv", sep="\t").set_index(["referee", "code"])
    co = load_cohort(cfg)
    codes = np.load(step_dir(cfg, "x4_strings") / "m3" / "codes.npy")
    r = evaluate_codes(codes, cfg, co, ref_dir)
    assert r["coverage"] == pytest.approx(cov.loc["pq_m3b8", "coverage_ge20"], abs=1e-9)
    assert r["effective_strings"] == pytest.approx(cov.loc["pq_m3b8", "effective_strings"], abs=1e-9)
    assert r["strings_in_use"] == cov.loc["pq_m3b8", "strings_in_use"]
    for ref in REFS:
        assert r[f"purity_{ref}"] == pytest.approx(pur.loc[(ref, "pq_m3b8"), "purity"], abs=1e-6)
