import json
import math

import numpy as np
import pandas as pd
import pytest

from slidewas.io import load_config
from slidewas.steps import x14_intervals, x14_reference, x14_verdict
from slidewas.transfer import DECIDING, JUDGED, REFEREES, verdict

REF = {"coverage": 0.802, "purity_gigapath": 0.461, "purity_virchow2": 0.577}


def test_constants_defined_once():
    assert JUDGED == "all5__full" and DECIDING == ("gigapath", "virchow2") and len(REFEREES) == 4
    assert x14_verdict.JUDGED is JUDGED and x14_verdict.DECIDING is DECIDING and x14_reference.REFEREES is DECIDING


def row(c, g, v):
    return {"coverage": c, "purity_gigapath": g, "purity_virchow2": v}


def test_anti_goal():
    a = x14_verdict.anti_goal
    assert a(row(0.85, 0.40, 0.577), REF, 0.01)             # coverage up, GigaPath down by 0.061
    assert not a(row(0.80, 0.40, 0.577), REF, 0.01)         # coverage not above reference
    assert not a(row(0.85, 0.451, 0.567), REF, 0.01)        # drop of exactly the margin
    assert a(row(0.85, 0.461, 0.5669), REF, 0.01)           # Virchow2 drop just above the margin


def refit(cov=0.802, gp=0.461, vi=0.577):
    return pd.DataFrame([{"code": "pq_m3b8", "coverage_refit": cov, "purity_refit_gigapath": gp,
                          "purity_refit_virchow2": vi}])


def test_check_x8_row_reads_all_three_from_config():
    cfg = load_config()
    assert x14_reference.check_x8_row(refit(), cfg)["coverage_refit"] == 0.802
    for bad in (refit(cov=0.81), refit(gp=0.47), refit(vi=0.57)):
        with pytest.raises(ValueError):
            x14_reference.check_x8_row(bad, cfg)
    cfg2 = {"transfer": {"reference": {"coverage": 0.81, "gigapath": 0.461, "virchow2": 0.577}}}
    with pytest.raises(ValueError):      # expected values come from the config, not from literals
        x14_reference.check_x8_row(refit(), cfg2)


def test_json_has_no_bare_nan(tmp_path):
    p = tmp_path / "a.json"
    x14_verdict.write_json_nan_safe(p, {"a": float("nan"), "b": [1.0, float("nan")], "c": {"d": np.float64("nan")}, "e": 1})
    txt = p.read_text()
    assert "NaN" not in txt and json.loads(txt) == {"a": None, "b": [1.0, None], "c": {"d": None}, "e": 1}


def fit(name, c, g, v):
    return {"fit": name, **row(c, g, v)}


def test_assemble_judged_fails_with_per_criterion_flags():
    floor, margin = 0.80, 0.01
    rows = [fit(JUDGED, 0.886, 0.437, 0.5464), fit("all5__b04", 0.9, 0.46, 0.58)]
    res = x14_verdict.assemble(rows, REF, floor, margin)
    assert res["pass"] is False and res["judged_fit"] == JUDGED
    assert res["coverage_ok"] and not res["gigapath_ok"] and not res["virchow2_ok"]
    assert res["coverage_up_purity_down"] is True
    assert res["anti_goal_fits"] == [JUDGED] and res["secondary"]["all5__b04"]["pass"] is True


def test_assemble_without_judged_is_null():
    res = x14_verdict.assemble([fit("bcnb__b04", 0.9, 0.46, 0.58)], REF, 0.8, 0.01)
    assert res["pass"] is None and JUDGED in res["reason"]


def test_preflight(tmp_path):
    d = tmp_path / "fits"
    d.mkdir()
    for n in ("a__b04", "b__b04"):
        np.save(d / f"codes_{n}.npy", np.zeros((1, 3), np.uint8))
    (d / "report_a__b04.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="b__b04"):
        x14_verdict.preflight([("a__b04", d), ("b__b04", d)], smoke=True)
    (d / "report_b__b04.json").write_text("{}")
    x14_verdict.preflight([("a__b04", d), ("b__b04", d)], smoke=True)
    with pytest.raises(ValueError, match="62"):
        x14_verdict.preflight([("a__b04", d), ("b__b04", d)], smoke=False)
    names = [(f"n{i}", d) for i in range(62)]
    for n, _ in names:
        np.save(d / f"codes_{n}.npy", np.zeros((1, 3), np.uint8))
        (d / f"report_{n}.json").write_text("{}")
    x14_verdict.preflight(names, smoke=False)


def test_reference_required_unless_opted_out(tmp_path):
    with pytest.raises(FileNotFoundError, match="reference.tsv"):
        x14_verdict.read_reference(tmp_path / "reference.tsv", allow_missing=False)
    assert x14_verdict.read_reference(tmp_path / "reference.tsv", allow_missing=True) is None


# ---- x14_intervals ----

def test_boot_interval_known_vector_and_nan_skipped():
    v = np.array([0.0, 1.0, np.nan, 1.0, 0.0, np.nan])
    est, lo, hi, n = x14_intervals.interval(v, seed_rng=np.random.default_rng(1), n_boot=2000)
    assert n == 4 and est == pytest.approx(0.5)
    # patients are 0,1,1,0 (NaN dropped): replicate the draws by hand
    rng = np.random.default_rng(1)
    w = np.array([0.0, 1.0, 1.0, 0.0])
    means = np.array([w[rng.integers(0, 4, 4)].mean() for _ in range(2000)])
    assert (lo, hi) == pytest.approx(tuple(np.percentile(means, [2.5, 97.5])))
    assert 0.0 <= lo < 0.5 < hi <= 1.0


def test_interval_constant_vector_is_degenerate():
    est, lo, hi, n = x14_intervals.interval(np.full(50, 0.3), np.random.default_rng(0), 200)
    assert (est, n) == (pytest.approx(0.3), 50) and lo == pytest.approx(0.3) and hi == pytest.approx(0.3)


def test_interval_rows_cover_requested_metrics():
    res = {"coverage_by_patient": np.array([1.0, 0.0, 1.0, 1.0]), "purity_by_patient_gigapath": np.array([0.5, np.nan, 0.4, 0.6])}
    rows = x14_intervals.interval_rows("f", res, ("gigapath",), lambda: np.random.default_rng(0), 100)
    assert [(r["fit"], r["metric"], r["n_patients"]) for r in rows] == [("f", "coverage", 4), ("f", "purity_gigapath", 3)]
    assert all(r["lo"] <= r["estimate"] <= r["hi"] for r in rows)


def test_shuffled_keeps_strings_and_sizes():
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 4, size=(1000, 3), dtype=np.uint8)
    s = x14_reference.shuffled(codes, np.random.default_rng(1))
    assert s.shape == codes.shape and s.dtype == codes.dtype
    a, ca = np.unique(codes, axis=0, return_counts=True)
    b, cb = np.unique(s, axis=0, return_counts=True)
    assert np.array_equal(a, b) and np.array_equal(ca, cb)          # same strings, same sizes
    assert (s != codes).any(axis=1).mean() > 0.5                     # but on other tiles
    assert np.array_equal(s, x14_reference.shuffled(codes, np.random.default_rng(1)))


def test_chance_rows():
    fitted = {"coverage": 0.90, "purity_gigapath": 0.401, "purity_virchow2": 0.489, "effective_strings": 834.6,
              "studies": "camelyon16"}
    scored = {"coverage": 0.92, "purity_gigapath": -0.002, "purity_virchow2": 0.0, "effective_strings": 834.6,
              "purity_by_patient_gigapath": np.zeros(3)}
    rows = x14_reference.chance_rows(fitted, scored, "camelyon16__full")
    assert [r["strings"] for r in rows] == ["fitted", "shuffled"]
    assert list(rows[0]) == ["fit", "strings", "coverage", "purity_gigapath", "purity_virchow2", "effective_strings"]
    assert rows[1]["purity_gigapath"] == -0.002 and rows[0]["purity_virchow2"] == 0.489
