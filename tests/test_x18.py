import numpy as np
import pandas as pd
import pytest

from slidewas.steps import x18_codes, x18_compare, x18_eval


def test_check2_passes_on_equal_views_and_fails_on_turned_ones():
    rng = np.random.default_rng(0)
    x17 = rng.standard_normal((30, 8, 16)).astype(np.float32)
    assert x18_codes.check2(x17.astype(np.float16), x17)["pass"]
    bad = x17.copy()
    bad[:, 1] = rng.standard_normal((30, 16))
    c = x18_codes.check2(bad, x17)
    assert not c["pass"] and c["per_symmetry"]["r0"]["median"] > 0.999


def table(cov):
    codes = ["id_m2", "id_m3", "id_m4", "r8_m2", "r8_m3", "r8_m4", "r4_m3"]
    return pd.DataFrame({"code": codes, "coverage": cov})


def test_pick_is_finest_r8_candidate_and_flags_finer_than_identity():
    v = x18_eval.pick(table([0.95, 0.81, 0.60, 0.97, 0.88, 0.80, 0.85]))
    assert v["pick"] == "r8_m4" and v["identity_pick"] == "id_m3" and v["r8_admits_finer"]
    v = x18_eval.pick(table([0.95, 0.81, 0.60, 0.97, 0.88, 0.7999, 0.85]))
    assert v["pick"] == "r8_m3" and not v["r8_admits_finer"]
    v = x18_eval.pick(table([0.95, 0.81, 0.60, 0.7, 0.6, 0.5, 0.85]))
    assert v["pick"] is None and not v["r8_admits_finer"]


def res(cov, gp, v2):
    return {"coverage_by_patient": np.array(cov, float), "purity_by_patient_gigapath": np.array(gp, float),
            "purity_by_patient_virchow2": np.array(v2, float)}


def test_diff_rows_pairs_patients_and_applies_noise_rule():
    base = res([0.8] * 50, [0.45] * 50, [0.56] * 50)
    up = res([0.9] * 50, [0.452] * 50, [0.57] * 50)          # GigaPath +0.002 < 2 x 0.0014; Virchow2 +0.01
    results = {k: base for k in ("id_m2", "id_m3", "id_m4", "r8_m3")}
    results.update({"r8_m2": up, "r8_m4": up, "r4_m3": up})
    rows = pd.DataFrame(x18_eval.diff_rows(results, {"gigapath": 0.0014, "virchow2": 0.0006},
                                           lambda: np.random.default_rng(0), n_boot=200))
    r = rows[(rows.a == "r8_m2") & (rows.b == "id_m2")].set_index("metric")
    assert r.loc["coverage", "diff"] == pytest.approx(0.1) and r.loc["coverage", "counts"]
    assert r.loc["purity_gigapath", "interval_excludes_0"] and not r.loc["purity_gigapath", "counts"]
    assert r.loc["purity_virchow2", "counts"]
    assert len(rows) == len(x18_eval.PAIRS) * len(x18_eval.METRICS)


def arm(aurocs, calls=10, t5=(0.8, 0.75, 0.85), lo=None, hi=None):
    tasks = ["T1", "T2"]
    sc = pd.DataFrame({"run": tasks, "auroc": aurocs, "lo": lo or [0.0] * 2, "hi": hi or [1.0] * 2})
    runs = tasks + [f"T5_{c}" for c in ("LumA", "LumB", "Basal", "HER2E")]
    ex = pd.DataFrame({"run": runs, "calls_sum": calls})
    return {"scores": sc, "exact": ex, "t5": {"auroc": t5[0], "ci95": [t5[1], t5[2]]}}


def test_compare_gain_loss_bounds_and_seed_difference():
    t = arm([0.80, 0.80], lo=[0.75, 0.75], hi=[0.85, 0.85])
    r8 = arm([0.851, 0.749], calls=20, t5=(0.85, 0.0, 1.0))         # T1 gains, T2 loses, T5 at hi: no gain
    tab, s = x18_compare.compare(t, {"R8": r8}, arm([0.81, 0.79]), n_tasks=3)
    g = tab.set_index("task")
    assert g.loc["T1", "gain_R8"] and g.loc["T2", "loss_R8"] and not g.loc["T5", "gain_R8"]
    assert s["R8"]["gains"] == 1 and s["R8"]["losses"] == 1 and g.loc["T1", "ratio_R8"] == 2.0
    assert g.loc["T1", "diff_T2"] == pytest.approx(0.01)
    with pytest.raises(ValueError):
        x18_compare.compare(t, {"R8": r8}, arm([0.81, 0.79]))     # 3 tasks, 11 expected
