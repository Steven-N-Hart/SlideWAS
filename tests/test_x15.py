import json
import types

import numpy as np
import pandas as pd
import pytest

from slidewas.io import load_config
from slidewas.steps import x10_tasks, x15_compare


def fake_cohort(n_pat=6, tiles_per=40, seed=0):
    rng = np.random.default_rng(seed)
    tp = np.repeat(np.arange(n_pat), tiles_per)
    return types.SimpleNamespace(tile_patient=tp, patients=pd.DataFrame({"patient_id": range(n_pat)}))


def test_shares_from_codes_shape_and_rows():
    co = fake_cohort()
    rng = np.random.default_rng(1)
    codes = rng.integers(0, 3, size=(len(co.tile_patient), 3), dtype=np.uint8)     # 27 possible strings
    cfg = {"scan": {"min_carriers": 2}}
    H, inputs = x10_tasks.shares(cfg, co, codes=codes)
    assert H.shape[0] == 6 and 0 < H.shape[1] <= 27
    assert inputs == []
    assert np.allclose(H.sum(1) <= 1 + 1e-9, True)
    assert ((H > 0).sum(0) >= 2).all()


def test_shares_rejects_wrong_row_count():
    co = fake_cohort()
    with pytest.raises(ValueError):
        x10_tasks.shares({"scan": {"min_carriers": 2}}, co, codes=np.zeros((5, 3), np.uint8))


def test_tag_step_names():
    assert x10_tasks.tasks_step(None) == "x10_tasks"
    assert x10_tasks.tasks_step("E") == "x15_tasks_E"
    with pytest.raises(ValueError):
        x10_tasks.tasks_step("a/b")


@pytest.mark.integration
def test_default_shares_reproduce_strings_tsv():
    from slidewas.data import load_cohort
    cfg = load_config()
    co = load_cohort({**cfg, "task": "T4"})
    H, inputs = x10_tasks.shares(cfg, co)       # raises if it differs from X4's strings.tsv
    assert H.shape[0] == len(co.patients) and len(inputs) == 1


def test_default_shares_check_is_still_made(tmp_path, monkeypatch):
    """The default path reads strings.tsv and fails if the shares differ from it."""
    co = fake_cohort()
    ids = np.repeat(np.arange(4), 60).astype(np.uint32)
    d = tmp_path / "x4_strings" / "m3"
    d.mkdir(parents=True)
    np.save(d / "string_id.npy", ids)
    pd.DataFrame({"string_id": [0, 1]}).to_csv(d / "strings.tsv", sep="\t", index=False)
    cfg = {"paths": {"S": str(tmp_path)}, "scan": {"min_carriers": 2}}
    with pytest.raises(ValueError, match="strings.tsv"):
        x10_tasks.shares(cfg, co)


# ---- x15_compare: the survive logic -------------------------------------------------------------------------

def tables(e_auroc, lo=0.80, t2_auroc=0.85, t_auroc=0.85):
    tasks = ["T1", "T2", "T3", "T4", "T6", "T7", "T8", "T9", "T10", "T11"]
    s_t = pd.DataFrame({"run": tasks, "auroc": t_auroc, "lo": lo, "hi": 0.9})
    s_e = pd.DataFrame({"run": tasks, "auroc": e_auroc, "lo": 0.0, "hi": 1.0})
    s_2 = pd.DataFrame({"run": tasks, "auroc": t2_auroc, "lo": 0.0, "hi": 1.0})
    runs = tasks + [f"T5_{c}" for c in x10_tasks.T5_CLASSES]
    ex = pd.DataFrame({"run": runs, "calls_sum": 100})
    ex_e = pd.DataFrame({"run": runs, "calls_sum": 50})
    ex_2 = pd.DataFrame({"run": runs, "calls_sum": 0})
    return s_t, s_e, s_2, ex, ex_e, ex_2


def macro(a, lo=0.80):
    return {"auroc": a, "ci95": [lo, 0.9]}


def build(e, lo=0.80, t2=0.85, e5=0.85, t5_t=0.85, t5_lo=0.80, t5_2=0.85):
    s_t, s_e, s_2, ex, ex_e, ex_2 = tables(e, lo, t2)
    return x15_compare.compare(
        {"scores": s_t, "exact": ex, "t5": macro(t5_t, t5_lo)},
        {"scores": s_e, "exact": ex_e, "t5": macro(e5)},
        {"scores": s_2, "exact": ex_2, "t5": macro(t5_2)})


def test_boundary_equal_survives_epsilon_below_does_not():
    tab, summ = build(0.80)
    assert tab.loc[tab.task == "T1", "survive_E"].item()
    tab, summ = build(0.80 - 1e-9)
    assert not tab.loc[tab.task == "T1", "survive_E"].item()
    assert summ["survive_E"] == 1 and summ["survive_E_tasks"] == ["T5"]     # only T5 (macro 0.85) survives


def test_counts_out_of_11_and_t5_by_macro():
    tab, summ = build(0.80)
    assert summ["n_tasks"] == 11 and summ["survive_E"] == 11 and summ["survive_T2"] == 11
    tab, summ = build(0.80, e5=0.80 - 1e-9)             # T5 macro just below T's macro lo: only T5 fails
    assert summ["survive_E"] == 10
    t5 = tab[tab.task == "T5"].iloc[0]
    assert t5.auroc_T == 0.85 and t5.lo_T == 0.80 and not t5.survive_E
    tab, summ = build(0.80, e5=0.80)
    assert summ["survive_E"] == 11


def test_table_has_every_run_and_T5_row():
    tab, _ = build(0.9)
    assert len(tab) == 11                                  # 10 binary + T5 (macro)
    assert {"calls_T", "calls_E", "calls_T2", "ratio_E", "ratio_T2", "auroc_T", "auroc_E", "auroc_T2", "lo_T",
            "diff_E", "diff_T2", "survive_E", "survive_T2", "not_resolved"} <= set(tab.columns)


def test_not_resolved_when_T2_fails_bound():
    tab, summ = build(0.9, t2=0.70, t5_2=0.70)
    assert tab.not_resolved.all() and not tab.survive_T2.any()
    assert summ["survive_T2"] == 0 and len(summ["not_resolved"]) == 11
    assert summ["survive_E"] == 11                         # E survives, still listed as not resolved
    tab, summ = build(0.9, t2=0.85)
    assert not tab.not_resolved.any() and summ["not_resolved"] == []


def test_ratio_and_differences():
    tab, _ = build(0.82, t2=0.86)
    r = tab.iloc[0]
    assert r.ratio_E == 0.5 and r.ratio_T2 == 0.0 and (r.calls_T, r.calls_E, r.calls_T2) == (100, 50, 0)
    assert r.diff_E == pytest.approx(0.82 - 0.85) and r.diff_T2 == pytest.approx(0.01)


def test_ratio_nan_when_T_has_no_calls():
    s_t, s_e, s_2, ex, ex_e, ex_2 = tables(0.9)
    ex["calls_sum"] = 0
    tab, _ = x15_compare.compare({"scores": s_t, "exact": ex, "t5": macro(0.85)},
                                 {"scores": s_e, "exact": ex_e, "t5": macro(0.85)},
                                 {"scores": s_2, "exact": ex_2, "t5": macro(0.85)})
    assert tab.ratio_E.isna().all()


def test_t5_calls_are_summed_over_classes():
    tasks = ["T1"] + [f"T5_{c}" for c in x10_tasks.T5_CLASSES]
    ex = lambda n: pd.DataFrame({"run": tasks, "calls_sum": [10] + [n] * 4})
    sc = pd.DataFrame({"run": ["T1"], "auroc": 0.9, "lo": 0.8, "hi": 1.0})
    tab, _ = x15_compare.compare({"scores": sc, "exact": ex(10), "t5": macro(0.8)},
                                 {"scores": sc, "exact": ex(5), "t5": macro(0.8)},
                                 {"scores": sc, "exact": ex(20), "t5": macro(0.8)}, n_tasks=2)
    r = tab[tab.task == "T5"].iloc[0]
    assert (r.calls_T, r.calls_E, r.calls_T2) == (40, 20, 80)
