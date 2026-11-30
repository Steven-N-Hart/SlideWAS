"""The runs of the phenome-wide scan: each trait once, and the plotting order."""
import pandas as pd
import pytest

from slidewas.steps import x13_runs
from slidewas.steps.x10_tasks import names as x10_names


def fake_S(tmp_path, labels):
    """$S with the two inputs `x13_runs.runs` reads: x12_summary/phewas.tsv and x12_phewas/x10_runs."""
    (tmp_path / "x12_summary").mkdir()
    (tmp_path / "x12_phewas" / "x10_runs").mkdir(parents=True)
    pd.DataFrame({"label": labels, "kind": "binary", "category": "pathology"}).to_csv(
        tmp_path / "x12_summary" / "phewas.tsv", sep="\t", index=False)
    return {"paths": {"S": str(tmp_path)}}


def test_runs_count_each_trait_once(tmp_path):
    cfg = fake_S(tmp_path, ["ER_ihc", "PR_ihc", "pN_positive", "age"])
    r = x13_runs.runs(cfg)
    assert r.run.is_unique
    assert not set(x13_runs.DUPLICATES) & set(r.run)               # T2, T3, T11 left out
    assert set(x13_runs.DUPLICATES.values()) <= set(r.run)         # their clinical fields kept
    assert len(r) == len(x10_names()) - len(x13_runs.DUPLICATES) + 4


def test_runs_refuse_a_missing_stand_in(tmp_path):
    cfg = fake_S(tmp_path, ["ER_ihc", "age"])                      # PR_ihc and pN_positive missing
    with pytest.raises(ValueError):
        x13_runs.runs(cfg)


def test_by_significance_puts_the_smallest_p_first_with_no_grouping():
    tab = pd.DataFrame({"run": ["a", "T1", "b", "c"], "category": ["stage", "Aim 1 tasks", "outcome", "stage"],
                        "min_p": [1e-3, 1e-60, 1e-20, 1e-3]})
    out = x13_runs.by_significance(tab)
    assert list(out.run) == ["T1", "b", "a", "c"]                  # ties by name
    assert list(out.index) == [0, 1, 2, 3]
