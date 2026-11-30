"""Extended Data Fig. 4 (site audit) and the run labels of Fig. 5d."""
import pandas as pd
import pytest

from slidewas.steps.ed_site import RUNS, audit, tick_name


def split_table():
    """A split_score.tsv with one row per run, in an order other than that of RUNS, and one extra run."""
    runs = list(RUNS)[::-1] + ["other"]
    n = len(runs)
    return pd.DataFrame({
        "p_threshold": 0.01, "strings_used": [1000 + 10 * i for i in range(n)],
        "strings_marking_site": [600 + 5 * i for i in range(n)],
        "auroc_full": [0.80 + 0.001 * i for i in range(n)], "auroc_site_part": 0.75,
        "auroc_other_part": [0.79 + 0.002 * i for i in range(n)], "site_abs_share_mean": 0.70}, index=pd.Index(runs, name="run"))


def test_audit_keeps_the_runs_of_the_figure_in_their_order():
    t = audit(split_table())
    assert t.run.tolist() == list(RUNS) and t.trait.tolist() == list(RUNS.values())
    assert len(t) == 14


def test_audit_gives_shares_in_percent_and_the_auroc_change():
    sp = split_table()
    t = audit(sp).set_index("run")
    r = sp.loc["T2"]
    assert t.loc["T2", "site_marked_strings_pct"] == pytest.approx(100 * r.strings_marking_site / r.strings_used)
    assert t.loc["T2", "site_marked_weight_pct"] == pytest.approx(70.0)
    assert t.loc["T2", "auroc_change_without"] == pytest.approx(r.auroc_other_part - r.auroc_full)
    assert t.loc["T2", "auroc_all"] == r.auroc_full and t.loc["T2", "auroc_site_marked_only"] == 0.75


def test_audit_fails_when_a_run_is_missing():
    with pytest.raises(KeyError):
        audit(split_table().drop(index="T9"))


def test_tick_name_breaks_after_the_first_word_and_a_hyphen():
    assert tick_name("ER") == "ER"
    assert tick_name("Lobular vs ductal") == "Lobular\nvs ductal"
    assert tick_name("PAM50 HER2-enriched") == "PAM50\nHER2-\nenriched"
