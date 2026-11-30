"""Table 1 and the Extended Data tables: their committed source data, and the LaTeX rows they give."""
import numpy as np
import pandas as pd
import pytest

from slidewas.steps.tables import (COHORTS, NA, PREDICTION, ROWS, TASKS, TEX, TRAITS, block, prediction_rows, read, splice,
                                   trait_rows)


@pytest.mark.skipif(not TEX.is_file(), reason="the manuscript paper/main.tex is not in this repository")
@pytest.mark.parametrize("name", [PREDICTION, TRAITS, COHORTS])
def test_rows_in_main_tex_match_the_source_data(name):
    assert block(TEX.read_text(), name) == ROWS[name](read(name))


def test_splice_replaces_only_the_block():
    tex = "a\n% rows: t\nold 1\nold 2\n% end rows: t\nb\n"
    assert splice(tex, "t", ["new"]) == "a\n% rows: t\nnew\n% end rows: t\nb\n"
    with pytest.raises(ValueError):
        splice(tex + "% rows: t\n", "t", ["new"])
    with pytest.raises(ValueError):
        splice("a\n", "t", ["new"])


def test_prediction_has_every_task_once_in_the_methods_order():
    t = read(PREDICTION)
    assert t.task.tolist() == [k for k, _ in TASKS]
    assert ((t.lo <= t.auroc) & (t.auroc <= t.hi)).all()
    assert ((t.diff_mean_lo <= t.diff_mean) & (t.diff_mean <= t.diff_mean_hi)).all()
    assert np.allclose(t.diff_abmil, t.auroc - t.abmil, atol=2e-6)     # the file keeps 6 significant digits


def test_traits_follow_the_plot_order_and_count_each_trait_once():
    t = read(TRAITS)
    assert t.run.is_unique and len(t) == 43
    assert not {"T2", "T3", "T11"} & set(t.run)              # the same labels as ER_ihc, PR_ihc and pN_positive
    assert t.min_p.is_monotonic_increasing
    assert t.calls_phenome.sum() == 2596
    assert (t.calls_phenome[t.kind == "survival"] == 0).all()
    assert t.group.notna().all() and (t.group == "control").sum() == 1
    assert set(t.run[t.group == "record"]) == {"dx_year", "prospective", "core_biopsy_dx"}


def test_survival_rows_show_no_phenome_wide_count_and_empty_replication_shows_a_dash():
    t = pd.DataFrame({"run": ["os", "age"], "name": ["OS", "age"], "group": ["outcome", "demographics"],
                      "kind": ["survival", "continuous"],
                      "patients": [987, 1054],
                      "strings": [12666, 13161], "calls_trait": [0, 21], "calls_phenome": [0, 14],
                      "heldout_calls": [0, 48], "heldout_same_direction": [np.nan, 1.0],
                      "heldout_lo": [np.nan, 0.926], "heldout_hi": [np.nan, 1.0], "heldout_p05": [np.nan, 0.791]})
    os_row, age_row = trait_rows(t)
    assert f"& {NA} &" in os_row and os_row.endswith("& 0 & -- & -- \\\\")
    assert age_row == "age & demographics & continuous & 1,054 & 13,161 & 21 & 14 & 48 & 100 (93--100) & 79 \\\\"


def test_prediction_row_signs_both_ends_of_the_interval():
    t = pd.DataFrame({"name": ["X"], "n": [1000], "auroc": [0.8], "lo": [0.75], "hi": [0.85], "mean": [0.79],
                      "abmil": [0.83], "diff_mean": [0.01], "diff_mean_lo": [-0.02], "diff_mean_hi": [0.04],
                      "diff_abmil": [-0.03], "diff_abmil_lo": [-0.05], "diff_abmil_hi": [-0.01]})
    assert prediction_rows(t) == ["X & 1,000 & 0.800 & 0.790 & 0.830 & $+0.010$ & $-0.030$ \\\\",
                                  " & & (0.750--0.850) & & & ($-0.020$, $+0.040$) & ($-0.050$, $-0.010$) \\\\"]


def test_cohorts_count_the_slides_and_tiles_of_the_index():
    t = read(COHORTS).set_index("cohort")
    assert t.loc["TCGA-BRCA", ["patients", "slides", "tiles", "centers"]].tolist() == [1062, 1133, 4074948, 39]
    assert t.loc["BCNB", "centers"] == 1 and t.loc["CPTAC-BRCA", "centers"] == 15
    assert (t.patients <= t.slides).all()
