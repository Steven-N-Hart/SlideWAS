"""The exact check of the transcriptome-wide scan: the exact p, its interval, and the pooled readout."""
import numpy as np
import pandas as pd
import pytest

from slidewas.steps import x22_exact as xe


def table(cnt, z, p_two, b=1e11):
    cnt, z = np.asarray(cnt), np.asarray(z, dtype=float)
    up = z >= 0
    return pd.DataFrame({"key": ["G_1"] * (len(cnt) - 1) + ["G_2"], "idx": np.arange(len(cnt)), "z": z, "z_exact": z,
                         "p_two": p_two, "ge": np.where(up, cnt, b - cnt).astype(np.int64),
                         "le": np.where(up, b - cnt, cnt).astype(np.int64), "B": np.int64(b)})


def test_poisson_interval_brackets_the_count_and_starts_at_zero_for_none():
    lo, hi = xe.poisson_interval([0, 15, 400])
    assert lo[0] == 0 and hi[0] == pytest.approx(3.689, abs=1e-3)
    assert lo[1] < 15 < hi[1] and lo[2] < 400 < hi[2]
    assert (hi[2] - lo[2]) / 400 < (hi[1] - lo[1]) / 15


def test_summarise_counts_draws_beyond_in_the_observed_direction():
    e = table([15, 15, 30], [4.0, -4.0, 5.0], [3.2e-10, 3.2e-10, 6.2e-10])
    t, s = xe.summarise(e, thr=3.16e-10)
    np.testing.assert_array_equal(t.draws_beyond, [15, 15, 30])
    np.testing.assert_allclose(t.p_exact, 2 * (1 + np.array([15, 15, 30])) / (1e11 + 1))
    assert t.in_interval.all() and s["in_interval"] == 3 and s["genes"] == 2
    assert s["pooled"]["draws_beyond"] == 60
    assert s["pooled"]["implied_by_saddlepoint"] == pytest.approx((3.2 + 3.2 + 6.2) * 1e-10 * 1e11 / 2)
    assert s["called_exact"] == 0 and s["called_saddlepoint"] == 0


def test_summarise_flags_a_saddlepoint_p_outside_the_interval_and_counts_calls():
    e = table([15, 15], [4.0, 4.0], [3.0e-11, 3.0e-10])
    t, s = xe.summarise(e, thr=3.16e-10)
    assert list(t.in_interval) == [False, True]
    assert s["called_saddlepoint"] == 2 and s["called_exact"] == 0 and s["called_both"] == 0
    assert s["ratio_saddlepoint_to_exact"]["min"] == pytest.approx(3.0e-11 / (32 / (1e11 + 1)))
