"""Figure 1c: the cost model against the number of traits."""
import numpy as np

from slidewas.steps.fig1_overview import ALPHA, LEAN_FITS, break_even, method_hours

M = {"scan_cpu_s_per_trait": 7.2, "abmil_gpu_s_per_fit": 47.7, "abmil_fits_per_trait": 40,
     "exact_1e6_gpu_s_per_trait": 38.0, "exact_tail_gpu_s_per_1e8": 83.0, "tests_per_trait": 11_038,
     "mean_cpu_s_per_fit": 1.83, "mean_fits_per_trait": 40}


def test_scan_and_baselines_are_linear_in_traits():
    h = method_hours(M, [1, 10, 10_000])
    assert np.allclose(h["scan"], np.array([1, 10, 10_000]) * 7.2 / 3600)
    assert np.allclose(h["abmil"], np.array([1, 10, 10_000]) * 40 * 47.7 / 3600)
    assert np.allclose(h["mean"], np.array([1, 10, 10_000]) * 40 * 1.83 / 3600)


def test_exact_draws_reach_the_phenome_wide_threshold():
    L = np.array([1, 43, 10_000])
    h = method_hours(M, L)
    # the smallest two-sided Monte Carlo p, 2 / B, equals alpha over all m * L tests
    assert np.allclose(2 / h["draws"], ALPHA / (M["tests_per_trait"] * L))
    assert np.isclose(h["draws"][1], 1.8985e7, rtol=1e-3)        # 43 traits, as in this study


def test_exact_cost_has_the_1e6_pass_as_its_floor_and_grows_faster_than_linear():
    h = method_hours(M, [1, 1_000, 10_000])
    assert np.isclose(h["exact"][0], 38.0 / 3600)                  # B < 1e6 at one trait: the first pass only
    per_trait = h["exact"] / np.array([1, 1_000, 10_000])
    assert per_trait[2] > 9 * per_trait[1]
    assert np.isclose(h["exact"][2], 10_000 * (38 + 83 * (2 * 11_038 * 10_000 / ALPHA - 1e6) / 1e8) / 3600)


def test_lean_baselines_take_five_fits_and_the_break_even_balances_the_costs():
    h = method_hours(M, [17_172])
    assert LEAN_FITS == 5
    assert np.allclose(h["mean_lean"], h["mean"] * 5 / 40) and np.allclose(h["abmil_lean"], h["abmil"] * 5 / 40)
    m = {**M, "coding_cpu_h_at_most": 2.85, "mean_bag_means_cpu_h_at_most": 4.5 / 3600}
    for fits in (40, 5):
        L = break_even(m, fits)
        scan = m["coding_cpu_h_at_most"] + L * 7.2 / 3600
        mean = m["mean_bag_means_cpu_h_at_most"] + L * fits * 1.83 / 3600
        assert np.isclose(scan, mean)
    assert 150 < break_even(m, 40) < 170 and 5_000 < break_even(m, 5) < 5_500
