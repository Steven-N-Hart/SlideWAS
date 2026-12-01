"""X31: greedy clumping and quartiles within groups."""
import numpy as np
import pandas as pd

from slidewas.steps import x31_associations as x31


def test_clump_joins_correlated_items_to_the_strongest_lead():
    R2 = np.array([[1.0, 0.6, 0.0, 0.05],
                   [0.6, 1.0, 0.3, 0.0],
                   [0.0, 0.3, 1.0, 0.0],
                   [0.05, 0.0, 0.0, 1.0]])
    order = np.array([0, 1, 2, 3])
    np.testing.assert_array_equal(x31.clump(order, R2, 0.5), [0, 0, 2, 3])
    np.testing.assert_array_equal(x31.clump(order, R2, 0.25), [0, 0, 2, 3])     # 2 joins only a lead, never 1
    np.testing.assert_array_equal(x31.clump(np.array([2, 1, 0, 3]), R2, 0.25), [0, 0, 2, 3])


def test_within_quartile_ranks_inside_each_group():
    v = pd.Series([1, 2, 3, 4, 10, 20, 30, 40.0])
    g = pd.Series(list("aaaabbbb"))
    assert x31.within_quartile(v, g).tolist() == [0, 1, 2, 3, 0, 1, 2, 3]
