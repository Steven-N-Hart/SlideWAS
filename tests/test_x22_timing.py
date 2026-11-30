"""The transcriptome-wide scan, timed again: the same strings and p-values as the scan's table."""
import numpy as np
import pandas as pd

from slidewas.steps import x22_expression as x22
from slidewas.steps import x22_timing as xt


def gene(tmp_path, seed=0):
    rng = np.random.default_rng(seed)
    n, w = 150, 40
    site = np.repeat(np.array([f"S{i}" for i in range(5)]), n // 5)
    fold = np.repeat(np.arange(5), n // 5)
    H = rng.dirichlet(np.ones(w) * 0.3, size=n)
    H[H < 0.01] = 0
    y, *_ = x22.tertile_label(H[:, 0] + rng.normal(scale=0.02, size=n))
    t = x22.tested_mask("binary", pd.DataFrame({"y": y}), site)
    x22.one_gene(H, site, fold, y, t, "G_1", "test", tmp_path)
    return H, site, y, t


def test_time_gene_reproduces_the_scan_table(tmp_path):
    H, site, y, t = gene(tmp_path)
    r = xt.time_gene(H, site, y, t, "G_1", tmp_path)
    tab = pd.read_parquet(tmp_path / "G_1.parquet")
    assert r["same_p"] and r["strings"] == len(tab) and r["patients"] == int(t.sum())
    assert r["cpu_s"] >= 0 and r["wall_s"] >= 0


def test_time_gene_flags_a_table_that_differs(tmp_path):
    H, site, y, t = gene(tmp_path)
    tab = pd.read_parquet(tmp_path / "G_1.parquet")
    tab.loc[0, "p_two"] *= 1.0001
    tab.to_parquet(tmp_path / "G_1.parquet", index=False)
    assert not xt.time_gene(H, site, y, t, "G_1", tmp_path)["same_p"]
