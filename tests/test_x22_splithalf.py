"""Pairs of genes on disjoint halves: the check against the scan, and one split."""
import numpy as np
import pandas as pd
import pytest

from slidewas.steps import x22_expression as x22
from slidewas.steps import x22_splithalf as xs
from slidewas.steps.x25_splithalf import sparse_shares


def data(tmp_path, seed=0):
    rng = np.random.default_rng(seed)
    n, w = 200, 40
    site = np.repeat(np.array([f"S{i}" for i in range(5)]), n // 5)
    fold = np.repeat(np.arange(5), n // 5)
    H = rng.dirichlet(np.ones(w) * 0.5, size=n)
    H[H < 0.005] = 0
    beta = rng.normal(size=(2, w))                # G_1 and G_3 share one weighting of the strings, G_2 has another
    items = {}
    for k, j in (("G_1", 0), ("G_2", 1), ("G_3", 0)):
        y, *_ = x22.tertile_label(H @ beta[j] + rng.normal(scale=0.02, size=n))
        t = x22.tested_mask("binary", pd.DataFrame({"y": y}), site)
        x22.one_gene(H, site, fold, y, t, k, "test", tmp_path)
        items[k] = ("binary", pd.DataFrame({"y": y}))
    Hs, Hs2 = sparse_shares(H)
    return Hs, Hs2, site, items


def test_check_against_scan_passes_on_the_scan_and_fails_on_a_changed_z(tmp_path):
    Hs, Hs2, site, items = data(tmp_path)
    assert xs.check_against_scan(Hs, Hs2, items, site, tmp_path, ["G_1", "G_2"])["max_abs_dz"] < 1e-9
    t = pd.read_parquet(tmp_path / "G_2.parquet")
    t.loc[0, "z"] += 1e-3
    t.to_parquet(tmp_path / "G_2.parquet", index=False)
    with pytest.raises(ValueError):
        xs.check_against_scan(Hs, Hs2, items, site, tmp_path, ["G_1", "G_2"])


def test_one_split_is_seeded_and_a_gene_with_itself_gives_its_reliability(tmp_path):
    Hs, Hs2, site, items = data(tmp_path)
    pairs = [("G_1", "G_2"), ("G_1", "G_1"), ("G_1", "G_3")]
    a = xs.one_split(Hs, Hs2, items, site, pairs, "test", 0)
    b = xs.one_split(Hs, Hs2, items, site, pairs, "test", 0)
    for k in ("split", "strings", "perm_split", "perm_same"):
        assert len(a[k]) == len(pairs)
        np.testing.assert_array_equal(a[k], b[k])
    assert a["split"][1] == pytest.approx(a["reliability"]["G_1"])
    assert a["split"][2] > a["split"][0]          # G_3 shares G_1's signal; G_2 does not
    assert set(a["reliability"]) == {"G_1", "G_2", "G_3"}


def test_label_rho_uses_the_patients_labelled_for_both():
    y = np.r_[np.zeros(20), np.ones(20), np.full(10, np.nan)]
    items = {"a": ("binary", pd.DataFrame({"y": y})), "b": ("binary", pd.DataFrame({"y": np.r_[y[:40], np.zeros(10)]})),
             "c": ("binary", pd.DataFrame({"y": 1 - y}))}
    assert xs.label_rho(items, "a", "b") == pytest.approx(1.0)
    assert xs.label_rho(items, "a", "c") == pytest.approx(-1.0)
