"""X28: k-means ids as 2-byte codes, the phenome-wide rules, the rotation tables and faiss assignment."""
import numpy as np
import pandas as pd
import pytest

from slidewas.steps import x28_kmeans as x28
from slidewas.words import tile_strings


def test_id_bytes_round_trip_and_keep_the_order_of_ids():
    ids = np.array([0, 255, 256, 65535, 300, 7])
    codes = x28.id_bytes(ids)
    assert codes.dtype == np.uint8 and codes.shape == (6, 2)
    np.testing.assert_array_equal(codes[:, 0].astype(int) * 256 + codes[:, 1], ids)
    sid, rows = tile_strings(codes)
    np.testing.assert_array_equal(np.argsort(sid), np.argsort(ids))         # string ids sort like cluster ids


def test_id_bytes_refuse_ids_beyond_two_bytes():
    with pytest.raises(ValueError):
        x28.id_bytes(np.array([65536]))


def test_phenome_calls_follow_the_x13_rules():
    t = pd.DataFrame({"p_two_sum": [1e-9, 1e-9, 1e-9, 0.5], "p_two_rank": [1e-9, 0.5, 1e-9, 1e-9],
                      "z_sum": [5.0, 5.0, 5.0, 1.0], "z_rank": [5.0, 5.0, -5.0, 5.0]})
    assert list(x28.phenome_calls("binary", t, 1e-7)) == [True, True, True, False]
    assert list(x28.phenome_calls("continuous", t, 1e-7)) == [True, False, False, False]
    assert not x28.phenome_calls("survival", t, 1e-7).any()


def test_rotation_tables_count_kept_labels():
    lab = np.array([[1, 1, 1, 1, 1, 1, 1, 1],
                    [2, 3, 2, 3, 2, 2, 2, 2],
                    [4, 4, 4, 4, 4, 4, 4, 5],
                    [6, 6, 6, 6, 6, 6, 6, 6]])
    names = ["r0", "r90", "r180", "r270", "m0", "m90", "m180", "m270"]
    per, by_margin, by_freq, summ = x28.rotation_tables(lab, np.array([4.0, 1.0, 2.0, 3.0]),
                                                        np.array([10, 20, 30, 40]), names, n_bins=2)
    assert per.set_index("comparison").same_label["r90"] == pytest.approx(0.75)
    assert summ["same_under_all8"] == pytest.approx(0.5)
    assert summ["same_quarter_turn"] == pytest.approx(0.75)
    assert summ["distinct_per_tile"] == pytest.approx((1 + 2 + 2 + 1) / 4)
    assert by_margin.tiles.sum() == 4 and by_margin.flip_any.iloc[0] == 1.0     # the two smallest margins flip


def test_assign_finds_the_nearest_centroid():
    faiss = pytest.importorskip("faiss")
    rng = np.random.default_rng(0)
    cen = rng.normal(size=(50, 16)).astype(np.float32)
    x = (cen[rng.integers(0, 50, 1000)] + rng.normal(scale=0.01, size=(1000, 16))).astype(np.float32)
    index = faiss.IndexFlatL2(16)
    index.add(cen)
    D, I = x28.assign(index, x, k=2, chunk=128)
    brute = ((x[:, None] - cen[None]) ** 2).sum(2)
    np.testing.assert_array_equal(I[:, 0], brute.argmin(1))
    assert (D[:, 1] >= D[:, 0]).all()


def test_codes_raise_the_blas_threads_the_module_caps():
    import inspect
    src = inspect.getsource(x28.cmd_codes)
    assert "threadpool_limits(threads)" in src and src.index("threadpool_limits(threads)") < src.index("km.train(x)")


def test_split_empty_follows_faiss():
    rng = np.random.default_rng(0)
    cent = np.array([[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    counts = np.array([1, 9, 0])
    assert x28.split_empty(cent, counts, rng) == 1
    np.testing.assert_allclose(cent[2], 2 * (1 + np.array([1, -1, 1, -1]) / 1024), rtol=1e-6)   # copied from 1
    np.testing.assert_allclose(cent[1], 2 * (1 - np.array([1, -1, 1, -1]) / 1024), rtol=1e-6)
    assert list(counts) == [1, 5, 4]


def test_kmeans_gpu_recovers_separated_clusters_and_nearest_matches_brute_force():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    rng = np.random.default_rng(1)
    true = rng.normal(scale=10, size=(20, 8)).astype(np.float32)
    lab = rng.integers(0, 20, 4000)
    x = (true[lab] + rng.normal(size=(4000, 8))).astype(np.float32)
    cent, log = x28.kmeans_gpu(x, 20, 10, 3, "cuda:0")
    obj = np.array([r["objective"] for r in log])
    assert (np.diff(obj) <= 1e-6 * obj[:-1]).all()                   # Lloyd iterations never raise the objective
    D, I = x28.nearest_gpu(torch.from_numpy(x).cuda(), torch.from_numpy(cent).cuda(), k=2, chunk=512)
    I = I.cpu().numpy()
    brute = ((x[:, None] - cent[None]) ** 2).sum(2)
    assert (I[:, 0] == brute.argmin(1)).mean() > 0.999 and (D[:, 1] >= D[:, 0]).all()
    # fitted clusters are nearly pure (random starts may merge two true clusters, as in faiss)
    purity = np.mean([np.bincount(lab[I[:, 0] == k]).max() / (I[:, 0] == k).sum() for k in np.unique(I[:, 0])])
    assert purity > 0.85
