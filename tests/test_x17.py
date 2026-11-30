import numpy as np
import pytest
from PIL import Image

from slidewas.steps.x17_agree import (agreement, assign, codeword_table, embedding_effects, flip_by_margin, margins,
                                      quant_error, readout, rescaled_mean, stability_by_frequency)
from slidewas.steps.x17_embed import SYMMETRIES, sample, symmetries


def asym_image():
    a = np.zeros((4, 4, 3), np.uint8)
    a[0, 1] = 255          # one marked pixel, off every axis of symmetry
    return Image.fromarray(a)


def test_symmetries_are_the_eight_distinct_images_identity_first():
    img = asym_image()
    out = symmetries(img)
    assert len(out) == len(SYMMETRIES) == 8 and SYMMETRIES[0][0] == "r0"
    assert np.array_equal(np.asarray(out[0]), np.asarray(img))
    assert len({np.asarray(o).tobytes() for o in out}) == 8


def test_symmetries_r90_is_a_quarter_turn():
    out = symmetries(asym_image())
    assert np.array_equal(np.asarray(out[1]), np.rot90(np.asarray(asym_image())))      # counter-clockwise
    assert np.array_equal(np.asarray(out[4]), np.asarray(asym_image())[:, ::-1])       # mirror, no turn


def test_sample_is_deterministic_and_within_slides():
    import pandas as pd
    idx = pd.DataFrame({"start": [0, 10, 15], "stop": [10, 15, 115]})
    a = sample(idx, np.random.default_rng(1), n_slides=2, n_tiles=8)
    b = sample(idx, np.random.default_rng(1), n_slides=2, n_tiles=8)
    assert [(i, list(l)) for i, l in a] == [(i, list(l)) for i, l in b]
    for i, local in a:
        n = idx.stop[i] - idx.start[i]
        assert len(local) == min(n, 8) and local.max() < n and np.all(np.diff(local) > 0)


def test_assign_matches_brute_force():
    rng = np.random.default_rng(0)
    C = rng.standard_normal((3, 16, 4)).astype(np.float32)
    x = rng.standard_normal((200, 12)).astype(np.float32)
    got = assign(x, C, chunk=37)
    for m in range(3):
        d = ((x[:, None, m * 4:(m + 1) * 4] - C[m][None]) ** 2).sum(2)
        assert np.array_equal(got[:, m], d.argmin(1))


def test_rescaled_mean_keeps_member_norm():
    rng = np.random.default_rng(0)
    e = rng.standard_normal((5, 8, 6))
    e /= np.linalg.norm(e, axis=2, keepdims=True) / 3.0      # every member has norm 3
    assert np.allclose(np.linalg.norm(rescaled_mean(e), axis=1), 3.0)


def test_agreement_whole_string_and_bytes():
    a = np.array([[1, 2, 3], [1, 2, 3], [4, 5, 6], [7, 8, 9]], np.uint8)
    b = np.array([[1, 2, 3], [1, 0, 3], [4, 5, 6], [0, 0, 0]], np.uint8)
    r = agreement(a, b)
    assert r["same_string"] == 0.5 and r["same_byte0"] == 0.75 and r["same_byte1"] == 0.5 and r["same_byte2"] == 0.75


def test_readout_on_invariant_embeddings_is_all_agreement():
    rng = np.random.default_rng(0)
    C = rng.standard_normal((3, 8, 4))
    x = rng.standard_normal((50, 12))
    emb = np.repeat(x[:, None], 8, 1)
    df, s, codes = readout(emb, x, C)
    assert codes.shape == (50, 8, 3)
    assert (df.same_string == 1.0).all() and s["same_under_all8"] == 1.0 and s["distinct_strings_per_tile_mean"] == 1.0
    assert list(df.comparison)[:7] == [n for n, _, _ in SYMMETRIES[1:]]
    assert df.cosine_median.to_numpy() == pytest.approx(1.0)


def toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    C = rng.standard_normal((3, 8, 4))
    x = rng.standard_normal((n, 12))
    emb = x[:, None] + 0.05 * rng.standard_normal((n, 8, 12))
    emb[:, 0] = x
    return C, x, emb


def test_margins_are_gap_between_two_nearest():
    C, x, _ = toy(50)
    m = margins(x, C, chunk=7)
    for p in range(3):
        d = np.sort(((x[:, None, p * 4:(p + 1) * 4] - C[p][None]) ** 2).sum(2), 1)
        assert np.allclose(m[:, p], d[:, 1] - d[:, 0])


def test_quant_error_zero_on_codewords():
    C, _, _ = toy()
    codes = np.array([[1, 2, 3], [0, 7, 5]], np.uint8)
    x = np.stack([np.concatenate([C[m][c[m]] for m in range(3)]) for c in codes])
    assert np.allclose(quant_error(x, codes, C), 0)


def test_embedding_effects_within_share_and_systematic_shift():
    C, x, emb = toy()
    codes = np.stack([assign(emb[:, g], C) for g in range(8)], 1)
    e = embedding_effects(emb, codes, C, n_axes=5)
    assert 0 < e["within_tile_variance_share"] < 0.01 and len(e["axes"]) == 5 and len(e["symmetries"]) == 7
    same = np.repeat(x[:, None], 8, 1)
    same[:, 1] += 1.0                                   # r90 shifts every tile the same way
    e = embedding_effects(same, codes, C, n_axes=5)
    assert e["symmetries"][0]["systematic_share"] == pytest.approx(1.0) and e["symmetries"][1]["drift_over_qerr_median"] == 0


def test_codeword_table_counts_keeps_and_destination():
    codes = np.zeros((4, 8, 1), np.uint8)
    codes[:, 0, 0] = [5, 5, 5, 9]
    codes[:, 1:, 0] = 5
    codes[0, 3, 0] = 7
    codes[1, 4, 0] = 7
    codes[3, 1:, 0] = 9
    t = codeword_table(codes).set_index("codeword")
    assert t.loc[5, "tiles"] == 3 and t.loc[5, "keep_all8"] == pytest.approx(1 / 3)
    assert t.loc[5, "top_destination"] == 7 and t.loc[5, "top_destination_share"] == 1.0
    assert t.loc[9, "keep_all8"] == 1.0 and t.loc[9, "top_destination"] == -1


def test_flip_by_margin_and_frequency_shapes():
    C, x, emb = toy()
    codes = np.stack([assign(emb[:, g], C) for g in range(8)], 1)
    fm = flip_by_margin(codes, margins(x, C))
    assert len(fm) == 30 and fm.tiles.sum() == 3 * len(x)
    assert fm[fm.decile == 1].flip_any.mean() >= fm[fm.decile == 10].flip_any.mean()   # small margins flip more
    fq = stability_by_frequency(codes, np.arange(len(x)) + 1)
    assert list(fq.quartile) == [1, 2, 3, 4] and fq.tiles.sum() == len(x)
