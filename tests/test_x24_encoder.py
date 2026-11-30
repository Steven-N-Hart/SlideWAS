import numpy as np

from slidewas.steps import x24_encoder as x24


def test_padding_keeps_distances():
    a = np.random.default_rng(0).normal(size=(5, 2560)).astype(np.float16)
    p = x24.padded(a, -(-2560 // x24.M) * x24.M)
    assert p.shape == (5, 2562) and p.dtype == np.float32 and not p[:, 2560:].any()
    assert np.allclose(p[:, :2560], a.astype(np.float32))
    assert x24.padded(a[:, :768], 768).shape == (5, 768)


def test_tags_are_plain_words_and_distinct():
    tags = [x24.tag(e) for e in (*x24.ENCODERS, x24.BASELINE)]
    assert all(t.isidentifier() for t in tags) and len(set(tags)) == len(tags)
