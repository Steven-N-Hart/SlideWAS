import os
import socket

import numpy as np
import pytest
from PIL import Image

from slidewas.steps.x17_embed import SYMMETRIES, symmetries
from slidewas.steps.x18_embed import claim, gpu_views

torch = pytest.importorskip("torch")      # the GPU step runs in the Aim 1 environment


def asym_image():
    a = np.zeros((4, 4, 3), np.uint8)
    a[0, 1] = 255
    return Image.fromarray(a)


def as_tensor(img):
    return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float()[None]


def test_gpu_views_equal_pil_symmetries_in_order():
    img = asym_image()
    got = gpu_views(as_tensor(img))
    want = [as_tensor(s) for s in symmetries(img)]
    assert len(got) == len(SYMMETRIES)
    for g, w in zip(got, want):
        assert torch.equal(g, w)


def test_claim_is_exclusive_and_takes_over_dead_claims(tmp_path):
    p = tmp_path / "7"
    assert claim(p) and not claim(p)                       # live claim (this process) is kept
    p.write_text(f"{socket.gethostname()}:999999999")       # a process that cannot exist
    assert claim(p) and p.read_text().endswith(f":{os.getpid()}")
    p.write_text("otherhost:1")                             # another host's claim is never taken over
    assert not claim(p)

