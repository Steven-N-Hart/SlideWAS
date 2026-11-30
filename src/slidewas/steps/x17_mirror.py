"""X17 mirror check: do the rotation mean of a tile and the rotation mean of its mirror image get the same
string? (Mean over r0..r270 against mean over m0..m270, same rescaling as x17_agree.) CPU only.

    $PY -m slidewas.steps.x17_mirror
"""
import numpy as np

from slidewas.io import load_config, out_dir, step_dir, write_json
from slidewas.steps.x17_agree import CODEBOOK, assign, rescaled_mean


def main():
    cfg = load_config()
    src = step_dir(cfg, "x17_embed")
    emb = np.load(src / "emb.npy")
    cb = step_dir(cfg, CODEBOOK[0]) / CODEBOOK[1]
    centroids = np.load(cb / "centroids.npy")
    a = assign(rescaled_mean(emb[:, [0, 1, 2, 3]]), centroids)
    b = assign(rescaled_mean(emb[:, [4, 5, 6, 7]]), centroids)
    res = {"tiles": int(len(emb)), "rotation_mean_equals_mirror_rotation_mean": float((a == b).all(1).mean())}
    out = out_dir(cfg, "x17_mirror")
    write_json(out / "mirror.json", res, [src / "emb.npy", cb / "centroids.npy"], {"step": "X17 mirror check"})
    print(res)


if __name__ == "__main__":
    main()
