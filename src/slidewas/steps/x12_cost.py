"""X12.5: the X10 chain of T2 again, to time it: as in X10, and without the permuted scans.

The chain is X10.1's (`x2_codeword_swas.analyze` on the 3-byte shares, 5 folds in 5 processes, the same seeds), so the
full variant must reproduce X10's T2 scan. Run under /usr/bin/time -v; the log gives CPU (user + system) and wall time.

    /usr/bin/time -v $PY -m slidewas.steps.x12_cost full
    /usr/bin/time -v $PY -m slidewas.steps.x12_cost noperm
"""
import sys
from pathlib import Path

from slidewas.io import load_config, out_dir
from slidewas.steps.x2_codeword_swas import analyze
from slidewas.steps.x10_tasks import cohort_for, refs_for, shares


def main(variant: str):
    if variant not in ("full", "noperm"):
        raise ValueError("variant: full or noperm")
    cfg = load_config()
    (Path(cfg["paths"]["S"]) / "x12_cost").mkdir(exist_ok=True)
    out = out_dir(cfg, f"x12_cost/x10_T2_{variant}")
    if variant == "noperm":
        cfg = {**cfg, "scan": {**cfg["scan"], "n_permutations": 0}}
    co = cohort_for(cfg, "T2")
    H, inputs = shares(cfg, co)
    analyze({**cfg, "task": "T2"}, co, H, out, inputs, arm="x10_m3_T2", per_part=H.shape[1] + 1,
            step=f"X12.5 X10 chain of T2, {variant}", refs_fn=refs_for(cfg, "T2", co))


if __name__ == "__main__":
    main(sys.argv[1])
