"""X18: the R8 pick refitted per fold on the four other folds (as X8.4), beside the identity refit at the same
size (X8.4 for 2 and 3 bytes, the 4-byte TCGA refit per fold for 4 bytes).

    $PY -m slidewas.steps.x18_reference [--step x18_reference] [--eval x18_eval] [--folds 0 1 ...]

Reads the pick from x18_eval/verdict.json and refits it per fold on x18_embed/r8.npy (seed purpose
slidewas_x18_ref). Writes reference.tsv (the R8 refit) and reference_compare.json.
"""
import argparse
import json

import pandas as pd

from slidewas.io import load_config, step_dir, write_json
from slidewas.steps import x16_reference
from slidewas.steps.x18_eval import bytes_of
from slidewas.transfer import DECIDING

PURPOSE = "slidewas_x18_ref"
X8_REFIT = {2: "pq_b8", 3: "pq_m3b8"}


def identity_refit(cfg, m: int) -> dict:
    """Coverage and purities of the identity refit at m bytes."""
    if m in X8_REFIT:
        r = pd.read_csv(step_dir(cfg, "x8_checks") / "refit.tsv", sep="\t").set_index("code").loc[X8_REFIT[m]]
        return {"source": f"x8_checks/refit.tsv {X8_REFIT[m]}", "coverage": float(r.coverage_refit),
                **{f"purity_{ref}": float(r[f"purity_refit_{ref}"]) for ref in DECIDING}}
    r = pd.read_csv(step_dir(cfg, "x16_reference") / "reference_m4.tsv", sep="\t").iloc[0]
    return {"source": "x16_reference/reference_m4.tsv", "coverage": float(r.coverage),
            **{f"purity_{ref}": float(r[f"purity_{ref}"]) for ref in DECIDING}}


def main(step="x18_reference", eval_step="x18_eval", folds=None):
    cfg = load_config()
    verdict = json.loads((step_dir(cfg, eval_step) / "verdict.json").read_text())
    if verdict["pick"] is None:
        raise SystemExit("No R8 code clears the floor; there is nothing to refit.")
    m = bytes_of(verdict["pick"])
    arm = f"r8_m{m}_refit"
    x16_reference.main(step, folds, x_path=str(step_dir(cfg, "x18_embed") / "r8.npy"), m=m, purpose=PURPOSE, arm=arm,
                       out_name="reference.tsv", step_tag="X18.5")
    out = step_dir(cfg, step)
    r8 = pd.read_csv(out / "reference.tsv", sep="\t").iloc[0]
    ident = identity_refit(cfg, m)
    cmp = {"pick": verdict["pick"], "r8_refit": {k: float(r8[k]) for k in ("coverage", "effective_strings",
                                                                            *[f"purity_{r}" for r in DECIDING])},
           "identity_refit": ident,
           "difference": {k: float(r8[k]) - ident[k] for k in ("coverage", *[f"purity_{r}" for r in DECIDING])},
           "floor_met": bool(r8.coverage >= verdict["floor"])}
    write_json(out / "reference_compare.json", cmp, [out / "reference.tsv", step_dir(cfg, eval_step) / "verdict.json"],
               {"step": "X18.5"})
    print(json.dumps(cmp, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="x18_reference")
    ap.add_argument("--eval", default="x18_eval")
    ap.add_argument("--folds", type=int, nargs="+")
    a = ap.parse_args()
    main(a.step, a.eval, a.folds)
