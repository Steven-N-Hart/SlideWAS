"""X18: SlideWAS with strings from embeddings averaged over the 8 symmetries.

    $PY -m slidewas.steps.x18_compare [--step x18_compare] [--arms X18R8 [X18R8m4]]

Reads x10_summary (T), x15_exact_T2 (the seed difference, X15) and x15_exact_<arm> for each arm (the X10 chain run
with `x10_tasks --codes --tag` and `x10_summary --codes --tag`, as X15 did). Per task (T5 by its macro AUROC and its
summed calls): calls and AUROC of each arm against T, beside T2 - T. A task gains if AUROC(arm) > hi, the upper bound
of T's 95 % interval, and loses if AUROC(arm) < lo. Writes compare.tsv and compare.json.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from slidewas.io import load_config, out_dir, write_json, write_provenance
from slidewas.steps.x15_compare import _task_rows, load_arm


def compare(t: dict, arms: dict, t2: dict, n_tasks: int = 11) -> tuple[pd.DataFrame, dict]:
    """t, t2 and each arm: {"scores", "exact", "t5"} as x15_compare.load_arm gives."""
    rt, r2 = _task_rows(t), _task_rows(t2)
    ra = {name: _task_rows(res) for name, res in arms.items()}
    rows = []
    for task, (calls, auroc, lo, hi) in rt.items():
        r = {"task": task, "calls_T": calls, "auroc_T": auroc, "lo_T": lo, "hi_T": hi,
             "auroc_T2": r2[task][1], "diff_T2": r2[task][1] - auroc}
        for name, res in ra.items():
            c, au, _, _ = res[task]
            r.update({f"calls_{name}": c, f"ratio_{name}": c / calls if calls else float("nan"), f"auroc_{name}": au,
                      f"diff_{name}": au - auroc, f"gain_{name}": bool(au > hi), f"loss_{name}": bool(au < lo)})
        rows.append(r)
    tab = pd.DataFrame(rows)
    if len(tab) != n_tasks:
        raise ValueError(f"{len(tab)} tasks, expected {n_tasks}.")
    summary = {"n_tasks": len(tab), "rule": "gain = AUROC(arm) > hi of T's 95 % interval; loss = AUROC(arm) < lo; "
                                           "T5 by macro AUROC"}
    for name in ra:
        summary[name] = {"gains": int(tab[f"gain_{name}"].sum()), "losses": int(tab[f"loss_{name}"].sum()),
                         "gain_tasks": tab.task[tab[f"gain_{name}"]].tolist(),
                         "loss_tasks": tab.task[tab[f"loss_{name}"]].tolist(),
                         "median_diff": float(tab[f"diff_{name}"].median()),
                         "calls_ratio_median": float(tab[f"ratio_{name}"].median())}
    summary["T2_median_diff"] = float(tab.diff_T2.median())
    return tab, summary


def main(step="x18_compare", arms=("X18R8",)):
    cfg = load_config()
    S = Path(cfg["paths"]["S"])
    t, t_in = load_arm(S / "x10_summary")
    t2, t2_in = load_arm(S / "x15_exact_T2")
    loaded = {a: load_arm(S / f"x15_exact_{a}") for a in arms}
    tab, summary = compare(t, {a: v[0] for a, v in loaded.items()}, t2)
    inputs = t_in + t2_in + [p for _, ps in loaded.values() for p in ps]
    out = out_dir(cfg, step)
    tab.to_csv(out / "compare.tsv", sep="\t", index=False)
    write_provenance(out / "compare.tsv", inputs, {"step": "X18.6"})
    write_json(out / "compare.json", summary, inputs, {"step": "X18.6"})
    print(tab.round(3).to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="x18_compare")
    ap.add_argument("--arms", nargs="+", default=["X18R8"])
    a = ap.parse_args()
    main(a.step, tuple(a.arms))
