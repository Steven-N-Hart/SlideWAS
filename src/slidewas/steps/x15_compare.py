"""X15.4: T (X10 on disk) against E (external codebook) and T2 (TCGA seed 2).

    $PY -m slidewas.steps.x15_compare

Reads x10_summary (T) and x15_exact_E, x15_exact_T2 (each: exact.tsv, scores.tsv, t5_macro.json). Writes
compare.tsv (one row per task, T5 by its macro AUROC and the sum of its four classes' calls) and compare.json
(counts of surviving tasks out of 11 for E and T2, and the tasks not resolved), in out_dir(cfg, "x15_compare").

A task survives for an arm if AUROC(arm) >= lo, the lower bound of T's own 95 % interval (equality survives).
A task is not resolved if T2 fails that bound.
"""
import json
from pathlib import Path

import pandas as pd

from slidewas.io import load_config, out_dir, write_json, write_provenance
from slidewas.steps.x10_tasks import T5_CLASSES

ARMS = ("E", "T2")


def _task_rows(res):
    """{task: (calls, auroc, lo, hi)} from one arm's tables; T5 by macro AUROC and summed calls."""
    sc = res["scores"].set_index("run")
    ex = res["exact"].set_index("run")
    out = {t: (int(ex.calls_sum[t]), float(sc.auroc[t]), float(sc.lo[t]), float(sc.hi[t]))
           for t in sc.index if not t.startswith("T5_")}
    if any(r.startswith("T5_") for r in ex.index):
        out["T5"] = (int(sum(ex.calls_sum[f"T5_{c}"] for c in T5_CLASSES)), float(res["t5"]["auroc"]),
                     float(res["t5"]["ci95"][0]), float(res["t5"]["ci95"][1]))
    return out


def compare(t, e, t2, n_tasks=11):
    """The table and the summary. t, e, t2: {"scores": DataFrame, "exact": DataFrame, "t5": dict(auroc, ci95)}."""
    rt, arms = _task_rows(t), {"E": _task_rows(e), "T2": _task_rows(t2)}
    rows = []
    for task, (calls, auroc, lo, _) in rt.items():
        r = {"task": task, "calls_T": calls, "auroc_T": auroc, "lo_T": lo}
        for a, res in arms.items():
            c, au, _, _ = res[task]
            r.update({f"calls_{a}": c, f"ratio_{a}": c / calls if calls else float("nan"),
                      f"auroc_{a}": au, f"diff_{a}": au - auroc, f"survive_{a}": bool(au >= lo)})
        r["not_resolved"] = not r["survive_T2"]
        rows.append(r)
    tab = pd.DataFrame(rows)
    cols = ["task", "calls_T", "calls_E", "calls_T2", "ratio_E", "ratio_T2", "auroc_T", "lo_T", "auroc_E", "auroc_T2",
            "diff_E", "diff_T2", "survive_E", "survive_T2", "not_resolved"]
    tab = tab[cols]
    summary = {"n_tasks": len(tab), "survive_E": int(tab.survive_E.sum()), "survive_T2": int(tab.survive_T2.sum()),
               "survive_E_tasks": tab.task[tab.survive_E].tolist(), "survive_T2_tasks": tab.task[tab.survive_T2].tolist(),
               "not_resolved": tab.task[tab.not_resolved].tolist(),
               "rule": "survive = AUROC(arm) >= lo of T's 95 % interval; T5 by macro AUROC; not resolved = T2 fails the bound"}
    if len(tab) != n_tasks:
        raise ValueError(f"{len(tab)} tasks, expected {n_tasks}.")
    return tab, summary


def load_arm(d):
    d = Path(d)
    return {"scores": pd.read_csv(d / "scores.tsv", sep="\t"), "exact": pd.read_csv(d / "exact.tsv", sep="\t"),
            "t5": json.loads((d / "t5_macro.json").read_text())}, [d / f for f in ("scores.tsv", "exact.tsv", "t5_macro.json")]


def main():
    cfg = load_config()
    S = Path(cfg["paths"]["S"])
    dirs = {"T": S / "x10_summary", "E": S / "x15_exact_E", "T2": S / "x15_exact_T2"}
    loaded = {k: load_arm(d) for k, d in dirs.items()}
    tab, summary = compare(loaded["T"][0], loaded["E"][0], loaded["T2"][0])
    inputs = [p for _, ps in loaded.values() for p in ps]
    out = out_dir(cfg, "x15_compare")
    tab.to_csv(out / "compare.tsv", sep="\t", index=False)
    write_provenance(out / "compare.tsv", inputs, {"step": "X15.4"})
    write_json(out / "compare.json", summary, inputs, {"step": "X15.4"})
    print(tab.round(3).to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
