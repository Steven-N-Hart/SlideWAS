"""The raw references: stored Aim 1 A0 predictions of T2 with CONCH v1.5."""
from __future__ import annotations

import glob

import numpy as np
import pandas as pd


def raw_predictions(cfg: dict, aggregator: str, task: str | None = None, score_col: str = "score_1",
                    positive=None) -> tuple[pd.DataFrame, list[str]]:
    """Outer-test scores of the selected hyperparameters: patients x seeds.
    The selected setting of a fold is the one that was re-run with seeds 1-4.
    task: default cfg["task"]. For a class of a multi-class task (X10, T5): score_col = f"score_{class}" and
    positive = the class, so that y is 1 for that class and 0 for the others."""
    task = task or cfg["task"]
    pat = f"{cfg['paths']['predictions']}/{task}__{cfg['encoder']}__{aggregator}__A0__all__none__fold*__seed*__h*.parquet"
    files = sorted(glob.glob(pat))
    d = pd.concat([pd.read_parquet(f) for f in files])
    d["h"] = d.run_key.str.extract(r"__(h\d+)$")[0]
    sel = d[d.seed > 0].groupby("outer_fold").h.agg(lambda s: sorted(set(s)))
    if not all(len(v) == 1 for v in sel):
        raise ValueError(f"Not one selected setting per fold: {sel.to_dict()}")
    sel = sel.str[0]
    t = d[(d.split == "outer_test") & (d.h == d.outer_fold.map(sel)) & d.y_true.notna()]
    wide = t.pivot(index="patient_id", columns="seed", values=score_col)
    y = t.groupby("patient_id").y_true.first()
    y = (y == positive).astype(int) if positive is not None else y.astype(int)
    wide.insert(0, "y", y)
    used = sorted(f for f in files if any(f"fold{k}__" in f and f.endswith(f"__{h}.parquet") for k, h in sel.items()))
    return wide, used
