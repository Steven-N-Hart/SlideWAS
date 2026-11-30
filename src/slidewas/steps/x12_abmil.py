"""X12.5: GPU time per ABMIL fit on clinical labels, with Aim 1's A0 recipe.

Aim 1's trainer is reused as it is (`aim1.train.train_mil.fit`, `predict`, `class_weights`; `aim1.train.aggregators`;
the bags, packed CONCH v1.5 cache and outer site folds of `aim1.train.datasets`). Only the label changes: each
patient's bag gets the clinical label of X12.1 (missing: no label, as in Aim 1). One fit at a time on one GPU. A fit is
timed (CUDA synchronized) from building the model to the predictions of the test fold.
  stage_III_IV: the full A0 recipe, 4 settings x 5 folds at seed 0, the best inner-validation AUROC per fold
                (ties: the first, as `aim1.train.runs.best_hp`), then that setting at seeds 1-4 (40 fits);
  postmenopausal, prospective: setting h3, seed 0, 5 folds (10 fits).

    $D/envs/aim1/bin/python -m slidewas.steps.x12_abmil
"""
import dataclasses
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from aim1 import seeds
from aim1.config import load_config as aim1_config
from aim1.train.aggregators import build
from aim1.train.datasets import embed, load_task, task_splits
from aim1.train.train_mil import _cached, class_weights, fit, predict
from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance

DEV = "cuda:0"
ENCODER, AGG = "conch_v15", "abmil"
FULL = "stage_III_IV"
SHORT = ("postmenopausal", "prospective")
SHORT_HP = 3


def one_fit(c1, bags, features, label, fold, seed, hp, dim):
    t = c1["training"]
    key = f"X12__{label}__{ENCODER}__{AGG}__A0__all__none__fold{fold}__seed{seed}__h{hp}"
    parts = task_splits(bags, fold, 5)
    torch.cuda.synchronize(DEV)
    t0 = time.time()
    tr, va, te = parts["train"], parts["inner_val"], parts["outer_test"]
    train_y = np.array([b.y for b in tr], dtype=int)
    val_y = np.array([b.y for b in va], dtype=int)
    val_inputs = _cached(lambda: [embed(features, b) for b in va])
    torch.manual_seed(seeds.seed("train_init", bag=key, seed_index=seed) % 2 ** 63)
    model = build(AGG, dim, 2, t["aggregators"][AGG])
    g = t["hparam_grid"][hp]
    res = fit(model, lambda i, e: embed(features, tr[i]), train_y, val_inputs, val_y,
              class_weights(train_y, 2, t["class_weights"]), g["lr"], g["weight_decay"], int(t["max_epochs"]),
              int(t["early_stopping"]["patience"]), lambda e: seeds.rng("train_order", bag=key, epoch=e, seed_index=seed),
              DEV)
    pv, _ = predict(res["model"], val_inputs(), DEV)
    lab = [b for b in te if b.y is not None]
    pt, _ = predict(res["model"], [embed(features, b) for b in te], DEV)
    torch.cuda.synchronize(DEV)
    dt = time.time() - t0
    yt = np.array([b.y if b.y is not None else -1 for b in te])
    return ({"label": label, "fold": fold, "seed": seed, "hp": f"h{hp}", "seconds": dt,
             "epochs_run": len(res["val_losses"]), "best_epoch": res["best_epoch"], "train_bags": len(tr),
             "val_auroc": roc_auc_score(val_y, pv[:, 1]), "test_labelled": len(lab)},
            pd.DataFrame({"label": label, "fold": fold, "seed": seed, "hp": f"h{hp}",
                          "patient_id": [b.name for b in te], "y": yt, "score": pt[:, 1]}))


def main():
    cfg = load_config()
    out = out_dir(cfg, "x12_abmil")
    c1 = aim1_config()
    lab_dir = step_dir(cfg, "x12_labels")
    labels = pd.read_parquet(lab_dir / "labels.parquet").set_index("patient_id")
    base_bags, features = load_task(c1, "T2", ENCODER)
    dim = next(iter(features.values())).shape[1]
    fits, preds = [], []

    def bags_for(label):
        y = labels[label]
        return [dataclasses.replace(b, y=None if np.isnan(y.get(b.name, np.nan)) else int(y[b.name])) for b in base_bags]

    def run(label, fold, seed, hp, bags):
        rec, pr = one_fit(c1, bags, features, label, fold, seed, hp, dim)
        fits.append(rec)
        preds.append(pr)
        print(rec, flush=True)

    bags = bags_for(FULL)
    for fold in range(5):
        for hp in range(len(c1["training"]["hparam_grid"])):
            run(FULL, fold, 0, hp, bags)
    f = pd.DataFrame(fits)
    chosen = {k: int(g.sort_values(["val_auroc", "hp"], ascending=[False, True]).hp.iloc[0][1:])
              for k, g in f[f.label == FULL].groupby("fold")}
    for fold in range(5):
        for seed in range(1, 5):
            run(FULL, fold, seed, chosen[fold], bags)
    for label in SHORT:
        bags = bags_for(label)
        for fold in range(5):
            run(label, fold, 0, SHORT_HP, bags)

    fits = pd.DataFrame(fits)
    preds = pd.concat(preds, ignore_index=True)
    inputs = [lab_dir / "labels.parquet"]
    fits.to_csv(out / "fits.tsv", sep="\t", index=False)
    write_provenance(out / "fits.tsv", inputs, {"step": "X12.5 ABMIL", "device": DEV,
                                                "gpu": torch.cuda.get_device_name(DEV), "chosen_hp": chosen})
    preds.to_parquet(out / "predictions.parquet", index=False)
    write_provenance(out / "predictions.parquet", inputs, {"step": "X12.5 ABMIL"})
    # test AUROC of the full recipe: per seed, the chosen setting's test scores pooled over folds; then the mean
    p = preds[(preds.label == FULL) & (preds.y >= 0)]
    p = p[p.apply(lambda r: r.hp == f"h{chosen[r.fold]}", axis=1)]
    per_seed = {int(s): roc_auc_score(g.y, g.score) for s, g in p.groupby("seed")}
    write_json(out / "summary.json", {"chosen_hp": chosen, "test_auroc_per_seed": per_seed,
                                      "test_auroc_mean": float(np.mean(list(per_seed.values()))),
                                      "seconds_per_fit_median": float(fits.seconds.median()),
                                      "seconds_per_fit_mean": float(fits.seconds.mean()), "fits": len(fits)},
               inputs, {"step": "X12.5 ABMIL"})


if __name__ == "__main__":
    main()
