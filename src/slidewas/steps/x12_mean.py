"""X12.7: time per mean pooling fit on clinical labels, with Aim 1's A0 recipe, for Fig. 1c.

The mean pooling baseline of Extended Data Table 4 is Aim 1's `mean` aggregator (dropout on the bag mean, then a
linear head), trained by Aim 1's trainer (`aim1.train.train_mil.fit`, `predict`, `class_weights`) on the bags, packed
CONCH v1.5 cache and outer site folds of `aim1.train.datasets`. As in Aim 1's A0 runs, each bag is given as its mean
(one row), computed once. This step repeats the timing of `x12_abmil` with the `mean` aggregator: the stage III-IV
label of X12.1, the full A0 recipe (4 settings x 5 folds at seed 0, the best inner-validation AUROC per fold, ties to
the first, then that setting at seeds 1-4: 40 fits). One fit at a time. A fit is timed from building the model to the
predictions of the test fold (CUDA synchronized on a GPU).

Two devices, one output each:
  cpu      one thread (torch, BLAS), the resource of the saddlepoint scan; also the process time of each fit;
  cuda:K   one GPU, as `x12_abmil` timed ABMIL.
The bag means are computed once per run, from the packed cache, and timed (wall and process time, one thread): the
one-time cost of the method, as coding is for the scan.

Outputs ($S/x12_mean_cpu or $S/x12_mean_gpu): fits.tsv, predictions.parquet, summary.json.

    $D/envs/aim1/bin/python -m slidewas.steps.x12_mean cpu
    $D/envs/aim1/bin/python -m slidewas.steps.x12_mean cuda:0
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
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
from aim1.train.train_mil import class_weights, fit, predict
from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance

ENCODER, AGG = "conch_v15", "mean"
FULL = "stage_III_IV"


def sync(dev):
    if dev.startswith("cuda"):
        torch.cuda.synchronize(dev)


def one_fit(c1, bags, means, fold, seed, hp, dim, dev):
    t = c1["training"]
    key = f"X12mean__{FULL}__{ENCODER}__{AGG}__A0__all__none__fold{fold}__seed{seed}__h{hp}"
    parts = task_splits(bags, fold, 5)
    sync(dev)
    t0, p0 = time.time(), time.process_time()
    tr, va, te = parts["train"], parts["inner_val"], parts["outer_test"]
    train_y = np.array([b.y for b in tr], dtype=int)
    val_y = np.array([b.y for b in va], dtype=int)
    val_x = [means[b.name] for b in va]
    torch.manual_seed(seeds.seed("train_init", bag=key, seed_index=seed) % 2 ** 63)
    model = build(AGG, dim, 2, t["aggregators"][AGG])
    g = t["hparam_grid"][hp]
    res = fit(model, lambda i, e: means[tr[i].name], train_y, lambda: val_x, val_y,
              class_weights(train_y, 2, t["class_weights"]), g["lr"], g["weight_decay"], int(t["max_epochs"]),
              int(t["early_stopping"]["patience"]), lambda e: seeds.rng("train_order", bag=key, epoch=e, seed_index=seed),
              dev)
    pv, _ = predict(res["model"], val_x, dev)
    pt, _ = predict(res["model"], [means[b.name] for b in te], dev)
    sync(dev)
    dt, dp = time.time() - t0, time.process_time() - p0
    yt = np.array([b.y if b.y is not None else -1 for b in te])
    return ({"fold": fold, "seed": seed, "hp": f"h{hp}", "seconds": dt, "process_cpu_s": dp,
             "epochs_run": len(res["val_losses"]), "best_epoch": res["best_epoch"], "train_bags": len(tr),
             "val_auroc": roc_auc_score(val_y, pv[:, 1]), "test_labelled": int((yt >= 0).sum())},
            pd.DataFrame({"fold": fold, "seed": seed, "hp": f"h{hp}", "patient_id": [b.name for b in te],
                          "y": yt, "score": pt[:, 1]}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("device", help="cpu or cuda:K")
    dev = ap.parse_args().device
    torch.set_num_threads(1)
    cfg = load_config()
    out = out_dir(cfg, "x12_mean_cpu" if dev == "cpu" else "x12_mean_gpu")
    c1 = aim1_config()
    lab_dir = step_dir(cfg, "x12_labels")
    labels = pd.read_parquet(lab_dir / "labels.parquet").set_index("patient_id")
    base_bags, features = load_task(c1, "T2", ENCODER)
    dim = next(iter(features.values())).shape[1]
    y = labels[FULL]
    bags = [dataclasses.replace(b, y=None if np.isnan(y.get(b.name, np.nan)) else int(y[b.name])) for b in base_bags]

    # the one-time cost: every bag's mean, from the packed cache (as Aim 1's TaskData.mean)
    t0, p0 = time.time(), time.process_time()
    means = {b.name: embed(features, b).mean(0, keepdims=True) for b in bags}
    mean_wall, mean_cpu = time.time() - t0, time.process_time() - p0
    tiles = int(sum(sum(b.sizes) for b in bags))
    print({"bags": len(bags), "tiles": tiles, "means_wall_s": mean_wall, "means_cpu_s": mean_cpu}, flush=True)

    fits, preds = [], []

    def run(fold, seed, hp):
        rec, pr = one_fit(c1, bags, means, fold, seed, hp, dim, dev)
        fits.append(rec)
        preds.append(pr)
        print(rec, flush=True)

    for fold in range(5):
        for hp in range(len(c1["training"]["hparam_grid"])):
            run(fold, 0, hp)
    f = pd.DataFrame(fits)
    chosen = {int(k): int(g.sort_values(["val_auroc", "hp"], ascending=[False, True]).hp.iloc[0][1:])
              for k, g in f.groupby("fold")}
    for fold in range(5):
        for seed in range(1, 5):
            run(fold, seed, chosen[fold])

    fits = pd.DataFrame(fits)
    preds = pd.concat(preds, ignore_index=True)
    inputs = [lab_dir / "labels.parquet"]
    extra = {"step": "X12.7 mean pooling", "device": dev, "torch_threads": torch.get_num_threads(),
             "gpu": torch.cuda.get_device_name(dev) if dev.startswith("cuda") else None, "chosen_hp": chosen}
    fits.to_csv(out / "fits.tsv", sep="\t", index=False)
    write_provenance(out / "fits.tsv", inputs, extra)
    preds.to_parquet(out / "predictions.parquet", index=False)
    write_provenance(out / "predictions.parquet", inputs, extra)
    # test AUROC: per seed, the chosen setting's test scores pooled over folds; then the mean
    p = preds[preds.y >= 0]
    p = p[p.apply(lambda r: r.hp == f"h{chosen[r.fold]}", axis=1)]
    per_seed = {int(s): roc_auc_score(g.y, g.score) for s, g in p.groupby("seed")}
    write_json(out / "summary.json", {
        "device": dev, "chosen_hp": chosen, "fits": len(fits), "bags": len(bags), "tiles": tiles,
        "means_wall_s": mean_wall, "means_cpu_s": mean_cpu,
        "seconds_per_fit_median": float(fits.seconds.median()), "seconds_per_fit_mean": float(fits.seconds.mean()),
        "process_cpu_s_per_fit_median": float(fits.process_cpu_s.median()),
        "seconds_per_trait": float(fits.seconds.sum()), "epochs_median": float(fits.epochs_run.median()),
        "test_auroc_per_seed": per_seed, "test_auroc_mean": float(np.mean(list(per_seed.values())))},
        inputs, extra)


if __name__ == "__main__":
    main()
