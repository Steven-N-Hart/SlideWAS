"""The cohort: tiles, patients, labels and folds."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Cohort:
    patients: pd.DataFrame      # one row per patient with tiles: patient_id, site, outer_fold, y (NaN if unlabelled)
    tile_patient: np.ndarray    # int32, the row of `patients` of each tile, in packed row order
    n_tiles: int

    def labelled(self) -> np.ndarray:
        return self.patients.y.notna().to_numpy()

    def train_mask(self, k: int, n_folds: int = 5) -> np.ndarray:
        """Labelled patients of the three training folds of outer fold k."""
        f = self.patients.outer_fold.to_numpy()
        return self.labelled() & (f != k) & (f != (k + 1) % n_folds)

    def val_mask(self, k: int, n_folds: int = 5) -> np.ndarray:
        return self.labelled() & (self.patients.outer_fold.to_numpy() == (k + 1) % n_folds)

    def test_mask(self, k: int) -> np.ndarray:
        return self.labelled() & (self.patients.outer_fold.to_numpy() == k)


def load_cohort(cfg: dict) -> Cohort:
    p = cfg["paths"]
    index = pd.read_csv(p["index"], sep="\t")
    bags = pd.read_csv(p["bags"], sep="\t")[["bag", "slide"]]
    folds = pd.read_csv(p["folds"], sep="\t")
    labels = pd.read_parquet(p["labels"])[["patient_id", cfg["task"]]].rename(columns={cfg["task"]: "y"})

    if not (index.start.iloc[0] == 0 and index.stop.iloc[-1] == cfg["n_tiles"]
            and (index.start.iloc[1:].to_numpy() == index.stop.iloc[:-1].to_numpy()).all()):
        raise ValueError("The packed index does not cover the tiles in one contiguous run.")
    index = index.merge(bags, on="slide", how="left", validate="one_to_one")
    if index.bag.isna().any():
        raise ValueError("A slide of the packed index has no patient in bags.tsv.")

    patients = (pd.DataFrame({"patient_id": index.bag.unique()})
                .merge(folds[["patient_id", "site", "outer_fold"]], on="patient_id", how="left", validate="one_to_one")
                .merge(labels, on="patient_id", how="left", validate="one_to_one"))
    patients["y"] = patients.y.astype("float64")
    if patients.loc[patients.y.notna(), "outer_fold"].isna().any():
        raise ValueError("A labelled patient has no fold.")
    if not set(labels.dropna().patient_id) <= set(patients.patient_id):
        raise ValueError("A labelled patient has no tile.")

    row = pd.Series(np.arange(len(patients)), index=patients.patient_id)
    tile_patient = np.repeat(row[index.bag].to_numpy().astype(np.int32),
                             (index.stop - index.start).to_numpy())
    return Cohort(patients=patients, tile_patient=tile_patient, n_tiles=cfg["n_tiles"])
