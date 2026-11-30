"""X8.1: out-of-fold coverage of the 14 codes; the candidates. No phenotype, no embedding.

A test tile of outer fold k is covered if its string has >= 20 labelled carriers among the scan's three
training folds of k. A code's coverage is the mean over labelled patients of the share of their tiles
covered. Candidates: coverage >= 0.80. Also: bars of 5 and 100, >= 2 % of the training
patients, the worst fold. The second PQ seed (X5) is measured for the seed noise of X8.2, never a candidate.

    $PY -m slidewas.steps.x8_coverage
"""
import numpy as np
import pandas as pd

from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance
from slidewas.referee import carriers_by_fold, covered, effective_strings, patient_mean, tile_fold
from slidewas.words import tile_strings

FLOOR, BAR = 0.80, 20


def code_files(cfg) -> dict:
    """The 14 distinct codes (x4_strings/m2 is pq_b8 byte for byte), then the second PQ seed."""
    x6, x4 = step_dir(cfg, "x6_opq_frontier"), step_dir(cfg, "x4_strings")
    files = {f"{k}_b{b}": x6 / f"codes_{k}_b{b}.npy" for k in ("pq", "opq") for b in range(4, 9)}
    files |= {f"pq_m{m}b8": x4 / f"m{m}" / "codes.npy" for m in (3, 4, 6, 8)}
    files["pq_b8_seed2"] = step_dir(cfg, "x5_capq") / "codes_pq_seed2.npy"
    return files


def main():
    cfg = load_config()
    out = out_dir(cfg, "x8_coverage")
    co = load_cohort(cfg)
    pat = co.patients
    lab, pf, nf = co.labelled(), pat.outer_fold.to_numpy(), cfg["n_folds"]
    tf = tile_fold(co.tile_patient, pf, lab)
    n_train = np.array([co.train_mask(k, nf).sum() for k in range(nf)])
    bars = {"ge5": 5, f"ge{BAR}": BAR, "ge100": 100, "ge2pct": np.ceil(0.02 * n_train).astype(int)}
    files = code_files(cfg)
    rows = []
    for name, f in files.items():
        ids, _ = tile_strings(np.load(f))
        car = carriers_by_fold(ids, co.tile_patient, pf, lab, nf)
        row = {"code": name, "strings_in_use": int(ids.max()) + 1, "effective_strings": effective_strings(ids)}
        for b, bar in bars.items():
            cov = covered(ids, tf, car, bar, nf)
            per_pat = patient_mean(cov.astype(float), tf >= 0, co.tile_patient, len(pat))[lab]
            row[f"coverage_{b}"] = float(np.mean(per_pat))
            if b == f"ge{BAR}":
                row["coverage_worst_fold"] = float(min(per_pat[pf[lab] == k].mean() for k in range(nf)))
                row["coverage_tiles"] = float(cov[tf >= 0].mean())
        row["candidate"] = name != "pq_b8_seed2" and row[f"coverage_ge{BAR}"] >= FLOOR
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    df = pd.DataFrame(rows).sort_values("effective_strings")
    df.to_csv(out / "coverage.tsv", sep="\t", index=False)
    write_provenance(out / "coverage.tsv", list(files.values()),
                     {"step": "X8.1", "floor": FLOOR, "bar": BAR, "ge2pct_bars": bars["ge2pct"].tolist()})
    write_json(out / "candidates.json", {"floor": FLOOR, "bar": BAR,
                                         "candidates": df[df.candidate].code.tolist(),
                                         "files": {k: str(v) for k, v in files.items()}},
               list(files.values()), {"step": "X8.1"})
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
