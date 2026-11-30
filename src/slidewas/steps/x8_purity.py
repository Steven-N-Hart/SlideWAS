"""X8.2, second part: purity of the candidates in each referee; the rule; verdict.json.

Purity of a code: mean over labelled patients of the mean, over their covered test tiles, of the cosine
between the tile's referee embedding and the mean of its string's training tiles (both centred on the
training mean of the fold). Also the score with uncovered tiles at 0, for the report only.
Rule: GigaPath and Virchow2 each pick the coarsest candidate not below the purest beyond noise (paired
bootstrap over patients, 2,000 draws; twice the seed noise); the coarser pick wins.

    $PY -m slidewas.steps.x8_purity
"""
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from aim1 import seeds
from slidewas.data import load_cohort
from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance
from slidewas.referee import (carriers_by_fold, covered, fold_sums, paired_boot, patient_mean, pick,
                              purity_scores, tile_fold)
from slidewas.steps.x8_coverage import BAR
from slidewas.words import tile_strings

REFEREES = ("gigapath", "virchow2", "uni_v2", "ctranspath")
DECIDE = ("gigapath", "virchow2")
SEED_CODE, PAIR = "pq_b8_seed2", "pq_b8"
JOBS, N_BOOT = 4, 2000


def code_scores(code_file, ref_file, nsub_file, tile_patient, pf, lab, nf):
    ids, _ = tile_strings(code_file if isinstance(code_file, np.ndarray) else np.load(code_file))
    tf = tile_fold(tile_patient, pf, lab)
    car = carriers_by_fold(ids, tile_patient, pf, lab, nf)
    cov = covered(ids, tf, car, BAR, nf)
    E = np.load(ref_file, mmap_mode="r")
    has = np.load(nsub_file) > 0
    sums, cnt = fold_sums(E, ids, tf, has, int(ids.max()) + 1, nf)
    score = purity_scores(E, ids, tf, cov, has, sums, cnt, nf)
    total = np.where(cov, score, 0.0).astype(np.float32)
    total[~has | (tf < 0)] = np.nan
    return score, total


def main():
    cfg = load_config()
    out = out_dir(cfg, "x8_purity")
    co = load_cohort(cfg)
    pat = co.patients
    lab, pf, nf = co.labelled(), pat.outer_fold.to_numpy(), cfg["n_folds"]
    cov_dir, ref_dir = step_dir(cfg, "x8_coverage"), step_dir(cfg, "x8_referees")
    cand = json.loads((cov_dir / "candidates.json").read_text())
    coverage = pd.read_csv(cov_dir / "coverage.tsv", sep="\t").set_index("code")
    codes = cand["candidates"] + [SEED_CODE]
    files = {c: cand["files"][c] for c in codes}
    eff = coverage.loc[codes, "effective_strings"].to_numpy()
    is_cand = np.array([c != SEED_CODE for c in codes])
    rows, verdict, inputs = [], {"candidates": cand["candidates"], "floor": cand["floor"], "referees": {}}, []
    for ref in REFEREES:
        ref_file, nsub_file = ref_dir / f"{ref}.npy", ref_dir / f"{ref}_nsub.npy"
        inputs += [ref_file.with_name(ref_file.name + ".provenance.json")]
        res = Parallel(n_jobs=JOBS, verbose=5)(
            delayed(code_scores)(files[c], ref_file, nsub_file, co.tile_patient, pf, lab, nf) for c in codes)
        scores = np.stack([r[0] for r in res])
        np.save(out / f"scores_{ref}.npy", scores)
        write_provenance(out / f"scores_{ref}.npy", [cov_dir / "candidates.json"], {"step": "X8.2", "codes": codes})
        P = np.stack([patient_mean(np.nan_to_num(s), ~np.isnan(s), co.tile_patient, len(pat))[lab] for s in scores], 1)
        T = np.stack([patient_mean(np.nan_to_num(r[1]), ~np.isnan(r[1]), co.tile_patient, len(pat))[lab]
                      for r in res], 1)
        boot = paired_boot(P, seeds.rng("slidewas_x8_purity_boot", cohort=cfg["cohort"]), N_BOOT)
        purity = np.nanmean(P, 0)
        noise = abs(purity[codes.index(PAIR)] - purity[codes.index(SEED_CODE)])
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        for j, c in enumerate(codes):
            rows.append({"referee": ref, "code": c, "effective_strings": eff[j],
                         "coverage": coverage.loc[c, f"coverage_ge{BAR}"], "purity": purity[j],
                         "purity_lo": lo[j], "purity_hi": hi[j], "score_uncovered_0": float(np.nanmean(T[:, j])),
                         "patients": int(np.isfinite(P[:, j]).sum())})
        p, top, tied = pick(purity, boot, eff, is_cand, noise)
        verdict["referees"][ref] = {"seed_noise": float(noise), "purest": codes[top], "pick": codes[p],
                                    "tied_with_purest": [codes[t] for t in tied],
                                    "decides": ref in DECIDE}
        print(ref, json.dumps(verdict["referees"][ref]), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "purity.tsv", sep="\t", index=False)
    write_provenance(out / "purity.tsv", inputs, {"step": "X8.2", "n_boot": N_BOOT, "bar": BAR})
    picks = [verdict["referees"][r]["pick"] for r in DECIDE]
    verdict["chosen"] = min(picks, key=lambda c: eff[codes.index(c)])
    verdict["deciding_referees_agree"] = len(set(picks)) == 1
    write_json(out / "verdict.json", verdict, [out / "purity.tsv"], {"step": "X8.2"})
    print(df.to_string(index=False))
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
