"""X18: coverage and purity of the R8, R4 and identity codes; the X8 rule on R8;
the tracking of how averaging moves strings.

    $PY -m slidewas.steps.x18_eval [--step x18_eval] [--codes x18_codes] [--jobs 4]

Every code is scored by transfer.evaluate_codes (the X8 arithmetic; GigaPath and Virchow2), codebooks fitted on all
tiles. Differences between two codes are paired over patients (patients without a covered tile in either are
skipped) with 95 % bootstrap intervals (2,000 draws, seed purpose slidewas_x18_ci). A purity difference counts if it
is beyond twice the X8 seed noise (read from x8_purity/verdict.json) and its interval excludes 0.
Writes eval.tsv, intervals.tsv, diffs.tsv, verdict.json (candidates and the pick), tracking.json and
tracking_agree.tsv.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from aim1 import seeds
from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance
from slidewas.steps.x8_coverage import FLOOR
from slidewas.steps.x14_intervals import N_BOOT, interval, interval_rows
from slidewas.steps.x17_agree import agreement, assign, flip_by_margin, margins, readout
from slidewas.transfer import DECIDING, evaluate_codes

IDENTITY = {"id_m2": "m2", "id_m3": "m3", "id_m4": "m4"}           # code -> x4_strings folder
AVERAGED = ("r8_m2", "r8_m3", "r8_m4", "r4_m3")                   # code -> x18_codes folder
PAIRS = [("r8_m2", "id_m2"), ("r8_m3", "id_m3"), ("r8_m4", "id_m4"), ("r4_m3", "id_m3"), ("r4_m3", "r8_m3")]
METRICS = ["coverage"] + [f"purity_{r}" for r in DECIDING]
TRACK_CODE = "r8_m3"


def bytes_of(code: str) -> int:
    return int(code.split("_m")[1])


def _evaluate(name_path):
    from slidewas.data import load_cohort
    name, path = name_path
    cfg = load_config()
    res = evaluate_codes(np.load(path), cfg, load_cohort(cfg), step_dir(cfg, "x8_referees"), referees=DECIDING)
    return name, res


def per_patient(res: dict, metric: str) -> np.ndarray:
    return res["coverage_by_patient"] if metric == "coverage" else res[f"purity_by_patient_{metric[7:]}"]


def diff_rows(results: dict, noise: dict, rng_factory, n_boot=N_BOOT) -> list[dict]:
    """One row per pair and metric: a minus b, paired over patients, with its interval and whether it counts."""
    rows = []
    for a, b in PAIRS:
        for metric in METRICS:
            d = per_patient(results[a], metric) - per_patient(results[b], metric)
            est, lo, hi, n = interval(d, rng_factory(), n_boot)
            excl = bool(lo > 0 or hi < 0)
            ref = metric[7:] if metric.startswith("purity_") else None
            counts = excl and (ref is None or abs(est) > 2 * noise[ref])
            rows.append({"a": a, "b": b, "metric": metric, "diff": est, "lo": lo, "hi": hi, "n_patients": n,
                         "interval_excludes_0": excl, "twice_seed_noise": 2 * noise[ref] if ref else float("nan"),
                         "counts": bool(counts)})
    return rows


def pick(table: pd.DataFrame, floor: float = FLOOR) -> dict:
    """The X8 rule on R8: candidates are R8 codes with coverage >= floor; the pick is the finest (most bytes)."""
    r8 = table[table.code.str.startswith("r8_")]
    cand = r8[r8.coverage >= floor].code.tolist()
    finest = max(cand, key=bytes_of) if cand else None
    id_cand = table[table.code.str.startswith("id_") & (table.coverage >= floor)].code.tolist()
    id_finest = max(id_cand, key=bytes_of) if id_cand else None
    return {"floor": floor, "r8_candidates": cand, "pick": finest, "identity_candidates": id_cand,
            "identity_pick": id_finest,
            "r8_admits_finer": bool(finest and id_finest and bytes_of(finest) > bytes_of(id_finest))}


def tracking(cfg, codes_dir) -> tuple[dict, pd.DataFrame]:
    """Can one view stand in for the mean (all tiles), the X17 readout under the R8 3-byte codebook,
    and the total variance of R8 and R4 against identity."""
    S = step_dir(cfg, "x18_embed")
    C = np.load(codes_dir / TRACK_CODE / "centroids.npy")
    r8_codes = np.load(codes_dir / TRACK_CODE / "codes.npy")
    stored = np.load(cfg["paths"]["embeddings"], mmap_mode="r")
    one_view = assign(stored, C)
    out = {"one_view_vs_mean_" + TRACK_CODE: agreement(one_view, r8_codes)}
    x17 = step_dir(cfg, "x17_embed")
    rows, emb = np.load(x17 / "rows.npy"), np.load(x17 / "emb.npy")
    df, summary, codes = readout(emb, np.asarray(stored[rows], dtype=np.float32), C)
    out["x17_sample_under_" + TRACK_CODE] = summary
    fm = flip_by_margin(codes, margins(emb[:, 0], C))
    out["x17_sample_flip_by_margin_decile"] = fm.groupby("decile").flip_any.mean().round(4).tolist()

    def total_var(arr, chunk=500_000):
        s = np.zeros(arr.shape[1]); s2 = np.zeros(arr.shape[1])
        for a in range(0, len(arr), chunk):
            v = np.asarray(arr[a:a + chunk], dtype=np.float64)
            s += v.sum(0); s2 += (v ** 2).sum(0)
        n = len(arr)
        return float((s2 / n - (s / n) ** 2).sum())
    v_id = total_var(stored)
    out["total_variance"] = {"identity": v_id, **{k: total_var(np.load(S / f"{k}.npy", mmap_mode="r")) for k in ("r8", "r4")}}
    out["total_variance"]["r8_over_identity"] = out["total_variance"]["r8"] / v_id
    out["total_variance"]["r4_over_identity"] = out["total_variance"]["r4"] / v_id
    return out, df


def main(step="x18_eval", codes_step="x18_codes", jobs=4, n_boot=N_BOOT):
    cfg = load_config()
    codes_dir, x4 = step_dir(cfg, codes_step), step_dir(cfg, "x4_strings")
    paths = {**{n: x4 / f / "codes.npy" for n, f in IDENTITY.items()}, **{n: codes_dir / n / "codes.npy" for n in AVERAGED}}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing codes: " + ", ".join(missing))
    x8v = json.loads((step_dir(cfg, "x8_purity") / "verdict.json").read_text())
    noise = {r: x8v["referees"][r]["seed_noise"] for r in DECIDING}
    out = out_dir(cfg, step)
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        results = dict(ex.map(_evaluate, paths.items()))
    rng = lambda: seeds.rng("slidewas_x18_ci", cohort=cfg["cohort"])
    table = pd.DataFrame([{"code": n, "embedding": n.split("_")[0], "bytes": bytes_of(n),
                           **{k: v for k, v in results[n].items() if not isinstance(v, np.ndarray)}} for n in paths])
    intervals = pd.DataFrame([row for n in paths for row in interval_rows(n, results[n], DECIDING, rng, n_boot)])
    diffs = pd.DataFrame(diff_rows(results, noise, rng, n_boot))
    verdict = {**pick(table), "seed_noise": noise}
    inputs = list(paths.values()) + [step_dir(cfg, "x8_purity") / "verdict.json"]
    extra = {"step": "X18.4", "n_boot": n_boot, "seed_purpose": "slidewas_x18_ci"}
    for name, t in (("eval", table), ("intervals", intervals), ("diffs", diffs)):
        t.to_csv(out / f"{name}.tsv", sep="\t", index=False)
        write_provenance(out / f"{name}.tsv", inputs, extra)
    write_json(out / "verdict.json", verdict, inputs, extra)
    print(table.round(4).to_string(index=False))
    print(diffs.round(4).to_string(index=False))
    print(json.dumps(verdict, indent=1), flush=True)
    track, agree = tracking(cfg, codes_dir)
    agree.to_csv(out / "tracking_agree.tsv", sep="\t", index=False)
    write_provenance(out / "tracking_agree.tsv", inputs, extra)
    write_json(out / "tracking.json", track, inputs, extra)
    print(agree.round(4).to_string(index=False))
    print(json.dumps(track, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="x18_eval")
    ap.add_argument("--codes", default="x18_codes")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    main(a.step, a.codes, a.jobs, a.n_boot)
