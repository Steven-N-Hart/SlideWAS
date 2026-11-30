"""X14: score every external fit on TCGA and apply the pass rule.

    $PY -m slidewas.steps.x14_verdict [--step NAME] [--fits-dir STEP ...] [--reference-step STEP] [--jobs N]
                                      [--smoke] [--no-reference]

Before scoring: every codes_<name>.npy has its report_<name>.json and there are 62 fits (31 subsets x 2
budgets); --smoke waives the count (smoke directories only). A missing reference.tsv raises unless
--no-reference is given.

Reads codes_<name>.npy of each fit directory (default x14_fit_b04 and x14_fit_full). Every fit is scored on
GigaPath and Virchow2; the judged fit all5__full is scored on all four referees. Each fit's row is written
to fit_<name>.json as it finishes (a crash keeps finished rows); curve.tsv is assembled at the end.
verdict.json applies the pass rule to all5__full against the X8.4 reference of cfg["transfer"]; with no
all5__full (a smoke run) it holds "pass": null and the reason. A failed verdict is written, never raised.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from slidewas.io import load_config, out_dir, step_dir, write_json, write_provenance
from slidewas.transfer import DECIDING, JUDGED, REFEREES, evaluate_codes, verdict

N_FITS = 62
CAMELYON = ("camelyon16", "camelyon17")


def nan_to_null(obj):
    """obj with every float NaN replaced by None, so json.dumps writes null and never a bare NaN."""
    if isinstance(obj, dict):
        return {k: nan_to_null(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [nan_to_null(v) for v in obj]
    if isinstance(obj, (float, np.floating)) and np.isnan(obj):
        return None
    return obj


def write_json_nan_safe(path, obj, inputs=(), extra=None):
    write_json(Path(path), nan_to_null(obj), inputs, extra)


def fit_row(name: str, codes_path: str, report_path: str, out: str) -> dict:
    """Score one fit and write fit_<name>.json."""
    from slidewas.data import load_cohort
    cfg = load_config()
    co = load_cohort(cfg)
    t0 = time.time()
    referees = REFEREES if name == JUDGED else DECIDING
    r = evaluate_codes(np.load(codes_path), cfg, co, step_dir(cfg, "x8_referees"), referees=referees)
    row = {"fit": name, "budget": name.split("__")[1],
           **{k: v for k, v in r.items() if not isinstance(v, np.ndarray)}}
    rep = json.loads(Path(report_path).read_text())
    per = rep["sample"]["per_study"]
    row["studies"] = "+".join(rep["subset"])
    row["n_fit_tiles"] = int(sum(per.values()))
    row["camelyon_share"] = float(sum(per.get(s, 0) for s in CAMELYON) / max(1, sum(per.values())))
    row["quantization_error"] = rep["quantization_error"]
    row["referees"] = ",".join(referees)
    row["seconds"] = time.time() - t0
    write_json_nan_safe(Path(out) / f"fit_{name}.json", row, [codes_path], {"step": "X14.4"})
    print(f"{name}: coverage {row['coverage']:.4f} " + " ".join(f"{k} {row[f'purity_{k}']:.4f}" for k in referees)
          + f" ({row['seconds']:.0f} s)", flush=True)
    return row


def anti_goal(row: dict, reference: dict, margin: float) -> bool:
    """Coverage above the reference while a deciding purity is below it by more than the margin."""
    return bool(row["coverage"] > reference["coverage"] and any(
        reference[f"purity_{r}"] - row[f"purity_{r}"] > margin + 1e-12 for r in DECIDING))


def preflight(entries, smoke=False):
    """entries: [(name, fit directory)]. Every codes file needs its report; 62 fits unless smoke."""
    missing = [n for n, d in entries if not (Path(d) / f"report_{n}.json").exists()]
    if missing:
        raise FileNotFoundError(f"codes without a report: {', '.join(missing)}")
    if not smoke and len(entries) != N_FITS:
        raise ValueError(f"{len(entries)} fits found, expected {N_FITS} (31 subsets x 2 budgets); "
                         "pass --smoke only for a smoke directory.")


def read_reference(path, allow_missing=False):
    path = Path(path)
    if path.exists():
        return pd.read_csv(path, sep="\t")
    if allow_missing:
        return None
    raise FileNotFoundError(f"{path} is missing (reference.tsv): run x14_reference, or pass --no-reference.")


def assemble(rows, ref, floor, margin):
    """Apply the pass rule to every row (adds verdict, pass, coverage_up_purity_down) and build verdict.json's body."""
    for r in rows:
        r["verdict"] = verdict(r, ref, floor, margin)
        r["pass"] = r["verdict"]["pass"]
        r["coverage_up_purity_down"] = anti_goal(r, ref, margin)
    by = {r["fit"]: r for r in rows}
    result = {"reference": ref, "floor": floor, "margin": margin, "judged_fit": JUDGED}
    if JUDGED in by:
        j = by[JUDGED]
        result.update({"pass": j["pass"], "reason": None, **j["verdict"],
                       "external": {k: j[k] for k in ("coverage", "purity_gigapath", "purity_virchow2")},
                       "coverage_up_purity_down": j["coverage_up_purity_down"]})
    else:
        result.update({"pass": None, "reason": f"{JUDGED} is not among the scored fits ({len(rows)} fits: "
                       f"{', '.join(by)}); the rule is applied to {JUDGED} only."})
    result["secondary"] = {n: {"pass": by[n]["pass"], "coverage_up_purity_down": by[n]["coverage_up_purity_down"]}
                           for n in by if n == "all5__b04"}
    result["anti_goal_fits"] = [n for n, r in by.items() if r["coverage_up_purity_down"]]
    return result


def main(step="x14_verdict", fits_dirs=("x14_fit_b04", "x14_fit_full"), reference_step="x14_reference", jobs=5,
         smoke=False, no_reference=False):
    cfg = load_config()
    tcfg = cfg["transfer"]
    ref = {"coverage": tcfg["reference"]["coverage"], "purity_gigapath": tcfg["reference"]["gigapath"],
           "purity_virchow2": tcfg["reference"]["virchow2"]}
    floor, margin = tcfg["floor"], tcfg["purity_margin"]
    rp = Path(cfg["paths"]["S"]) / reference_step / "reference.tsv"
    refs = read_reference(rp, allow_missing=no_reference)     # before anything is written
    todo = []
    for d in fits_dirs:
        fd = step_dir(cfg, d)
        for p in sorted(fd.glob("codes_*.npy")):
            name = p.stem[len("codes_"):]
            todo.append((name, str(p), str(fd / f"report_{name}.json")))
    names = [t[0] for t in todo]
    assert len(set(names)) == len(names), "a fit appears in two directories"
    preflight([(t[0], Path(t[2]).parent) for t in todo], smoke)
    out = out_dir(cfg, step)
    print(f"{len(todo)} fits, {jobs} jobs", flush=True)
    rows = Parallel(n_jobs=jobs, backend="loky")(delayed(fit_row)(*t, str(out)) for t in todo)
    result = assemble(rows, ref, floor, margin)
    flat = [{k: v for k, v in r.items() if k != "verdict"} for r in rows]
    pd.DataFrame(flat).to_csv(out / "curve.tsv", sep="\t", index=False)
    inputs = [Path(t[1]) for t in todo]
    prov_inputs = inputs + ([rp] if refs is not None else [])
    write_provenance(out / "curve.tsv", prov_inputs, {"step": "X14.4", "fits_dirs": list(fits_dirs)})
    if refs is not None:
        result["reference_fits"] = {
            r.fit: {"coverage": r.coverage, "purity_gigapath": r.purity_gigapath, "purity_virchow2": r.purity_virchow2,
                    "effective_strings": r.effective_strings,
                    "verdict": verdict(r._asdict(), ref, floor, margin),
                    "coverage_up_purity_down": anti_goal(r._asdict(), ref, margin)}
            for r in refs.itertuples()}
    else:
        result["reference_fits"] = None
    write_json_nan_safe(out / "verdict.json", result, prov_inputs, {"step": "X14.4"})
    print(json.dumps({k: result[k] for k in ("pass", "reason", "anti_goal_fits")}, indent=2, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="x14_verdict")
    ap.add_argument("--fits-dir", nargs="+", default=["x14_fit_b04", "x14_fit_full"])
    ap.add_argument("--reference-step", default="x14_reference")
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--smoke", action="store_true", help="waive the 62-fit count (smoke directories only)")
    ap.add_argument("--no-reference", action="store_true", help="run without reference.tsv (smoke only)")
    a = ap.parse_args()
    main(a.step, a.fits_dir, a.reference_step, a.jobs, a.smoke, a.no_reference)
