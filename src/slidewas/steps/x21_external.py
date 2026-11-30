"""X21: do the TCGA-BRCA calls keep their direction in two independent cohorts?

The TCGA 3-byte codebook is frozen. BCNB (1 hospital) and CPTAC-BRCA (15 centres) are coded with it, nothing refitted.
For each of 11 trait-cohort pairs the TCGA calls of the matching run (`x13_summary_v3`: the phenome-wide calls and the
calls within the trait) are tested in the cohort: the share sum, the label permuted within centre (CPTAC; BCNB has one
hospital), B draws, one-sided in the TCGA direction. A call is testable if at least MIN_CARRIERS external patients carry
the string. The baseline is the same-direction share of the uncalled strings TCGA tested for the trait.
A pair replicates if it has at least 10 testable calls and its same-direction share beats the baseline by a one-sided
binomial test at Bonferroni 5 % over the pairs with at least 10 testable calls.

Check: the coder reproduces the stored TCGA 3-byte codes on 200,000 tiles.

    $D/envs/aim1/bin/python -m slidewas.steps.x21_external          (torch and openpyxl live in the aim1 environment)
"""
import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest

from aim1 import seeds
from slidewas.io import DATA, load_config, out_dir, step_dir, write_provenance
from slidewas.permtest import general_moments, perm_test

PACK = str(DATA / "aim1" / "packed" / "v1")
BCNB_XLSX = str(DATA / "bcnb" / "patient-clinical-data.xlsx")
CPTAC = str(DATA / "labels" / "cbioportal_brca_cptac_2020")
B, MIN_CARRIERS, MIN_TESTABLE, ALPHA = 1_000_000, 5, 10, 0.05
DEV = "cuda:0"
CALLS = "x13_summary_v3"
# (cohort, trait, TCGA run)
PAIRS = [("BCNB", "ER", "ER_ihc"), ("BCNB", "PR", "PR_ihc"), ("BCNB", "HER2", "HER2_ihc"),
         ("BCNB", "Lobular against ductal", "lobular_vs_ductal"), ("BCNB", "Nodal status", "pN_positive"),
         ("BCNB", "Age", "age"),
         ("CPTAC-BRCA", "ER", "ER_ihc"), ("CPTAC-BRCA", "PR", "PR_ihc"), ("CPTAC-BRCA", "PAM50 LumA", "T5_LumA"),
         ("CPTAC-BRCA", "PAM50 Basal", "T5_Basal"), ("CPTAC-BRCA", "Age", "age")]


def code_tiles(x: np.ndarray, cent: torch.Tensor) -> np.ndarray:
    """Product quantisation: the nearest centroid of each sub-vector (L2). x (n, M*ds); cent (M, 256, ds)."""
    M, _, ds = cent.shape
    out = np.empty((len(x), M), np.uint8)
    c2 = (cent ** 2).sum(-1)
    for a in range(0, len(x), 200_000):
        v = torch.from_numpy(np.ascontiguousarray(x[a:a + 200_000], dtype=np.float32)).to(DEV)
        for j in range(M):
            s = v[:, j * ds:(j + 1) * ds]
            out[a:a + 200_000, j] = (c2[j] - 2 * s @ cent[j].T).argmin(1).cpu().numpy().astype(np.uint8)
    return out


def string_key(c: np.ndarray) -> np.ndarray:
    return (c[:, 0].astype(np.int64) << 16) | (c[:, 1].astype(np.int64) << 8) | c[:, 2]


def cohort_shares(name: str, strings: pd.DataFrame, cent, check_codes) -> tuple[np.ndarray, np.ndarray]:
    """Patients (ids) and their share of tiles on each scanned string (rows follow `strings`)."""
    pk = {"BCNB": "bcnb", "CPTAC-BRCA": "cptac_brca"}[name]
    x = np.load(f"{PACK}/{pk}/conch_v15.npy", mmap_mode="r")
    idx = pd.read_csv(f"{PACK}/{pk}/conch_v15_index.tsv", sep="\t")
    pat = idx.slide.str.split("-").str[0] if name == "CPTAC-BRCA" else idx.slide
    tile_pat = np.repeat(pat.to_numpy(), (idx.stop - idx.start).to_numpy())
    assert len(tile_pat) == len(x)
    key = string_key(code_tiles(x, cent))
    pats, tp = np.unique(tile_pat, return_inverse=True)
    sk = np.array([sum(int(v) << s for v, s in zip(c.split(), (16, 8, 0))) for c in strings.code])
    order = np.argsort(sk)
    pos = np.searchsorted(sk[order], key)
    pos[pos == len(sk)] = 0
    hit = sk[order][pos] == key
    col = order[pos]
    n = len(pats)
    ntile = np.bincount(tp, minlength=n)
    H = np.bincount(tp[hit] * len(sk) + col[hit], minlength=n * len(sk)).reshape(n, len(sk)).astype(np.float64)
    return pats, H / ntile[:, None]


def labels_bcnb() -> pd.DataFrame:
    c = pd.read_excel(BCNB_XLSX).set_index("Patient ID")
    pos = lambda s, v: np.where(s.isna(), np.nan, (s == v).astype(float))
    return pd.DataFrame({
        "ER": pos(c.ER, "Positive"), "PR": pos(c.PR, "Positive"), "HER2": pos(c.HER2, "Positive"),
        "Lobular against ductal": c["Tumour Type"].map({"Invasive lobular carcinoma": 1.0,
                                                        "Invasive ductal carcinoma": 0.0}),
        "Nodal status": np.where(c["ALN status"].isna(), np.nan, (c["ALN status"] != "N0").astype(float)),
        "Age": c["Age(years)"].astype(float)}, index=c.index)


def labels_cptac() -> pd.DataFrame:
    p = pd.read_csv(f"{CPTAC}/clinical_patient.tsv", sep="\t", comment="#")
    s = pd.read_csv(f"{CPTAC}/clinical_sample.tsv", sep="\t", comment="#")
    p.index, s.index = p.patientId.str.replace("^X", "", regex=True), s.sampleId.str.replace("^X", "", regex=True)
    pos = lambda v: np.where(v.isna(), np.nan, v.astype(str).str.lower().eq("positive").astype(float))
    pam = s.PAM50.reindex(p.index)
    four = pam.isin(["LumA", "LumB", "Basal", "Her2"])
    return pd.DataFrame({"ER": pos(p.ER_UPDATED_CLINICAL_STATUS), "PR": pos(p.PR_CLINICAL_STATUS),
                         "PAM50 LumA": np.where(four, (pam == "LumA").astype(float), np.nan),
                         "PAM50 Basal": np.where(four, (pam == "Basal").astype(float), np.nan),
                         "Age": p.AGE.astype(float)}, index=p.index)


def main():
    cfg = load_config()
    out = out_dir(cfg, "x21_external")
    s4 = step_dir(cfg, "x4_strings") / "m3"
    strings = pd.read_csv(s4 / "strings.tsv", sep="\t")
    cent = torch.from_numpy(np.load(s4 / "centroids.npy").astype(np.float32)).to(DEV)
    # check: the coder against the stored TCGA codes
    tx = np.load(f"{PACK}/tcga_brca/conch_v15.npy", mmap_mode="r")
    tc = np.load(s4 / "codes.npy", mmap_mode="r")
    r = np.sort(np.random.default_rng(0).choice(len(tx), 200_000, replace=False))
    match = float((code_tiles(tx[r], cent) == np.asarray(tc[r])).all(1).mean())
    print("coder matches the stored TCGA codes on", f"{match:.4f}", "of 200,000 tiles", flush=True)
    if match < 0.995:
        raise ValueError(f"The coder reproduces only {match:.4f} of the stored TCGA codes.")

    cw = pd.read_csv(step_dir(cfg, "x17_agree") / "codewords.tsv", sep="\t").set_index(["part", "codeword"])
    keep = cw.keep_per_symmetry

    def stability(code):
        v = [keep.get((j, int(c)), np.nan) for j, c in enumerate(code.split())]
        return float(np.prod(v))

    strings["stability"] = [stability(c) for c in strings.code]
    labs = {"BCNB": labels_bcnb(), "CPTAC-BRCA": labels_cptac()}
    shares = {k: cohort_shares(k, strings, cent, None) for k in labs}
    for k, (pats, _) in shares.items():
        print(k, "patients with tiles", len(pats), "labelled for ER", len(set(pats) & set(labs[k].index[labs[k].ER.notna()])))

    calls_dir = step_dir(cfg, CALLS) / "calls"
    pos_of = pd.Series(np.arange(len(strings)), index=strings.idx)
    rows, calls_out = [], []
    for cohort, trait, run in PAIRS:
        t = pd.read_parquet(calls_dir / f"{run}.parquet")
        pats, H = shares[cohort]
        y_all = labs[cohort][trait].reindex(pats)
        ok = y_all.notna().to_numpy()
        site = (pd.Series(pats).str[:4].to_numpy() if cohort == "CPTAC-BRCA" else np.zeros(len(pats), int))[ok]
        y = y_all.to_numpy()[ok]
        X = H[ok][:, pos_of.loc[t.idx].to_numpy()]
        E, sd = general_moments(X, y, np.unique(site, return_inverse=True)[1])
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.where(sd > 0, (y @ X - E) / sd, np.nan)
        t = t.assign(ext_carriers=(X > 0).sum(0), ext_z=z, stability=strings.stability.to_numpy()[pos_of.loc[t.idx]])
        called = (t.called_run | t.called_phenome).to_numpy()
        res = perm_test(X[:, called], y, site, B, seeds.seed("slidewas_x21_external", cohort=cfg["cohort"],
                        arm=f"{cohort}/{trait}", draw=0), device=DEV, batch=10_000, moments=general_moments,
                        keep_max=False)
        sign = np.sign(t.z_sum.to_numpy())
        p_one = np.full(len(t), np.nan)
        pu, pl = (1 + res["ge"]) / (B + 1), (1 + res["le"]) / (B + 1)
        p_one[called] = np.where(sign[called] > 0, pu, pl)
        t = t.assign(p_one=p_one, same_direction=np.sign(np.nan_to_num(z)) == sign,
                     testable=t.ext_carriers >= MIN_CARRIERS)
        calls_out.append(t.assign(cohort=cohort, trait=trait, run=run))
        for rule, col in (("phenome", "called_phenome"), ("trait", "called_run")):
            c, u = t[t[col] & t.testable], t[~t[col] & t.testable]
            base = float(u.same_direction.mean()) if len(u) else np.nan
            k = int(c.same_direction.sum())
            pb = binomtest(k, len(c), base, alternative="greater").pvalue if len(c) and len(u) else np.nan
            rows.append({"cohort": cohort, "trait": trait, "run": run, "rule": rule, "n_patients": int(ok.sum()),
                         "tcga_calls": int(t[col].sum()), "testable": len(c), "same_direction": k,
                         "same_share": k / len(c) if len(c) else np.nan,
                         "p05": int((c.same_direction & (c.p_one < ALPHA)).sum()),
                         "baseline_testable": len(u), "baseline_share": base, "binom_p": pb})
        print(cohort, trait, rows[-2]["tcga_calls"], rows[-2]["testable"], rows[-2]["same_share"], flush=True)
    tab = pd.DataFrame(rows)
    for rule, g in tab.groupby("rule"):
        eligible = g.testable >= MIN_TESTABLE
        thr = ALPHA / max(int(eligible.sum()), 1)
        tab.loc[g.index, "bonferroni_threshold"] = thr
        tab.loc[g.index, "replicates"] = eligible & (g.binom_p < thr)
    pd.concat(calls_out, ignore_index=True).to_parquet(out / "calls.parquet", index=False)
    tab.to_csv(out / "pairs.tsv", sep="\t", index=False)
    summary = {"coder_match": match, "B": B, "min_carriers": MIN_CARRIERS, "min_testable": MIN_TESTABLE}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    inputs = [calls_dir.parent / "runs.tsv", s4 / "strings.tsv", s4 / "centroids.npy", s4 / "codes.npy"]
    for f in ("calls.parquet", "pairs.tsv", "summary.json"):
        write_provenance(out / f, inputs, {"step": "X21 external replication", "B": B, "device": DEV})


if __name__ == "__main__":
    main()
