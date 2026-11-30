import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from slidewas import spa
from slidewas.data import Cohort
from slidewas.steps import x26_subsample as x26


def brute_c(kind, y, s, event=None):
    num = den = 0.0
    for i in range(len(y)):
        for j in range(len(y)):
            if not y[i] < y[j] or (kind == "survival" and not event[i]):
                continue
            den += 1
            right = s[i] > s[j] if kind == "survival" else s[i] < s[j]
            num += 1.0 if right else 0.5 if s[i] == s[j] else 0.0
    return num / den


def test_harrell_c_matches_pair_count_and_auroc():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 60).astype(float)
    s = np.round(rng.normal(size=60), 1)                  # ties in the score
    assert x26.harrell_c("continuous", y, s) == pytest.approx(brute_c("continuous", y, s))
    t, e = rng.integers(1, 30, 60).astype(float), rng.random(60) < 0.4
    assert x26.harrell_c("survival", t, s, e) == pytest.approx(brute_c("survival", t, s, e))
    b = (y > 2).astype(float)
    assert x26.harrell_c("binary", b, s) == pytest.approx(roc_auc_score(b, s))
    assert x26.harrell_c("continuous", b, s) == pytest.approx(roc_auc_score(b, s))     # C is the AUROC on 0/1


def test_risk_sets_include_ties_and_stay_in_site():
    time = np.array([5., 3., 3., 1., 4., 4., 2.])
    site = np.array([0, 0, 0, 0, 1, 1, 1])
    order, start, end = x26._risk_bounds(time, site)
    t, s = time[order], site[order]
    for i in range(len(t)):
        risk = set(np.flatnonzero((s == s[i]) & (t >= t[i])))
        assert set(range(start[i], end[i] + 1)) == risk


def sim(n=300, W=4, seed=1):
    rng = np.random.default_rng(seed)
    site = rng.integers(0, 6, n)
    X = np.where(rng.random((n, W)) < 0.5, rng.random((n, W)) * 0.05, 0.0)
    return rng, site, X


def test_cox_scan_matches_statsmodels_stratified_breslow():
    from statsmodels.duration.hazard_regression import PHReg
    rng, site, X = sim()
    haz = np.exp(30 * X[:, 0])
    time = np.ceil(rng.exponential(1 / haz) * 20)          # ties
    event = (rng.random(len(time)) < 0.7).astype(float)
    got = x26.cox_scan_site(X, time, event, site)
    for j in range(X.shape[1]):
        m = PHReg(time, X[:, [j]], status=event, strata=site, ties="breslow").fit()
        ll0 = PHReg(time, np.zeros((len(time), 1)), status=event, strata=site, ties="breslow").loglike(np.zeros(1))
        from scipy import stats as st
        p = st.chi2.sf(2 * (m.llf - ll0), 1)
        assert got["converged"][j]
        assert got["slope"][j] == pytest.approx(m.params[0], rel=1e-5)
        assert got["p"][j] == pytest.approx(p, rel=1e-4, abs=1e-12)


def test_cox_scan_without_variation_or_events():
    rng, site, X = sim(W=2)
    X[:, 1] = 0.0
    time = rng.integers(1, 9, len(X)).astype(float)
    got = x26.cox_scan_site(X, time, np.ones(len(X)), site)
    assert not got["converged"][1] and got["p"][1] == 1 and got["slope"][1] == 0
    none = x26.cox_scan_site(X, time, np.zeros(len(X)), site)
    assert not none["converged"].any() and (none["p"] == 1).all()


def test_linear_scan_matches_ols_with_site_dummies():
    import statsmodels.api as sm
    rng, site, X = sim()
    y = 50 + 100 * X[:, 1] + rng.normal(size=len(X)) + site
    got = x26.linear_scan_site(X, y, site)
    g = spa.blom(y)
    D = pd.get_dummies(site, drop_first=True).to_numpy(float)
    for j in range(X.shape[1]):
        fit = sm.OLS(g, sm.add_constant(np.column_stack([X[:, j], D]))).fit()
        assert got["slope"][j] == pytest.approx(fit.params[1], rel=1e-8)
        assert got["p"][j] == pytest.approx(fit.pvalues[1], rel=1e-6)


def test_draws_are_nested_and_sized():
    rows = {p: x26.draw(10_000, p, "test") for p in x26.PERCENTS}
    for a, b in zip(x26.PERCENTS[:-1], x26.PERCENTS[1:]):
        assert set(rows[a]) <= set(rows[b])
    assert [len(rows[p]) for p in x26.PERCENTS] == [100, 500, 1000, 2000, 5000]
    assert all((np.diff(r) > 0).all() for r in rows.values())


def test_fold_scan_handles_an_empty_validation_fold():
    rng = np.random.default_rng(3)
    n, W = 250, 30
    fold = np.repeat(np.arange(5), n // 5).astype(float)
    y = (rng.random(n) < 0.4).astype(float)
    y[fold == 1] = np.nan                                  # no tested patient in fold 1: fold 0 has no validation
    H = np.where(rng.random((n, W)) < 0.5, rng.random((n, W)), 0.0)
    co = Cohort(patients=pd.DataFrame({"patient_id": [f"p{i}" for i in range(n)], "site": rng.integers(0, 10, n),
                                       "outer_fold": fold, "y": y}), tile_patient=np.zeros(0, np.int32), n_tiles=0)
    cfg = {"n_folds": 5, "scan": {"min_carriers": 20, "max_iter": 50, "tol": 1e-8},
           "score": {"p_thresholds": [1e-3, 0.05]}}
    scan, val = x26.fold_scan(cfg, co, None, H, 0, "binary")
    assert len(scan) and val.val_c.isna().all()
    _, val2 = x26.fold_scan(cfg, co, None, H, 2, "binary")
    assert val2.val_c.notna().all()


def test_change_rows_pairs_the_resamples():
    rng = np.random.default_rng(4)
    n = 120
    base = pd.DataFrame({"patient_id": [f"p{i}" for i in range(n)], "y": (rng.random(n) < 0.5).astype(float),
                         "event": np.nan})
    base["score"] = base.y + rng.normal(size=n)
    arms = {"full": base, "p1": base.assign(score=base.score + 0.3 * rng.normal(size=n)),
            "p5": base.sample(frac=1, random_state=0)}                # same scores, other row order
    rows = {r["arm"]: r for r in x26.change_rows("T1", "binary", arms, "test", n_boot=200)}
    assert rows["full"]["change"] == 0 and rows["full"]["change_lo"] == 0 == rows["full"]["change_hi"]
    assert rows["p5"]["change"] == 0 and rows["p5"]["change_hi"] == 0
    assert rows["p1"]["change_lo"] <= rows["p1"]["change"] <= rows["p1"]["change_hi"]
