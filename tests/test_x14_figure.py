import json

import numpy as np
import pandas as pd
import pytest

from slidewas.steps import x14_figure
from slidewas.transfer import subsets, fit_name


def fixture(tmp_path, pass_value=True):
    rng = np.random.default_rng(0)
    rows = []
    for k, s in enumerate(subsets()):
        for b in ("b04", "full"):
            rows.append({"fit": fit_name(s, b), "budget": b, "studies": "+".join(s), "n_fit_tiles": 1000 * (k + 1),
                         "camelyon_share": sum(x.startswith("camelyon") for x in s) / len(s),
                         "quantization_error": 1.0, "referees": "gigapath,virchow2", "coverage": 0.7 + 0.2 * rng.random(),
                         "effective_strings": 3000 + 1000 * rng.random(), "purity_gigapath": 0.5 + 0.05 * rng.random(),
                         "purity_virchow2": 0.4 + 0.05 * rng.random(), "pass": False,
                         "coverage_up_purity_down": bool(k == 3 and b == "full")})
    v = tmp_path / "v"
    v.mkdir()
    pd.DataFrame(rows).to_csv(v / "curve.tsv", sep="\t", index=False)
    (v / "verdict.json").write_text(json.dumps({"pass": pass_value, "judged_fit": "all5__full"}))
    r = tmp_path / "r"
    r.mkdir()
    pd.DataFrame([{"fit": "tcga_b04_refit", "coverage": 0.79, "purity_gigapath": 0.52, "purity_virchow2": 0.42,
                   "effective_strings": 5000},
                  {"fit": "tcga_seed2_refit", "coverage": 0.81, "purity_gigapath": 0.53, "purity_virchow2": 0.43,
                   "effective_strings": 6000},
                  {"fit": "tcga_refit", "coverage": 0.802, "purity_gigapath": 0.525, "purity_virchow2": 0.425,
                   "effective_strings": 6412}]).to_csv(r / "reference.tsv", sep="\t", index=False)
    p = tmp_path / "p"
    p.mkdir()
    pd.DataFrame([{"referee": ref, "code": c, "effective_strings": e, "purity": 0.3 + 0.05 * i + (0.1 if ref == "gigapath" else 0)}
                  for ref in ("gigapath", "virchow2", "uni_v2") for i, (c, e) in
                  enumerate((("pq_b6", 60), ("pq_b7", 120), ("pq_b8", 240), ("pq_m3b8", 6412)))]
                 ).to_csv(p / "purity.tsv", sep="\t", index=False)
    k = tmp_path / "k"
    k.mkdir()
    pd.DataFrame([{"code": "pq_b8", "purity_refit_gigapath": 0.44, "purity_refit_virchow2": 0.55},
                  {"code": "pq_m3b8", "purity_refit_gigapath": 0.461, "purity_refit_virchow2": 0.577}]
                 ).to_csv(k / "refit.tsv", sep="\t", index=False)
    cv = tmp_path / "cv"
    cv.mkdir()
    pd.DataFrame([{"code": "pq_b8", "effective_strings": 1368.0},
                  {"code": "pq_m3b8", "effective_strings": 6411.5}]).to_csv(cv / "coverage.tsv", sep="\t", index=False)
    return v, r, p, pd.read_csv(v / "curve.tsv", sep="\t")


def run(v, r, p, out):
    root = v.parent
    return x14_figure.main(str(v), str(r), str(p), str(out), str(root / "k"), str(root / "cv"))


def _offsets(ax):
    """All scatter points drawn on ax as (x, y), skipping ring and empty collections."""
    pts = []
    for c in ax.collections:
        o = np.asarray(c.get_offsets())
        if len(o) and len(c.get_sizes()) and c.get_sizes()[0] < 100:
            pts.append(o)
    return np.vstack(pts)


def test_figure_written_and_drawn_points_match_input(tmp_path):
    v, r, p, curve = fixture(tmp_path)
    out = tmp_path / "x14.png"
    res = run(v, r, p, out)
    assert out.exists() and out.with_name(out.name + ".provenance.json").exists()
    assert len(res["panel_a"]) == 62
    order = {"+".join(s): i for i, s in enumerate(subsets())}
    pts = _offsets(res["axes"][0])
    assert len(pts) == 62   # a flagged fit keeps its budget offset
    for _, row in curve.iterrows():
        dx = -0.15 if row.budget == "b04" else 0.15
        hit = pts[np.isclose(pts[:, 0], order[row.studies] + dx) & np.isclose(pts[:, 1], row.coverage)]
        assert len(hit) == 1, row.fit
    ring = [c for c in res["axes"][0].collections if len(c.get_sizes()) and c.get_sizes()[0] >= 100]
    assert len(ring) == 1
    j = curve[curve.fit == "all5__full"].iloc[0]
    assert np.allclose(np.asarray(ring[0].get_offsets())[0], [order[j.studies] + 0.15, j.coverage])


def test_reference_line_is_the_verdicts(tmp_path):
    v, r, p, _ = fixture(tmp_path)
    (v / "verdict.json").write_text(json.dumps({"pass": True, "floor": 0.8, "margin": 0.02,
                                                "reference": {"coverage": 0.77, "purity_gigapath": 0.51,
                                                              "purity_virchow2": 0.41}}))
    res = run(v, r, p, tmp_path / "r.png")
    ax = res["axes"][0]
    ys = [float(l.get_ydata()[0]) for l in ax.lines if len(set(l.get_ydata())) == 1]
    assert 0.77 in ys and 0.802 not in ys
    ys = [float(l.get_ydata()[0]) for l in res["axes"][1].lines if len(set(l.get_ydata())) == 1]
    assert 0.51 in ys and 0.41 in ys and any(np.isclose(ys, 0.49)) and any(np.isclose(ys, 0.39))


def test_flag_is_a_red_edge_only(tmp_path):
    v, r, p, curve = fixture(tmp_path)
    res = run(v, r, p, tmp_path / "f.png")
    flagged = curve[curve.coverage_up_purity_down].iloc[0]
    order = {"+".join(s): i for i, s in enumerate(subsets())}
    n_red = 0
    for c in res["axes"][0].collections:
        o = np.asarray(c.get_offsets())
        if not len(o) or c.get_sizes()[0] >= 100:
            continue
        edge = np.asarray(c.get_edgecolor())
        red = np.isclose(edge[:, 0], 0xe3 / 255, atol=0.01) & np.isclose(edge[:, 1], 0x49 / 255, atol=0.01)
        n_red += int(red.sum())
        for xy in o[red]:
            assert np.isclose(xy[0], order[flagged.studies] + 0.15) and np.isclose(xy[1], flagged.coverage)
    assert n_red == 1


def test_per_panel_verdict_words(tmp_path):
    v, r, p, _ = fixture(tmp_path)
    (v / "verdict.json").write_text(json.dumps({"pass": False, "coverage_ok": True, "gigapath_ok": False,
                                                "virchow2_ok": True}))
    res = run(v, r, p, tmp_path / "o.png")
    assert "all5__full: coverage ok" in [t.get_text() for t in res["axes"][0].texts]
    b = [t.get_text() for t in res["axes"][1].texts]
    assert "all5__full: GigaPath fails" in b and "all5__full: Virchow2 ok" in b
    assert res["annotation"] == "fail"


def test_seed_noise_band_and_b04_line(tmp_path):
    v, r, p, _ = fixture(tmp_path)
    res = run(v, r, p, tmp_path / "s.png")
    assert res["seed_noise"]["coverage"] == pytest.approx(abs(0.802 - 0.81))
    assert res["seed_noise"]["purity_gigapath"] == pytest.approx(0.005)
    ax = res["axes"][0]
    spans = [(q.get_y(), q.get_y() + q.get_height()) for q in ax.patches]
    r0, n = res["reference"]["coverage"], res["seed_noise"]["coverage"]
    assert any(np.isclose(lo, r0 - 2 * n) and np.isclose(hi, r0 + 2 * n) for lo, hi in spans)
    ys = [float(l.get_ydata()[0]) for l in ax.lines if len(set(l.get_ydata())) == 1]
    assert any(np.isclose(ys, 0.79))     # the 0.4M TCGA refit, its own line
    assert any("0.4M refit" in t.get_text() for t in ax.texts)


def test_panel_c_has_frontier_label_and_x84_points(tmp_path):
    v, r, p, _ = fixture(tmp_path)
    res = run(v, r, p, tmp_path / "c.png")
    ax = res["axes"][2]
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "TCGA codes, in-sample (X8.2)" in labels and any("X8.4" in t for t in labels)
    diamonds = [np.asarray(c.get_offsets()) for c in ax.collections if len(c.get_offsets()) == 2]
    assert len(diamonds) == 2
    assert any(np.allclose(d, [[1368.0, 0.44], [6411.5, 0.461]]) for d in diamonds)


def test_x_axis_names_the_subsets(tmp_path):
    v, r, p, _ = fixture(tmp_path)
    res = run(v, r, p, tmp_path / "x.png")
    labs = [t.get_text() for t in res["axes"][0].get_xticklabels()]
    assert len(labs) == 31 and labs[:5] == ["B", "P", "H", "C16", "C17"] and labs[-1] == "B+P+H+C16+C17"
    assert "C16+C17" in labs


def test_provenance_lists_every_input(tmp_path):
    v, r, p, _ = fixture(tmp_path)
    out = tmp_path / "pv.png"
    run(v, r, p, out)
    txt = out.with_name(out.name + ".provenance.json").read_text()
    for name in ("curve.tsv", "verdict.json", "reference.tsv", "purity.tsv"):
        assert name in txt


def test_overall_pass_and_fail_note(tmp_path):
    for val, word in ((True, "pass"), (False, "fail")):
        d = tmp_path / word
        d.mkdir()
        v, r, p, _ = fixture(d, pass_value=val)
        assert run(v, r, p, d / "o.png")["annotation"] == word


def test_null_pass_does_not_raise(tmp_path):
    v, r, p, _ = fixture(tmp_path, pass_value=None)
    out = tmp_path / "n.png"
    res = run(v, r, p, out)
    assert out.exists() and res["annotation"] == "no verdict"
    assert "all5__full: coverage no verdict" in [t.get_text() for t in res["axes"][0].texts]
