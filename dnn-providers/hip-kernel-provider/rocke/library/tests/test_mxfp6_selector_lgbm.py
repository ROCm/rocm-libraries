# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU tests of the learned MXFP6 tile-library selector (``kernels/gfx950/mxfp6_gemm/selector_lgbm.py``) and its
trainer's pure helpers (``builders/gfx950/mxfp6_gemm/train_selector.py``): feature computation, the LightGBM text
walker (against LightGBM itself when it is installed), the shipped model / sidecar contract, the decision rule
(class and origin margins, the rule-pick fallback) and the opt-in switch."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest

from kernels.gfx950.mxfp6_gemm import library as L
from kernels.gfx950.mxfp6_gemm import selector_lgbm as S


# --------------------------------------------------------------------------------------------- features
def test_problem_classes():
    assert S.problem_class(1, 16, 4096, 4096) == "decode"
    assert S.problem_class(256, 32, 4096, 7168) == "decode"
    assert S.problem_class(128, 64, 4096, 8192) == "G"
    assert S.problem_class(128, 256, 4096, 8192) == "G"
    assert S.problem_class(16, 2048, 2048, 8192) == "S"
    assert S.problem_class(1, 4096, 4096, 8192) == "D1"
    assert set(S.CLASSES) == {"decode", "G", "S", "D1"}


def test_roofline_balance():
    tc, tm = S.roofline_seconds("e2m3", 1, 4096, 4096, 65536)
    assert tc > tm  # large square: compute-bound
    tc, tm = S.roofline_seconds("e2m3", 1, 1, 14336, 4096)
    assert tm > tc  # decode: bandwidth-bound
    assert S.roof_seconds("e2m3", 1, 1, 14336, 4096) == tm
    # bytes: (M + N) K (6 bits + one E8M0 scale per 32) + 2 M N; the HBM roof is a fraction of the nominal rate
    by = (1 + 14336) * 4096 * (0.75 + 1 / 32) + 2 * 14336
    assert tm == pytest.approx(by / (S.HBM_FRAC * S.HBM_NOMINAL_BPS))
    # e3m2's capped ceiling is not above e2m3's
    assert S.roofline_seconds("e3m2", 1, 4096, 4096, 65536)[0] >= S.roofline_seconds("e2m3", 1, 4096, 4096, 65536)[0]


def _flat(**kw):
    base = dict(tile_m=64, tile_n=128, waves_m=1, waves_n=4, occupancy=2, stages=3, splitk="none", sk_split=1,
                edge_tiles=True, m_mask=False, schedule="dp")
    base.update(kw)
    return base


def test_problem_features_known_values():
    d = S.feature_dict("e2m3", "am", 2, 100, 1000, 4096, (128, 64, 256), "native", _flat())
    assert d["p_ln_b"] == pytest.approx(math.log(2))
    assert d["p_ln_m"] == pytest.approx(math.log(100))
    assert (d["p_m_a16"], d["p_m_a32"], d["p_n_a128"], d["p_k_a512"]) == (0.0, 0.0, 0.0, 1.0)
    assert d["p_am"] == 1.0 and d["p_e3m2"] == 0.0
    assert d["p_reg_g"] == 1.0 and d["p_reg_s"] + d["p_reg_decode"] + d["p_reg_d1"] == 0.0
    tc, tm = S.roofline_seconds("e2m3", 2, 100, 1000, 4096)
    assert d["p_ln_roof"] == pytest.approx(math.log(max(tc, tm)))
    assert d["p_comp_share"] == pytest.approx(tc / (tc + tm))


def test_grid_features_known_values():
    d = S.feature_dict("e2m3", "ak", 1, 100, 1000, 4096, (128, 64, 256), "native", _flat())
    assert (d["d_tiles_m"], d["d_tiles_n"]) == (2.0, 8.0)  # ceil(100 / 64), ceil(1000 / 128)
    assert d["d_fill_m"] == pytest.approx(100 / 128) and d["d_fill_n"] == pytest.approx(1000 / 1024)
    assert d["d_waves"] == 1.0 and d["d_last_fill"] == pytest.approx(16 / 512)  # 16 tiles on 256 CUs x 2
    assert d["d_split"] == 1.0 and d["d_ln_kiters"] == pytest.approx(math.log(32))
    assert (d["d_g0"], d["d_g1"]) == (1.0, 1.0)  # WG tile = config tile
    assert (d["d_fm"], d["d_fn"], d["d_nwave"]) == (4.0, 2.0, 4.0)
    assert d["d_ktail"] == 0.0 and d["d_kdu_tail"] == 0.0
    assert d["d_route_sk"] == 0.0 and d["d_mask"] == 1.0 and d["d_path"] == 0.0


def test_split_units_and_multi_tile_wg():
    d = S.feature_dict("e2m3", "ak", 1, 16, 4096, 4128, (32, 32, 512), "native",
                       _flat(tile_m=32, tile_n=64, splitk="fused", sk_split=4, m_mask=True))
    assert d["d_split"] == 4.0 and d["d_route_sk"] == 1.0
    assert d["d_ln_units"] == pytest.approx(math.log(64 * 4))  # 1 x 64 tiles x 4 splits
    assert d["d_ln_kiters"] == pytest.approx(math.log(33 // 4))  # ceil(4128 / 128) = 33 K tiles, 4 splits
    assert d["d_ktail"] == 1.0 and d["d_kdu_tail"] == 1.0
    assert d["d_g0"] == 2.0  # a 64-row work group of the 32-row config
    # a split degree of a non-split spec is ignored (the sk_* fields are host plan only)
    e = S.feature_dict("e2m3", "ak", 1, 16, 4096, 4128, (32, 32, 512), "native", _flat(sk_split=4))
    assert e["d_split"] == 1.0


def test_paths_and_transpose_share():
    nat = S.feature_dict("e2m3", "am", 1, 2048, 8192, 8192, (256, 256, 256), "native", _flat())
    tr = S.feature_dict("e2m3", "am", 1, 2048, 8192, 8192, (256, 256, 256), "c0c1", _flat(_tr_s=2e-5))
    assert nat["d_path"] == 0.0 and nat["d_tr_share"] == 0.0
    assert tr["d_path"] == float(S.PATHS.index("c0c1")) and 0.0 < tr["d_tr_share"] < 1.0


def test_spec_field_and_lever_encoding():
    vocab = {"schedule": ["dp", "persistent"], "frag_mode": ["jit", "prefetch"]}
    flat = _flat(schedule="persistent", frag_mode="mystery", b_direct=True, dlevers="scalesep,trtag")
    d = S.feature_dict("e2m3", "ak", 1, 256, 256, 1024, (128, 64, 256), "native", flat, vocab=vocab,
                       levers=["scalesep", "bankocc"])
    assert d["sp_schedule"] == 1.0  # by the vocabulary
    assert d["sp_frag_mode"] == -1.0  # a value the training data never had
    assert d["sp_b_direct"] == 1.0 and d["sp_tile_m"] == 64.0
    assert "sp_dlevers" not in d and "sp_m" not in d  # not features
    assert (d["lv_scalesep"], d["lv_bankocc"], d["lv_count"]) == (1.0, 0.0, 2.0)
    names = ["lv_bankocc", "sp_schedule", "p_ln_k", "sp_not_a_field", "d_tiles_m"]
    x = S.feature_vector(names, "e2m3", "ak", 1, 256, 256, 1024, (128, 64, 256), "native", flat, vocab=vocab)
    assert x == [0.0, 1.0, pytest.approx(math.log(1024)), -1.0, 4.0]


def test_flat_of_library_kernel():
    spec = L.dispatch(128, 128, 256, "ak", "e2m3", 2048, 2048, 16, k_target=8192)
    flat = S.flat_of(spec, 2048, 2048, 8192, 16)
    assert flat["tile_m"] == spec.tile_m and flat["_lds_bytes"] > 0 and flat["_sk_us"] > 0
    lev = flat["dlevers"].split(",")
    assert set(L.LEVERS.split(",")) <= set(lev)  # the library builds with LEVERS + the spec's own dlevers
    assert set(x for x in spec.dlevers.split(",") if x) <= set(lev)
    assert "_tr_s" not in flat
    assert S.flat_of(spec, 2048, 2048, 8192, 16, "c0c1")["_tr_s"] > 0
    assert S.flat_of(spec, 2048, 2048, 8192, 16, levers="x")["dlevers"] == "x"


# --------------------------------------------------------------------------------------------- walker
def _tree_text(split_feature, threshold, decision_type, left, right, leaves, names):
    nl = len(leaves)
    lines = ["tree", "version=v4", f"feature_names={' '.join(names)}", ""]
    lines += ["Tree=0", f"num_leaves={nl}", "num_cat=0",
              "split_feature=" + " ".join(map(str, split_feature)),
              "threshold=" + " ".join(map(repr, threshold)),
              "decision_type=" + " ".join(map(str, decision_type)),
              "left_child=" + " ".join(map(str, left)), "right_child=" + " ".join(map(str, right)),
              "leaf_value=" + " ".join(map(repr, leaves)), "shrinkage=1", "",
              "Tree=1", "num_leaves=1", "leaf_value=0.25", "", "end of trees", ""]
    return "\n".join(lines)


def test_walker_hand_tree():
    # node 0: f0 <= 1.5 ? node 1 : leaf 2; node 1: f1 <= 0 ? leaf 0 : leaf 1, zero-as-missing going right
    # (decision_type: bit 1 = default left, bits 2-3 = missing type, 1 = zero)
    txt = _tree_text([0, 1], [1.5, 0.0], [0, 4], [1, -1], [-3, -2], [-1.0, 2.0, 5.0], ["a", "b"])
    ens = S.TreeEnsemble.from_text(txt)
    assert ens.feature_names == ["a", "b"] and len(ens.trees) == 2
    rows = [[1.0, -0.5], [1.0, 0.0], [1.0, 3.0], [2.0, 0.0], [1.5, -1.0]]
    want = [-1.0 + 0.25, 2.0 + 0.25, 2.0 + 0.25, 5.0 + 0.25, -1.0 + 0.25]  # zero -> missing -> right (not default left)
    assert [ens.predict_one(r) for r in rows] == want
    assert ens.predict(rows) == pytest.approx(want, abs=0)  # the vectorised path (>= 4 rows)
    with pytest.raises(ValueError):
        S.TreeEnsemble.from_text(_tree_text([0], [0.5], [1], [-1], [-2], [0.0, 1.0], ["a"]))  # categorical split


def test_walker_matches_lightgbm():
    lgb = pytest.importorskip("lightgbm")
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(3)
    X = rng.normal(size=(600, 6))
    X[rng.random(X.shape) < 0.15] = 0.0  # exact zeros: LightGBM's zero-as-missing handling
    X[:, 5] = rng.integers(0, 3, size=600)
    y = X[:, 0] * 2 - np.abs(X[:, 1]) + (X[:, 5] == 1) * 0.7 + rng.normal(scale=0.1, size=600)
    bst = lgb.train(dict(objective="regression", num_leaves=15, learning_rate=0.1, min_data_in_leaf=5, verbose=-1,
                         num_threads=1, zero_as_missing=True), lgb.Dataset(X, label=y), num_boost_round=60)
    ens = S.TreeEnsemble.from_text(bst.model_to_string())
    Xt = rng.normal(size=(200, 6))
    Xt[rng.random(Xt.shape) < 0.2] = 0.0
    want = bst.predict(Xt)
    assert ens.predict(Xt.tolist()) == pytest.approx(list(want), rel=0, abs=1e-12)
    assert [ens.predict_one(r) for r in Xt[:20].tolist()] == pytest.approx(list(want[:20]), rel=0, abs=1e-12)


def test_shipped_model_contract():
    S.clear_cache()
    meta = json.loads((S.MODEL_DIR / f"{S.MODEL_STEM}.meta.json").read_text())
    assert meta["arch"] == "gfx950" and meta["feature_version"] == S.FEATURE_VERSION
    assert meta["default_on"] is False  # opt-in until validated on the GPU
    assert set(meta["margins"]) >= set(S.CLASSES) | {"default", "origin:neighbour"}
    assert all(v >= S.SELECTOR_MIN_MARGIN for c, v in meta["margins"].items() if c in S.CLASSES)
    assert set(meta["neighbour_levers"]) <= {n for n, _ in S.NEIGHBOUR_LEVERS}
    for nm in meta.get("guard", {}).get("bags", ()):  # every guard bag ships and reads the sidecar's features
        assert S.TreeEnsemble.from_text((S.MODEL_DIR / nm).read_text()).feature_names == meta["features"]
    ens = S.TreeEnsemble.from_text((S.MODEL_DIR / f"{S.MODEL_STEM}.model.txt").read_text())
    assert ens.feature_names == meta["features"]  # the sidecar fixes the feature order
    # every sidecar feature is one feature_vector computes for a real candidate
    spec = L.dispatch(128, 128, 256, "ak", "e2m3", 2048, 2048, 16, k_target=8192)
    d = S.feature_dict("e2m3", "ak", 16, 2048, 2048, 8192, (128, 128, 256), "native",
                       S.flat_of(spec, 2048, 2048, 8192, 16), vocab=meta["vocab"],
                       levers=[x[3:] for x in meta["features"] if x.startswith("lv_") and x != "lv_count"])
    missing = [x for x in meta["features"] if x not in d and not x.startswith("sp_")]
    assert not missing
    m = S.load_model()
    if meta.get("analytic_fingerprint") == S.analytic_fingerprint():
        assert m is not None and m.features == meta["features"]
    else:  # the hand-model constants moved since training: the model must not load (retrain)
        assert m is None and "fingerprint" in S.LOAD_STATUS["reason"]


# --------------------------------------------------------------------------------------------- decisions
PROB = (2048, 2048, 8192, 16, "ak", "e2m3")
CFGS = ((128, 128, 256), (256, 256, 256), (128, 256, 256))


def _stub_dir(tmp_path, cut_mt0: float, low: float, high: float, margins=None, neighbour_levers=(), feature="d_mt0"):
    """A one-split model on ``feature`` (d_mt0): candidates with a value <= cut score ``low``, the others ``high``."""
    txt = _tree_text([0], [cut_mt0], [0], [-1], [-2], [low, high], [feature]).replace("leaf_value=0.25", "leaf_value=0")
    (tmp_path / f"{S.MODEL_STEM}.model.txt").write_text(txt)
    meta = {"arch": "gfx950", "feature_version": S.FEATURE_VERSION, "features": [feature], "default_on": False,
            "margins": {"default": 0.03, **(margins or {})}, "min_margin": 0.02,
            "neighbour_levers": list(neighbour_levers)}
    (tmp_path / f"{S.MODEL_STEM}.meta.json").write_text(json.dumps(meta))
    return tmp_path


@pytest.fixture
def stub(tmp_path, monkeypatch):
    def make(**kw):
        d = _stub_dir(tmp_path, **kw)
        monkeypatch.setenv(S.MODEL_DIR_ENV, str(d))
        S.clear_cache()
        return S.load_model()

    yield make
    S.clear_cache()


def _rule():
    m, n, k, b, fam, fmt = PROB
    return L.select_plan(m, n, k, b, fam, fmt, CFGS)[0]


def test_decide_keeps_rule_within_margin(stub):
    rule = _rule()
    other_low = rule[0] > 128  # make the configs on the other side of the cut the predicted-faster ones
    cut = 128.5 if other_low else 128.5
    low, high = (0.0, 0.01) if rule[0] > 128 else (0.01, 0.0)  # predicted gain 0.01 < the 0.02 floor
    model = stub(cut_mt0=cut, low=low, high=high)
    m, n, k, b, fam, fmt = PROB
    d = S.decide(m, n, k, b, fam, fmt, model=model, configs=CFGS)
    assert d.rule_pick.cfg == rule and d.pick.cfg == rule and "keep rule pick" in d.reason
    assert d.margin == pytest.approx(0.03)  # the default margin (class S not named)


def test_decide_switches_beyond_margin(stub):
    rule = _rule()
    low, high = (0.0, 0.2) if rule[0] > 128 else (0.2, 0.0)
    model = stub(cut_mt0=128.5, low=low, high=high, margins={"S": 0.05})
    m, n, k, b, fam, fmt = PROB
    d = S.decide(m, n, k, b, fam, fmt, model=model, configs=CFGS)
    assert d.pick.cfg != rule and (d.pick.cfg[0] <= 128) == (low < high)
    assert d.cls == "S" and d.margin == pytest.approx(0.05) and "predicted gain" in d.reason
    assert d.predicted == pytest.approx(min(low, high)) and d.rule_predicted == pytest.approx(max(low, high))
    # a class margin above the gain keeps the rule pick
    model = stub(cut_mt0=128.5, low=low, high=high, margins={"S": 0.25})
    d = S.decide(m, n, k, b, fam, fmt, model=model, configs=CFGS)
    assert d.pick.cfg == rule
    # so does a class the sidecar does not enable
    model = stub(cut_mt0=128.5, low=low, high=high, margins={"S": 0.05})
    model.meta["enabled_classes"] = ["decode", "G"]
    d = S.decide(m, n, k, b, fam, fmt, model=model, configs=CFGS)
    assert d.pick.cfg == rule and "not enabled" in d.reason


def test_guard_bags_veto_a_switch(stub, tmp_path):
    rule = _rule()
    low, high = (0.0, 0.2) if rule[0] > 128 else (0.2, 0.0)
    model = stub(cut_mt0=128.5, low=low, high=high, margins={"S": 0.05})
    m, n, k, b, fam, fmt = PROB
    # a bag that agrees (same split) lets the switch through; one that disagrees (leaves swapped) vetoes it
    agree = S.TreeEnsemble.from_text(_tree_text([0], [128.5], [0], [-1], [-2], [low, high], ["d_mt0"]))
    disagree = S.TreeEnsemble.from_text(_tree_text([0], [128.5], [0], [-1], [-2], [high, low], ["d_mt0"]))
    model.meta["guard"] = {"enabled": True, "min_gain": 0.0}
    model.bags = (agree,)
    assert S.decide(m, n, k, b, fam, fmt, model=model, configs=CFGS).pick.cfg != rule
    model.bags = (agree, disagree)
    d = S.decide(m, n, k, b, fam, fmt, model=model, configs=CFGS)
    assert d.pick.cfg == rule and "guard" in d.reason
    model.meta["guard"]["enabled"] = False  # shipped but off: the margin rule alone
    assert S.decide(m, n, k, b, fam, fmt, model=model, configs=CFGS).pick.cfg != rule


def test_neighbour_variants_need_origin_margin(stub):
    m, n, k, b, fam, fmt = PROB
    model = stub(cut_mt0=1e9, low=0.0, high=0.0, neighbour_levers=("schedule",))
    cands = S.candidates(m, n, k, b, fam, fmt, model=model, configs=CFGS)
    nb = [c for c in cands if c.origin.startswith("neighbour")]
    assert nb and all(c.origin == "neighbour:schedule" for c in nb)
    lib = {c.key for c in cands if c.origin == "library"}
    assert all(c.key not in lib for c in nb)  # variants are new kernels
    assert model.origin_margin("neighbour:schedule") == S.ORIGIN_MARGIN["neighbour"]
    assert model.origin_margin("library") == 0.0
    # neighbours are offered only for the levers the sidecar names
    model = stub(cut_mt0=1e9, low=0.0, high=0.0)
    assert not [c for c in S.candidates(m, n, k, b, fam, fmt, model=model, configs=CFGS) if c.origin != "library"]


def test_am_candidates_have_both_paths(stub):
    model = stub(cut_mt0=1e9, low=0.0, high=0.0)
    cands = S.candidates(2048, 8192, 8192, 1, "am", "e2m3", model=model, configs=((256, 256, 256),))
    paths = {c.path for c in cands}
    assert "native" in paths and paths & {"transpose", "c0c1"}
    for c in cands:
        pl = S.plan_of(c, 2048, 8192, 8192, 1, "e2m3")
        assert pl.gemm is c.spec and (pl.path == "native") == (c.path == "native")


def test_switch_and_fallback(stub, monkeypatch):
    m, n, k, b, fam, fmt = PROB
    want = L.select_plan(m, n, k, b, fam, fmt, CFGS)
    monkeypatch.setenv(S.SELECTOR_ENV, "0")
    got = S.select_plan(m, n, k, b, fam, fmt, CFGS)
    assert got[0] == want[0] and got[1].gemm == want[1].gemm
    monkeypatch.delenv(S.SELECTOR_ENV)
    stub(cut_mt0=128.5, low=0.0, high=1.0)  # default_on false in the sidecar: off
    assert not S.selector_enabled()
    assert S.select_plan(m, n, k, b, fam, fmt, CFGS)[0] == want[0]
    monkeypatch.setenv(S.SELECTOR_ENV, "1")
    assert S.selector_enabled()
    cfg, plan = S.select_plan(m, n, k, b, fam, fmt, CFGS)
    assert cfg[0] <= 128 and plan.path == "native"  # the stub's predicted-fastest side of the cut
    monkeypatch.setenv(S.MODEL_DIR_ENV, str(S.MODEL_DIR / "no_such_dir"))
    S.clear_cache()
    assert S.select_plan(m, n, k, b, fam, fmt, CFGS)[0] == want[0]  # no model: the library decides


def test_fingerprint_guard(tmp_path, monkeypatch):
    d = _stub_dir(tmp_path, cut_mt0=1.0, low=0.0, high=0.0)
    meta = json.loads((d / f"{S.MODEL_STEM}.meta.json").read_text())
    meta["analytic_fingerprint"] = "0" * 16
    (d / f"{S.MODEL_STEM}.meta.json").write_text(json.dumps(meta))
    monkeypatch.setenv(S.MODEL_DIR_ENV, str(d))
    S.clear_cache()
    assert S.load_model() is None and "fingerprint" in S.LOAD_STATUS["reason"]
    monkeypatch.setenv(S.DRIFT_ENV, "1")
    S.clear_cache()
    assert S.load_model() is not None
    S.clear_cache()


# --------------------------------------------------------------------------------------------- trainer helpers
def test_trainer_helpers():
    from builders.gfx950.mxfp6_gemm import train_selector as T

    assert T._cfg("128x160x512") == (128, 160, 512) and T._cfg("t") is None and T._cfg("64x64") == (64, 64, 256)
    f = T.apply_lay({"frag_mode": "jit", "acq_slot": -1}, "2x4p")
    assert (f["waves_m"], f["waves_n"], f["frag_mode"], f["acq_slot"], f["acc_agpr"]) == (2, 4, "prefetch", 0, False)
    assert T.apply_lay({"acq_slot": 0}, "4x1jv")["acq_slot"] == -1
    assert T.levers_apply({"rl_bankocc": 1, "rl_scalesep": 0}, "scalesep,dsrebase") == "dsrebase,bankocc"

    class A:
        plain_floor_us, prepared_floor_us = 40.0, 15.0

    assert T._keep_time(5e-6, "gpu", A) and not T._keep_time(20e-6, "plain", A) and T._keep_time(20e-6, "prepared", A)
    base = dict(code="x", fmt="e2m3", batch=1, m=16, n=4096, k=4096, family="ak", path="native", group="g", src="sk")
    recs = [T.Rec(base, t_s=t, group=g) for t, g in ((3e-6, "a"), (5e-6, "b"), (4e-6, "a"))]
    (r,) = T.dedupe(recs)
    assert r["t_s"] == 4e-6 and r["nmeas"] == 3 and r["n"] == 4096 and r["groups"] == ["a", "b"]
    r2 = T.dedupe(recs[:2])[0]
    assert r2["t_s"] == pytest.approx(math.sqrt(3e-6 * 5e-6))


# --------------------------------------------------------------------------------------------- search prior
def test_config_fields_pseudo_knobs():
    from builders.gfx950.mxfp6_gemm.selector_prior import config_fields

    base = L.family_spec(128, 128, 256, "ak", "e2m3")
    f, lev = config_fields(base, {"stages": 2, "lay": "4x1p", "rl_bankocc": 0, "rl_licm": 1, "backend": "rust"},
                           "scalesep,bankocc")
    assert f["stages"] == 2 and (f["waves_m"], f["waves_n"], f["frag_mode"]) == (4, 1, "prefetch")
    assert "backend" not in f or f.get("backend") != "rust"
    assert lev.split(",")[:2] == ["scalesep", "licm"]


def test_selector_prior_ranks_search_configs(tmp_path):
    from builders.gfx950.mxfp6_gemm.selector_prior import SelectorPrior

    d = _stub_dir(tmp_path, cut_mt0=2.5, low=-0.5, high=0.5, feature="sp_stages")
    model = S._load_cached(str(d))
    base = L.family_spec(128, 128, 256, "ak", "e2m3")
    pr = SelectorPrior((16, 2048, 2048, 8192), (128, 128, 256), "ak", "e2m3", base, model=model)
    t = pr.predict([{"stages": 2}, {"stages": 4}, {"tile_m": None}])
    roof = S.roof_seconds("e2m3", 16, 2048, 2048, 8192)
    assert t[0] == pytest.approx(roof * math.exp(-0.5)) and t[1] == pytest.approx(roof * math.exp(0.5))
    assert t[0] < t[1]
    assert pr.scale == "log"
    from rocke.dispatch.tuning.search.surrogate import Prior, PriorScale

    assert isinstance(pr, Prior) and PriorScale(pr).mode == "log"
    S.clear_cache()
