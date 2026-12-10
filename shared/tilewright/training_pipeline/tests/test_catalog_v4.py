# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import math

import numpy as np
import pytest

from lib import features as fs
from lib import mlrec
from lib.hardware import DeviceHardware, arch_constants
from test_v3 import HASH_EMPTY, HASH_ENGINE_SPEC, ENGINE_SPEC, LARGE, v3_bundle, write

HW = DeviceHardware(n_cu=128, lds_bytes=65536, l2_bytes=4 << 20)
CLUSTER_SPEC = (
    fs.AttributeFeature("cluster_dim_x", 1, "identity"),
    fs.AttributeFeature("cluster_dim_y", 1, "identity"),
    fs.AttributeFeature("temporal_hint_a", 0, "identity"),
    fs.AttributeFeature("temporal_hint_b", 0, "identity"),
)
BF16_TN = dict(
    batch=1, a_transpose="T", b_transpose="N", a_dtype="bfloat16", b_dtype="bfloat16",
    c_dtype="bfloat16", d_dtype="bfloat16", mi_dtype="bfloat16",
)  # fmt: skip
TILE = dict(mt_m=256, mt_n=256, mt_k=64, mi_m=16, mi_n=16, mi_k=32, cache_hints_a=0, cache_hints_b=0)


def problem(m, n, k, **kw):
    return dict(BF16_TN, m=m, n=n, k=k, **kw)


def extras(p, attrs, spec=CLUSTER_SPEC, plan=fs.DEFAULT_LAUNCH, context=fs.EXCLUSIVE):
    q, _, x = fs.v4_feature_vectors(
        p, TILE, attrs, hardware=HW, constants=arch_constants("gfx950"),
        context=context, spec=spec, plan=plan,
    )  # fmt: skip
    named_q = dict(zip(fs.v4_query_feature_names(), q))
    named_x = dict(zip(fs.v4_interaction_feature_names(), x))
    return {n: named_q[n] for n in fs.V4_QUERY_EXTRA} | {
        n: named_x[n] for n in fs.V4_INTERACTION_EXTRA
    }


def test_v3_catalog_and_spec_hashes_are_unchanged():
    assert fs.v3_catalog_hash() == "b8b9f4a518add96f"
    assert fs.catalog_hash("v3") == fs.v3_catalog_hash()
    assert mlrec.feature_spec_hash(()) == HASH_EMPTY
    assert mlrec.feature_spec_hash((), "v3") == HASH_EMPTY
    assert mlrec.feature_spec_hash(ENGINE_SPEC, "v3") == HASH_ENGINE_SPEC
    assert len(mlrec.golden_cases("v3")) == len(mlrec._GOLDEN_CASES) == 4
    assert fs.Catalog("v3").version == 3 and fs.Catalog("v2").version == 2


# The sample spec of the engine's tests/test_v3.cpp and tests/test_v4.cpp.
SAMPLE_SPEC = (
    fs.AttributeFeature("param_a", 0, "log2p1"),
    fs.AttributeFeature("param_b", 8, "identity"),
    fs.AttributeFeature("param_c", 0, "nonzero"),
    fs.AttributeFeature("param_d", -1, "onehot", (-1, 1, 2, 4, 8)),
)


def test_v4_spec_hashes_are_the_engine_tests():
    # Frozen: shared/tilewright/tests/test_v4.cpp pins the same values. A new
    # value means the v4 features changed, which needs every v4 model to be
    # trained again.
    assert fs.v4_catalog_hash() == "ed2a43d8dd66ca6c"
    assert mlrec.feature_spec_hash((), "v4") == 0x1C45A079905D0D31
    assert mlrec.feature_spec_hash(SAMPLE_SPEC, "v4") == 0x99596337CECEE52C
    assert mlrec.feature_spec_hash(CLUSTER_SPEC[:2], "v4") == 0x3FD9692D0529FF98
    assert mlrec.feature_spec_hash(SAMPLE_SPEC, "v3") == 0x40D53A0BF908F951
    assert mlrec.feature_spec_hash(CLUSTER_SPEC[:2], "v3") == 0x3A58F7B49DA57C41


def test_v4_names_extend_v3():
    assert fs.v4_query_feature_names() == fs.v3_query_feature_names() + list(fs.V4_QUERY_EXTRA)
    assert fs.v4_item_feature_names(CLUSTER_SPEC) == fs.v3_item_feature_names(CLUSTER_SPEC)
    assert fs.v4_interaction_feature_names() == (
        fs.v3_interaction_feature_names() + list(fs.V4_INTERACTION_EXTRA)
    )
    assert (len(fs.v4_query_feature_names()), len(fs.v4_interaction_feature_names())) == (61, 50)
    assert fs.v4_catalog_hash() != fs.v3_catalog_hash()
    assert fs.catalog_of_hash(fs.v4_catalog_hash()) == "v4"
    assert fs.catalog_of_hash(fs.v3_catalog_hash()) == "v3"
    assert fs.catalog_of_hash(fs.feature_names_hash()) is None
    cat = fs.Catalog("v4", CLUSTER_SPEC)
    assert cat.version == 3 and cat.hash() == fs.v4_catalog_hash()
    assert cat.names() == fs.catalog_feature_names("v4", CLUSTER_SPEC)
    assert fs.is_v3_family("v4") and fs.is_v3_family("v3") and not fs.is_v3_family(None)
    with pytest.raises(ValueError, match="unknown feature catalog"):
        fs.Catalog("v6")


def test_row_alignment_and_leading_dims():
    assert fs.row_align_bytes(4095, "bfloat16") == 2.0
    assert fs.row_align_bytes(4096, "bfloat16") == 256.0
    assert fs.row_align_bytes(64, "bfloat16") == 128.0
    assert fs.row_align_bytes(1000, "float8") == 8.0
    assert fs.row_align_bytes(3, "float4") == 0.5
    assert fs.row_align_bytes(0, "bfloat16") == 256.0
    assert fs.leading_dims(problem(10, 20, 30)) == (30, 30)
    assert fs.leading_dims(problem(10, 20, 30, a_transpose="N")) == (10, 30)
    assert fs.leading_dims(problem(10, 20, 30, a_transpose="N", b_transpose="T")) == (10, 20)
    assert fs.leading_dims(problem(10, 20, 30, b_transpose="T")) == (30, 20)


def test_cluster_dims_come_through_the_spec():
    assert fs.spec_cluster_dims((), {"cluster_dim_x": 4, "cluster_dim_y": 2}) == (1, 1)
    assert fs.spec_cluster_dims(CLUSTER_SPEC, {"cluster_dim_x": 4, "cluster_dim_y": 2}) == (4, 2)
    assert fs.spec_cluster_dims(CLUSTER_SPEC, {}) == (1, 1)
    assert fs.spec_cluster_dims(CLUSTER_SPEC, {"cluster_dim_x": 0, "cluster_dim_y": -3}) == (1, 1)
    spec = (fs.AttributeFeature("cluster_dim_x", 2, "identity"),)
    assert fs.spec_cluster_dims(spec, None) == (2, 1)


def test_cluster_features_by_hand():
    cd44 = {"cluster_dim_x": 4, "cluster_dim_y": 4}
    e = extras(problem(4096, 4096, 4096), cd44)
    assert e["a_row_align"] == e["b_row_align"] == 1.0
    assert e["log2_cluster_wgs"] == 4.0
    assert e["cluster_fill"] == 1.0
    assert e["log2_mc_traffic_ratio"] == -2.0
    # 16 x 16 tiles x 64 K iterations x 64 x (256 * 2 / 4 + 256 * 2 / 4) bytes over HW's CUs
    assert e["log2_mc_bytes_per_cu"] == 21.0
    assert e["cluster_misaligned"] == 0.0
    # 4 x 4 clusters of 16 workgroups, 8 at a time on HW's CUs
    assert e["log2_cluster_waves"] == 1.0
    odd = extras(problem(4096, 4096, 4095), cd44)
    assert odd["a_row_align"] == odd["b_row_align"] == 1.0 / 8.0
    assert odd["cluster_misaligned"] == 0.75
    assert odd["log2_mc_bytes_per_cu"] == 21.0
    plain = extras(problem(4096, 4096, 4095), {})
    assert plain["cluster_misaligned"] == 0.0 and plain["log2_cluster_wgs"] == 0.0
    assert plain["log2_mc_traffic_ratio"] == 0.0 and plain["cluster_fill"] == 1.0
    ragged = extras(problem(4096 + 256, 4096, 4096), cd44)
    assert ragged["cluster_fill"] == pytest.approx(17 * 16 / (20 * 16))
    assert ragged["log2_cluster_waves"] == math.log2(math.ceil(5 * 4 / 8))
    budget = extras(problem(4096, 4096, 4096), cd44, context=fs.ExecutionContext(cu_budget=64))
    assert budget["log2_mc_bytes_per_cu"] == 22.0
    assert budget["log2_cluster_waves"] == 2.0
    k8 = extras(problem(4096, 4096, 4104), {"cluster_dim_x": 2, "cluster_dim_y": 1})
    assert k8["cluster_misaligned"] == 0.0 and k8["log2_mc_traffic_ratio"] == math.log2(0.75)


def test_v4_vectors_extend_v3_and_follow_the_catalog():
    rng = np.random.default_rng(5)
    constants = arch_constants("gfx950")
    for _ in range(50):
        p = problem(int(rng.integers(1, 20000)), int(rng.integers(1, 20000)),
                    int(rng.integers(1, 20000)), batch=int(rng.integers(1, 4)))  # fmt: skip
        attrs = {"cluster_dim_x": int(rng.choice([1, 2, 4, 8])),
                 "cluster_dim_y": int(rng.choice([1, 2, 4])), "temporal_hint_a": 1}  # fmt: skip
        ctx = fs.ExecutionContext(cu_budget=int(rng.choice([0, 64, 192])))
        plan = fs.LaunchPlan(False, int(rng.integers(0, 600)), "none")
        kw = dict(hardware=HW, constants=constants, context=ctx, spec=CLUSTER_SPEC, plan=plan)
        q3, i3, x3 = fs.v3_feature_vectors(p, TILE, attrs, **kw)
        q4, i4, x4 = fs.v4_feature_vectors(p, TILE, attrs, **kw)
        assert q4[: len(q3)] == q3 and i4 == i3 and x4[: len(x3)] == x3
        assert len(q4) == len(fs.v4_query_feature_names())
        assert len(x4) == len(fs.v4_interaction_feature_names())
        assert all(math.isfinite(v) for v in q4 + x4)
    cat = fs.Catalog("v4", CLUSTER_SPEC, lambda *a: fs.LaunchPlan(False, 300, "none"))
    got = cat.vectors(problem(5000, 3000, 777), TILE, {"cluster_dim_x": 2}, hardware=HW,
                      constants=constants)  # fmt: skip
    assert got == fs.v4_feature_vectors(problem(5000, 3000, 777), TILE, {"cluster_dim_x": 2},
                                        hardware=HW, constants=constants, spec=CLUSTER_SPEC,
                                        plan=fs.LaunchPlan(False, 300, "none"))  # fmt: skip


def v4_bundle(**extra):
    b = v3_bundle(labels=[LARGE], spec=CLUSTER_SPEC, **extra)
    rng = np.random.default_rng(1)
    q, i, x = fs.catalog_feature_names("v4", CLUSTER_SPEC)
    for entry in b["models"].values():
        for k, s in mlrec.tensor_shapes(len(q), len(i), len(x), 4, 6, 5).items():
            entry["state_dict"][k] = rng.standard_normal(s).astype(np.float32)
        entry["feature_norms"] = {
            f"{t}_{s}": [0.0 if s == "mean" else 1.0] * len(n)
            for t, n in zip("qix", (q, i, x))
            for s in ("mean", "std")
        }
    b.update(catalog="v4", q_names=q, i_names=i, x_names=x)
    return b


def test_v4_spec_hash_and_model_round_trip():
    h4 = mlrec.feature_spec_hash(CLUSTER_SPEC, "v4")
    assert h4 != mlrec.feature_spec_hash(CLUSTER_SPEC, "v3")
    assert mlrec.feature_spec_hash((), "v4") != HASH_EMPTY
    assert len(mlrec.golden_cases("v4")) == 6
    data = write(v4_bundle(), arch="gfx950", dtype="int8")
    header = mlrec.read_header(data)
    assert header["catalog"] == "v4"
    assert header["feature_catalog_hash"] == fs.v4_catalog_hash()
    assert header["feature_spec_hash"] == h4
    assert header["dims"] == tuple(len(n) for n in fs.catalog_feature_names("v4", CLUSTER_SPEC))
    parsed = mlrec.read_model(data)
    assert parsed["catalog"] == "v4" and parsed["names"] == fs.catalog_feature_names("v4", CLUSTER_SPEC)
    again = mlrec.bundle_from_model(parsed)
    assert again["catalog"] == "v4"
    assert write(again, arch="gfx950", dtype="int8") == data
    v3_data = write(v3_bundle(labels=[LARGE], spec=CLUSTER_SPEC), arch="gfx950", dtype="int8")
    assert mlrec.read_header(v3_data)["catalog"] == "v3"
    assert mlrec.read_header(v3_data)["feature_catalog_hash"] == fs.v3_catalog_hash()
    wrong = v4_bundle()
    wrong["catalog"] = "v3"
    with pytest.raises(ValueError, match="v3 catalog"):
        write(wrong, arch="gfx950")


def test_v4_spec_hash_covers_the_new_features(monkeypatch):
    base = mlrec.feature_spec_hash(CLUSTER_SPEC, "v4")
    real = fs.cluster_features

    for index in range(len(fs.V4_INTERACTION_EXTRA)):

        def drifted(*args, index=index, **kwargs):
            x = real(*args, **kwargs)
            x[index] += 0.125
            return x

        monkeypatch.setattr(fs, "cluster_features", drifted)
        assert mlrec.feature_spec_hash(CLUSTER_SPEC, "v4") != base, fs.V4_INTERACTION_EXTRA[index]
        assert mlrec.feature_spec_hash(CLUSTER_SPEC, "v3") == mlrec.feature_spec_hash(
            CLUSTER_SPEC
        )
    monkeypatch.setattr(fs, "cluster_features", real)
    real_align = fs.row_align_bytes
    monkeypatch.setattr(fs, "row_align_bytes", lambda lead, dt: real_align(lead + 1, dt))
    assert mlrec.feature_spec_hash(CLUSTER_SPEC, "v4") != base


def test_engine_computes_the_v4_features():
    from lib import evaluate as ev

    tw = pytest.importorskip("tilewright")
    if fs.v4_catalog_hash() not in list(tw.feature_catalog_hashes()):
        pytest.skip("the tilewright module predates catalog v4")
    model = tw.load_model_from_memory(write(v4_bundle(), dtype="int8"))
    assert tw.describe(model).feature_catalog_hash == fs.v4_catalog_hash()
    rng = np.random.default_rng(3)
    constants = arch_constants("gfx950")
    hw = ev.make_hardware(tw, HW)
    for _ in range(300):
        a = str(rng.choice(["bfloat16", "half", "float8", "float", "float4"]))
        p = problem(int(rng.integers(1, 30000)), int(rng.integers(1, 30000)), int(rng.integers(1, 30000)),
                    batch=int(rng.choice([1, 3])), a_dtype=a, mi_dtype=a)  # fmt: skip
        p["a_transpose"], p["b_transpose"] = str(rng.choice(["T", "N"])), str(rng.choice(["T", "N"]))
        cfg = dict(TILE, occupancy=1, grvw_a=1, grvw_b=1, gwvw_d=1)
        attrs = {"cluster_dim_x": int(rng.choice([1, 2, 4])), "cluster_dim_y": int(rng.choice([1, 2, 8]))}
        kernel = dict(cfg, attributes=attrs)
        ctx = fs.ExecutionContext(cu_budget=int(rng.choice([0, 32])))
        plan = fs.LaunchPlan(False, int(rng.choice([0, 300])), "none")
        q, i, x = fs.v4_feature_vectors(p, cfg, attrs, hardware=HW, constants=constants, context=ctx,
                                        spec=CLUSTER_SPEC, plan=plan)  # fmt: skip
        got = tw.compute_features(model, ev.make_problem(tw, p), ev.make_config(tw, kernel, 0), hw,
                                  ev.make_context(tw, ctx), ev.make_plan(tw, plan))  # fmt: skip
        want = np.asarray(q + i + x, dtype=np.float32).view(np.uint32)
        have = np.asarray(list(got.query) + list(got.item) + list(got.interaction), dtype=np.float32)
        assert np.array_equal(want, have.view(np.uint32)), (p, attrs)


def test_stage05_trains_the_v4_catalog():
    import argparse

    import stage05_train as s5

    args = argparse.Namespace(catalog="v4", attribute_spec=None, library_stem=None,
                              arch="gfx950", hardware_device=0)  # fmt: skip
    cfg = {"train": {"attribute_spec": [a.to_dict() for a in CLUSTER_SPEC]}}
    cat = s5.training_catalog(args, cfg)
    assert cat.name == "v4" and cat.spec == CLUSTER_SPEC and cat.launch is not None
    assert s5.serving_options(argparse.Namespace(catalog="v4"))["trained_key_gate"]
    parsed = s5.arg_parser().parse_args(
        ["--enriched-csv-dir", "x", "--output-dir", "y", "--arch", "gfx950", "--catalog", "v4"]
    )
    assert parsed.catalog == "v4"
