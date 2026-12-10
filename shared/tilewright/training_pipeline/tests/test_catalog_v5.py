# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import math

import numpy as np
import pytest

from lib import features as fs
from lib import mlrec
from lib.hardware import DESCRIPTOR_FIELDS, DeviceDescriptor, DeviceHardware, arch_constants
from test_catalog_v4 import CLUSTER_SPEC, SAMPLE_SPEC, TILE, problem
from test_v3 import LARGE, v3_bundle, write

# A synthetic device: 120 CUs over 4 XCCs.
DEVICE = DeviceDescriptor(
    cus=120, xccs=4, lds_bytes=65536, l2_bytes=2 << 20,
    memory_clock_khz=1000000, memory_bus_bits=4096, engine_clock_khz=2000000,
)  # fmt: skip
HW = DeviceHardware(n_cu=120, lds_bytes=65536, l2_bytes=2 << 20, device=DEVICE)
CONSTANTS = arch_constants("gfx1250")
# The engine's tests/test_v5.cpp pins the same values.
HASH_V5_EMPTY = 0xA889566BB44B662E
HASH_V5_SAMPLE = 0x715013765F1550D4
HASH_V5_CLUSTER = 0x8BA1F0D77CADFF83


def vectors(p, attrs=None, hardware=HW, context=fs.EXCLUSIVE, spec=CLUSTER_SPEC, envelope=None,
            plan=fs.DEFAULT_LAUNCH, tile=TILE):  # fmt: skip
    return fs.v5_feature_vectors(
        p, tile, attrs, hardware=hardware, constants=CONSTANTS, context=context, spec=spec,
        plan=plan, envelope=envelope,
    )  # fmt: skip


def named(p, attrs=None, **kw):
    q, _, x = vectors(p, attrs, **kw)
    return dict(zip(fs.v5_query_feature_names(), q)) | dict(
        zip(fs.v5_interaction_feature_names(), x)
    )


def test_v5_names_extend_v4():
    assert fs.v5_query_feature_names() == fs.v4_query_feature_names() + list(fs.V5_QUERY_EXTRA)
    assert fs.v5_item_feature_names(CLUSTER_SPEC) == fs.v4_item_feature_names(CLUSTER_SPEC)
    assert fs.v5_interaction_feature_names() == (
        fs.v4_interaction_feature_names() + list(fs.V5_INTERACTION_EXTRA)
    )
    assert (len(fs.v5_query_feature_names()), len(fs.v5_interaction_feature_names())) == (65, 56)
    assert fs.catalog_of_hash(fs.v5_catalog_hash()) == "v5"
    cat = fs.Catalog("v5", CLUSTER_SPEC)
    assert cat.version == 3 and cat.hash() == fs.v5_catalog_hash()
    assert fs.is_v3_family("v5") and fs.reads_device("v5")
    assert not fs.reads_device("v4") and not fs.reads_device(None)


def test_v5_spec_hashes_are_the_engine_tests():
    # Frozen: shared/tilewright/tests/test_v5.cpp pins the same values. A new
    # value means the v5 features changed, which needs every v5 model to be
    # trained again.
    assert fs.v5_catalog_hash() == "b4f03f6e64fd0e40"
    assert mlrec.feature_spec_hash((), "v5") == HASH_V5_EMPTY
    assert mlrec.feature_spec_hash(SAMPLE_SPEC, "v5") == HASH_V5_SAMPLE
    assert mlrec.feature_spec_hash(CLUSTER_SPEC[:2], "v5") == HASH_V5_CLUSTER
    assert len(mlrec.golden_cases("v5")) == 8
    # v3's and v4's are unchanged.
    assert mlrec.feature_spec_hash(CLUSTER_SPEC[:2], "v4") == 0x3FD9692D0529FF98
    assert len(mlrec.golden_cases("v4")) == 6


def test_v5_extends_v4_on_tight_problems_with_the_descriptor():
    rng = np.random.default_rng(5)
    for _ in range(60):
        p = problem(int(rng.integers(1, 20000)), int(rng.integers(1, 20000)),
                    int(rng.integers(1, 20000)), batch=int(rng.integers(1, 4)))  # fmt: skip
        attrs = {"cluster_dim_x": int(rng.choice([1, 2, 4, 8])),
                 "cluster_dim_y": int(rng.choice([1, 2, 4]))}  # fmt: skip
        ctx = fs.ExecutionContext(cu_budget=int(rng.choice([0, 40, 60])))
        plan = fs.LaunchPlan(False, int(rng.integers(0, 600)), "none")
        served = DeviceHardware(n_cu=DEVICE.cus, lds_bytes=DEVICE.lds_bytes, l2_bytes=DEVICE.l2_bytes)
        q4, i4, x4 = fs.v4_feature_vectors(p, TILE, attrs, hardware=served, constants=CONSTANTS,
                                           context=ctx, spec=CLUSTER_SPEC, plan=plan)  # fmt: skip
        q5, i5, x5 = vectors(p, attrs, context=ctx, plan=plan)
        assert q5[: len(q4)] == q4 and i5 == i4 and x5[: len(x4)] == x4
        assert all(math.isfinite(v) for v in q5 + x5)
    # The descriptor's CUs, LDS and L2, whatever the hardware's other values.
    other = DeviceHardware(n_cu=999, lds_bytes=12345, l2_bytes=777, device=DEVICE)
    assert vectors(problem(5000, 3000, 777)) == vectors(problem(5000, 3000, 777), hardware=other)
    with pytest.raises(ValueError, match="device descriptor"):
        vectors(problem(5000, 3000, 777), hardware=DeviceHardware(120, 65536, 2 << 20))


def test_v5_row_alignments_read_the_pitch():
    cd42 = {"cluster_dim_x": 4, "cluster_dim_y": 2}
    tight = named(problem(8192, 7168, 4096), cd42)
    assert tight["a_row_align"] == tight["b_row_align"] == 1.0
    assert tight["cluster_misaligned"] == 0.0
    pad_a = named(problem(8192, 7168, 4096, lda=4097), cd42)
    assert (pad_a["a_row_align"], pad_a["b_row_align"]) == (0.125, 1.0)
    assert pad_a["cluster_misaligned"] == 0.75
    pad_b = named(problem(8192, 7168, 4096, ldb=4160), cd42)
    assert (pad_b["a_row_align"], pad_b["b_row_align"]) == (1.0, 0.875)
    assert pad_b["cluster_misaligned"] == 0.0
    nn = named(problem(1000, 4096, 4096, a_transpose="N", lda=1001), cd42)
    assert (nn["a_row_align"], nn["b_row_align"]) == (0.125, 1.0)
    # ldc, ldd and the batch strides enter no feature.
    base = vectors(problem(8192, 7168, 4096, batch=2), cd42)
    assert vectors(problem(8192, 7168, 4096, batch=2, ldc=8200, ldd=8200, stride_a=1 << 28,
                           stride_b=1 << 28, stride_c=1 << 28, stride_d=1 << 28), cd42) == base  # fmt: skip
    assert fs.pitch_dims(problem(10, 20, 30, lda=31, ldb=0)) == (31, 30)


def test_layouts_of_rows():
    p = problem(100, 200, 300, batch=2)
    assert fs.tight_layout(p) == {
        "lda": 300, "ldb": 300, "ldc": 100, "ldd": 100,
        "stride_a": 300 * 100, "stride_b": 300 * 200, "stride_c": 100 * 200, "stride_d": 100 * 200,
    }  # fmt: skip
    assert not fs.padded_layout(p)
    assert not fs.padded_layout(dict(p, **fs.tight_layout(p)))
    assert fs.padded_layout(dict(p, lda=301))
    assert fs.padded_layout(dict(p, stride_c=100 * 200 + 1))
    assert not fs.padded_layout(dict(problem(100, 200, 300), stride_c=7))
    assert fs.layout_kwargs_from_row({"lda": "301", "ldb": "", "ldc": "100.0"}) == {"lda": 301, "ldc": 100}


def test_device_features_by_hand():
    cd22 = {"cluster_dim_x": 2, "cluster_dim_y": 2}
    e = named(problem(8192, 8192, 4096), cd22)
    assert e["log2_cus_per_xcc"] == math.log2(30.0)
    assert e["log2_l2_per_cu"] == pytest.approx(math.log2(4 * (2 << 20) / 120))
    bandwidth = 1000000 * 1000.0 * 4096 / 8.0
    assert e["log2_mem_bytes_per_cu_cycle"] == pytest.approx(math.log2(bandwidth / (120 * 2.0e9)))
    total = 8192 * 4096 * 2 * 2 + 8192 * 8192 * 2 * 2
    assert e["log2_t_mem"] == pytest.approx(math.log2(total / bandwidth * 1e6))
    # 2 x 2 clusters on 30 CUs per XCC: 7 at once per XCC; 256 clusters in 10 waves.
    assert e["log2_cluster_slots_xcc"] == math.log2(7.0)
    assert e["log2_cluster_waves_xcc"] == math.log2(10.0)
    # 32 x 32 tiles x 64 K steps of 16 x 16 x 2 MIs of 8 cycles over 4 per CU.
    t_cmp = 32 * 32 * 64 * (16 * 16 * 2 * 8 / 4.0) / (120 * 2.0e9) * 1e6
    assert e["log2_t_cmp"] == pytest.approx(math.log2(t_cmp))
    operands = 32 * 32 * 64 * 64 * (256 * 2 / 2 + 256 * 2 / 2)
    t_traffic = (operands + 8192 * 8192 * 4) / bandwidth * 1e6
    assert e["log2_t_traffic"] == pytest.approx(math.log2(t_traffic))
    assert e["mem_bound_share"] == pytest.approx(t_traffic / (t_traffic + t_cmp))
    working_set = 32 * 256 * 64 * 2 * 2
    assert e["l2_fit_total"] == pytest.approx(min(working_set / (4 * (2 << 20)), 2.0) / 2.0)
    # A cluster larger than an XCC's CUs holds one slot; under a budget each XCC
    # keeps its share of the usable CUs.
    assert named(problem(8192, 8192, 4096), {"cluster_dim_x": 8, "cluster_dim_y": 8})[
        "log2_cluster_slots_xcc"
    ] == 0.0
    budget = named(problem(8192, 8192, 4096), cd22, context=fs.ExecutionContext(cu_budget=60))
    assert budget["log2_cus_per_xcc"] == math.log2(15.0)


def test_device_view_clamps_outside_the_envelope():
    envelope = {"usable_cus": (30, 120), "xccs": (4, 4), "cus_per_xcc": (8, 30),
                "engine_clock_khz": (2000000, 2000000)}  # fmt: skip
    inside = fs.device_view(DEVICE, 120, envelope)
    assert not inside.outside and inside.cus_per_xcc == 30.0 and inside.xccs == 4.0
    assert inside == fs.device_view(DEVICE, 120)
    big = DeviceDescriptor(128, 2, 65536, 2 << 20, 1000000, 4096, 2200000)
    out = fs.device_view(big, 128, envelope)
    assert out.outside
    assert out.cus_per_xcc == 30.0 and out.xccs == 128 / 30.0 and out.engine_hz == 2.0e9
    # The bytes per CU cycle are the device's: its bandwidth at the clamped clock.
    raw = fs.device_axes(big, 128)
    assert out.bandwidth == raw["memory_bytes_per_cu_cycle"] * 128.0 * 2.0e9
    assert out.l2_total == raw["l2_bytes_per_cu"] * 128.0
    # v4's features keep the device's own usable CUs.
    hw = DeviceHardware(128, 65536, 2 << 20, device=big)
    q, _, x = vectors(problem(8192, 8192, 4096), {"cluster_dim_x": 4, "cluster_dim_y": 4}, hardware=hw,
                      envelope=envelope)  # fmt: skip
    q0, _, x0 = vectors(problem(8192, 8192, 4096), {"cluster_dim_x": 4, "cluster_dim_y": 4}, hardware=hw)
    assert q[:61] == q0[:61] and x[:50] == x0[:50]
    assert q[61] == math.log2(30.0) and q0[61] == math.log2(64.0)
    with pytest.raises(ValueError, match="unknown device envelope axes"):
        fs.device_view(DEVICE, 120, {"cus": (1, 2)})
    with pytest.raises(ValueError, match="0 < lo <= hi"):
        fs.device_view(DEVICE, 120, {"xccs": (7, 5)})


def v5_bundle(envelope=None, **extra):
    b = v3_bundle(labels=[LARGE], spec=CLUSTER_SPEC, **extra)
    rng = np.random.default_rng(1)
    q, i, x = fs.catalog_feature_names("v5", CLUSTER_SPEC)
    for entry in b["models"].values():
        for k, s in mlrec.tensor_shapes(len(q), len(i), len(x), 4, 6, 5).items():
            entry["state_dict"][k] = rng.standard_normal(s).astype(np.float32)
        entry["feature_norms"] = {
            f"{t}_{s}": [0.0 if s == "mean" else 1.0] * len(n)
            for t, n in zip("qix", (q, i, x))
            for s in ("mean", "std")
        }
    b.update(catalog="v5", q_names=q, i_names=i, x_names=x)
    b.setdefault("contexts", {})
    b["contexts"] = dict(b["contexts"], device_envelope=envelope or {"cus_per_xcc": (4.0, 30.0),
                                                                    "usable_cus": (16.0, 240.0)},
                         training_device=DEVICE.record())  # fmt: skip
    return b


def test_v5_model_round_trip_records_the_envelope():
    data = write(v5_bundle(), arch="gfx950", dtype="int8")
    header = mlrec.read_header(data)
    assert header["catalog"] == "v5"
    assert header["feature_catalog_hash"] == fs.v5_catalog_hash()
    assert header["contexts"]["device_envelope"] == {"usable_cus": [16.0, 240.0], "cus_per_xcc": [4.0, 30.0]}
    assert header["contexts"]["training_device"] == DEVICE.record()
    parsed = mlrec.read_model(data)
    again = mlrec.bundle_from_model(parsed)
    assert again["catalog"] == "v5"
    assert write(again, arch="gfx950", dtype="int8") == data
    # A v5 bundle needs an envelope and a training device, and only v5 bundles
    # take them.
    for key in ("device_envelope", "training_device"):
        bare = v5_bundle()
        bare["contexts"].pop(key)
        with pytest.raises(ValueError, match="device envelope and training device"):
            write(bare, arch="gfx950")
    partial = v5_bundle()
    partial["contexts"]["training_device"] = dict(DEVICE.record(), xccs=0)
    with pytest.raises(ValueError, match="not a device descriptor"):
        write(partial, arch="gfx950")
    v3 = v3_bundle(labels=[LARGE], spec=CLUSTER_SPEC)
    v3["contexts"] = dict(v3.get("contexts") or {}, device_envelope={"xccs": (1.0, 7.0)})
    with pytest.raises(ValueError, match="records no device envelope"):
        write(v3, arch="gfx950")
    with pytest.raises(ValueError, match="0 < lo <= hi"):
        write(v5_bundle({"xccs": (0.0, 7.0)}), arch="gfx950")
    # The section survives the serving-option editors, which may not drop it.
    flagged = mlrec.with_bank(data, True)
    assert mlrec.read_header(flagged)["contexts"]["device_envelope"] == header["contexts"]["device_envelope"]
    assert mlrec.read_header(flagged)["contexts"]["training_device"] == DEVICE.record()
    with pytest.raises(ValueError, match="device envelope"):
        mlrec._with_flags(data, lambda f: f & ~mlrec.V3_DEVICE_ENVELOPE)
    assert mlrec.read_header(mlrec.with_cu_floor(data, 16))["contexts"]["device_envelope"] == (
        header["contexts"]["device_envelope"]
    )


def test_unknown_device_values_are_the_training_devices():
    import dataclasses

    trained = DeviceDescriptor(64, 2, 32768, 1 << 20, 900000, 2048, 1500000)
    fields = dict(DEVICE.record(), xccs=0, engine_clock_khz=0)
    assert fs.served_descriptor(fields, 99, trained) == dataclasses.replace(DEVICE, xccs=2,
                                                                            engine_clock_khz=1500000)  # fmt: skip
    assert fs.served_descriptor({}, 99, trained) == dataclasses.replace(trained, cus=99)
    assert fs.served_descriptor({}, 0, trained) == trained
    plain = DeviceHardware(n_cu=99, lds_bytes=1, l2_bytes=1)
    assert fs.served_hardware(plain, trained).device == dataclasses.replace(trained, cus=99)
    with pytest.raises(ValueError, match="has none"):
        fs.served_hardware(plain)
    served = dataclasses.replace(trained, cus=99)
    p = problem(4096, 4096, 4096)
    kw = dict(constants=CONSTANTS, spec=CLUSTER_SPEC, envelope=None)
    assert fs.v5_feature_vectors(p, TILE, {}, hardware=plain, training_device=trained, **kw) == (
        fs.v5_feature_vectors(p, TILE, {}, hardware=DeviceHardware(99, 32768, 1 << 20, device=served), **kw)
    )


def random_descriptor(rng):
    xccs = int(rng.choice([1, 2, 3, 4, 6]))
    return DeviceDescriptor(
        cus=xccs * int(rng.choice([8, 10, 20, 30])), xccs=xccs,
        lds_bytes=int(rng.choice([65536, 163840])), l2_bytes=int(rng.choice([1 << 20, 2 << 20, 6 << 20])),
        memory_clock_khz=int(rng.choice([800000, 1000000, 1300000])),
        memory_bus_bits=int(rng.choice([2048, 4096, 8192])),
        engine_clock_khz=int(rng.choice([1500000, 2000000, 2100000])),
    )  # fmt: skip


def test_engine_computes_the_v5_features():
    from lib import evaluate as ev

    tw = pytest.importorskip("tilewright")
    if fs.v5_catalog_hash() not in list(tw.feature_catalog_hashes()):
        pytest.skip("the tilewright module predates catalog v5")
    envelopes = [
        None,
        {"usable_cus": (16, 120), "cus_per_xcc": (8, 20), "memory_bytes_per_cu_cycle": (2.0, 40.0),
         "l2_bytes_per_cu": (40000.0, 200000.0), "engine_clock_khz": (1600000, 2000000)},
    ]  # fmt: skip
    rng = np.random.default_rng(3)
    for envelope in envelopes:
        bundle = v5_bundle(envelope) if envelope else v5_bundle(
            {axis: (1e-9, 1e18) for axis in fs.V5_DEVICE_AXES}
        )
        model = tw.load_model_from_memory(write(bundle, arch="gfx1250", dtype="int8"))
        assert tw.describe(model).feature_catalog_hash == fs.v5_catalog_hash()
        for _ in range(300):
            a = str(rng.choice(["bfloat16", "half", "float8", "float", "float4"]))
            p = problem(int(rng.integers(1, 30000)), int(rng.integers(1, 30000)), int(rng.integers(1, 30000)),
                        batch=int(rng.choice([1, 3])), a_dtype=a, mi_dtype=a)  # fmt: skip
            p["a_transpose"], p["b_transpose"] = str(rng.choice(["T", "N"])), str(rng.choice(["T", "N"]))
            lead_a, lead_b = fs.leading_dims(p)
            if rng.random() < 0.5:
                p["lda"] = lead_a + int(rng.choice([0, 1, 8, 64]))
            if rng.random() < 0.5:
                p["ldb"] = lead_b + int(rng.choice([0, 1, 8, 64]))
            if rng.random() < 0.3:
                p["ldc"] = p["ldd"] = int(p["m"]) + 4
            device = random_descriptor(rng)
            hardware = DeviceHardware(n_cu=device.cus, lds_bytes=device.lds_bytes,
                                      l2_bytes=device.l2_bytes, device=device)  # fmt: skip
            engine_hw = ev.make_hardware(tw, hardware)
            if rng.random() < 0.3:
                # A value the device leaves unknown: the engine reads the
                # training device's (served_descriptor; unknown CUs: N_CU).
                unknown = str(rng.choice(list(DESCRIPTOR_FIELDS)))
                fields = dict(device.record(), **{unknown: 0})
                engine_hw = tw.Hardware(N_CU=77, lds_capacity=1, L2_capacity=1,
                                        device=tw.DeviceDescriptor(**fields))  # fmt: skip
                served = fs.served_descriptor(fields, 77, DEVICE)
                hardware = DeviceHardware(n_cu=served.cus, lds_bytes=served.lds_bytes,
                                          l2_bytes=served.l2_bytes, device=served)  # fmt: skip
            cfg = dict(TILE, occupancy=1, grvw_a=1, grvw_b=1, gwvw_d=1)
            cfg["mi_k"] = int(rng.choice([32, 64, 128]))
            attrs = {"cluster_dim_x": int(rng.choice([1, 2, 4])), "cluster_dim_y": int(rng.choice([1, 2, 8]))}
            kernel = dict(cfg, attributes=attrs)
            ctx = fs.ExecutionContext(cu_budget=int(rng.choice([0, 16, 50])))
            plan = fs.LaunchPlan(False, int(rng.choice([0, 300])), "none")
            q, i, x = fs.v5_feature_vectors(p, cfg, attrs, hardware=hardware, constants=CONSTANTS,
                                            context=ctx, spec=CLUSTER_SPEC, plan=plan,
                                            envelope=envelope)  # fmt: skip
            got = tw.compute_features(model, ev.make_problem(tw, p), ev.make_config(tw, kernel, 0),
                                      engine_hw, ev.make_context(tw, ctx), ev.make_plan(tw, plan))  # fmt: skip
            want = np.asarray(q + i + x, dtype=np.float32).view(np.uint32)
            have = np.asarray(list(got.query) + list(got.item) + list(got.interaction), dtype=np.float32)
            assert np.array_equal(want, have.view(np.uint32)), (p, attrs, device, ctx, envelope)
        # The engine reports the envelope's axes as device_view reads them.
        if envelope:
            device = DeviceDescriptor(128, 2, 65536, 2 << 20, 1000000, 4096, 2200000)
            hardware = DeviceHardware(128, 65536, 2 << 20, device=device)
            checked = tw.device_envelope_check(model, ev.make_hardware(tw, hardware))
            axes = fs.device_axes(device, 128)
            assert [tw.device_axis_name(v.axis) for v in checked] == list(fs.check_device_envelope(envelope))
            for v in checked:
                name = tw.device_axis_name(v.axis)
                assert v.value == axes[name]
                assert v.outside == (not envelope[name][0] <= axes[name] <= envelope[name][1])


def test_stage05_trains_the_v5_catalog():
    import argparse

    import stage05_train as s5

    args = argparse.Namespace(catalog="v5", attribute_spec=None, library_stem=None,
                              arch="gfx950", hardware_device=0)  # fmt: skip
    cfg = {"train": {"attribute_spec": [a.to_dict() for a in CLUSTER_SPEC]}}
    cat = s5.training_catalog(args, cfg)
    assert cat.name == "v5" and cat.spec == CLUSTER_SPEC and cat.launch is not None
    assert s5.serving_options(argparse.Namespace(catalog="v5"))["trained_key_gate"]
    parsed = s5.arg_parser().parse_args(
        ["--enriched-csv-dir", "x", "--output-dir", "y", "--arch", "gfx950", "--catalog", "v5"]
    )
    assert parsed.catalog == "v5"


def test_stage05_trains_a_v5_model_that_ranks_on_its_descriptor(tmp_path):
    import json

    from lib import evaluate as ev
    from test_stage05_train import (
        CELLS3, HARDWARE, have_engine, kernel_pool, load_bundle, shapes_for, train, write_attributes,
        write_context_round, write_round,
    )  # fmt: skip

    pool = kernel_pool()
    data = write_round(tmp_path / "r0" / "stage04", shapes_for(0, 20, CELLS3[:2]))
    write_attributes(data, pool)
    ctx = write_context_round(tmp_path / "ctx" / "stage04", shapes_for(1, 16, CELLS3[:2]), 50, "dynamic")
    write_attributes(ctx, pool)
    described = {"xccs": 4, "memory_clock_khz": 1000000, "memory_bus_bits": 4096, "engine_clock_khz": 2000000}
    config = tmp_path / "v5.yaml"
    config.write_text(
        "config_id: unit_bbs_tn\narch: gfx950\nhardware:\n"
        + "".join(f"  {k}: {v}\n" for k, v in {**HARDWARE, **described}.items())
    )
    out = tmp_path / "v5" / "stage05"
    train(tmp_path, [data, ctx], out, "--catalog", "v5", "--whitelist", "view-key", "--config-yaml", config)
    bundle = load_bundle(out / "models.pt")
    assert bundle["catalog"] == "v5"
    assert bundle["q_names"] == fs.v5_query_feature_names()
    assert bundle["x_names"] == fs.v5_interaction_feature_names()
    device = DeviceDescriptor(
        cus=HARDWARE["n_cu"], lds_bytes=HARDWARE["lds_bytes"], l2_bytes=HARDWARE["l2_bytes"], **described
    )
    envelope = {axis: tuple(r) for axis, r in bundle["contexts"]["device_envelope"].items()}
    full, half = fs.device_axes(device, HARDWARE["n_cu"]), fs.device_axes(device, 50)
    assert envelope == {a: (min(full[a], half[a]), max(full[a], half[a])) for a in fs.V5_DEVICE_AXES}
    assert bundle["contexts"]["training_device"] == device.record()
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["hardware"]["device"] == device.record()
    assert metrics["feature_names_hash"] == fs.v5_catalog_hash()
    if not have_engine():
        return
    import tilewright as tw

    cells = json.loads((out / "cells.json").read_text())
    for c in cells["cells"]:
        assert c["deployed"]["n_model_served"] == c["deployed"]["n_eval"] > 0
    model_bytes = mlrec.write_model(bundle, None, "gfx950", arch_constants("gfx950"), "int8")
    model = tw.load_model_from_memory(model_bytes)
    info = tw.describe(model)
    assert info.feature_catalog_hash == fs.v5_catalog_hash() and len(info.device_envelope) == 6
    gemms = [g for gs in s5_load([data, ctx]).values() for g in gs]
    plain = DeviceHardware(n_cu=HARDWARE["n_cu"], lds_bytes=HARDWARE["lds_bytes"], l2_bytes=HARDWARE["l2_bytes"])
    served = ev.evaluate_model(model_bytes, gemms, hardware=DeviceHardware(**HARDWARE, device=device))
    assert all(r.served_by == "model" for r in served.results)
    # Without a descriptor the model ranks on its training device: the same picks.
    blind = ev.evaluate_model(model_bytes, gemms, hardware=plain)
    assert [(r.served_by, r.pick_sol_idx) for r in blind.results] == [
        (r.served_by, r.pick_sol_idx) for r in served.results
    ]


def s5_load(folders):
    import stage05_train as s5

    return s5.load_enriched_chunks([str(f) for f in folders], True, layouts=True, devices=True)[0]


def _write_chunk(folder, rows, columns):
    import csv

    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "chunk_0000.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    return folder


def test_padded_layouts_are_gemms_of_their_own_for_v5_only(tmp_path):
    import stage05_train as s5
    from test_stage05_train import COLUMNS, gemm_rows, kernel_pool

    pool = kernel_pool()[:3]
    shape = (512, 256, 384, 1)
    tight = gemm_rows(shape, pool)
    padded = gemm_rows(shape, pool)
    for r in tight:
        r.update(lda=384, ldb=384, ldc=512, ldd=512, stride_a=0)
    for r in padded:
        r.update(lda=448, stride_a=9)
    folder = _write_chunk(tmp_path / "rows", tight + padded, COLUMNS)

    cells, stats = s5.load_enriched_chunks(str(folder), True)
    ((g,),) = cells.values()
    assert stats["rows_padded_layout"] == len(padded) and "layout" not in g
    assert len(g["candidates"]) == len(pool)

    cells, stats = s5.load_enriched_chunks(str(folder), True, layouts=True)
    gemms = sorted((g for gs in cells.values() for g in gs), key=lambda g: "layout" in g)
    assert len(gemms) == 2 and stats["gemms_padded_layout"] == 1
    assert "rows_padded_layout" not in stats
    prob = fs.problem_kwargs_from_row(gemms[0])
    assert not set(fs.LAYOUT_KEYS) & set(prob)
    want = dict(fs.tight_layout(prob), lda=448)
    assert gemms[1]["layout"] == want
    assert {k: v for k, v in fs.problem_kwargs_from_row(gemms[1]).items() if k in want} == want
    assert s5.gemm_shapes_by_leaf(str(folder)) == s5.gemm_shapes_by_leaf(str(folder), layouts=True)


def test_gemms_train_on_the_descriptor_of_their_context(tmp_path):
    import json

    import stage05_train as s5
    from test_stage05_train import COLUMNS, gemm_rows, kernel_pool

    pool = kernel_pool()[:3]
    narrow = DeviceDescriptor(
        cus=72, xccs=6, lds_bytes=65536, l2_bytes=2 << 20,
        memory_clock_khz=500000, memory_bus_bits=4096, engine_clock_khz=2000000,
    )  # fmt: skip
    own = gemm_rows((512, 256, 384, 1), pool)
    emulated = [dict(r, context="narrow") for r in gemm_rows((256, 512, 384, 1), pool)]
    folder = _write_chunk(tmp_path / "rows", own + emulated, list(COLUMNS) + ["context"])
    (folder / "enrich_summary.json").write_text(
        json.dumps({"device_descriptors": {"narrow": narrow.record(), "bad": {"cus": 0}}})
    )

    cells, _ = s5.load_enriched_chunks(str(folder), True)
    assert not any("device" in g for gs in cells.values() for g in gs)
    cells, _ = s5.load_enriched_chunks(str(folder), True, devices=True)
    by_context = {g.get("context", ""): g for gs in cells.values() for g in gs}
    assert by_context["narrow"]["device"] == narrow.record()
    assert "device" not in by_context[""]

    plain = DeviceHardware(n_cu=120, lds_bytes=65536, l2_bytes=2 << 20)
    assert s5.gemm_hardware(HW, by_context[""]) is HW
    assert s5.gemm_hardware(plain, by_context["narrow"]).device == narrow
    envelope = s5.device_envelope(by_context.values(), HW)
    own_axes, narrow_axes = fs.device_axes(DEVICE, 120), fs.device_axes(narrow, 72)
    assert list(envelope) == list(fs.V5_DEVICE_AXES)
    for axis, (lo, hi) in envelope.items():
        assert (lo, hi) == (
            min(own_axes[axis], narrow_axes[axis]),
            max(own_axes[axis], narrow_axes[axis]),
        )
    budget = dict(by_context[""], cu_budget=60, schedule="default")
    assert s5.device_envelope([budget], HW)["usable_cus"] == (60.0, 60.0)
    with pytest.raises(ValueError, match="descriptor"):
        s5.device_envelope([by_context[""]], plain)
    with pytest.raises(ValueError, match="needs a GEMM"):
        s5.device_envelope([], HW)


def test_a_context_records_the_descriptor_it_ran_on(tmp_path):
    import json

    import stage04_convert_to_enriched_dataset as s4
    from lib import contexts as cx

    ctx = cx.BenchContext(cu_budget=48)
    spec = cx.bench_spec(ctx, 64, "bench", None, "l", descriptor=DEVICE)
    assert spec[cx.DESCRIPTOR_KEY] == DEVICE.record()
    assert cx.context_descriptor(DEVICE, ctx) == DEVICE
    assert cx.DESCRIPTOR_KEY not in cx.bench_spec(ctx, 64, "bench", None, "l")
    logs = tmp_path / ctx.label / "stage03" / "logs"
    logs.mkdir(parents=True)
    (tmp_path / ctx.label / cx.SPEC_FILE).write_text(json.dumps(spec))
    assert s4.context_descriptor(str(logs)) == DEVICE.record()
    (tmp_path / ctx.label / cx.SPEC_FILE).write_text(json.dumps({"context": {}}))
    assert s4.context_descriptor(str(logs)) is None
    assert s4.context_descriptor(str(tmp_path / "elsewhere")) is None


def test_the_descriptor_is_compared_with_hips_for_v5_runs():
    from lib import device_values as dv

    hip = {"n_cu": 120, "lds_bytes": 65536, "l2_bytes": 2 << 20, "wave_size": 32}
    used = dict(hip, xccs=4, memory_clock_khz=1000000, memory_bus_bits=4096,
                engine_clock_khz=2000000)  # fmt: skip

    def compared(reads_descriptor, **hip_values):
        c = dv.Check(device=0, gpu=0, kfd=dict(hip), hip={**hip, **hip_values},
                     used=dict(used), reads_descriptor=reads_descriptor)  # fmt: skip
        dv.compare(c)
        return c

    same = compared(True, xccs=4, memory_clock_khz=1000000)
    assert same.errors == [] and same.warnings == []
    other = compared(True, memory_clock_khz=900000)
    assert len(other.errors) == 1 and "memory clock" in other.errors[0]
    noted = compared(False, memory_clock_khz=900000)
    assert noted.errors == [] and len(noted.warnings) == 1
    used.pop("xccs")
    assert len(compared(True, xccs=4).errors) == 1
    assert compared(False, xccs=4).warnings == []


# A synthetic layout: 2 shader engines per XCC of 15 WGPs, 4 memory
# partitions and a last-level cache of 40 MiB.
LAYOUT = dict(se_per_xcc=2, wgp_per_se=15, memory_partitions=4, llc_bytes=40 << 20)


def test_the_extra_device_values_are_recorded_and_read_back():
    import dataclasses

    described = dataclasses.replace(DEVICE, **LAYOUT)
    assert described.record() == dict(DEVICE.record(), **LAYOUT)
    assert list(DEVICE.record()) == list(DESCRIPTOR_FIELDS)
    with pytest.raises(ValueError, match="non-negative"):
        dataclasses.replace(DEVICE, wgp_per_se=-1)
    bundle = v5_bundle({"cus_per_xcc": (4.0, 30.0), "wgp_per_se": (15.0, 15.0)})
    bundle["contexts"]["training_device"] = described.record()
    data = write(bundle, arch="gfx950", dtype="int8")
    header = mlrec.read_header(data)
    assert header["contexts"]["training_device"] == described.record()
    assert header["contexts"]["device_envelope"]["wgp_per_se"] == [15.0, 15.0]
    assert write(mlrec.bundle_from_model(mlrec.read_model(data)), arch="gfx950", dtype="int8") == data
    plain = mlrec.read_header(write(v5_bundle(), arch="gfx950", dtype="int8"))
    assert plain["contexts"]["training_device"] == DEVICE.record()
    # The section, and what its reader refuses.
    section = mlrec.device_extras_bytes(described.record())
    assert section[0] == 4 and len(section) == 1 + 4 * 9
    with pytest.raises(ValueError, match="none of its extra values"):
        mlrec.device_extras_bytes(DEVICE.record())
    for blob, why in (
        (bytes([0]), "value count 0"),
        (bytes([1, 4]) + (1).to_bytes(8, "little"), "unknown training device value field 4"),
        (bytes([2, 1]) + (1).to_bytes(8, "little") + bytes([0]) + (1).to_bytes(8, "little"),
         "not strictly ascending"),
        (bytes([1, 1]) + (0).to_bytes(8, "little"), "has wgp_per_se 0"),
    ):  # fmt: skip
        with pytest.raises(mlrec.FormatError, match=why):
            mlrec._read_device_extras(mlrec._Cursor(blob, 0, len(blob)))
    # The engine reads the same file: its training device and its envelope.
    tw = pytest.importorskip("tilewright")
    if fs.v5_catalog_hash() not in list(tw.feature_catalog_hashes()):
        pytest.skip("the tilewright module predates catalog v5")
    from lib import evaluate as ev

    model = tw.load_model_from_memory(data)
    t = tw.describe(model).training_device
    assert (t.se_per_xcc, t.wgp_per_se, t.memory_partitions, t.llc_bytes) == tuple(LAYOUT.values())
    checked = tw.device_envelope_check(model, ev.make_hardware(tw, HW))
    assert [tw.device_axis_name(v.axis) for v in checked] == ["cus_per_xcc", "wgp_per_se"]
    assert checked[1].value == 15.0 and not checked[1].outside
    masked = DeviceHardware(120, 65536, 2 << 20, device=dataclasses.replace(DEVICE, wgp_per_se=8))
    bounded = tw.device_envelope_check(model, ev.make_hardware(tw, masked))[1]
    assert bounded.outside and bounded.served == 8.0
    view = fs.device_view(fs.served_hardware(masked, described).device, 120,
                          header["contexts"]["device_envelope"])  # fmt: skip
    assert view.outside


def test_a_bound_on_the_wgps_per_shader_engine_leaves_out_larger_clusters():
    import dataclasses

    from lib import evaluate as ev

    tw = pytest.importorskip("tilewright")
    if fs.v5_catalog_hash() not in list(tw.feature_catalog_hashes()):
        pytest.skip("the tilewright module predates catalog v5")
    kernels = [
        dict(TILE, occupancy=1, grvw_a=1, grvw_b=1, gwvw_d=1,
             attributes={"cluster_dim_x": x, "cluster_dim_y": y})
        for x, y in ((1, 1), (2, 1), (2, 2), (4, 2), (4, 4))
    ]  # fmt: skip
    sizes = [k["attributes"]["cluster_dim_x"] * k["attributes"]["cluster_dim_y"] for k in kernels]
    configs = [ev.make_config(tw, k, i) for i, k in enumerate(kernels)]
    p = ev.make_problem(tw, problem(4096, 4096, 4096))
    everything = len(kernels)
    for bundle in (v3_bundle(labels=[LARGE], spec=CLUSTER_SPEC), v5_bundle()):
        model = tw.load_model_from_memory(write(bundle, arch="gfx950", dtype="int8"))
        full = tw.rank_configs(model, p, ev.make_hardware(tw, HW), configs, min_scored=everything)
        assert all(r.scored for r in full)
        for wgps in (1, 2, 4, 8, 16):
            hardware = DeviceHardware(120, 65536, 2 << 20, device=dataclasses.replace(DEVICE, wgp_per_se=wgps))
            got = tw.rank_configs(model, p, ev.make_hardware(tw, hardware), configs, min_scored=everything)
            scored = [r.config_index for r in got if r.scored]
            assert scored == [r.config_index for r in full if sizes[r.config_index] <= wgps], wgps
            assert sorted(r.config_index for r in got if not r.scored) == [
                i for i, s in enumerate(sizes) if s > wgps
            ]


def test_kfd_gives_the_shader_engines_partitions_and_last_level_cache(tmp_path, monkeypatch):
    from lib import hardware as hwlib

    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    sys_root = tmp_path / "sys"
    nodes = sys_root / "class" / "kfd" / "kfd" / "topology" / "nodes"
    node = nodes / "1"
    node.mkdir(parents=True)
    props = {"simd_count": 480, "simd_per_cu": 4, "lds_size_in_kb": 64, "array_count": 16,
             "simd_arrays_per_engine": 2, "num_xcc": 4, "domain": 1, "location_id": 256}  # fmt: skip
    (node / "properties").write_text("".join(f"{k} {v}\n" for k, v in props.items()))
    for i, (level, kib) in enumerate(((1, 32), (2, 2048), (3, 20480), (3, 20480))):
        (node / "caches" / str(i)).mkdir(parents=True)
        (node / "caches" / str(i) / "properties").write_text(f"level {level}\nsize {kib}\n")
    card = sys_root / "bus" / "pci" / "devices" / "0001:01:00.0"
    card.mkdir(parents=True)
    (card / "current_memory_partition").write_text("NPS4\n")
    assert hwlib.kfd_extra_descriptor_values(0, nodes) == LAYOUT
    (card / "current_memory_partition").write_text("unknown\n")
    assert hwlib.kfd_extra_descriptor_values(0, nodes)["memory_partitions"] is None
    # A config that describes the device leaves them to its own block.
    block = dict(n_cu=120, lds_bytes=65536, l2_bytes=2 << 20, xccs=4, memory_clock_khz=1000000,
                 memory_bus_bits=4096, engine_clock_khz=2000000)  # fmt: skip
    assert hwlib.device_descriptor({"hardware": block}, 0, nodes) == DEVICE
    assert hwlib.device_descriptor({"hardware": dict(block, wgp_per_se=8)}, 0, nodes).wgp_per_se == 8
