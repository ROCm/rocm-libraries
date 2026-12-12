# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The temporal hint of D, `temporal_hint_d`: the library gives it,
kernels.json carries it, a spec that names it keys and features kernels by
it, a kernel attribute file without it reads the spec's default, and the
engine reads it as the pipeline does."""

import json

import numpy as np
import pytest

import bench_fakes as bf
from lib import dat
from lib import features as fs
from lib import mlrec
from lib.hardware import arch_constants
from test_catalog_v4 import CLUSTER_SPEC, TILE, problem
from test_catalog_v5 import DEVICE, HW
from test_v3 import LARGE, v3_bundle, write

CONSTANTS = arch_constants("gfx950")
HINT_D = fs.AttributeFeature("temporal_hint_d", 0, "identity")
# The spec of the cluster identity rule's configs: the cluster shape and the three temporal
# hints.
RULE_SPEC = CLUSTER_SPEC + (HINT_D,)
HINTED = {"cluster_dim_x": 2, "cluster_dim_y": 1, "temporal_hint_a": 1, "temporal_hint_b": 0}


def without_hint(path):
    """Rewrite the kernel attribute file `path` as a pipeline that did not
    write the hint of D wrote it."""
    doc = json.loads(path.read_text())
    at = doc["attribute_names"].index("temporal_hint_d")
    del doc["attribute_names"][at]
    doc["kernels"] = {s: v[:at] + v[at + 1 :] for s, v in doc["kernels"].items()}
    path.write_text(json.dumps(doc))


def test_the_library_gives_the_hint_of_d_after_the_hint_of_b():
    names = list(dat.ATTRIBUTE_NAMES)
    assert names.index("temporal_hint_d") == names.index("temporal_hint_b") + 1
    plain = bf.solution(1, 0)
    plain["sizeMapping"].update(hasTemporalHint=True)
    hinted = bf.solution(1, 0)
    hinted["sizeMapping"].update(hasTemporalHint=True, temporalHintD=1)
    plain, hinted = dat.kernel_dat_info(plain), dat.kernel_dat_info(hinted)
    # TensileLite reads the key where a library has it, else 0.
    assert "temporalHintD" not in dat.missing_size_mapping_keys({})
    hints = [k["attributes"]["temporal_hint_d"] for k in (plain, hinted)]
    assert hints == [0, 1]
    # It is the hint of no operand: the signature stays.
    assert [hinted[f] for f in fs.SIGNATURE_FIELDS] == [plain[f] for f in fs.SIGNATURE_FIELDS]


def test_a_kernel_file_written_before_the_hint_reads_the_specs_default(tmp_path):
    sol = bf.solution(7, 0)
    sol["sizeMapping"].update(hasTemporalHint=True, temporalHintD=1)
    path = tmp_path / dat.KERNELS_FILE
    dat.write_kernel_attributes(path, {7: dat.kernel_dat_info(sol)}, bf.LIBRARY_STEM)
    assert dat.read_kernel_attributes(path)[7]["temporal_hint_d"] == 1
    without_hint(path)
    old = dat.read_kernel_attributes(path)[7]
    assert "temporal_hint_d" not in old
    zero = dict(old, temporal_hint_d=0)
    assert fs.v3_view_key(TILE, old, RULE_SPEC) == fs.v3_view_key(TILE, zero, RULE_SPEC)
    p = problem(4096, 4096, 4096)
    kw = dict(hardware=HW, constants=CONSTANTS, spec=RULE_SPEC, envelope=None)
    assert fs.v5_feature_vectors(p, TILE, old, **kw) == fs.v5_feature_vectors(p, TILE, zero, **kw)


def test_a_spec_naming_the_hint_tells_its_kernels_apart():
    zero, one = dict(HINTED, temporal_hint_d=0), dict(HINTED, temporal_hint_d=1)
    assert fs.v5_item_feature_names(RULE_SPEC) == (
        fs.v5_item_feature_names(CLUSTER_SPEC) + ["attr_temporal_hint_d"]
    )
    p = problem(4096, 4096, 4096)
    kw = dict(hardware=HW, constants=CONSTANTS, envelope=None)
    for spec, apart in ((CLUSTER_SPEC, False), (RULE_SPEC, True)):
        keys = {fs.v3_view_key(TILE, a, spec) for a in (zero, one)}
        assert len(keys) == (2 if apart else 1), spec
        items = [fs.v5_feature_vectors(p, TILE, a, spec=spec, **kw)[1] for a in (zero, one)]
        assert (items[0] != items[1]) == apart, spec
    # A model of either spec is its own: the spec hash covers the entry.
    assert mlrec.feature_spec_hash(RULE_SPEC, "v5") != mlrec.feature_spec_hash(
        CLUSTER_SPEC, "v5"
    )


def rule_v5_bundle():
    """A v5 bundle of RULE_SPEC whose envelope no device leaves."""
    b = v3_bundle(labels=[LARGE], spec=RULE_SPEC)
    rng = np.random.default_rng(1)
    q, i, x = fs.catalog_feature_names("v5", RULE_SPEC)
    for entry in b["models"].values():
        for k, s in mlrec.tensor_shapes(len(q), len(i), len(x), 4, 6, 5).items():
            entry["state_dict"][k] = rng.standard_normal(s).astype(np.float32)
        entry["feature_norms"] = {
            f"{t}_{s}": [0.0 if s == "mean" else 1.0] * len(n)
            for t, n in zip("qix", (q, i, x))
            for s in ("mean", "std")
        }
    b.update(catalog="v5", q_names=q, i_names=i, x_names=x)
    b["contexts"] = dict(
        b.get("contexts") or {},
        device_envelope={axis: (1e-9, 1e18) for axis in fs.V5_DEVICE_AXES},
        training_device=DEVICE.record(),
    )
    return b


def test_the_engine_reads_the_hint_as_the_pipeline_does():
    from lib import evaluate as ev

    tw = pytest.importorskip("tilewright")
    if fs.v5_catalog_hash() not in list(tw.feature_catalog_hashes()):
        pytest.skip("the tilewright module predates catalog v5")
    model = tw.load_model_from_memory(write(rule_v5_bundle(), arch="gfx950", dtype="int8"))
    assert list(tw.attribute_names(model)) == [a.name for a in RULE_SPEC]
    p = problem(4096, 4096, 4096)
    cfg = dict(TILE, occupancy=1, grvw_a=1, grvw_b=1, gwvw_d=1)
    hardware = ev.make_hardware(tw, HW)
    seen = []
    # A kernel without the hint, as an older TensileLite hands it over, reads
    # the spec's default on both sides.
    for attrs in (dict(HINTED, temporal_hint_d=0), dict(HINTED, temporal_hint_d=1), HINTED):
        q, i, x = fs.v5_feature_vectors(
            p, cfg, attrs, hardware=HW, constants=CONSTANTS, spec=RULE_SPEC, envelope=None
        )
        got = tw.compute_features(
            model,
            ev.make_problem(tw, p),
            ev.make_config(tw, dict(cfg, attributes=attrs), 0),
            hardware,
            ev.make_context(tw, fs.EXCLUSIVE),
            ev.make_plan(tw, fs.DEFAULT_LAUNCH),
        )
        want = np.asarray(q + i + x, dtype=np.float32).view(np.uint32)
        have = list(got.query) + list(got.item) + list(got.interaction)
        assert np.array_equal(want, np.asarray(have, dtype=np.float32).view(np.uint32)), attrs
        seen.append(tuple(want))
    assert seen[0] != seen[1] and seen[0] == seen[2]


def write_hinted_attributes(data, pool, hint=True):
    """kernels.json of `pool` with the hint of D 1 on every other kernel; with
    `hint` false, as a pipeline that did not write the hint wrote it."""
    base = dat.kernel_dat_info(bf.solution(0, 0))["attributes"]
    listed = {
        k["sol_idx_global"]: {"attributes": dict(base, temporal_hint_d=k["sol_idx_global"] % 2)}
        for k in pool
    }
    path = data / dat.KERNELS_FILE
    dat.write_kernel_attributes(path, listed, bf.LIBRARY_STEM)
    if not hint:
        without_hint(path)


def test_stage05_trains_and_packs_a_spec_naming_the_hint(tmp_path):
    from test_stage05_train import CELLS3, have_engine, kernel_pool, load_bundle, shapes_for
    from test_stage05_train import train, write_round

    pool = kernel_pool()
    data = write_round(tmp_path / "r0" / "stage04", shapes_for(0, 20, CELLS3[:2]))
    write_hinted_attributes(data, pool)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps([a.to_dict() for a in RULE_SPEC]))
    out = tmp_path / "out"
    proc = train(tmp_path, [data], out, "--catalog", "v3", "--attribute-spec", spec)
    assert "no kernel of the data carries" not in proc.stderr
    bundle = load_bundle(out / "models.pt")
    assert [a["name"] for a in bundle["attribute_spec"]] == [a.name for a in RULE_SPEC]
    if have_engine():
        import tilewright as tw

        packed = mlrec.write_model(bundle, None, "gfx950", arch_constants("gfx950"), "int8")
        model = tw.load_model_from_memory(packed)
        assert list(tw.attribute_names(model)) == [a.name for a in RULE_SPEC]
    # A kernel attribute file without the hint trains every kernel at the
    # spec's default, and stage05 says so.
    write_hinted_attributes(data, pool, hint=False)
    old = tmp_path / "old"
    proc = train(
        tmp_path, [data], old, "--catalog", "v3", "--attribute-spec", spec,
        "--skip-deployed-eval",
    )  # fmt: skip
    assert (
        "[attributes]" in proc.stderr
        and "the attribute spec names temporal_hint_d, which no kernel of the data carries"
        in proc.stderr
    ), proc.stderr[-2000:]
    assert [a["name"] for a in load_bundle(old / "models.pt")["attribute_spec"]] == [
        a.name for a in RULE_SPEC
    ]
