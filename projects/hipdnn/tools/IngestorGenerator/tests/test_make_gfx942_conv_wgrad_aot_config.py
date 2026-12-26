# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests for tools/make_gfx942_conv_wgrad_aot_config.py: instance_spec conversion correctness,
sharding, UUID stability, the trained-ranker binding, and the generator config this
tool emits loading back. The shipped hipkernel:Gfx942ConvWgradAot bundle's ranker is
gated by tests/test_trained_rankers.py. Compare tests/test_make_conv_dgrad_aot_config.py.
"""

import collections
import copy
import json
import os
import sys
import uuid
from pathlib import Path

import pytest
import yaml

from codegen.config_loader import load_config

pytest.importorskip("numpy", reason="the rocKE builders need numpy")

_TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(_TOOLS))

import launch_surface  # noqa: E402
import make_conv_aot_config as fwd_tool  # noqa: E402
import make_gfx942_conv_wgrad_aot_config as tool  # noqa: E402

_REPO = launch_surface.find_repo_root(_TOOLS)
_ROCKE = _REPO / "dnn-providers" / "hip-kernel-provider" / "rocke"
_CONFIGS = Path(__file__).resolve().parent.parent / "configs"
_INSTANCES = [
    _CONFIGS / f"gfx942_conv_wgrad_aot_{dtype}.instances.json"
    for dtype in ("bf16", "fp16")
]
_FILE_SIZE_LIMIT = 50 * 1000 * 1000
_JOBS = min(32, os.cpu_count() or 1)


@pytest.fixture(scope="module", autouse=True)
def _rocke_on_path():
    before = list(sys.path)
    tool._bind_rocke(_ROCKE)
    yield
    sys.path[:] = before


@pytest.fixture(scope="module")
def identities():
    return [
        i for path in _INSTANCES for i in json.loads(path.read_text(encoding="utf-8"))
    ]


@pytest.fixture(scope="module")
def specs(identities):
    out = []
    for spec, reason in tool.instance_specs(identities, _JOBS):
        assert spec is not None, reason
        out.append(spec)
    return sorted(out, key=lambda s: (s.dtype, s.instance_id))


def test_the_committed_lists_hold_the_pruned_gfx942_catalog(specs):
    """The instances are exactly rocKE's gfx942 wgrad catalog (gfx942_wgrad.json, whose
    census its dispatcher test pins), per dtype and family, plus the helpers they launch:
    the Stage 2 at 8 slabs for the two-stage instances, and for bf16's
    direct_wgrad_dw_cols instances their fold and their one-slab cast into a 16-bit dW.
    """
    from dispatch.grouped_convolution import registered_conv_grouped_instances

    catalog = [
        i.identity
        for i in registered_conv_grouped_instances("gfx942", direction="wgrad")
    ]
    expected = collections.defaultdict(collections.Counter)
    for identity in catalog:
        family = (1, identity.algorithm) if identity.is_direct else (0, "none")
        expected[identity.dtype_a][family] += 1
    expected["fp16"][(2, "direct_wgrad_ws_reduce")] += 1
    expected["bf16"].update(
        {(2, "direct_wgrad_fold"): 1, (2, "direct_wgrad_ws_reduce"): 2}
    )
    by_dtype = collections.defaultdict(collections.Counter)
    for spec in specs:
        by_dtype[spec.dtype][(spec.kernel_family, spec.direct_variant)] += 1
    assert by_dtype == expected
    assert sorted(s.instance_id for s in specs if not s.is_helper) == sorted(
        i.stable_hash() for i in catalog
    )
    assert sum(1 for s in specs if s.two_stage) == sum(
        1 for i in catalog if i.two_stage
    )


def test_every_two_stage_instance_has_its_stage2_in_the_catalog(specs):
    """The Stage 2 fold a two-stage instance launches is shipped beside it, keyed by
    the fields the native pack looks it up by (dtype and ws_replicas)."""
    from builders.common.convolution_backward_filter_gfx942 import (
        gfx942_conv_wgrad_aot_ws_reduce_fields,
    )

    shipped = {
        (s.dtype, s.ws_replicas)
        for s in specs
        if s.direct_variant == "direct_wgrad_ws_reduce"
    }
    for spec in specs:
        if spec.two_stage:
            fields = gfx942_conv_wgrad_aot_ws_reduce_fields(spec)
            assert (fields["dtype"], fields["ws_replicas"]) in shipped


def test_the_ued_knobs_tell_apart_every_pair_that_can_serve_one_problem(specs):
    """hipdnn_bench enrolls each candidate by its UED knob tuple and refuses a graph
    whose candidates share one. Implicit GEMM is shape-generic, so any two instances of
    a dtype may serve one problem; two direct ones only when their compiled capability
    agrees."""
    capabilities = (
        "filter_h",
        "filter_w",
        "stride_h",
        "stride_w",
        "pad_h",
        "pad_w",
        "dilation_h",
        "dilation_w",
        "cpg",
        "kpg",
    )
    seen = {}
    for spec in specs:
        if spec.is_helper:
            continue
        key = (
            spec.dtype,
            tuple(getattr(spec, c) for c in capabilities) if spec.is_direct else (),
            tuple(getattr(spec, k) for k in tool.engine_knobs()),
        )
        assert key not in seen, (seen.get(key), spec.instance_id)
        seen[key] = spec.instance_id


def test_every_direct_instance_has_its_cast_in_the_catalog(specs):
    """The cast a direct instance launches on a 16-bit dW (the one-slab Stage 2) is
    shipped beside it, keyed as the native pack looks it up (dtype and ws_replicas)."""
    from builders.common.convolution_backward_filter_gfx942 import (
        gfx942_conv_wgrad_aot_cast_fields,
    )

    shipped = {
        (s.dtype, s.ws_replicas)
        for s in specs
        if s.direct_variant == "direct_wgrad_ws_reduce"
    }
    checked = 0
    for spec in specs:
        if spec.is_direct and not spec.is_helper:
            fields = gfx942_conv_wgrad_aot_cast_fields(spec)
            assert (fields["dtype"], fields["ws_replicas"]) in shipped
            checked += 1
    assert checked == 2


def test_instance_id_is_the_identity_stable_hash(identities):
    from benchmarks.common.kernel_cache import KernelIdentity

    for identity in identities:
        spec, reason = tool.instance_spec(identity)
        assert spec is not None, reason
        assert spec.instance_id == KernelIdentity.from_dict(identity).stable_hash()


def test_every_committed_instance_validates(identities):
    from builders.common.convolution_backward_filter_gfx942 import (
        supports_gfx942_conv_wgrad_aot,
    )

    for identity in identities:
        spec, reason = tool.instance_spec(identity)
        assert spec is not None, reason
        ok, why = supports_gfx942_conv_wgrad_aot(spec)
        assert ok, (identity, why)


def test_a_fold_helper_instance_bakes_no_geometry(specs):
    """Unlike dgrad's transpose/reorganize helpers, a wgrad fold-helper instance bakes
    no filter, stride, padding, dilation or channel count at all -- only taps."""
    helpers = [s for s in specs if s.is_helper]
    assert helpers, "the catalog must carry the fold helper"
    for spec in helpers:
        assert spec.direct_variant in ("direct_wgrad_fold", "direct_wgrad_ws_reduce")
        if spec.direct_variant == "direct_wgrad_fold":
            assert spec.taps > 0 and spec.ws_replicas == 0
        else:
            assert spec.taps == 0 and spec.ws_replicas > 0
        for name in (
            "filter_h",
            "filter_w",
            "stride_h",
            "stride_w",
            "pad_h",
            "pad_w",
            "dilation_h",
            "dilation_w",
            "cpg",
            "kpg",
        ):
            assert getattr(spec, name) == 0, name


def test_kernel_uuids_are_derived_and_stable_across_regenerations(specs):
    for spec in specs[:20]:
        assert tool.kernel_uuid(spec.instance_id) == str(
            uuid.uuid5(tool.INSTANCE_UUID_NAMESPACE, spec.instance_id)
        )
        # Twice: regenerating the bundle must not mint a new id.
        assert tool.kernel_uuid(spec.instance_id) == tool.kernel_uuid(spec.instance_id)


def test_kernel_uuids_differ_from_another_engines_namespace(specs):
    assert tool.kernel_uuid(specs[0].instance_id, "hipkernel:X") != tool.kernel_uuid(
        specs[0].instance_id
    )


def test_every_shard_holds_only_its_own_family(specs):
    by_shard = collections.defaultdict(list)
    for spec in specs:
        by_shard[tool.shard_name(spec)].append(spec)
    for shard, members in by_shard.items():
        dtype, _, rest = shard.partition("_")
        assert dtype in ("bf16", "fp16")
        if rest == "implicit":
            assert all(not s.is_direct for s in members)
        else:
            assert all(s.is_direct and s.direct_variant == rest for s in members)


def test_dtype_sharding_is_one_pack_per_dtype(specs):
    shards = {tool.shard_name(spec, "dtype") for spec in specs}
    assert shards == {"bf16", "fp16"}


def test_generated_config_expands_to_one_kernel_per_instance(tmp_path, specs):
    path = tmp_path / "wgrad.yaml"
    path.write_text(tool.dump_config(tool.build_config(specs)), encoding="utf-8")
    config = load_config(path)
    assert config.engine.name == tool.PRODUCT_ENGINE
    assert config.is_multi_pack and not config.has_operation_matchers
    assert sum(len(pack.kernels) for pack in config.packs) == len(specs)


def test_the_config_borrows_no_native_symbols(specs):
    config = tool.build_config(specs)
    assert "native_symbols_from" not in config["engine"]
    assert config["workspace_policy"] == "derived"
    other = tool.build_config(specs[:3], "hipkernel:Gfx942ConvWgradAotSeed")
    assert other["engine"]["native_symbols_from"] == tool.PRODUCT_ENGINE
    # Only the product engine binds the trained ranker (another name, another catalog).
    assert "heuristics" not in other["engine"]
    assert tool.kernel_uuid(specs[0].instance_id, "hipkernel:X") != tool.kernel_uuid(
        specs[0].instance_id
    )


def test_the_config_binds_the_trained_ranker_and_its_catalog(tmp_path, specs):
    """The generator config, not a hand edit of the UED, binds the shipped ranker,
    beside the catalog it was trained on (tests/test_trained_rankers.py gates both)."""
    engine = tool.build_config(specs)["engine"]
    assert engine["heuristics"] == {"sort_kernel_catalog": tool.TRAINED_RANKERS}
    assert engine["trained_catalog_sha256"] == tool.TRAINED_CATALOG_SHA256
    path = tmp_path / "wgrad.yaml"
    path.write_text(tool.dump_config(tool.build_config(specs)), encoding="utf-8")
    config = load_config(path)
    assert config.engine.heuristics["sort_kernel_catalog"] == tool.TRAINED_RANKERS
    assert config.engine.trained_catalog_sha256 == tool.TRAINED_CATALOG_SHA256


def test_dumped_config_loads_back(specs):
    text = tool.dump_config(tool.build_config(specs))
    assert yaml.safe_load(text) == tool.build_config(specs)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"direction": "fwd"}, "wgrad implicit-GEMM"),
        ({"direction": "dgrad"}, "wgrad implicit-GEMM"),
        ({"arch": "gfx950"}, "wgrad implicit-GEMM"),
        ({"dtype_d": "fp32"}, "mixed operand dtypes"),
        ({"filter_h": 3}, "filter_h"),
        ({"pad_h": 1}, "pad_h"),
        ({"pipeline": "basic"}, "not produced"),
    ],
)
def test_unsupported_implicit_identities_are_named_with_their_reason(
    identities, change, reason
):
    identity = copy.deepcopy(
        next(i for i in identities if i["algorithm"] == "implicit_gemm")
    )
    identity.update(change)
    spec, why = tool.instance_spec(identity)
    assert spec is None and reason in why, why


@pytest.mark.parametrize(
    ("algorithm", "change", "reason"),
    [
        ("direct_wgrad_dw_cols", {"algorithm": "direct_grouped_dgrad"}, "no packaged"),
        ("direct_wgrad_dw_cols", {"direction": "direct_fwd"}, "direct_wgrad"),
        (
            "direct_wgrad_dw_cols",
            {
                "knobs": '{"channels": 3, "strip": 16, "target_blocks": 2048, '
                '"threads": 256, "nonsense": 1}'
            },
            "nonsense",
        ),
    ],
)
def test_unsupported_direct_identities_are_named_with_their_reason(
    identities, algorithm, change, reason
):
    identity = copy.deepcopy(next(i for i in identities if i["algorithm"] == algorithm))
    identity.update(change)
    spec, why = tool.instance_spec(identity)
    assert spec is None and reason in why, why


def test_main_dedups_and_refuses_unsupported_unless_asked(tmp_path, identities, capsys):
    unsupported = dict(identities[0], filter_h=1)
    entries = [identities[0], {"identity": identities[0]}, unsupported]
    instances = tmp_path / "instances.json"
    instances.write_text(json.dumps(entries), encoding="utf-8")
    out = tmp_path / "out.yaml"
    argv = [
        "--rocke-root",
        str(_ROCKE),
        "--instances",
        str(instances),
        "--output",
        str(out),
    ]
    assert tool.main(argv) == 1
    assert not out.exists()
    assert "unsupported instance [2]" in capsys.readouterr().err
    assert tool.main(argv + ["--skip-unsupported"]) == 0
    assert "1 instance(s)" in capsys.readouterr().out


def test_stabilize_ids_rewrites_kernel_uuids_and_refuses_referenced_ids(
    tmp_path, specs
):
    spec = next(s for s in specs if not s.is_direct)
    document = {
        "kernelDescriptors": [
            {
                "id": str(uuid.uuid4()),
                "kernel_source": {"kind": "rocke"},
                "metadata": {"instance_id": spec.instance_id},
            }
        ]
    }
    kdp = tmp_path / "x.kdp.json"
    kdp.write_text(json.dumps(document), encoding="utf-8")
    assert tool.stabilize_ids(kdp) == 1
    rewritten = json.loads(kdp.read_text(encoding="utf-8"))
    assert rewritten["kernelDescriptors"][0]["id"] == tool.kernel_uuid(spec.instance_id)
    # The forward tool's default product engine would derive a different id.
    assert fwd_tool.kernel_uuid(
        spec.instance_id, tool.PRODUCT_ENGINE
    ) != tool.kernel_uuid(spec.instance_id)


def test_the_native_pack_states_the_python_arch_facts():
    """Gfx942ConvWgradGeometry.hpp's gfx942 facts are rocKE's: the CU count the split-K
    formula and the fallback order read (rocke.helpers.split_k.num_cus) and the LDS a
    workgroup can allocate (ArchTarget.lds_capacity_bytes), one home each."""
    import re

    from rocke.core.arch.target import ArchTarget
    from rocke.helpers.split_k import num_cus

    packs = (
        _REPO
        / "dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/packs"
    )
    header = (packs / "Gfx942ConvWgradGeometry.hpp").read_text(encoding="utf-8")
    # The shared gfx942 Target (conv_aot::GFX942) the pack bounds a direct
    # instance by.
    common = (packs / "ConvAotGeometryCommon.hpp").read_text(encoding="utf-8")
    cus = re.search(r"constexpr int64_t NUM_CUS = (\d+);", header)
    target = re.search(r'Target GFX942\{"gfx942", (\d+), (\d+)[,}]', common)
    assert cus and target
    arch = ArchTarget.from_gfx("gfx942")
    assert int(cus.group(1)) == num_cus("gfx942")
    assert int(target.group(1)) == arch.wave_size
    assert int(target.group(2)) == arch.lds_capacity_bytes
    # planScore reads the one constant, not a second CU count.
    assert "CU_COUNT = static_cast<double>(NUM_CUS)" in header


def test_every_numerics_refusal_names_a_shipped_kernel(specs):
    """Every kernel id of the gfx942 wgrad numerics refusal table
    (Gfx942ConvWgradNumericsRefusalIds.inc) is a kernel this bundle ships, so a catalog
    change that renames or drops an instance cannot leave a refusal row that no longer
    refuses anything. Each problem key has the 16 fields problemKey writes, and every
    non-comment line of the file is such a row."""
    import re

    inc = (
        _REPO
        / "dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/packs"
        / "Gfx942ConvWgradNumericsRefusalIds.inc"
    )
    text = inc.read_text(encoding="utf-8")
    rows = re.findall(r'^\{"([^"]+)", "([^"]+)"\},$', text, re.MULTILINE)
    assert rows
    # Every non-comment line is a row: a malformed one is not silently skipped.
    lines = [
        line
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("//")
    ]
    assert len(rows) == len(lines), [
        line for line in lines if not re.fullmatch(r'\{"[^"]+", "[^"]+"\},', line)
    ]
    shipped = {tool.kernel_uuid(spec.instance_id) for spec in specs}
    for key, kernel_id in rows:
        assert len(key.split(",")) == 16, key
        assert kernel_id in shipped, (key, kernel_id)
