# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests for the wgrad AOT tools at ``--arch gfx1250``
(tools/enumerate_conv_wgrad_aot_instances.py, tools/make_conv_wgrad_aot_config.py)
and the hipkernel:Gfx1250ConvWgradAot bundle they wrote, plus the native pack's
hand copies of gfx1250's Python constants.

The bundle checks read the committed KDPs alone. The round trip enumerates the
instance lists from rocKE's catalog itself, so it does not depend on the
DVC-tracked copies."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

# The rocKE builders need numpy, a prerequisite of every lane that runs these
# tests: imported outright, so a lane without it fails rather than skips.
import numpy  # noqa: F401

_HERE = Path(__file__).resolve().parent
_TOOLS = _HERE.parent / "tools"
sys.path.insert(0, str(_TOOLS))

import enumerate_conv_wgrad_aot_instances as enumerate_tool  # noqa: E402
import launch_surface  # noqa: E402
import make_conv_wgrad_aot_config as tool  # noqa: E402

_ARCH = "gfx1250"
_REPO = launch_surface.find_repo_root(_TOOLS)
_ROCKE = _REPO / "dnn-providers" / "hip-kernel-provider" / "rocke"
_PACKS = _REPO / "dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine"
_BUNDLE = _PACKS / "descriptors/rocKE/gfx1250_conv_wgrad_aot"
_HEADER = _PACKS / "packs/ConvWgradAotGeometry.hpp"
_COMMON_HEADER = _PACKS / "packs/ConvAotGeometryCommon.hpp"
_DTYPES = ("fp16", "bf16")
_JOBS = min(16, os.cpu_count() or 1)


@pytest.fixture(scope="module", autouse=True)
def _rocke():
    """rocKE bound, at the flavor the gfx1250 catalog is lowered for."""
    before = list(sys.path)
    flavor = os.environ.get("ROCKE_LLVM_FLAVOR")
    tool._bind_rocke(_ROCKE)
    from builders.common.convolution_backward_filter import TARGETS

    os.environ["ROCKE_LLVM_FLAVOR"] = TARGETS[_ARCH].llvm_flavor
    try:
        yield
    finally:
        sys.path[:] = before
        if flavor is None:
            os.environ.pop("ROCKE_LLVM_FLAVOR", None)
        else:
            os.environ["ROCKE_LLVM_FLAVOR"] = flavor


def _kdps() -> list:
    """The shipped KDPs, DVC-tracked under the bundle's ``artifacts/``; the tests
    that read them skip in a checkout that has not pulled them."""
    paths = sorted((_BUNDLE / "artifacts").glob("*.kdp.json"))
    if not paths:
        pytest.skip(
            f"shipped KDPs not in this checkout (dvc pull): {_BUNDLE / 'artifacts'}"
        )
    return paths


def _kernels():
    for path in _kdps():
        for kernel in json.loads(path.read_text())["kernelDescriptors"]:
            yield path, kernel


def _instance_lists(tmp_path) -> list:
    """The instance lists, as the enumerate tool writes them from rocKE's
    catalog (never the DVC copies, which may lag)."""
    argv = ["--arch", _ARCH, "--output-dir", str(tmp_path), "--jobs", str(_JOBS)]
    assert enumerate_tool.main(argv) == 0
    return [
        tmp_path / enumerate_tool.instance_list(_ARCH).format(dtype=dtype)
        for dtype in _DTYPES
    ]


def test_the_dvc_pointers_name_the_enumerated_instance_lists(tmp_path):
    """Each instance-list DVC pointer under configs/ names exactly the bytes the
    enumerate tool writes from rocKE's gfx1250 catalog (md5 and size)."""
    import hashlib

    for path in _instance_lists(tmp_path):
        pointer = _HERE.parent / "configs" / f"{path.name}.dvc"
        text = pointer.read_text(encoding="utf-8")
        data = path.read_bytes()
        assert (
            f"md5: {hashlib.md5(data, usedforsecurity=False).hexdigest()}" in text
        ), pointer.name
        assert f"size: {len(data)}" in text, pointer.name
        assert f"path: {path.name}" in text, pointer.name


def test_every_kernel_id_is_the_uuid5_of_its_instance_id():
    for path, kernel in _kernels():
        instance_id = kernel["kernel_source"]["spec"]["instance_id"]
        assert kernel["id"] == tool.kernel_uuid(instance_id, arch=_ARCH), (
            path.name,
            instance_id,
        )


def test_every_kernel_is_named_for_its_family_and_instance():
    for _, kernel in _kernels():
        spec = kernel["kernel_source"]["spec"]
        template = (
            tool.IMPLICIT_VARIANT_NAME
            if spec.get("kernel_family", 0) == 0
            else tool._DIRECT_VARIANT_NAMES[spec["direct_variant"]]
        )
        assert kernel["name"] == tool._variant_name(template, _ARCH).format(
            dtype=spec["dtype"], instance_id=spec["instance_id"]
        )


def test_every_kernel_is_built_by_the_gfx1250_builder():
    for path, kernel in _kernels():
        assert (
            kernel["kernel_source"]["builder"] == "build_gfx1250_conv_wgrad_aot"
        ), path


def test_the_instance_lists_round_trip_to_the_committed_kdps(tmp_path):
    """make_conv_wgrad_aot_config --arch gfx1250 -> generate.py -> --stabilize-ids
    writes the committed KDPs byte for byte."""
    instances = _instance_lists(tmp_path / "lists")
    config = tmp_path / "wgrad_aot.yaml"
    argv = [
        "--arch",
        _ARCH,
        "--output",
        str(config),
        "--jobs",
        str(_JOBS),
        "--instances",
    ]
    assert tool.main(argv + [str(p) for p in instances]) == 0
    out = tmp_path / "out"
    subprocess.run(
        [
            sys.executable,
            str(_HERE.parent / "generate.py"),
            "--config",
            str(config),
            "--output-dir",
            str(out),
            "--force",
        ],
        check=True,
        capture_output=True,
        cwd=_HERE.parent,
    )
    shipped = _kdps()
    written = sorted(
        (out / "descriptors/rocKE/gfx1250_conv_wgrad_aot").glob("*.kdp.json")
    )
    assert [p.name for p in written] == [p.name for p in shipped]
    for path, committed in zip(written, shipped):
        assert tool.stabilize_ids(path, arch=_ARCH) > 0
        assert path.read_text() == committed.read_text(), path.name


def test_gfx1250_shards_by_dtype():
    """The gfx1250 direct families reduce through the helper binaries the
    two-stage implicit-GEMM instances use, so its catalog is one pack per dtype
    (the pipeline sharding would split callers from their helper)."""
    assert tool.default_sharding(_ARCH) == "dtype"
    assert sorted(p.name for p in _kdps()) == [
        f"gfx1250_conv_wgrad_aot_{dtype}.kdp.json" for dtype in sorted(_DTYPES)
    ]


def _native_block(namespace: str) -> str:
    block = re.search(
        rf"namespace {namespace}\s*\{{(.*?)\}}\s*//\s*namespace {namespace}",
        _HEADER.read_text(),
        re.S,
    )
    assert block, namespace
    return block.group(1)


def test_the_native_gfx1250_split_k_policy_mirrors_the_python_constants():
    """The pack's gfx1250 split-K policy (``gfx1250_split_k_policy`` in
    ``packs/ConvWgradAotGeometry.hpp``) is a hand copy of
    ``kernels.common.conv_split_k``'s fitted WgradSplitPolicy for gfx1250: every
    constant must equal the Python one, so a refit that updates one side only
    fails here."""
    from kernels.common.conv_split_k import (
        _WGRAD_SPLIT_POLICY,
        _WGRAD_SPLIT_POLICY_BY_DTYPE,
        ATOMIC_16BIT_MAX_SPLIT_K,
        MAX_WGRAD_WS_BYTES,
        WGRAD_ATOMIC_16BIT_CAPPED_ARCHS,
    )

    block = _native_block("gfx1250_split_k_policy")
    policies = {
        name: tuple(int(v) for v in values.split(","))
        for name, values in re.findall(
            r"constexpr\s+Policy\s+(\w+)\{([0-9, ]+)\};", block
        )
    }

    def row(policy, dtype):
        return (
            policy.target_ctas,
            policy.grouped_target_ctas,
            policy.min_slice_k,
            policy.grouped_min_slice_k,
            policy.degree_cap(dtype),
        )

    generic = _WGRAD_SPLIT_POLICY[_ARCH]
    assert policies == {
        "GENERIC": row(generic, "fp32"),
        "BF16": row(generic, "bf16"),
        "FP16": row(_WGRAD_SPLIT_POLICY_BY_DTYPE[(_ARCH, "fp16")], "fp16"),
    }
    assert _ARCH not in WGRAD_ATOMIC_16BIT_CAPPED_ARCHS
    # ATOMIC_16BIT_MAX_SPLIT_K is shared across gfx942 and gfx1250 via
    # conv_aot::ATOMIC_16BIT_MAX_SPLIT_K in ConvAotGeometryCommon.hpp (the
    # gfx1250 namespace brings it in with a using-declaration).  Read the
    # canonical definition from the common header.
    common = _COMMON_HEADER.read_text()
    common_scalars = dict(
        re.findall(r"constexpr\s+int64_t\s+(\w+)\s*=\s*([^;]+);", common)
    )
    assert int(common_scalars["ATOMIC_16BIT_MAX_SPLIT_K"]) == ATOMIC_16BIT_MAX_SPLIT_K
    # Verify the gfx1250 namespace brings it in (using-declaration present).
    assert re.search(r"using\s+conv_aot::ATOMIC_16BIT_MAX_SPLIT_K\s*;", block)
    scalars = dict(re.findall(r"constexpr\s+int64_t\s+(\w+)\s*=\s*([^;]+);", block))
    assert scalars["MAX_WGRAD_WS_BYTES"].replace(" ", "") == "(int64_t{1}<<31)-4"
    assert (1 << 31) - 4 == MAX_WGRAD_WS_BYTES


def test_the_split_k_resolution_has_no_cost_model_on_gfx1250():
    """The native policy port is right only while gfx1250 has no fitted cost
    model: a fit added to ``split_k_planner._COST_MODELS`` must move the pack to
    it too."""
    from kernels.conv.split_k_planner import split_k_cost_model

    assert split_k_cost_model(_ARCH) is None


def test_the_native_fold_shape_constants_mirror_the_python_ones():
    from kernels.common.conv_direct_dw_wgrad import (
        _FOLD_COLS,
        _FOLD_SLICES,
        _FOLD_UNROLL,
    )
    from kernels.conv.direct_variants import direct_wgrad_fold_knobs

    header = _HEADER.read_text()

    def native(name):
        found = re.findall(rf"constexpr\s+int64_t\s+{name}\s*=\s*(\d+);", header)
        assert len(found) == 1, name
        return int(found[0])

    assert native("FOLD_COLS") == _FOLD_COLS
    assert native("FOLD_SLICES") == _FOLD_SLICES
    assert native("FOLD_UNROLL") == _FOLD_UNROLL
    shape = direct_wgrad_fold_knobs("direct_wgrad_grouped_wmma", 3, 3, 4)
    assert re.search(
        rf"return FoldShape\{{{shape['cols']}, {shape['slices']}, {shape['unroll']}\}};",
        header,
    )


def test_the_native_gfx1250_knob_fields_are_the_adapters():
    """``GFX1250_DIRECT_KNOB_FIELDS`` is the adapter's gfx1250 knob fields past
    gfx950's, in KMD order."""
    from builders.common.convolution_backward_filter import (
        Gfx1250ConvWgradAotSpec,
        Gfx950ConvWgradAotSpec,
    )

    block = re.search(
        r"GFX1250_DIRECT_KNOB_FIELDS\{(.*?)\};", _HEADER.read_text(), re.S
    ).group(1)
    native = re.findall(r'"(\w+)"', block)
    gfx950 = set(Gfx950ConvWgradAotSpec.KNOB_DEFAULTS)
    assert native == [
        name for name in Gfx1250ConvWgradAotSpec.KNOB_DEFAULTS if name not in gfx950
    ]


#: The shipped gfx1250 sort_kernel_catalog ranker, keyed by its UHD id: the sha256
#: of the sorted instance ids of the catalog it was trained against (the shipped
#: kernels, helpers included), and its model.bin's md5 and size. Stated here, not
#: read from the bundle, so a retrain must update this table and a catalog edit
#: the ranker never saw fails.
_TRAINED_RANKERS = {
    "d438592e-3899-44ec-87f3-45c89a0194bc": {
        "catalog_ids_sha256": (
            "f46d4d589095b3f29db93970ddcb0723ab46a6b2c152acfe230ba2b38052bb85"
        ),
        "model_md5": "9b44c18c7212debf97088b1c284963bb",
        "model_size": 642936,
    },
}


def _bound_ranker():
    """The bound ranker's UHD id and heuristic.uhd.json (the UED binds the native
    score first, then the model, under the ``default`` key)."""
    ued = json.loads((_BUNDLE / "gfx1250_conv_wgrad_aot.ued.json").read_text())
    bound = ued["sort_kernel_catalog"]["default"]
    paths = sorted(_BUNDLE.glob("heuristics/**/heuristic.uhd.json"))
    if not paths:
        pytest.skip(f"heuristics not in this checkout (dvc pull): {_BUNDLE}")
    rankers = {json.loads(p.read_text())["id"]: p for p in paths}
    (uhd_id,) = [i for i in bound if i in rankers]
    return uhd_id, rankers[uhd_id]


def test_the_bound_ranker_has_seen_every_shipped_kernel():
    """The loader ties a ranker to the UED/KMD/UMD ids only; the shipped kernels
    must be exactly the recorded training catalog, so a re-selected catalog
    without a retrain fails here."""
    import hashlib

    uhd_id, _ = _bound_ranker()
    assert uhd_id in _TRAINED_RANKERS, f"record the retrained ranker {uhd_id}"
    shipped = {k["kernel_source"]["spec"]["instance_id"] for _, k in _kernels()}
    digest = hashlib.sha256("\n".join(sorted(shipped)).encode()).hexdigest()
    assert digest == _TRAINED_RANKERS[uhd_id]["catalog_ids_sha256"]


def test_the_bound_ranker_model_is_the_recorded_artifact():
    """The bound ranker's model.bin is the recorded artifact, and its bytes are
    the ones heuristic.uhd.json hashes."""
    import hashlib

    uhd_id, path = _bound_ranker()
    recorded = _TRAINED_RANKERS[uhd_id]
    data = (path.parent / "model.bin").read_bytes()
    assert hashlib.md5(data, usedforsecurity=False).hexdigest() == recorded["model_md5"]
    assert len(data) == recorded["model_size"]
    assert (
        hashlib.sha256(data).hexdigest()
        == json.loads(path.read_text())["tree_data"]["hash"]
    )


def test_a_direct_instance_off_the_cast_replica_count_is_refused_by_pipeline_sharding():
    """Pipeline sharding packs the one-replica reduce helper with the direct
    kernels; a gfx1250 direct instance adding into more fp32 dW replicas needs
    the helper at its own count, so build_config refuses that sharding."""
    from types import SimpleNamespace

    def direct(variant, replicas):
        return SimpleNamespace(
            instance_id=f"{variant}-{replicas}",
            is_direct=True,
            is_helper=False,
            direct_variant=variant,
            dw16=0,
            direct_ws_replicas=replicas,
            ARCH=_ARCH,
        )

    cast = tool._adapter().TILED_CAST_WS_REPLICAS
    tool._refuse_split_helper_packs([direct("direct_wgrad", cast)])
    with pytest.raises(ValueError, match="direct_wgrad-16"):
        tool._refuse_split_helper_packs([direct("direct_wgrad", 16)])
