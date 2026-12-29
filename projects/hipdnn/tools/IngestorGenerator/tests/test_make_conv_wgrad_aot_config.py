# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests for the wgrad AOT tools (tools/enumerate_conv_wgrad_aot_instances.py,
tools/make_conv_wgrad_aot_config.py) and the hipkernel:Gfx950ConvWgradAot bundle
they wrote.

The bundle checks read the committed KDPs alone. The round trip enumerates the
instance lists from rocKE's catalog itself, so it does not depend on the
DVC-tracked copies."""

import collections
import json
import os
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

_REPO = launch_surface.find_repo_root(_TOOLS)
_ROCKE = _REPO / "dnn-providers" / "hip-kernel-provider" / "rocke"
_BUNDLE = (
    _REPO / "dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine"
    "/descriptors/rocKE/gfx950_conv_wgrad_aot"
)
_DTYPES = ("fp16", "bf16")
_JOBS = min(16, os.cpu_count() or 1)


@pytest.fixture(scope="module", autouse=True)
def _rocke():
    """rocKE bound, at the flavor the catalog is lowered for."""
    before = list(sys.path)
    flavor = os.environ.get("ROCKE_LLVM_FLAVOR")
    tool._bind_rocke(_ROCKE)
    from builders.common.convolution_backward_filter import PACKAGED_LLVM_FLAVOR

    os.environ["ROCKE_LLVM_FLAVOR"] = PACKAGED_LLVM_FLAVOR
    try:
        yield
    finally:
        sys.path[:] = before
        if flavor is None:
            os.environ.pop("ROCKE_LLVM_FLAVOR", None)
        else:
            os.environ["ROCKE_LLVM_FLAVOR"] = flavor


def _is_helper_pack(path) -> bool:
    """A pack of the bundle's own HIP helpers (the NCHW transposes): written by hand
    beside the generated rocKE packs, not by this tool."""
    kernels = json.loads(path.read_text())["kernelDescriptors"]
    return all(kernel["kernel_source"]["kind"] == "hip" for kernel in kernels)


def _kdps() -> list:
    """The bundle's generated rocKE packs: its DVC output artifacts/
    (descriptors/README.md); skips the test when they are not pulled."""
    paths = [
        p
        for p in sorted((_BUNDLE / "artifacts").glob("*.kdp.json"))
        if not tool.is_supplementary_pack(p.name) and not _is_helper_pack(p)
    ]
    if not paths:
        pytest.skip(
            f"shipped KDPs not in this checkout (dvc pull): {_BUNDLE}/artifacts"
        )
    return paths


def _kernels():
    for path in _kdps():
        for kernel in json.loads(path.read_text())["kernelDescriptors"]:
            yield path, kernel


def _kmd_defaults() -> dict:
    kmd = json.loads((_BUNDLE / "gfx950_conv_wgrad_aot.kmd.json").read_text())
    return {f["name"]: f.get("default_value") for f in kmd["fields"]}


def _instance_lists(tmp_path) -> list:
    """The instance lists, as the enumerate tool writes them from rocKE's
    catalog (never the DVC copies, which may lag)."""
    assert enumerate_tool.main(["--output-dir", str(tmp_path)]) == 0
    return [
        tmp_path / enumerate_tool.instance_list("gfx950").format(dtype=dtype)
        for dtype in _DTYPES
    ]


def test_the_dvc_pointers_name_the_enumerated_instance_lists(tmp_path):
    """Each instance-list DVC pointer under configs/ names exactly the bytes the
    enumerate tool writes from rocKE's catalog (md5 and size), so a catalog
    change that does not refresh the pointers fails here, not silently."""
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
    """``--stabilize-ids`` ran on every KDP: a kernel's id is derived, never
    hand-assigned, so a re-generation reproduces it."""
    for path, kernel in _kernels():
        instance_id = kernel["kernel_source"]["spec"]["instance_id"]
        assert kernel["id"] == tool.kernel_uuid(instance_id), (path.name, instance_id)


def test_every_kernel_is_named_for_its_family_and_instance():
    for _, kernel in _kernels():
        spec = kernel["kernel_source"]["spec"]
        template = (
            tool.IMPLICIT_VARIANT_NAME
            if spec.get("kernel_family", 0) == 0
            else tool._DIRECT_VARIANT_NAMES[spec["direct_variant"]]
        )
        assert kernel["name"] == template.format(
            arch="gfx950", dtype=spec["dtype"], instance_id=spec["instance_id"]
        )


def test_instance_ids_are_unique_and_every_spec_is_packageable():
    from builders.common.convolution_backward_filter import (
        Gfx950ConvWgradAotSpec,
        supports_gfx950_conv_wgrad_aot,
    )

    seen = {}
    for path, kernel in _kernels():
        spec = Gfx950ConvWgradAotSpec(**kernel["kernel_source"]["spec"])
        assert seen.setdefault(spec.instance_id, path) == path, spec.instance_id
        ok, why = supports_gfx950_conv_wgrad_aot(spec)
        assert ok, (spec.direct_variant, spec.instance_id, why)
    # 69 per dtype, less the held-back dw_cols pair and the fold helper only it
    # launches (unranked_direct_variants()).
    assert len(seen) == 2 * 66


def test_knob_tuples_are_unique_within_every_dtype_family_and_capability():
    """GenericPlanBuilder refuses a graph whose matched catalog repeats a UED knob
    tuple; instances that can meet in one graph share (dtype, family, capability)."""
    defaults = _kmd_defaults()
    capability = (
        "dtype",
        "kernel_family",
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
    partitions = collections.defaultdict(list)
    for _, kernel in _kernels():
        values = dict(defaults, **kernel["metadata"])
        if values["kernel_family"] == 2:
            continue  # helpers are never matched
        partitions[tuple(values[k] for k in capability)].append(
            tuple(values[k] for k in tool.engine_knobs())
        )
    assert partitions
    for key, tuples in partitions.items():
        assert len(tuples) == len(set(tuples)), key


def test_the_packaged_fold_states_its_native_out():
    """The packaged fold writes dW at its native dtype; the AOT cache's fold
    (no ``out``) writes fp32 and is another binary with another key."""
    from benchmarks.common.kernel_cache import KernelIdentity

    folded = [
        i
        for i in enumerate_tool.read_rocke_catalog("wgrad")
        if i["algorithm"] in ("direct_wgrad_dw", "direct_wgrad_gather")
    ]
    assert folded
    for identity in folded:
        (helper,) = enumerate_tool.helper_identities(identity)
        knobs = json.loads(helper["knobs"])
        assert knobs["out"] == identity["dtype_a"]
        assert helper["llvm_flavor"] == identity["llvm_flavor"]
        without_out = dict(helper, knobs=json.dumps({"taps": knobs["taps"]}))
        assert (
            KernelIdentity.from_dict(helper).stable_hash()
            != KernelIdentity.from_dict(without_out).stable_hash()
        )


def test_every_reduce_helper_is_keyed_by_the_one_shared_rule():
    """Which reduce helper an instance launches (replica count, dW dtype,
    flavor) is stated once, by ``wgrad_launched_reduce_identity``: the
    enumerator pulls in exactly that identity, the dispatcher launches the
    same one after a two-stage instance, the adapter's reduce_fields name the
    same replica count and dtype, and shard_name packs the helper with its
    caller (the C++ HelperRegistry looks it up in the caller's pack)."""
    from benchmarks.common.kernel_cache import KernelIdentity
    from dispatch import grouped_convolution as gc
    from kernels.conv.direct_aot_jobs import wgrad_launched_reduce_identity

    adapter = tool._adapter()
    checked = collections.Counter()
    for raw in enumerate_tool.read_rocke_catalog("wgrad"):
        identity = KernelIdentity.from_dict(raw)
        two_stage = not identity.is_direct and identity.two_stage
        cast = identity.algorithm == "direct_wgrad_tiled" and not json.loads(
            identity.knobs
        ).get("dw16")
        if not (two_stage or cast):
            continue
        expected = wgrad_launched_reduce_identity(
            identity, None if two_stage else adapter.TILED_CAST_WS_REPLICAS
        )
        assert enumerate_tool.helper_identities(raw) == [expected.to_dict()]
        if two_stage:
            assert gc._instance_helpers(identity) == (expected,)
        caller, why = tool.instance_spec(raw)
        assert caller is not None, why
        helper, why = tool.instance_spec(expected.to_dict())
        assert helper is not None, why
        fields = adapter.gfx950_conv_wgrad_aot_reduce_fields(caller)
        replicas = json.loads(expected.knobs)["ws_replicas"]
        assert fields["reduce_ws_replicas"] == replicas == helper.reduce_ws_replicas
        assert fields["dtype"] == expected.dtype_d == helper.dtype
        assert tool.shard_name(helper) == tool.shard_name(caller)
        checked["two_stage" if two_stage else "cast"] += 1
    assert checked["two_stage"] and checked["cast"], checked


def test_the_instance_lists_round_trip_to_the_committed_kdps(tmp_path):
    """make_conv_wgrad_aot_config -> generate.py -> --stabilize-ids writes the
    committed KDPs byte for byte."""
    expected = _kdps()
    instances = _instance_lists(tmp_path / "lists")
    config = tmp_path / "wgrad_aot.yaml"
    argv = ["--output", str(config), "--jobs", str(_JOBS), "--instances"]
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
    written = sorted(
        (out / "descriptors/rocKE/gfx950_conv_wgrad_aot").glob("*.kdp.json")
    )
    assert [p.name for p in written] == [p.name for p in expected]
    for path in written:
        assert tool.stabilize_ids(path) > 0
        assert (
            path.read_text() == (_BUNDLE / "artifacts" / path.name).read_text()
        ), path.name


def test_the_16bit_atomic_knob_marks_exactly_the_packed_atomic_instances():
    """``atomic_16bit_split_k`` is the engine's 16-bit atomic opt-out: a UED knob,
    matcher-only (no builder reads it), 1 on exactly the single-stage split-K
    implicit-GEMM instances, so pinning it to 0 drops those and keeps the
    two-stage ones."""
    field = tool.ATOMIC_16BIT_FIELD
    ued = json.loads((_BUNDLE / "gfx950_conv_wgrad_aot.ued.json").read_text())
    assert field in ued["knobs"]
    assert field in tool.engine_knobs()
    defaults = _kmd_defaults()
    assert defaults[field] == 0
    for path in _kdps():
        contract = json.loads(path.read_text())["provenance"]["specialization_contract"]
        assert field in contract["consumers"][0]["matcher_only_fields"], path.name
    marked = collections.Counter()
    for path, kernel in _kernels():
        metadata = dict(defaults, **kernel["metadata"])
        assert field not in kernel["kernel_source"]["spec"], kernel["name"]
        expected = int(
            metadata["kernel_family"] == 0
            and metadata["split_k"] > 1
            and not metadata["two_stage"]
        )
        assert metadata[field] == expected, (path.name, kernel["name"])
        marked[(metadata[field], metadata["two_stage"])] += 1
    # The catalog ships no single-stage split-K implicit-GEMM instance (each one
    # is a two-stage twin instead), so the knob marks none of them today; the
    # per-kernel rule above still holds the moment one comes back.
    assert marked[(1, 0)] == 0 and marked[(0, 1)] > 0, marked


def _rankers() -> list:
    paths = sorted(_BUNDLE.glob("heuristics/**/heuristic.uhd.json"))
    assert paths, _BUNDLE
    return [(p, json.loads(p.read_text())) for p in paths]


def test_every_admitted_kernel_has_a_code_in_every_shipped_ranker():
    """The test-time check behind unranked_direct_variants(): a kernel the matcher
    can admit whose categorical ``$kernel.*`` value the installed ranker has no
    code for makes the heuristic's feature extraction fail, and the ranking of
    every problem it serves falls back to the native order."""
    defaults = _kmd_defaults()
    kernels = [kernel for _, kernel in _kernels()]
    for path, uhd in _rankers():
        assert uhd.get("categorical_encoding"), path
        assert tool.uncoded_categoricals(kernels, uhd, defaults) == [], path


def test_the_uncoded_categorical_check_names_a_kernel_the_ranker_cannot_code():
    """Negative control for the check above: a held-back family's kernel (and
    any unknown categorical value) is reported; a helper never is."""
    defaults = _kmd_defaults()
    (_, kernel), *_ = (
        (p, k) for p, k in _kernels() if k["metadata"].get("kernel_family") == 1
    )
    _, uhd = _rankers()[0]
    for variant in sorted(tool.unranked_direct_variants()) + ["not_a_variant"]:
        bad = dict(kernel, name="probe", metadata=dict(kernel["metadata"]))
        bad["metadata"]["direct_variant"] = variant
        assert tool.uncoded_categoricals([bad], uhd, defaults) == [
            ("probe", "$kernel.direct_variant", variant)
        ]
        helper = dict(bad, metadata=dict(bad["metadata"], kernel_family=2))
        assert tool.uncoded_categoricals([helper], uhd, defaults) == []


def test_held_back_families_are_not_shipped_but_stay_in_the_instance_lists(tmp_path):
    """unranked_direct_variants() leave the KDPs (with the helpers only they
    launch) while rocKE's catalog, and so the instance lists, keep them."""
    shipped = {k["metadata"].get("direct_variant") for _, k in _kernels()}
    assert not shipped & tool.unranked_direct_variants()
    listed = {
        entry.get("identity", entry)["algorithm"]
        for path in _instance_lists(tmp_path)
        for entry in json.loads(path.read_text())
    }
    assert tool.unranked_direct_variants() <= listed


#: The shipped gfx950 sort_kernel_catalog ranker, keyed by its UHD id: the sha256
#: of the sorted instance ids of the catalog it was trained against (rocKE's
#: whole wgrad catalog, 245 per dtype), and its model.bin's DVC md5 and size.
#: Stated here, not read from the bundle, so a retrain must update this table,
#: and a catalog edit the ranker never saw fails
#: test_the_shipped_ranker_has_seen_every_shipped_kernel.
_TRAINED_RANKERS = {
    "b1a72829-8c1b-4fac-b589-1d22870c1c9a": {
        "catalog_ids_sha256": (
            "8e62ae1e5e8b6a2c3ebd3cff140b74b9aa4fd54e5ffa79cda18bb651869b817c"
        ),
        "model_md5": "bf83e65750a84263eb2722e03621cf89",
        "model_size": 645296,
    },
}


def _bound_ranker():
    ued = json.loads((_BUNDLE / "gfx950_conv_wgrad_aot.ued.json").read_text())
    (uhd_id,) = ued["sort_kernel_catalog"]["gfx950"]
    (path,) = [p for p, uhd in _rankers() if uhd["id"] == uhd_id]
    return uhd_id, path


#: Why the bound ranker has not seen the shipped catalog yet. The check below is a
#: strict xfail while this is set, so it turns red the moment the retrain lands (clear
#: it then, recording the new ranker in _TRAINED_RANKERS); allow_skip because
#: hipdnn_strict_skips fails an xfail like any other skip.
_PENDING_RETRAIN = (
    "the shipped gfx950 wgrad catalog has grown past the one its ranker was trained "
    "on (stale on staging since #18258/#18269), and has since been reduced to the "
    "instances that keep every brad-corpus graph within 5% of the full catalog's "
    "best; it is retrained on the reduced catalog in a follow-up"
)


@pytest.mark.xfail(strict=True, reason=_PENDING_RETRAIN)
@pytest.mark.allow_skip(reason=_PENDING_RETRAIN)
def test_the_shipped_ranker_has_seen_every_shipped_kernel(tmp_path):
    """The loader ties a ranker to the UED/KMD/UMD ids only. The bound ranker's
    training catalog is recorded (by instance id): the shipped kernels plus the
    held-back unranked_direct_variants() ones (and the helpers only they launch)
    must be exactly it, so a catalog edit without a retrain fails here."""
    import hashlib

    uhd_id, _ = _bound_ranker()
    assert uhd_id in _TRAINED_RANKERS, f"record the retrained ranker {uhd_id}"
    shipped = {k["kernel_source"]["spec"]["instance_id"] for _, k in _kernels()}
    specs, identity_of = [], {}
    for path in _instance_lists(tmp_path):
        for entry in json.loads(path.read_text()):
            identity = entry.get("identity", entry)
            ((spec, why),) = tool.instance_specs([identity], 1)
            assert spec is not None, why
            if spec.instance_id not in identity_of:
                identity_of[spec.instance_id] = identity
                specs.append(spec)
    _, held = tool.shipped_specs(specs, identity_of)
    catalog = shipped | {s.instance_id for s in held}
    digest = hashlib.sha256("\n".join(sorted(catalog)).encode()).hexdigest()
    assert digest == _TRAINED_RANKERS[uhd_id]["catalog_ids_sha256"]


def test_the_bound_ranker_model_is_the_recorded_artifact():
    """model.bin.dvc names the recorded artifact of the bound ranker, and, when
    the model has been pulled, its bytes are the ones heuristic.uhd.json hashes."""
    import hashlib

    uhd_id, path = _bound_ranker()
    recorded = _TRAINED_RANKERS[uhd_id]
    pointer = (path.parent / "model.bin.dvc").read_text()
    assert f"md5: {recorded['model_md5']}" in pointer
    assert f"size: {recorded['model_size']}" in pointer
    model = path.parent / "model.bin"
    if not model.exists():
        pytest.skip(f"model.bin not pulled (dvc pull): {model}")
    data = model.read_bytes()
    assert hashlib.md5(data, usedforsecurity=False).hexdigest() == recorded["model_md5"]
    assert len(data) == recorded["model_size"]
    uhd = json.loads(path.read_text())
    assert hashlib.sha256(data).hexdigest() == uhd["tree_data"]["hash"]


def test_the_wgrad_enumerator_shares_the_flavor_check(capsys):
    """The wgrad enumerator's check_flavor is the shared one the forward and
    dgrad tools alias, so a catalog mixing LLVM flavors is refused."""
    import conv_aot_common

    assert enumerate_tool.check_flavor is conv_aot_common.check_flavor
    mixed = [{"llvm_flavor": "llvm22"}, {"llvm_flavor": "llvm24"}]
    assert enumerate_tool.check_flavor(mixed) == 1
    assert "mixes LLVM flavors" in capsys.readouterr().err


def test_a_two_stage_instance_at_the_cast_replica_count_is_refused():
    """shard_name packs the one-replica reduce helper with the direct kernels
    (it is the tiled cast's); a two-stage implicit instance at one replica
    would lose its helper to the other pack, so build_config refuses it."""
    from types import SimpleNamespace

    def implicit(two_stage, ws_replicas):
        return SimpleNamespace(
            instance_id=f"i{two_stage}{ws_replicas}",
            is_direct=False,
            two_stage=two_stage,
            ws_replicas=ws_replicas,
        )

    tool._refuse_split_helper_packs([implicit(1, 4), implicit(0, 1)])
    with pytest.raises(ValueError, match="i11"):
        tool._refuse_split_helper_packs([implicit(1, 4), implicit(1, 1)])


def test_the_native_wgrad_cost_model_mirrors_the_python_constants():
    """The provider's gfx950 wgrad pack carries a hand copy of
    ``_COST_MODELS["gfx950"]`` (``split_k_cost_model`` in
    ``packs/ConvWgradAotGeometry.hpp``); every constant must equal the Python
    one, so a refit that updates one side only fails here."""
    import re

    from kernels.conv.split_k_planner import _COST_MODELS

    header = (
        _REPO
        / "dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine"
        / "packs/ConvWgradAotGeometry.hpp"
    )
    block = re.search(
        r"namespace split_k_cost_model\s*\{(.*?)\}\s*//\s*namespace split_k_cost_model",
        header.read_text(),
        re.S,
    )
    assert block, header
    native = {
        name: float(value)
        for name, value in re.findall(
            r"constexpr\s+\w+\s+(\w+)\s*=\s*([0-9.]+);", block.group(1)
        )
    }
    model = _COST_MODELS["gfx950"]
    assert model.atomic_bytes_per_latency["fp16"] == (
        model.atomic_bytes_per_latency["bf16"]
    )
    assert native == {
        "NUM_CUS": model.num_cus,
        "MAX_WAVES_PER_CU": model.max_waves_per_cu,
        "FLOPS_PER_LATENCY": model.flops_per_latency,
        "LOAD_BYTES_PER_LATENCY": model.load_bytes_per_latency,
        "CTA_COST": model.cta_cost,
        "ATOMIC_BYTES_PER_LATENCY_16BIT": model.atomic_bytes_per_latency["bf16"],
        "ATOMIC_BYTES_PER_LATENCY_FP32": model.atomic_bytes_per_latency["fp32"],
        "FILL_BYTES_PER_LATENCY": model.fill_bytes_per_latency,
        "MAX_SPLIT_K": model.max_split_k,
        "LADDER_MARGIN": model.ladder_margin,
        "NUM_XCDS": model.num_xcds,
    }


def test_the_native_wgrad_replica_and_reduce_constants_mirror_the_python_ones():
    """The pack's hand copies of the two-stage workspace constants
    (``DEFAULT_WS_REPLICAS``, ``TILED_CAST_WS_REPLICAS``, the reduce helper's
    tile) equal the Python ones, and ``effectiveWsReplicas``'s unset-0 rule is
    ``wgrad_ws_replicas``'s. Every shipped two-stage instance states its
    ``ws_replicas``, so the unset path never reaches the golden digests: this is
    its only pin."""
    import re

    from builders.common.convolution_backward_filter import TILED_CAST_WS_REPLICAS
    from kernels.common.conv_implicit_gemm_wgrad import (
        _DEFAULT_WS_REPLICAS,
        wgrad_ws_replicas,
    )
    from kernels.common.conv_wgrad_workspace_reduce import (
        _DEFAULT_TILE_M,
        _DEFAULT_TILE_N,
    )

    header = (
        _REPO
        / "dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine"
        / "packs/ConvWgradAotGeometry.hpp"
    ).read_text()

    def native(name):
        found = re.findall(rf"constexpr\s+int64_t\s+{name}\s*=\s*(\d+);", header)
        assert len(found) == 1, name
        return int(found[0])

    assert native("DEFAULT_WS_REPLICAS") == _DEFAULT_WS_REPLICAS
    assert native("TILED_CAST_WS_REPLICAS") == TILED_CAST_WS_REPLICAS
    assert native("REDUCE_TILE_M") == _DEFAULT_TILE_M
    assert native("REDUCE_TILE_N") == _DEFAULT_TILE_N
    assert wgrad_ws_replicas(0) == native("DEFAULT_WS_REPLICAS")
    assert re.search(
        r"effectiveWsReplicas\(int64_t wsReplicas\)\s*\{\s*return wsReplicas != 0 \? "
        r"wsReplicas : DEFAULT_WS_REPLICAS;",
        header,
    )


def test_the_16bit_atomic_predicate_marks_single_stage_split_k_only():
    """The positive branch of atomic_16bit_split_k(): the catalog ships no
    single-stage split-K instance, so the per-kernel test above never sees a 1."""
    from types import SimpleNamespace

    def spec(**kw):
        base = dict(is_direct=False, split_k=4, two_stage=0, dtype="fp16")
        return SimpleNamespace(**{**base, **kw})

    assert tool.atomic_16bit_split_k(spec()) == 1
    assert tool.atomic_16bit_split_k(spec(dtype="bf16")) == 1
    assert tool.atomic_16bit_split_k(spec(two_stage=1)) == 0
    assert tool.atomic_16bit_split_k(spec(split_k=1)) == 0
    assert tool.atomic_16bit_split_k(spec(is_direct=True)) == 0


@pytest.mark.parametrize(
    "name, expected",
    [
        ("gfx950_conv_wgrad_aot_fp16_implicit_wsst.kdp.json", True),
        ("gfx950_conv_wgrad_aot_bf16_implicit_wsst.kdp.json", True),
        ("gfx950_conv_wgrad_aot_ig_fp16.kdp.json", True),
        ("gfx950_conv_wgrad_aot_fx_bf16.kdp.json", True),
        ("gfx950_conv_wgrad_aot_c2b_fp16.kdp.json", True),
        ("gfx950_conv_wgrad_aot_nchw_native_fp16.kdp.json", True),
        ("gfx950_conv_wgrad_aot_nchw_native_stemts_bf16.kdp.json", True),
        ("gfx950_conv_wgrad_aot_fp16_direct.kdp.json", False),
        ("gfx950_conv_wgrad_aot_bf16_implicit.kdp.json", False),
        ("gfx950_conv_wgrad_aot_c2b_fp32.kdp.json", False),
        ("gfx950_conv_wgrad_aot_ig_fp16.kdp", False),
        ("gfx950_conv_wgrad_aot_nchw_native_fp32.kdp.json", False),
        ("gfx950_conv_wgrad_aot_fp16_implicit_wsst.json", False),
    ],
)
def test_is_supplementary_pack(name, expected):
    assert tool.is_supplementary_pack(name) is expected


def _single_stage_split_k_identity() -> dict:
    """A catalog two-stage implicit-GEMM identity turned into its single-stage
    split-K original (the shape the catalog's 16-bit-atomic instances had)."""
    from benchmarks.common.kernel_cache import KernelIdentity

    for raw in enumerate_tool.read_rocke_catalog("wgrad"):
        ident = KernelIdentity.from_dict(raw)
        if not ident.is_direct and ident.two_stage and ident.split_k > 1:
            return dict(raw, two_stage=False)
    pytest.skip("no two-stage split-K implicit-GEMM identity in rocKE's catalog")


def test_a_single_stage_split_k_identity_is_refused_and_twinned():
    import conv_aot_common
    from benchmarks.common.kernel_cache import KernelIdentity
    from kernels.common.conv_implicit_gemm_wgrad import wgrad_ws_replicas

    single = _single_stage_split_k_identity()
    spec, why = tool.instance_spec(single)
    assert spec is None and why == tool.SINGLE_STAGE_SPLIT_K_REASON

    kept, twinned = enumerate_tool.twin_single_stage_split_k([single])
    assert twinned == [single]
    (twin,) = kept
    assert twin == conv_aot_common.two_stage_twin(single)
    assert twin["two_stage"] and twin["epilogue"] == "default"
    assert twin["ws_replicas"] == wgrad_ws_replicas(0)
    twin_spec, why = tool.instance_spec(twin)
    assert twin_spec is not None, why
    assert not KernelIdentity.from_dict(twin).stable_hash() == (
        KernelIdentity.from_dict(single).stable_hash()
    )
    # The catalog already lists a two-stage instance of that tile: no second twin.
    kept, twinned = enumerate_tool.twin_single_stage_split_k([twin, single])
    assert kept == [twin] and twinned == [single]
    # A single-stage identity without split-K, and any two-stage one, pass through.
    plain = dict(single, split_k=1)
    assert enumerate_tool.twin_single_stage_split_k([plain, twin]) == (
        [plain, twin],
        [],
    )
