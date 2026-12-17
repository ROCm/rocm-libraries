# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Trained ``sort_kernel_catalog`` rankers: ``engine.trained_catalog_sha256`` and
``engine.trained_codegen`` beside the ``engine.heuristics`` binding, the catalog and codegen
fingerprints, and the gates that a shipped ranker was trained on the shipped catalog and code.

The descriptor loader ties a trained model to its engine's UED/KMD/UMD ids only, so a
catalog edit that keeps them (a kernel added, removed or renamed) leaves the model ranking a
catalog it never saw, with no refusal. ``engine.trained_catalog_sha256.<arch>`` records the
fingerprint of the catalog the models bound under ``engine.heuristics.sort_kernel_catalog.
<arch>`` were trained on, and `TestShippedRankers` fails when the shipped KDP no longer
matches it: retrain (or remove the binding) before shipping the edit.

That fingerprint hashes descriptor fields only: a change to the code a kernel's builder emits
under an unchanged spec does not move it. ``engine.trained_codegen.<arch>`` records the
fingerprint of the code the catalog's kernels compiled from (`tools/codegen_fingerprint.py`:
the packer's code-object identity of each launch's IR, ISA name and options, at one LLVM
flavor), and `TestShippedRankers` fails when the shipped kernels compile from other code.
A compiler update that only rebuilds the code objects moves neither fingerprint.
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from codegen.config_loader import ConfigError, load_config
from codegen.generator import build_ued, mint_ids

_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(_ROOT / "tools"))

from catalog_fingerprint import catalog_fingerprint, catalog_fingerprints  # noqa: E402
import codegen_fingerprint  # noqa: E402
import ranker_records  # noqa: E402
from ranker_records import engine_kdps, slot_kdps  # noqa: E402

_REPO = _ROOT.parents[3]
_DESCRIPTORS = (
    _REPO
    / "dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/descriptors"
)

_TFLOPS_ID = "11111111-2222-4333-8444-555555555555"
_TIME_ID = "66666666-7777-4888-9999-aaaaaaaaaaaa"
_SHA = "ab" * 32


def _write(tmp_path: Path, raw: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


@pytest.fixture
def scale_add_raw(config_path) -> dict:
    return yaml.safe_load(config_path("scale_add.yaml").read_text())


def _with_rankers(raw: dict, ids, sha256) -> dict:
    """``engine.heuristics.sort_kernel_catalog`` = ``ids`` and
    ``engine.trained_catalog_sha256`` = ``sha256``; ``None`` leaves a key out."""
    out = copy.deepcopy(raw)
    if ids is not None:
        out["engine"]["heuristics"] = {"sort_kernel_catalog": ids}
    if sha256 is not None:
        out["engine"]["trained_catalog_sha256"] = sha256
    return out


# ---------------------------------------------------------------------------
# config -> UED
# ---------------------------------------------------------------------------


def test_the_ued_binds_trained_rankers_beside_the_native_default(
    scale_add_raw, tmp_path
):
    raw = _with_rankers(
        scale_add_raw, {"gfx950": [_TFLOPS_ID, _TIME_ID]}, {"gfx950": _SHA}
    )
    config = load_config(_write(tmp_path, raw))
    assert config.engine.trained_catalog_sha256 == {"gfx950": _SHA}
    ids = mint_ids(config)
    ued = build_ued(config, ids)
    assert ued["sort_kernel_catalog"] == {
        "default": ids["uhd"],
        "gfx950": [_TFLOPS_ID, _TIME_ID],
    }
    # The default stays first, as uhd_gen promote leaves it.
    assert list(ued["sort_kernel_catalog"])[0] == "default"


def test_no_trained_rankers_leaves_only_the_default(scale_add_config):
    ids = mint_ids(scale_add_config)
    assert build_ued(scale_add_config, ids)["sort_kernel_catalog"] == {
        "default": ids["uhd"]
    }


@pytest.mark.parametrize(
    ("ids", "sha256"),
    [
        (None, {"gfx950": _SHA}),
        ({"gfx950": [_TFLOPS_ID]}, {"gfx942": _SHA}),
        ({"gfx950": [_TFLOPS_ID]}, {"gfx950": _SHA, "gfx942": _SHA}),
        ({"gfx950": [_TFLOPS_ID], "gfx942": [_TIME_ID]}, {"gfx950": _SHA}),
        ({"gfx950": [_TFLOPS_ID]}, {"gfx950": "abc"}),
        ({"gfx950": [_TFLOPS_ID]}, {"gfx950": _SHA.upper()}),
        ({"gfx950": [_TFLOPS_ID]}, {"gfx950": 1}),
        ({"gfx950": [_TFLOPS_ID]}, [_SHA]),
    ],
    ids=[
        "without-a-binding",
        "other-arch",
        "extra-arch",
        "arch-without-sha",
        "short-sha",
        "uppercase-sha",
        "not-a-string",
        "not-a-mapping",
    ],
)
def test_malformed_trained_catalog_sha256_is_refused(
    scale_add_raw, tmp_path, ids, sha256
):
    with pytest.raises(ConfigError, match="trained_catalog_sha256"):
        load_config(_write(tmp_path, _with_rankers(scale_add_raw, ids, sha256)))


def test_a_binding_without_a_fingerprint_gates_nothing(scale_add_raw, tmp_path):
    raw = _with_rankers(scale_add_raw, {"gfx950": [_TFLOPS_ID]}, None)
    assert load_config(_write(tmp_path, raw)).engine.trained_catalog_sha256 == {}


_CODEGEN = {
    "llvm_flavor": "llvm24",
    "sha256": _SHA,
    "trained_at": "0123456789ab",
    "basis": "retrained",
}


def _with_codegen(raw: dict, codegen) -> dict:
    out = copy.deepcopy(raw)
    out["engine"]["trained_codegen"] = codegen
    return out


def test_trained_codegen_is_read_per_bound_arch(scale_add_raw, tmp_path):
    raw = _with_rankers(scale_add_raw, {"gfx950": [_TFLOPS_ID]}, {"gfx950": _SHA})
    config = load_config(_write(tmp_path, _with_codegen(raw, {"gfx950": _CODEGEN})))
    assert config.engine.trained_codegen == {"gfx950": _CODEGEN}


@pytest.mark.parametrize(
    "basis", ["retrained", "unchanged", "re-recorded", "revalidated"]
)
def test_every_basis_is_read(scale_add_raw, tmp_path, basis):
    raw = _with_rankers(scale_add_raw, {"gfx950": [_TFLOPS_ID]}, {"gfx950": _SHA})
    entry = {**_CODEGEN, "basis": basis, "trained_at": "ab" * 20}
    config = load_config(_write(tmp_path, _with_codegen(raw, {"gfx950": entry})))
    assert config.engine.trained_codegen == {"gfx950": entry}


def test_a_stale_entry_is_read_with_its_commit(scale_add_raw, tmp_path):
    raw = _with_rankers(scale_add_raw, {"gfx950": [_TFLOPS_ID]}, {"gfx950": _SHA})
    entry = {**_CODEGEN, "basis": "stale", "stale_since": "cd" * 6}
    config = load_config(_write(tmp_path, _with_codegen(raw, {"gfx950": entry})))
    assert config.engine.trained_codegen == {"gfx950": entry}


def test_a_binding_without_a_codegen_fingerprint_gates_nothing(scale_add_raw, tmp_path):
    raw = _with_rankers(scale_add_raw, {"gfx950": [_TFLOPS_ID]}, {"gfx950": _SHA})
    assert load_config(_write(tmp_path, raw)).engine.trained_codegen == {}


@pytest.mark.parametrize(
    "codegen",
    [
        {"gfx942": _CODEGEN},
        {"gfx950": _CODEGEN, "gfx942": _CODEGEN},
        {"gfx950": {k: v for k, v in _CODEGEN.items() if k != "llvm_flavor"}},
        {"gfx950": {**_CODEGEN, "extra": 1}},
        {"gfx950": {**_CODEGEN, "llvm_flavor": "24"}},
        {"gfx950": {**_CODEGEN, "sha256": "abc"}},
        {"gfx950": {"llvm_flavor": "llvm24", "sha256": _SHA}},
        {"gfx950": {k: v for k, v in _CODEGEN.items() if k != "basis"}},
        {"gfx950": {**_CODEGEN, "trained_at": "0123456"}},
        {"gfx950": {**_CODEGEN, "trained_at": "0123456789AB"}},
        {"gfx950": {**_CODEGEN, "trained_at": 123456789012}},
        {"gfx950": {**_CODEGEN, "basis": "trained"}},
        {"gfx950": {**_CODEGEN, "basis": "stale"}},
        {"gfx950": {**_CODEGEN, "basis": "stale", "stale_since": "0123456"}},
        {"gfx950": {**_CODEGEN, "stale_since": "cd" * 6}},
        {"gfx950": _SHA},
        [_CODEGEN],
    ],
    ids=[
        "other-arch",
        "extra-arch",
        "no-flavor",
        "extra-key",
        "bad-flavor",
        "short-sha",
        "no-provenance",
        "no-basis",
        "short-commit",
        "uppercase-commit",
        "commit-not-a-string",
        "unknown-basis",
        "stale-without-commit",
        "stale-short-commit",
        "commit-without-stale",
        "not-a-mapping",
        "list",
    ],
)
def test_malformed_trained_codegen_is_refused(scale_add_raw, tmp_path, codegen):
    raw = _with_rankers(scale_add_raw, {"gfx950": [_TFLOPS_ID]}, {"gfx950": _SHA})
    with pytest.raises(ConfigError, match="trained_codegen"):
        load_config(_write(tmp_path, _with_codegen(raw, codegen)))


def test_trained_rankers_need_the_native_default(scale_add_raw, tmp_path):
    raw = _with_rankers(scale_add_raw, {"gfx950": [_TFLOPS_ID]}, {"gfx950": _SHA})
    raw["engine"]["heuristic"] = "none"
    with pytest.raises(ConfigError, match="heuristic"):
        load_config(_write(tmp_path, raw))


# ---------------------------------------------------------------------------
# catalog fingerprint
# ---------------------------------------------------------------------------


def _kdp(*kernels) -> dict:
    return {"id": "kdp-id", "kernelDescriptors": list(kernels)}


def _kernel(
    name,
    *,
    kid="k-id",
    tile=64,
    spec_tile=64,
    kind="rocke",
    target=None,
    arch=None,
    priority=None,
) -> dict:
    source = {"kind": kind, "spec": {"tile_size": spec_tile}}
    if target is not None:
        source["target"] = target
    entry = {
        "id": kid,
        "name": name,
        "metadata": {"tile_size": tile},
        "kernel_source": source,
    }
    if arch is not None:
        entry["arch"] = arch
    if priority is not None:
        entry["priority"] = priority
    return entry


def test_the_fingerprint_ignores_ids_and_kernel_order():
    a, b = _kernel("a", kid="1"), _kernel("b", kid="2")
    renumbered = _kernel("a", kid="9"), _kernel("b", kid="8")
    assert catalog_fingerprint(_kdp(a, b)) == catalog_fingerprint(
        _kdp(*reversed(renumbered))
    )


@pytest.mark.parametrize(
    "edited",
    [
        _kdp(_kernel("a"), _kernel("b"), _kernel("c")),  # added
        _kdp(_kernel("a")),  # removed
        _kdp(_kernel("a"), _kernel("b2")),  # renamed
        _kdp(_kernel("a"), _kernel("b", tile=32)),  # metadata
        _kdp(_kernel("a"), _kernel("b", spec_tile=32)),  # spec
        _kdp(_kernel("a"), _kernel("b", kind="cktile")),  # builder
        _kdp(_kernel("a"), _kernel("b", target="gfx942")),  # target
        _kdp(_kernel("a"), _kernel("b", arch=["gfx950"])),  # arch
        _kdp(_kernel("a"), _kernel("b", priority=1)),  # priority
    ],
    ids=[
        "added",
        "removed",
        "renamed",
        "metadata",
        "spec",
        "builder",
        "target",
        "arch",
        "priority",
    ],
)
def test_the_fingerprint_changes_with_the_catalog(edited):
    """Every edit ``catalog_diff``'s regeneration gate (g3) catches must also move the
    fingerprint: a builder (kernel_source kind), target, arch or priority edit that the
    gate flags as a different catalog must not leave a trained ranker's fingerprint
    unchanged (it would then rank a catalog it was never trained on, undetected)."""
    assert catalog_fingerprint(edited) != catalog_fingerprint(
        _kdp(_kernel("a"), _kernel("b"))
    )


def test_the_fingerprint_covers_multi_launch_specs():
    def launches(reduce_tile):
        return {
            "id": "k",
            "name": "m",
            "metadata": {},
            "sources": {
                "segment": {"spec": {"t": 1}},
                "reduce": {"spec": {"t": reduce_tile}},
            },
        }

    assert catalog_fingerprint(_kdp(launches(1))) != catalog_fingerprint(
        _kdp(launches(2))
    )


def test_a_slot_fingerprint_spans_its_packs_and_ignores_the_split():
    """A slot ranker is trained on every pack serving its slot: one KDP fingerprints as
    before, and moving a kernel between the slot's KDPs leaves the hash unchanged."""

    def kernel(name, tile):
        return {
            "name": name,
            "kernel_source": {"kind": "rocke", "spec": {"t": tile}},
            "metadata": {"tile": tile},
        }

    a, b, c = kernel("a", 1), kernel("b", 2), kernel("c", 3)
    one = {"kernelDescriptors": [a, b, c]}
    assert catalog_fingerprints([one]) == catalog_fingerprint(one)
    split = [{"kernelDescriptors": [a]}, {"kernelDescriptors": [c, b]}]
    assert catalog_fingerprints(split) == catalog_fingerprint(one)
    assert catalog_fingerprints(split[:1]) != catalog_fingerprint(one)


# ---------------------------------------------------------------------------
# codegen fingerprint
# ---------------------------------------------------------------------------


@pytest.fixture
def stub_compile(monkeypatch):
    """Stand in for building and lowering a kernel_source: its IR names the spec and the
    flavor, its ISA the arch, and its options come from the spec's ``opts`` (``-O3`` by
    default), so the fingerprint's own rules are checked without importing rocKE.
    ``ir[tile]`` overrides one spec's IR text."""
    ir = {}

    def compile_inputs(source, arch, flavor):
        spec = source["spec"]
        text = ir.get(
            spec.get("tile_size"), f"{flavor}/{json.dumps(spec, sort_keys=True)}"
        )
        isa = f"amdgcn-amd-amdhsa--{source.get('isa_arch', arch)}"
        return (text,), isa, tuple(spec.get("opts", ["-O3"]))

    monkeypatch.setattr(codegen_fingerprint, "compile_inputs", compile_inputs)
    return ir


def _fingerprint(*kernels, flavor="llvm24"):
    return codegen_fingerprint.codegen_fingerprint(_kdp(*kernels), "gfx942", flavor)


def test_the_codegen_fingerprint_ignores_kernel_order(stub_compile):
    a, b = _kernel("a", spec_tile=32), _kernel("b", spec_tile=64)
    assert _fingerprint(a, b) == _fingerprint(b, a)


def test_the_codegen_fingerprint_moves_with_the_ir_and_the_flavor(stub_compile):
    kernels = (_kernel("a", spec_tile=32), _kernel("b", spec_tile=64))
    base = _fingerprint(*kernels)
    assert _fingerprint(*kernels, flavor="llvm23") != base
    # The same specs, one kernel emitting other code: the catalog fingerprint stays.
    stub_compile[64] = "changed IR"
    assert _fingerprint(*kernels) != base
    assert catalog_fingerprint(_kdp(*kernels)) == catalog_fingerprint(
        _kdp(_kernel("a", spec_tile=32), _kernel("b", spec_tile=64))
    )


def test_the_codegen_fingerprint_moves_with_the_options_and_the_isa(stub_compile):
    """The IR alone misses a change to the options a kernel implies or to the processor it
    compiles for; the packer's identity, and so the fingerprint, sees both."""
    kernel = _kernel("a", spec_tile=32)
    base = _fingerprint(kernel)
    vgpr_form = copy.deepcopy(kernel)
    vgpr_form["kernel_source"]["spec"]["opts"] = [
        "-O3",
        "-mllvm",
        "-amdgpu-mfma-vgpr-form",
    ]
    stub_compile[32] = "the same IR"
    assert _fingerprint(kernel) != _fingerprint(vgpr_form)
    generic = copy.deepcopy(kernel)
    generic["kernel_source"]["isa_arch"] = "gfx9-4-generic"
    assert _fingerprint(kernel) != _fingerprint(generic)
    del stub_compile[32]
    assert _fingerprint(kernel) == base


@pytest.mark.parametrize("module", [False, True], ids=["kernel", "module"])
def test_a_launch_identity_is_the_packers_code_object_identity(monkeypatch, module):
    """The tool's value for a launch is what the packer stamps as its ``identity``: the
    packer's ``artifact_identity`` of a compile handed the same IR, ISA and options."""
    codegen_fingerprint._import_paths()
    rocke_compile = pytest.importorskip("hkp_pack.rocke_compile")
    irs = ("; primary", "; companion") if module else ("; primary",)
    isa, options = "amdgcn-amd-amdhsa--gfx942", (
        "-O3",
        "-mllvm",
        "-amdgpu-mfma-vgpr-form",
    )
    monkeypatch.setattr(
        codegen_fingerprint, "compile_inputs", lambda *_: (irs, isa, options)
    )
    artifact = SimpleNamespace(
        llvm_text=irs[0], llvm_texts=irs, isa=isa, options=options
    )
    assert codegen_fingerprint.launch_identity(
        {"kind": "rocke"}, "gfx942", "llvm24"
    ) == rocke_compile.artifact_identity(artifact, module=module)


def _toy_module(monkeypatch, *names, companion_attrs=None):
    """Make the packer's ``build_rocke_kernel`` return a real ``KernelModule`` of
    empty kernels named ``names``, primary first, so ``compile_inputs`` lowers it."""
    codegen_fingerprint._import_paths()
    rocke_compile = pytest.importorskip("hkp_pack.rocke_compile")
    pytest.importorskip("numpy", reason="rocKE lowering needs numpy")
    from rocke.core.ir import KernelDef, Region
    from rocke.helpers import KernelModule

    kernels = [KernelDef(name, [], Region("entry")) for name in names]
    kernels[-1].attrs.update(companion_attrs or {})
    module = KernelModule(
        kernels[0], {f"part{i}": k for i, k in enumerate(kernels[1:])}
    )
    monkeypatch.setattr(
        rocke_compile, "build_rocke_kernel", lambda *_: (module, "gfx942")
    )
    return {"kind": "rocke", "source": "s.py", "builder": "b", "spec": {}}


@pytest.mark.parametrize("module", [False, True], ids=["kernel", "module"])
def test_compile_inputs_are_what_the_compile_path_hands_comgr(monkeypatch, module):
    """For one kernel and for a module, the IR, ISA name and options equal what rocKE's
    compile path lowers each kernel to (`lower_kernel_for_comgr`, Python backend) for a
    compiler of the same LLVM major."""
    codegen_fingerprint._import_paths()
    rocke_compile = pytest.importorskip("hkp_pack.rocke_compile")
    pytest.importorskip("numpy", reason="rocKE lowering needs numpy")
    import rocke.helpers.compile as compile_helpers
    from rocke.core.ir import KernelDef, Region
    from rocke.helpers import KernelModule

    kernels = [KernelDef(n, [], Region("entry")) for n in ("toy_primary", "toy_merge")]
    built = KernelModule(kernels[0], {"merge": kernels[1]}) if module else kernels[0]
    monkeypatch.setattr(
        rocke_compile, "build_rocke_kernel", lambda *_: (built, "gfx942")
    )
    source = {"kind": "rocke", "source": "s.py", "builder": "b", "spec": {}}
    irs, isa, options = codegen_fingerprint.compile_inputs(source, "gfx942", "llvm24")

    monkeypatch.setenv("ROCKE_LLVM_FLAVOR", "llvm24")
    monkeypatch.delenv("ROCKE_DEBUG_LOC", raising=False)
    monkeypatch.setattr(compile_helpers, "_comgr_llvm_major", lambda: 24)
    inputs = [
        compile_helpers.lower_kernel_for_comgr(k, arch="gfx942", backend="python")
        for k in (kernels if module else kernels[:1])
    ]
    assert irs == tuple(i.llvm_text for i in inputs)
    assert {isa} == {i.isa for i in inputs}
    assert {options} == {i.options for i in inputs}


def test_compile_inputs_leave_the_environment_as_it_was(monkeypatch):
    """The packer's backend and the absence of debug locations hold only while a launch
    is built and lowered; later code in the process sees its own settings."""
    source = _toy_module(monkeypatch, "toy_primary", "toy_merge")
    monkeypatch.setenv("ROCKE_BACKEND", "cpp")
    monkeypatch.setenv("ROCKE_DEBUG_LOC", "1")
    seen = {}
    real = codegen_fingerprint._lowering_env

    @contextlib.contextmanager
    def spy():
        with real():
            seen.update(
                backend=os.environ.get("ROCKE_BACKEND"),
                debug_loc=os.environ.get("ROCKE_DEBUG_LOC"),
            )
            yield

    monkeypatch.setattr(codegen_fingerprint, "_lowering_env", spy)
    codegen_fingerprint.compile_inputs(source, "gfx942", "llvm24")
    assert seen == {"backend": "python", "debug_loc": None}
    assert os.environ["ROCKE_BACKEND"] == "cpp"
    assert os.environ["ROCKE_DEBUG_LOC"] == "1"


def test_a_modules_identity_covers_every_kernel_in_link_order(monkeypatch):
    """A ``KernelModule`` ships as one code object, so its identity hashes every
    kernel's IR in link order; hashing the primary alone would miss a companion
    whose code changed."""
    source = _toy_module(monkeypatch, "toy_primary", "toy_merge")
    irs, isa, options = codegen_fingerprint.compile_inputs(source, "gfx942", "llvm24")
    assert [("@toy_primary(" in ir, "@toy_merge(" in ir) for ir in irs] == [
        (True, False),
        (False, True),
    ]
    from hkp_pack.rocke_compile import code_object_identity

    identity = codegen_fingerprint.launch_identity(source, "gfx942", "llvm24")
    assert identity == code_object_identity(irs, isa, options)
    assert identity != code_object_identity(irs[:1], isa, options)
    _toy_module(monkeypatch, "toy_merge", "toy_primary")
    swapped = codegen_fingerprint.launch_identity(source, "gfx942", "llvm24")
    assert swapped != identity
    _toy_module(monkeypatch, "toy_primary", "toy_other")
    assert codegen_fingerprint.launch_identity(source, "gfx942", "llvm24") != identity


def test_a_module_whose_kernels_imply_different_options_is_refused(monkeypatch):
    source = _toy_module(
        monkeypatch,
        "toy_primary",
        "toy_merge",
        companion_attrs={"mfma_vgpr_form": True},
    )
    with pytest.raises(ValueError, match="one set of COMGR codegen options"):
        codegen_fingerprint.compile_inputs(source, "gfx942", "llvm24")


def _two_launches(segment_tile=32, reduce_tile=64) -> dict:
    return {
        "id": "k-id",
        "name": "split",
        "metadata": {},
        "sources": {
            "segment": {"kind": "rocke", "spec": {"tile_size": segment_tile}},
            "reduce": {"kind": "rocke", "spec": {"tile_size": reduce_tile}},
        },
    }


def test_the_codegen_fingerprint_covers_every_launch(stub_compile):
    base = _fingerprint(_two_launches())
    assert _fingerprint(_two_launches(segment_tile=16)) != base
    assert _fingerprint(_two_launches(reduce_tile=16)) != base
    rows = codegen_fingerprint.launch_identities(
        [_kdp(_two_launches())], "gfx942", "llvm24"
    )
    assert [(name, launch) for name, launch, _ in rows] == [
        ("split", "reduce"),
        ("split", "segment"),
    ]


def test_the_codegen_fingerprint_ignores_the_split_across_kdps(stub_compile):
    a, b, c = (_kernel(n, spec_tile=t) for n, t in (("a", 1), ("b", 2), ("c", 3)))
    one = _kdp(a, b, c)
    split = [_kdp(a), _kdp(c, b)]
    whole = codegen_fingerprint.codegen_fingerprint(one, "gfx942", "llvm24")
    assert codegen_fingerprint.codegen_fingerprints(split, "gfx942", "llvm24") == whole
    assert (
        codegen_fingerprint.codegen_fingerprints(split[:1], "gfx942", "llvm24") != whole
    )


def test_a_shared_kernel_source_is_built_once(stub_compile, monkeypatch):
    stubbed = codegen_fingerprint.compile_inputs
    built = []

    def counting(source, arch, flavor):
        built.append(source["spec"]["tile_size"])
        return stubbed(source, arch, flavor)

    monkeypatch.setattr(codegen_fingerprint, "compile_inputs", counting)
    rows = codegen_fingerprint.launch_identities(
        [_kdp(_two_launches(16, 16), _kernel("other", spec_tile=16))],
        "gfx942",
        "llvm24",
    )
    assert built == [16]
    assert len(rows) == 3 and len({identity for *_, identity in rows}) == 1


def test_llvm_major_reads_the_flavor():
    assert codegen_fingerprint.llvm_major("llvm24") == 24
    with pytest.raises(ValueError, match="LLVM flavor"):
        codegen_fingerprint.llvm_major("default")


def test_the_codegen_fingerprint_builds_through_the_packer(monkeypatch):
    """The tool builds each kernel with the packer's `build_rocke_kernel`, so a variant
    the packer refuses fails the fingerprint instead of being hashed anyway."""
    codegen_fingerprint._import_paths()
    rocke_compile = pytest.importorskip("hkp_pack.rocke_compile")
    calls = []

    def refuse(source, builder, spec, arch, target):
        calls.append((source, builder, spec, arch, target))
        raise rocke_compile.HkpPackError("refused by the packer")

    monkeypatch.setattr(rocke_compile, "build_rocke_kernel", refuse)
    source = dict(
        _kernel("a", spec_tile=32)["kernel_source"],
        source="kernels/gfx942/attention_tiled_2d.py",
        builder="build_unified_attention_2d_tiled",
    )
    with pytest.raises(rocke_compile.HkpPackError, match="refused by the packer"):
        codegen_fingerprint.kernel_irs(source, "gfx942", "llvm24")
    assert calls == [
        (source["source"], source["builder"], source["spec"], "gfx942", "native")
    ]


# ---------------------------------------------------------------------------
# the shipped rankers: trained on the shipped catalog, bound as configured
# ---------------------------------------------------------------------------


_CODEGEN_MOVED = (
    "their generated code changed under unchanged specs, so the model ranks kernels it "
    "never timed. Mark the record stale with `python3 tools/ranker_records.py "
    "mark-stale`, re-record it if the kernels' instructions are unchanged, or retrain "
    '(README, "Trained rankers and catalog changes").'
)


def _binds_a_ranker(path: Path) -> bool:
    """Whether the config binds a trained ``sort_kernel_catalog`` model for any arch.
    Selecting on the binding, not on ``trained_catalog_sha256``, keeps a binding
    that never recorded its catalog from skipping the gate."""
    engine = yaml.safe_load(path.read_text()).get("engine") or {}
    return bool((engine.get("heuristics") or {}).get("sort_kernel_catalog"))


_SELECTIONS = [
    p
    for p in sorted((_ROOT / "configs").glob("*.yaml"))
    if not p.name.endswith(".engine.yaml") and _binds_a_ranker(p)
]


def _present(kdps: list) -> list:
    """The KDPs of @p kdps this checkout has. Skips only when it has none of them, so a
    gate still checks every KDP that was pulled."""
    present = [k for k in kdps if k.is_file()]
    if not present:
        pytest.skip(f"shipped KDPs not in this checkout (dvc pull): {kdps}")
    return present


def _present_slot_kdps(config, bundle: Path, record: str) -> list:
    """``(slot, arch, kdps)`` for every bound slot's arch in its @p record whose KDPs this
    checkout has all of. Skips only when no arch of any slot can be checked."""
    found, absent = [], []
    for slot in _bound_slots(config):
        for arch in getattr(slot, record):
            kdps = slot_kdps(config, bundle, slot, arch)
            missing = [k for k in kdps if not k.is_file()]
            if missing:
                absent.extend(missing)
            else:
                found.append((slot, arch, kdps))
    if not found:
        pytest.skip(f"shipped KDPs not in this checkout (dvc pull): {absent}")
    return found


@pytest.mark.parametrize("selection_path", _SELECTIONS, ids=lambda p: p.name)
class TestShippedRankers:
    @pytest.fixture
    def config(self, selection_path):
        return load_config(selection_path)

    @pytest.fixture
    def bundle(self, config) -> Path:
        return _DESCRIPTORS / config.authored_subpath

    def test_every_bound_arch_records_its_trained_catalog(self, config):
        """A ranker bound with no recorded catalog cannot be checked against the
        shipped one, so the binding alone requires the fingerprint."""
        bound = config.engine.heuristics["sort_kernel_catalog"]
        recorded = config.engine.trained_catalog_sha256 or {}
        missing = sorted(set(bound) - set(recorded))
        assert not missing, (
            f"{config.engine.name} binds sort_kernel_catalog for {missing} without "
            f"engine.trained_catalog_sha256: record the catalog the models were trained "
            f"on (tools/catalog_fingerprint.py) in both configs."
        )

    def test_trained_on_the_shipped_catalog(self, config, bundle):
        for kdp in _present(engine_kdps(config, bundle)):
            shipped = catalog_fingerprint(json.loads(kdp.read_text()))
            bound = config.engine.heuristics["sort_kernel_catalog"]
            for arch, trained in config.engine.trained_catalog_sha256.items():
                assert shipped == trained, (
                    f"{config.engine.name}'s {arch} ranker(s) {bound[arch]} were trained on "
                    f"catalog {trained}, but {kdp.name} is now {shipped}. "
                    f"The loader would keep using the stale model silently: retrain on the new "
                    f"catalog (hipdnn-uhd skill) and record the new fingerprint "
                    f"(tools/catalog_fingerprint.py), or remove the binding."
                )

    @pytest.mark.allow_skip(
        reason="lowering the shipped kernels needs rocKE importable (numpy) and the "
        "shipped KDP pulled (dvc pull)"
    )
    def test_trained_on_the_shipped_codegen(self, config, bundle):
        pytest.importorskip("numpy", reason="rocKE lowering needs numpy")
        for kdp in _present(engine_kdps(config, bundle)):
            catalog = json.loads(kdp.read_text())
            bound = config.engine.heuristics["sort_kernel_catalog"]
            for arch, trained in config.engine.trained_codegen.items():
                if trained["basis"] == "stale":
                    continue
                shipped = codegen_fingerprint.codegen_fingerprint(
                    catalog, arch, trained["llvm_flavor"]
                )
                assert shipped == trained["sha256"], (
                    f"{config.engine.name}'s {arch} ranker(s) {bound[arch]} were trained on "
                    f"kernels whose {trained['llvm_flavor']} codegen fingerprint is "
                    f"{trained['sha256']}, but {kdp.name}'s kernels now give {shipped}: "
                    f"{_CODEGEN_MOVED}"
                )

    def test_the_shipped_ued_binds_the_configured_ids(self, config, bundle):
        ued = json.loads((bundle / f"{config.engine.slug}.ued.json").read_text())
        bound = config.engine.heuristics["sort_kernel_catalog"]
        assert set(bound) == set(config.engine.trained_catalog_sha256 or {})
        for arch, ids in bound.items():
            assert ued["sort_kernel_catalog"].get(arch) == ids

    def test_each_bound_id_is_installed(self, config, bundle):
        heuristics = bundle / "heuristics"
        if not heuristics.is_dir():
            pytest.skip(
                f"heuristic models not in this checkout (dvc pull): {heuristics}"
            )
        installed = {
            json.loads(p.read_text())["id"]
            for p in heuristics.rglob("heuristic.uhd.json")
        }
        for arch, ids in config.engine.heuristics["sort_kernel_catalog"].items():
            missing = sorted(set(ids) - installed)
            assert not missing, f"{arch}: {missing} bound but not under {heuristics}"


# ---------------------------------------------------------------------------
# the shipped slot rankers (RFC 0021): the same gates, per slot
# ---------------------------------------------------------------------------


def _binds_a_slot_ranker(path: Path) -> bool:
    """Whether any slot of the config binds a trained ``sort_kernel_catalog`` model."""
    slots = yaml.safe_load(path.read_text()).get("slots") or []
    return any(
        (slot.get("heuristics") or {}).get("sort_kernel_catalog") for slot in slots
    )


_SLOT_SELECTIONS = [
    p
    for p in sorted((_ROOT / "configs").glob("*.yaml"))
    if not p.name.endswith(".engine.yaml") and _binds_a_slot_ranker(p)
]


def _bound_slots(config):
    return [s for s in config.slots if s.heuristics.get("sort_kernel_catalog")]


def test_a_slots_kdps_are_its_packs_for_the_arch():
    def pack(name, slot, arch):
        return SimpleNamespace(name=name, slot=slot, arch=arch)

    config = SimpleNamespace(
        packs=[
            pack("main_gfx942", "main", ["gfx942"]),
            pack("main_gfx950", "main", ["gfx950"]),
            pack("main_any", "main", []),
            pack("prep_gfx942", "prep", ["gfx942"]),
        ],
        kdp_stem=lambda p: p.name,
    )
    slot = SimpleNamespace(name="main")
    kdps = slot_kdps(config, Path("b"), slot, "gfx942")
    assert [k.name for k in kdps] == ["main_gfx942.kdp.json", "main_any.kdp.json"]


def test_a_slot_gate_checks_every_arch_whose_kdps_are_pulled(tmp_path):
    """An arch whose KDPs are absent is left out; the others are still checked. Only a
    checkout with none of them skips."""
    config = SimpleNamespace(
        packs=[
            SimpleNamespace(name="main_gfx942", slot="main", arch=["gfx942"]),
            SimpleNamespace(name="main_gfx950", slot="main", arch=["gfx950"]),
        ],
        kdp_stem=lambda p: p.name,
        slots=[
            SimpleNamespace(
                name="main",
                heuristics={"sort_kernel_catalog": {"gfx942": ["a"], "gfx950": ["b"]}},
                trained_codegen={"gfx942": {}, "gfx950": {}},
            )
        ],
    )
    (tmp_path / "artifacts").mkdir()
    with pytest.raises(pytest.skip.Exception):
        _present_slot_kdps(config, tmp_path, "trained_codegen")
    (tmp_path / "artifacts" / "main_gfx950.kdp.json").write_text("{}")
    found = _present_slot_kdps(config, tmp_path, "trained_codegen")
    assert [(arch, [k.name for k in kdps]) for _slot, arch, kdps in found] == [
        ("gfx950", ["main_gfx950.kdp.json"])
    ]


@pytest.mark.parametrize("selection_path", _SLOT_SELECTIONS, ids=lambda p: p.name)
class TestShippedSlotRankers:
    @pytest.fixture
    def config(self, selection_path):
        return load_config(selection_path)

    @pytest.fixture
    def bundle(self, config) -> Path:
        return _DESCRIPTORS / config.authored_subpath

    def test_every_bound_slot_arch_records_its_trained_catalog(self, config):
        for slot in _bound_slots(config):
            bound = slot.heuristics["sort_kernel_catalog"]
            missing = sorted(set(bound) - set(slot.trained_catalog_sha256))
            assert not missing, (
                f"{config.engine.name} slot {slot.name!r} binds sort_kernel_catalog for "
                f"{missing} without slots[{slot.name}].trained_catalog_sha256: record "
                f"the catalog the models were trained on (tools/catalog_fingerprint.py "
                f"over every KDP of the slot on that arch)."
            )

    def test_trained_on_the_shipped_slot_catalog(self, config, bundle):
        for slot, arch, kdps in _present_slot_kdps(
            config, bundle, "trained_catalog_sha256"
        ):
            trained = slot.trained_catalog_sha256[arch]
            shipped = catalog_fingerprints(json.loads(k.read_text()) for k in kdps)
            assert shipped == trained, (
                f"{config.engine.name} slot {slot.name!r} {arch} ranker(s) "
                f"{slot.heuristics['sort_kernel_catalog'][arch]} were trained on "
                f"catalog {trained}, but its KDPs {[k.name for k in kdps]} are now "
                f"{shipped}: retrain on the new catalog (hipdnn-uhd skill) and record "
                f"the new fingerprint, or remove the binding."
            )

    @pytest.mark.allow_skip(
        reason="lowering the shipped kernels needs rocKE importable (numpy) and the "
        "slot's KDPs pulled (dvc pull)"
    )
    def test_trained_on_the_shipped_slot_codegen(self, config, bundle):
        pytest.importorskip("numpy", reason="rocKE lowering needs numpy")
        for slot, arch, kdps in _present_slot_kdps(config, bundle, "trained_codegen"):
            trained = slot.trained_codegen[arch]
            if trained["basis"] == "stale":
                continue
            shipped = codegen_fingerprint.codegen_fingerprints(
                [json.loads(k.read_text()) for k in kdps],
                arch,
                trained["llvm_flavor"],
            )
            assert shipped == trained["sha256"], (
                f"{config.engine.name} slot {slot.name!r} {arch} ranker(s) "
                f"{slot.heuristics['sort_kernel_catalog'][arch]} were trained on "
                f"kernels whose {trained['llvm_flavor']} codegen fingerprint is "
                f"{trained['sha256']}, but its KDPs {[k.name for k in kdps]} now give "
                f"{shipped}: {_CODEGEN_MOVED}"
            )

    def test_the_shipped_ued_binds_the_configured_slot_ids(self, config, bundle):
        ued = json.loads((bundle / f"{config.engine.slug}.ued.json").read_text())
        entries = {entry["name"]: entry for entry in ued["slots"]}
        for slot in _bound_slots(config):
            catalog = entries[slot.name]["sort_kernel_catalog"]
            for arch, ids in slot.heuristics["sort_kernel_catalog"].items():
                assert catalog.get(arch) == ids

    def test_each_bound_slot_id_is_installed(self, config, bundle):
        for slot in _bound_slots(config):
            heuristics = bundle / "heuristics"
            installed_dirs = list(heuristics.glob(f"*/{slot.name}"))
            if not installed_dirs:
                pytest.skip(
                    f"slot {slot.name!r} models not in this checkout (dvc pull): "
                    f"{heuristics}"
                )
            installed = {
                json.loads(p.read_text())["id"]
                for d in installed_dirs
                for p in d.rglob("heuristic.uhd.json")
            }
            for arch, ids in slot.heuristics["sort_kernel_catalog"].items():
                missing = sorted(set(ids) - installed)
                assert not missing, (
                    f"slot {slot.name!r} {arch}: {missing} bound but not under "
                    f"{heuristics}/<ued>/{slot.name}"
                )


@pytest.mark.parametrize(
    "dropped",
    [
        ("trained_codegen",),
        ("trained_catalog_sha256",),
        ("trained_catalog_sha256", "trained_codegen"),
    ],
    ids=["codegen", "catalog", "both"],
)
@pytest.mark.parametrize(
    "selection_path", _SELECTIONS + _SLOT_SELECTIONS, ids=lambda p: p.name
)
def test_a_shipped_rocke_binding_without_its_training_records_does_not_load(
    selection_path, tmp_path, dropped
):
    """Every shipped ranker ranks a rocke catalog, so the loader refuses its binding
    once either record is gone: a ranker cannot ship ungated."""
    raw = yaml.safe_load(selection_path.read_text())
    owners = [raw["engine"], *raw.get("slots", [])]
    bound = [
        o for o in owners if (o.get("heuristics") or {}).get("sort_kernel_catalog")
    ]
    assert bound
    for owner in bound:
        for key in dropped:
            owner.pop(key)
    path = tmp_path / selection_path.name
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    with pytest.raises(ConfigError, match="over a rocke catalog without") as refused:
        load_config(path)
    assert all(key in str(refused.value) for key in dropped)
