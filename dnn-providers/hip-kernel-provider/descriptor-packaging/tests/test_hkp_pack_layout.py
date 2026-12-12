"""Nested-layout behaviour for the single authored source root.

There is exactly ONE source root. Child folders under it scope the content
(a `hip/` tree, a `rocKE/` tree, per-integration folders beneath those), and
each descriptor's authored subpath is preserved verbatim into the staged and
installed trees. Producer selection is per-UKD on `kernel_source.kind`, never
per-folder.

The invariants this file holds: whole-set id validation, descriptor-relative
hip source resolution, path-preserving output, per-arch atomicity, toolchain
provenance, and the refusal of rocKE descriptors by a build without rocKE. The
rocKE producer's half of the layout (hip+rocKE coexistence in one kpack, the
example tree's rocKE subtree) is held in `tests/rocke/test_hkp_pack_layout_rocke.py`.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from pack_helpers import _restem_uuid_ids
from hkp_pack.descriptors import load_flat_input
from hkp_pack.errors import HkpPackError
from hkp_pack.graph_pattern import DEFAULT_OP_SCHEMA_REGISTRY, OP_SCHEMA_REGISTRY_ENV
from hkp_pack.hip_compile import hip_variant_key
from hkp_pack import pipeline
from hkp_pack.pipeline import (
    UNPULLED_RECORD,
    ArchResult,
    _agreement_inputs,
    compile_intermediate,
    offered_engines,
    offered_engines_by_arch,
    shipped_engines,
)
from hkp_pack.provenance_sidecar import PACKED_MARKER
from pack_helpers import (
    ARCH,
    EXAMPLE_ROOT,
    GENERIC_TARGETS,
    GENERIC_TARGETS_JSON,
    PACKAGING,
    ROCKE_ARCH,
    _load_kpack,
    _nest,
    _read,
    _silent,
    read_shipped,
    run_pipeline,
)


def _run(
    source_root,
    tmp_path,
    hip_compiler,
    rocm_kpack_dir,
    arches,
    hip_path=None,
    device_lib_path=None,
    source_label=None,
):
    """Pack one root. Overrides pack_helpers._run with hip_compiler API."""
    return run_pipeline(
        source_root=source_root,
        arches=list(arches),
        out_root=tmp_path / "out",
        hip_compiler=hip_compiler,
        rocm_kpack_dir=rocm_kpack_dir,
        inter_root=tmp_path / "inter",
        hip_path=hip_path,
        device_lib_path=device_lib_path,
        source_label=source_label,
    )


def _rename_ids(folder, stem, new_stem):
    """Re-stem a fixture's files and ids so two copies can coexist in one root."""
    for src in sorted(folder.glob(f"{stem}.*")):
        dst = folder / src.name.replace(f"{stem}.", f"{new_stem}.", 1)
        dst.write_text(
            src.read_text(encoding="utf-8").replace(f"-{stem}", f"-{new_stem}"),
            encoding="utf-8",
        )
        src.unlink()
    _restem_uuid_ids(folder, new_stem)


# --- A. Recursive discovery and rel_dir (quick, compile-free) ---------------
@pytest.mark.quick
def test_discovery_is_recursive(tmp_path, main_fixture):
    # A flat glob finds nothing under a nested tree; the loader must descend.
    root = tmp_path / "root"
    _nest(root, "hip/pointwise", main_fixture)

    flat = load_flat_input(root, GENERIC_TARGETS)
    assert flat.descriptors, "nested descriptors must be discovered"
    for d in flat.descriptors:
        assert d.rel_dir.as_posix() == "hip/pointwise"


@pytest.mark.quick
def test_rel_dir_is_root_relative_parent(tmp_path, main_fixture, empty_arch_fixture):
    root = tmp_path / "root"
    _nest(root, "hip/a", main_fixture)
    _nest(root, "rocKE/b", empty_arch_fixture)

    flat = load_flat_input(root, GENERIC_TARGETS)
    by_rel = {}
    for d in flat.descriptors:
        by_rel.setdefault(d.rel_dir.as_posix(), set()).add(d.path.name)
    assert set(by_rel) == {"hip/a", "rocKE/b"}
    # rel_dir is exactly the parent, relative to the root.
    for d in flat.descriptors:
        assert (root / d.rel_dir / d.path.name) == d.path


@pytest.mark.quick
def test_same_filename_in_two_folders_both_survive(
    tmp_path, main_fixture, empty_arch_fixture
):
    """Two child folders may carry the same filename; distinct rel_dirs keep
    them apart.

    The in-tree ingestor corpus does exactly this with
    kernel_dtype_matches_graph.umd.json.
    """
    root = tmp_path / "root"
    a = _nest(root, "hip/a", empty_arch_fixture)
    b = _nest(root, "hip/b", empty_arch_fixture)
    # Same filenames in both folders, but distinct ids so the whole-set
    # validation is satisfied — filename reuse is the point of the test.
    _rename_ids(b, "solo", "solob")
    for src in sorted(b.glob("solob.*")):
        src.rename(b / src.name.replace("solob.", "solo.", 1))
    assert {p.name for p in a.glob("solo.*")} == {p.name for p in b.glob("solo.*")}

    flat = load_flat_input(root, GENERIC_TARGETS)
    kdp_paths = {(d.rel_dir.as_posix(), d.path.name) for d in flat.kdps()}
    assert ("hip/a", "solo.kdp.json") in kdp_paths
    assert ("hip/b", "solo.kdp.json") in kdp_paths


@pytest.mark.quick
def test_duplicate_id_across_folders_rejected(tmp_path, empty_arch_fixture):
    # Whole-set validation runs over the union of the tree, not per folder:
    # the same id in two child folders is still a duplicate.
    root = tmp_path / "root"
    _nest(root, "hip/a", empty_arch_fixture)
    _nest(root, "hip/b", empty_arch_fixture)

    with pytest.raises(HkpPackError, match="duplicate"):
        load_flat_input(root, GENERIC_TARGETS)


@pytest.mark.quick
def test_kdp_duplicate_json_key_names_the_key_and_the_file(
    tmp_path, empty_arch_fixture
):
    # Stricter than the runtime, which keeps the last occurrence in a KDP. Both
    # values of the duplicated key are valid, so only the duplicate can fail.
    root = tmp_path / "root"
    folder = _nest(root, "hip", empty_arch_fixture)
    kdp = folder / "solo.kdp.json"
    text = kdp.read_text(encoding="utf-8")
    duplicated = text.replace('"name": ', '"name": "Solo pack (first)", "name": ', 1)
    assert duplicated != text
    kdp.write_text(duplicated, encoding="utf-8")

    with pytest.raises(HkpPackError, match="solo.kdp.json has duplicate key 'name'"):
        load_flat_input(root, GENERIC_TARGETS)


@pytest.mark.quick
def test_a_hidden_folder_is_skipped_and_logged(tmp_path, empty_arch_fixture):
    """A dot-prefixed folder is passed over, and every file it holds is named.

    The source root is user-supplied, so a `.git/` or `.venv/` under it must
    not become descriptors. A silent skip would be the same invisible omission
    the verifier exists to prevent, so the log line is part of the behaviour.
    """
    root = tmp_path / "root"
    _nest(root, "hip/a", empty_arch_fixture)
    hidden = _nest(root, ".vendor/b", empty_arch_fixture)
    _rename_ids(hidden, "solo", "vendor")
    logs = []

    flat = load_flat_input(root, GENERIC_TARGETS, log=logs.append)

    assert {d.rel_dir.as_posix() for d in flat.descriptors} == {"hip/a"}
    assert not [d for d in flat.descriptors if d.path.name.startswith("vendor.")]

    skipped = [m for m in logs if m.startswith("skipping hidden path")]
    assert any("vendor.kdp.json" in m for m in skipped), logs
    assert all(".vendor" in m for m in skipped), logs


@pytest.mark.quick
def test_a_non_descriptor_json_is_skipped_and_logged(tmp_path, empty_arch_fixture):
    """A `.json` carrying no type token is passed over, and it is named in the log.

    The source root is user-supplied, so an incidental file like a
    `compile_commands.json` must be tolerated rather than abort the pack. The
    log line is half the behaviour: skipping silently would be the same
    invisible omission the hidden-path case above is logged to prevent.

    Removing either the log call or the skip in `load_flat_input` fails this.
    """
    root = tmp_path / "root"
    _nest(root, "hip/a", empty_arch_fixture)
    incidental = root / "hip" / "a" / "compile_commands.json"
    incidental.write_text("[]", encoding="utf-8")
    logs = []

    flat = load_flat_input(root, GENERIC_TARGETS, log=logs.append)

    assert {d.rel_dir.as_posix() for d in flat.descriptors} == {"hip/a"}
    assert not [d for d in flat.descriptors if d.path.name == incidental.name]

    skipped = [m for m in logs if m.startswith("skipping non-descriptor file")]
    assert any(incidental.name in m for m in skipped), logs


# --- B. Path-preserving output (real compile) -------------------------------
def test_output_mirrors_authored_subpath(
    tmp_path,
    empty_arch_fixture,
    hip_compiler,
    hip_path,
    device_lib_path,
    rocm_kpack_dir,
):
    root = tmp_path / "root"
    _nest(root, "hip/solo_add", empty_arch_fixture)

    _run(
        root,
        tmp_path,
        hip_compiler,
        rocm_kpack_dir,
        [ARCH],
        hip_path=hip_path,
        device_lib_path=device_lib_path,
    )
    out = tmp_path / "out" / ARCH

    # The authored subpath is carried through verbatim...
    assert (out / "hip" / "solo_add" / "solo.kdp.json").is_file()
    # ...and the kpack stays arch-root-relative, one per arch, not per folder.
    assert (out / "kpack" / f"hip_kernel_provider_{ARCH}.kpack").is_file()
    assert not (out / "hip" / "solo_add" / "kpack").exists()


def test_hip_source_resolves_relative_to_its_descriptor(
    tmp_path,
    empty_arch_fixture,
    hip_compiler,
    hip_path,
    device_lib_path,
    rocm_kpack_dir,
):
    """Two folders, same source relpath and build, different .cpp bytes.

    Resolution is descriptor-relative, so each compiles its OWN neighbour file
    and the two ship distinct blobs. Under root-relative resolution both would
    bind to the same file and one kernel would silently ship the other's bytes.
    """
    root = tmp_path / "root"
    a = _nest(root, "hip/a", empty_arch_fixture)
    b = _nest(root, "hip/b", empty_arch_fixture)
    _rename_ids(b, "solo", "solob")

    cpp_b = b / "PointwiseAdd.cpp"
    mutated, n = re.subn(
        r"a\[i\] \+ b\[i\]", "a[i] - b[i]", cpp_b.read_text(encoding="utf-8")
    )
    if n == 0:
        pytest.fail(
            "seed kernel line changed; the byte-difference proof no longer applies"
        )
    cpp_b.write_text(mutated, encoding="utf-8")
    assert (a / "PointwiseAdd.cpp").read_bytes() != cpp_b.read_bytes()

    _run(
        root,
        tmp_path,
        hip_compiler,
        rocm_kpack_dir,
        [ARCH],
        hip_path=hip_path,
        device_lib_path=device_lib_path,
    )
    out = tmp_path / "out" / ARCH
    ukd_a = _read(out / "hip" / "a" / "solo.kdp.json")["kernelDescriptors"][0]
    ukd_b = _read(out / "hip" / "b" / "solob.kdp.json")["kernelDescriptors"][0]
    ks_a, ks_b = ukd_a["kernel_source"], ukd_b["kernel_source"]

    kpack = _load_kpack(rocm_kpack_dir)
    archive = kpack.PackedKernelArchive.read(
        out / "kpack" / f"hip_kernel_provider_{ARCH}.kpack"
    )
    blob_a = bytes(archive.get_kernel(ks_a["toc_key"], ARCH))
    blob_b = bytes(archive.get_kernel(ks_b["toc_key"], ARCH))
    assert blob_a != blob_b, "each descriptor must compile its own neighbour .cpp"
    assert hashlib.sha256(blob_a).hexdigest() == ks_a["sha256"]
    assert hashlib.sha256(blob_b).hexdigest() == ks_b["sha256"]


@pytest.mark.quick
def test_missing_descriptor_local_source_is_an_error(tmp_path, empty_arch_fixture):
    """No root-relative fallback.

    A descriptor naming a source it does not have beside it is an error, even
    when a same-named file exists at the root. Falling back would turn a typo
    into a silent bind to the wrong kernel.
    """
    from hkp_pack.hip_compile import compile_hip_variant

    root = tmp_path / "root"
    child = _nest(root, "hip/a", empty_arch_fixture)
    # Move the .cpp up to the root: root-relative resolution would find it.
    shutil.move(str(child / "PointwiseAdd.cpp"), str(root / "PointwiseAdd.cpp"))

    with pytest.raises(HkpPackError, match="source not found"):
        compile_hip_variant(
            "compiler-not-invoked",
            root,
            "hip/a",
            "PointwiseAdd.cpp",
            {},
            ARCH,
            tmp_path / "co",
        )


@pytest.mark.quick
def test_source_escaping_the_root_is_rejected(tmp_path, empty_arch_fixture):
    from hkp_pack.hip_compile import compile_hip_variant

    root = tmp_path / "root"
    _nest(root, "hip/a", empty_arch_fixture)
    (tmp_path / "outside.cpp").write_text("// not ours\n", encoding="utf-8")

    with pytest.raises(HkpPackError, match="escapes the source root"):
        compile_hip_variant(
            "compiler-not-invoked",
            root,
            "hip/a",
            "../../../outside.cpp",
            {},
            ARCH,
            tmp_path / "co",
        )


def test_variant_key_is_location_independent(
    tmp_path,
    empty_arch_fixture,
    hip_compiler,
    hip_path,
    device_lib_path,
    rocm_kpack_dir,
):
    # The key hashes the ROOT-RELATIVE source path and the build — never the
    # absolute path and never a root ordinal — so the same tree packs to the
    # same toc_key from any build location.
    ks_seed = _read(empty_arch_fixture / "solo.kdp.json")["kernelDescriptors"][0][
        "kernel_source"
    ]
    source = ks_seed["source"]
    build = ks_seed["build"]

    def _pack_from(parent_name):
        parent = tmp_path / parent_name
        parent.mkdir()
        root = parent / "src"
        _nest(root, "hip/solo_add", empty_arch_fixture)
        run_pipeline(
            source_root=root,
            arches=[ARCH],
            out_root=parent / "out",
            hip_compiler=hip_compiler,
            rocm_kpack_dir=rocm_kpack_dir,
            inter_root=parent / "inter",
            hip_path=hip_path,
            device_lib_path=device_lib_path,
        )
        ukd = _read(parent / "out" / ARCH / "hip" / "solo_add" / "solo.kdp.json")[
            "kernelDescriptors"
        ][0]
        return ukd["kernel_source"]["toc_key"]

    tk_first = _pack_from("alpha_parent")
    tk_second = _pack_from("beta_parent_differently_named")
    assert tk_first == tk_second
    # It is the key for the nested path, not the bare filename.
    assert tk_first == hip_variant_key(f"hip/solo_add/{source}", build)
    assert tk_first != hip_variant_key(source, build)


@pytest.mark.quick
def test_flat_layout_keys_on_source_alone(empty_arch_fixture):
    """A flat root keys on `source` alone.

    rel_dir is "." at the root, so hip_source_relpath is the identity on
    `source` and the variant key is the same as it would be with no rel_dir.
    """
    from hkp_pack.hip_compile import hip_source_relpath

    ks = _read(empty_arch_fixture / "solo.kdp.json")["kernelDescriptors"][0][
        "kernel_source"
    ]
    source, build = ks["source"], ks["build"]

    assert hip_source_relpath(".", source) == source
    assert hip_variant_key(hip_source_relpath(".", source), build) == hip_variant_key(
        source, build
    )


# --- C. Child folders sharing one arch's output (real compile) --------------
def test_same_filename_in_two_folders_both_ship(
    tmp_path,
    empty_arch_fixture,
    hip_compiler,
    hip_path,
    device_lib_path,
    rocm_kpack_dir,
):
    """The packed half of the same-filename case: loading keeps both, and so must
    writing the shard. An output keyed on filename alone writes one folder's
    descriptors over the other's and ships a single set without error.
    """
    root = tmp_path / "root"
    _nest(root, "hip/a", empty_arch_fixture)
    b = _nest(root, "hip/b", empty_arch_fixture)
    _rename_ids(b, "solo", "solob")
    for src in sorted(b.glob("solob.*")):
        src.rename(b / src.name.replace("solob.", "solo.", 1))

    _run(
        root,
        tmp_path,
        hip_compiler,
        rocm_kpack_dir,
        [ARCH],
        hip_path=hip_path,
        device_lib_path=device_lib_path,
    )

    out = tmp_path / "out" / ARCH
    authored = sorted(p.name for p in empty_arch_fixture.glob("solo.*.json"))
    for name in authored:
        shipped = [out / "hip" / sub / name for sub in ("a", "b")]
        assert all(p.is_file() for p in shipped), name
        assert len({_read(p)["id"] for p in shipped}) == 2, name


def test_non_hkp_failure_still_leaves_no_partial_tree(
    tmp_path,
    main_fixture,
    hip_compiler,
    hip_path,
    device_lib_path,
    rocm_kpack_dir,
    monkeypatch,
):
    """Staging must protect the output even when no cleanup handler runs.

    run_pipeline's `except HkpPackError` tidies up after an expected failure, so
    it alone makes an in-place write look safe. It does not run for a
    MemoryError, a TypeError from a bug, or a SIGKILL -- and pack_arch creates
    <out>/kpack/ before it validates anything. Only staging-then-rename makes
    the output directory safe against a failure nobody caught, which is the
    actual reason to do it.
    """
    from hkp_pack import pipeline

    root = tmp_path / "root"
    _nest(root, "hip/pointwise", main_fixture)

    def crash(flat, inter, out_arch_dir, *a, **kw):
        # Create the output dir the way pack_arch does, then die in a way
        # run_pipeline does not catch.
        Path(out_arch_dir / "kpack").mkdir(parents=True, exist_ok=True)
        raise RuntimeError("uncaught failure mid-pack")

    monkeypatch.setattr(pipeline, "pack_arch", crash)

    out_root = tmp_path / "out"
    with pytest.raises(RuntimeError, match="uncaught failure"):
        run_pipeline(
            source_root=root,
            arches=[ARCH],
            out_root=out_root,
            hip_compiler=hip_compiler,
            rocm_kpack_dir=rocm_kpack_dir,
            inter_root=tmp_path / "inter",
            hip_path=hip_path,
            device_lib_path=device_lib_path,
        )

    # The shipped path must not exist. A staging directory may survive -- it is
    # never installed, and leaving it aids debugging -- but <out>/<arch> must be
    # absent so install(DIRECTORY ... OPTIONAL) skips the arch entirely.
    assert not (
        out_root / ARCH
    ).exists(), "an uncaught failure left a partial arch tree that install() would ship"


# --- D. Per-arch atomicity and isolation ------------------------------------
def test_failed_arch_leaves_no_partial_tree(
    tmp_path,
    main_fixture,
    hip_compiler,
    hip_path,
    device_lib_path,
    rocm_kpack_dir,
    monkeypatch,
):
    """A failing arch must leave NO directory behind, not an empty one.

    pack_arch creates <out>/kpack/ before it validates anything, so an in-place
    write leaves a present-but-empty arch dir on failure. install(DIRECTORY ...
    OPTIONAL) skips only a MISSING directory, so that partial tree would install
    -- shipping an arch with no kernels in it.
    """
    from hkp_pack import pipeline

    root = tmp_path / "root"
    _nest(root, "hip/pointwise", main_fixture)

    real_pack = pipeline.pack_arch
    calls = {"n": 0}

    def flaky_pack(flat, inter, out_arch_dir, *a, **kw):
        calls["n"] += 1
        if inter.arch == "gfx950":
            # Fail AFTER pack_arch has created its output dir, which is what
            # makes the partial tree possible in the first place.
            Path(out_arch_dir / "kpack").mkdir(parents=True, exist_ok=True)
            raise HkpPackError("induced failure on gfx950")
        return real_pack(flat, inter, out_arch_dir, *a, **kw)

    monkeypatch.setattr(pipeline, "pack_arch", flaky_pack)

    out_root = tmp_path / "out"
    with pytest.raises(HkpPackError, match="gfx950"):
        run_pipeline(
            source_root=root,
            arches=["gfx942", "gfx950"],
            out_root=out_root,
            hip_compiler=hip_compiler,
            rocm_kpack_dir=rocm_kpack_dir,
            inter_root=tmp_path / "inter",
            hip_path=hip_path,
            device_lib_path=device_lib_path,
        )

    # The good arch survived...
    assert (out_root / "gfx942" / "kpack").is_dir()
    assert any((out_root / "gfx942" / "kpack").iterdir())
    # ...and the failed one left nothing at all, not an empty shell.
    assert not (out_root / "gfx950").exists()
    # No staging residue either.
    assert not list(out_root.glob(".*staging"))


def test_failed_arch_removes_its_previous_good_output(
    tmp_path,
    main_fixture,
    hip_compiler,
    hip_path,
    device_lib_path,
    rocm_kpack_dir,
    monkeypatch,
):
    """A re-pack that fails must delete the shard its last good run wrote.

    The partial-tree case above starts from an empty output root, so it holds
    only the staging cleanup: it passes whether or not the failure path removes
    a PRE-EXISTING <out>/<arch>. Pack once to create that shard, then re-pack
    the same arch into the same root with the arch failing. A surviving shard
    would be stale -- built from the previous sources, installed by
    install(DIRECTORY ... OPTIONAL) as though current, and wrong at dispatch.

    Removing the `out_arch_dir` rmtree from run_pipeline's failure path fails
    this and nothing else in the suite.
    """
    from hkp_pack import pipeline

    root = tmp_path / "root"
    _nest(root, "hip/pointwise", main_fixture)
    out_root = tmp_path / "out"

    run_pipeline(
        source_root=root,
        arches=[ARCH],
        out_root=out_root,
        hip_compiler=hip_compiler,
        rocm_kpack_dir=rocm_kpack_dir,
        inter_root=tmp_path / "inter",
        hip_path=hip_path,
        device_lib_path=device_lib_path,
    )
    good_shard = out_root / ARCH
    assert good_shard.is_dir() and any(good_shard.rglob("*.kpack"))

    def always_fail(flat, inter, out_arch_dir, *a, **kw):
        raise HkpPackError(f"induced {inter.arch}")

    monkeypatch.setattr(pipeline, "pack_arch", always_fail)

    with pytest.raises(HkpPackError, match=ARCH):
        run_pipeline(
            source_root=root,
            arches=[ARCH],
            out_root=out_root,
            hip_compiler=hip_compiler,
            rocm_kpack_dir=rocm_kpack_dir,
            inter_root=tmp_path / "inter",
            hip_path=hip_path,
            device_lib_path=device_lib_path,
        )

    assert (
        not good_shard.exists()
    ), "a failed re-pack left the previous run's shard, which install() would ship as current"


def test_failure_names_every_failed_arch(
    tmp_path,
    main_fixture,
    hip_compiler,
    hip_path,
    device_lib_path,
    rocm_kpack_dir,
    monkeypatch,
):
    """Exit non-zero listing which arches failed -- a silent 0 would hide it."""
    from hkp_pack import pipeline

    root = tmp_path / "root"
    _nest(root, "hip/pointwise", main_fixture)

    def always_fail(flat, inter, out_arch_dir, *a, **kw):
        raise HkpPackError(f"induced {inter.arch}")

    monkeypatch.setattr(pipeline, "pack_arch", always_fail)

    with pytest.raises(HkpPackError) as exc:
        run_pipeline(
            source_root=root,
            arches=["gfx942", "gfx950"],
            out_root=tmp_path / "out",
            hip_compiler=hip_compiler,
            rocm_kpack_dir=rocm_kpack_dir,
            inter_root=tmp_path / "inter",
            hip_path=hip_path,
            device_lib_path=device_lib_path,
        )

    message = str(exc.value)
    assert "gfx942" in message and "gfx950" in message


# --- E. The shipped example tree -------------------------------------------
@pytest.mark.quick
def test_example_tree_is_self_consistent():
    """Load-time validation of the committed tree, no toolchain required.

    Catches a broken example on any box, including one with no toolchain, so
    the tree cannot rot silently between full runs.
    """
    flat = load_flat_input(EXAMPLE_ROOT, GENERIC_TARGETS)

    ids = [d.id for d in flat.descriptors]
    assert len(ids) == len(set(ids)), "duplicate descriptor ids in the example"
    # Every KDP committed to the tree loads, from the folder it was authored in.
    rel_dirs = {d.rel_dir.as_posix() for d in flat.kdps()}
    on_disk = {
        p.parent.relative_to(EXAMPLE_ROOT).as_posix()
        for p in EXAMPLE_ROOT.rglob("*.kdp.json")
    }
    assert rel_dirs == on_disk
    assert "hip/pointwise_add" in rel_dirs


def test_example_hip_tree_packs_end_to_end(
    tmp_path,
    hip_compiler,
    hip_path,
    device_lib_path,
    rocm_kpack_dir,
):
    """The example tree's hip subtree must drive the hip producer end to end.

    Packing the real committed tree -- not a fixture -- is what keeps it honest:
    if the example rots, this fails. The subtree is packed from a copy nested at
    its authored subpath, since the whole tree also holds rocKE descriptors.
    """
    root = tmp_path / "root"
    shutil.copytree(EXAMPLE_ROOT / "hip", root / "hip")

    results = _run(
        root,
        tmp_path,
        hip_compiler,
        rocm_kpack_dir,
        [ARCH],
        hip_path=hip_path,
        device_lib_path=device_lib_path,
    )
    assert not results[ARCH].skipped

    out = tmp_path / "out" / ARCH
    kpack = out / "kpack" / f"hip_kernel_provider_{ARCH}.kpack"
    assert kpack.is_file()
    assert kpack.stat().st_size > 0, "an empty kpack is finding 3.9 reappearing"

    # Every authored descriptor ships at its authored subpath, the two UMDs the
    # folder carries included.
    authored = {
        p.relative_to(EXAMPLE_ROOT).as_posix()
        for p in (EXAMPLE_ROOT / "hip").rglob("*.json")
    }
    shipped = {p.relative_to(out).as_posix() for p in out.rglob("*.json")}
    assert authored <= shipped

    kinds = {
        ukd["provenance"]["origin_kind"]
        for kdp in out.rglob("*.kdp.json")
        for ukd in read_shipped(kdp)["kernelDescriptors"]
        if not isinstance(ukd, str)
    }
    assert kinds == {"hip"}


# --- F. Toolchain provenance ------------------------------------------------
def test_provenance_records_the_toolchain_that_built_each_kernel(
    tmp_path,
    main_fixture,
    hip_compiler,
    hip_path,
    device_lib_path,
    rocm_kpack_dir,
):
    """Authored fields say what was asked for; this says what answered.

    Without it two builds of byte-identical descriptors are indistinguishable
    after the fact, even though a compiler change may be the whole difference
    between them. The wheel stamp is supplied so a rocKE field could appear: a
    hip kernel must carry the hip_version record and nothing from the rocKE
    toolchain or the rocKE provenance shape.
    """
    from hkp_pack import toolchain

    stamp = tmp_path / "wheels.sha256"
    stamp.write_text("deadbeefcafe\n", encoding="utf-8")

    run_pipeline(
        source_root=main_fixture,
        arches=[ARCH],
        out_root=tmp_path / "out",
        hip_compiler=hip_compiler,
        rocm_kpack_dir=rocm_kpack_dir,
        inter_root=tmp_path / "inter",
        rocke_wheel_stamp=stamp,
        hip_path=hip_path,
        device_lib_path=device_lib_path,
    )

    expected = toolchain.hip_version(hip_path)
    assert expected, "the hip compiler under test reports no version to record"
    out = tmp_path / "out" / ARCH
    shipped = [
        ukd
        for kdp in out.rglob("*.kdp.json")
        for ukd in read_shipped(kdp)["kernelDescriptors"]
        if not isinstance(ukd, str)
    ] + [read_shipped(p) for p in out.rglob("*.ukd.json")]
    assert shipped
    for ukd in shipped:
        prov = ukd["provenance"]
        assert prov["origin_kind"] == "hip"
        assert prov["hip_version"] == expected, ukd["id"]
        leaked = {
            "comgr_path",
            "comgr_rocm_version",
            "rocke_wheel_sha256",
            "builder",
            "spec",
        } & set(prov)
        assert not leaked, f"{ukd['id']} carries rocKE provenance {sorted(leaked)}"


@pytest.mark.quick
def test_wheel_digest_absent_stamp_is_not_fatal(tmp_path):
    """Provenance is a record, not a gate.

    A hip-only build has no wheel stamp at all; that must degrade to omitting
    the field rather than failing the pack.
    """
    from hkp_pack import toolchain

    toolchain.wheel_digest.cache_clear()
    assert toolchain.wheel_digest(None) is None
    assert toolchain.wheel_digest(tmp_path / "does-not-exist") is None


@pytest.mark.quick
def test_hip_version_probe_is_best_effort():
    from hkp_pack import toolchain

    toolchain.hip_version.cache_clear()
    assert toolchain.hip_version(None) is None
    assert toolchain.hip_version("/nonexistent/path") is None


# --- G. The library field, resolved the way the runtime resolves it ---------
def _resolve_library_like_runtime(descriptor_path, library):
    """Mirror IngestorKernelCode.hpp's `originDirectory / library` join.

    originDirectory is the parent of the descriptor FILE (DescriptorLoader.hpp
    sets it from `path.parent_path()`), and the C++ applies weakly_canonical to
    the join. os.path.normpath is the equivalent for a path that need not exist.
    """
    return Path(os.path.normpath(Path(descriptor_path).parent / library))


def _assert_runtime_would_load(descriptor_path, library, tree_root):
    """Both halves of what the runtime does with `library`, not just one.

    Resolution and CONTAINMENT are separate rules and only the first was checked
    here. That gap is exactly how the packer and the guard shipped mutually
    incompatible behaviour with this suite green: the packer emitted `../..` for
    a nested descriptor, the guard refused anything leaving the descriptor's own
    directory, and a test that only asked "does the file exist" saw nothing wrong.

    So assert what the runtime asserts (IngestorKernelCode.hpp, KPACK branch):
    the join resolves to a real archive, AND it stays inside the descriptor TREE
    -- which is the boundary, not the descriptor's own folder.

    This is still a reimplementation; the authoritative check is the C++
    `TestPackedDescriptorLoad.PackedKernelsSatisfyTheRuntimeContainmentGuard`,
    which reads the loader's own fields. Keeping a Python copy is worth it only
    because it fails at pack time, where the packer's author is looking.
    """
    resolved = _resolve_library_like_runtime(descriptor_path, library)
    assert resolved.is_file(), (
        f"{descriptor_path} declares library={library!r}, which resolves to "
        f"{resolved} -- the runtime would fail to open it"
    )

    root = Path(os.path.normpath(tree_root))
    assert root == resolved or root in resolved.parents, (
        f"{descriptor_path} declares library={library!r}, which resolves to "
        f"{resolved} -- OUTSIDE the descriptor tree {root}. The runtime's "
        f"containment guard refuses this and the kernel never loads."
    )
    return resolved


def test_library_resolves_from_a_nested_descriptor(
    tmp_path,
    main_fixture,
    hip_compiler,
    hip_path,
    device_lib_path,
    rocm_kpack_dir,
):
    """A packed UKD's `library` must resolve against ITS OWN directory.

    The runtime joins originDirectory (the descriptor's parent) with `library`.
    Writing it arch-root-relative works only for a flat layout and silently
    breaks the moment a descriptor nests -- which path preservation made the
    normal case. The archive is written once per arch at the ARCH ROOT, so a
    nested descriptor has to climb back out to reach it.
    """
    root = tmp_path / "root"
    _nest(root, "hip/deep/deeper", main_fixture)

    run_pipeline(
        source_root=root,
        arches=[ARCH],
        out_root=tmp_path / "out",
        hip_compiler=hip_compiler,
        rocm_kpack_dir=rocm_kpack_dir,
        inter_root=tmp_path / "inter",
        hip_path=hip_path,
        device_lib_path=device_lib_path,
    )

    out = tmp_path / "out" / ARCH
    checked = 0
    for kdp in out.rglob("*.kdp.json"):
        for ukd in _read(kdp)["kernelDescriptors"]:
            if isinstance(ukd, str):
                continue
            ks = ukd["kernel_source"]
            if ks.get("kind") != "kpack":
                continue
            _assert_runtime_would_load(kdp, ks["library"], out)
            checked += 1
    assert checked, "no kpack UKD was produced, so nothing was actually asserted"


def test_library_resolves_for_a_flat_descriptor(
    tmp_path,
    empty_arch_fixture,
    hip_compiler,
    hip_path,
    device_lib_path,
    rocm_kpack_dir,
):
    root = tmp_path / "root"
    shutil.copytree(empty_arch_fixture, root)

    run_pipeline(
        source_root=root,
        arches=[ARCH],
        out_root=tmp_path / "out",
        hip_compiler=hip_compiler,
        rocm_kpack_dir=rocm_kpack_dir,
        inter_root=tmp_path / "inter",
        hip_path=hip_path,
        device_lib_path=device_lib_path,
    )

    out = tmp_path / "out" / ARCH
    kdp = out / "solo.kdp.json"
    ks = _read(kdp)["kernelDescriptors"][0]["kernel_source"]
    assert ks["library"] == f"kpack/hip_kernel_provider_{ARCH}.kpack"
    _assert_runtime_would_load(kdp, ks["library"], out)


@pytest.mark.quick
def test_authored_kpack_folder_is_rejected(tmp_path, empty_arch_fixture):
    """`kpack/` is where the archive lands; an authored folder cannot claim it.

    Descriptors placed there would be written into the reserved directory
    alongside the archive. Nothing corrupts today only because the archive is
    written last -- a write-order accident, not a guarantee.
    """
    root = tmp_path / "root"
    _nest(root, "kpack", empty_arch_fixture)

    with pytest.raises(HkpPackError, match="reserved"):
        load_flat_input(root, GENERIC_TARGETS)


@pytest.mark.quick
def test_kpack_folder_rejected_only_at_the_arch_root(tmp_path, empty_arch_fixture):
    # Only the FIRST path segment is reserved: the archive lives at
    # <arch>/kpack/, so hip/kpack/ is a different path and must stay legal.
    root = tmp_path / "root"
    _nest(root, "hip/kpack", empty_arch_fixture)

    flat = load_flat_input(root, GENERIC_TARGETS)
    assert {d.rel_dir.as_posix() for d in flat.kdps()} == {"hip/kpack"}


# --- H. The example tree must satisfy the RUNTIME's schema ------------------
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
RUNTIME_FIXTURE = (
    Path(__file__).resolve().parent.parent.parent
    / "src/engines/kernel_ingestor_engine/test_descriptors/archive_fixture"
)


def _descriptor_files(root):
    return sorted(p for p in Path(root).rglob("*.json"))


@pytest.mark.quick
def test_example_tree_uses_the_runtime_descriptor_version():
    """Every descriptor must be major version 1, which is what the loader reads.

    `DescriptorLoader.hpp` gates each type on a major/minor and this build reads
    major 1 (UKD_VERSION_MAJOR). An earlier version of this tree was authored at
    "0.1" -- copied from tests/fixtures/, which is packer-only test data and
    never passes through the C++ loader -- so the whole tree was unloadable
    while every packer test still passed.
    """
    for path in _descriptor_files(EXAMPLE_ROOT):
        version = _read(path).get("version")
        assert (
            isinstance(version, str) and "." in version
        ), f"{path.name}: missing or malformed version {version!r}"
        assert version.split(".")[0] == "1", (
            f"{path.name}: version {version!r} is not major 1; the loader "
            "rejects it outright"
        )


@pytest.mark.quick
def test_example_tree_ids_are_uuids():
    """Descriptor ids are UUIDs; the loader cross-references packs by them."""
    for path in _descriptor_files(EXAMPLE_ROOT):
        did = _read(path).get("id")
        assert isinstance(did, str) and _UUID_RE.match(
            did
        ), f"{path.name}: id {did!r} is not a UUID"


@pytest.mark.quick
def test_example_tree_field_shape_matches_the_runtime_fixture():
    """Per descriptor type, carry the fields the runtime fixture carries.

    `archive_fixture/` is the tree the C++ integration test actually loads
    and dispatches, so it is the authority on shape. Comparing against it catches
    an example that drops a field the runtime fixture relies on, such as a UDD
    without `dispatch_symbol` or a UMD without `match_symbol`.
    """
    if not RUNTIME_FIXTURE.is_dir():
        pytest.skip(f"runtime fixture not present at {RUNTIME_FIXTURE}")

    def shapes(root):
        out = {}
        for path in _descriptor_files(root):
            kind = path.name.split(".")[-2]
            out.setdefault(kind, set()).update(_read(path).keys())
        return out

    fixture = shapes(RUNTIME_FIXTURE)
    example = shapes(EXAMPLE_ROOT)

    for kind, required in fixture.items():
        if kind not in example:
            # The example need not exercise every descriptor type the fixture
            # does (it has no standalone UKD, for instance).
            continue
        missing = required - example[kind]
        assert not missing, (
            f"example {kind} descriptors omit {sorted(missing)}, which the "
            f"runtime fixture carries -- the loader will not resolve them"
        )


def _named_native_symbols(path, doc):
    """Return the native symbols a descriptor names, read from the naming fields.

    A UED names one only in the `native` arm of `graph_match`, a UMD only in
    `match_symbol`, and a UDD only in `dispatch_symbol`. A `nodes` pattern, a
    `criteria` expression or a declarative launch names none.
    """
    kind = path.name.split(".")[-2]
    if kind == "ued":
        native = (doc.get("graph_match") or {}).get("native")
        return {native} if native else set()
    if kind == "umd":
        return {doc["match_symbol"]} if "match_symbol" in doc else set()
    if kind == "udd":
        return {doc["dispatch_symbol"]} if "dispatch_symbol" in doc else set()
    if kind == "uhd" and doc.get("kind") == "native":
        return {doc["payload"]}
    return set()


@pytest.mark.quick
def test_example_tree_native_symbols_are_registered():
    """Symbols the descriptors name must exist in a compiled native pack.

    A descriptor can only resolve to something the C++ side registered. Naming
    an unregistered symbol produces a tree that packs cleanly and then fails to
    dispatch -- the packer has no way to know the difference.
    """
    packs_dir = (
        Path(__file__).resolve().parent.parent.parent
        / "src/engines/kernel_ingestor_engine/packs"
    )
    if not packs_dir.is_dir():
        pytest.skip(f"native packs not present at {packs_dir}")

    registered = set()
    for cpp in packs_dir.glob("*.cpp"):
        registered.update(re.findall(r'"(hipkernel\.[\w.]+)"', cpp.read_text()))
    assert registered, "no native symbols found; the scan is broken, not the tree"

    named = {}
    for path in _descriptor_files(EXAMPLE_ROOT):
        for symbol in _named_native_symbols(path, _read(path)):
            named.setdefault(symbol, set()).add(path.name)
    # Every example engine uses the native arm, so no UED symbol at all means the
    # walk is broken.
    assert any(
        name.endswith(".ued.json") for names in named.values() for name in names
    ), "no UED names a native graph_match; the walk is broken, not the tree"

    unknown = {
        symbol: sorted(names)
        for symbol, names in named.items()
        if symbol not in registered
    }
    assert not unknown, (
        f"example descriptors name unregistered native symbols {unknown}; "
        f"registered: {sorted(registered)}"
    )


def test_library_resolves_for_a_nested_standalone_ukd(
    tmp_path,
    main_fixture,
    hip_compiler,
    hip_path,
    device_lib_path,
    rocm_kpack_dir,
):
    """The standalone-UKD branch of the library rule.

    A standalone UKD ships as its own file and anchors on its own directory --
    a different code path from an inline UKD, which ships inside its KDP and
    anchors on the KDP's.
    """
    root = tmp_path / "root"
    _nest(root, "hip/deep", main_fixture)

    run_pipeline(
        source_root=root,
        arches=[ARCH],
        out_root=tmp_path / "out",
        hip_compiler=hip_compiler,
        rocm_kpack_dir=rocm_kpack_dir,
        inter_root=tmp_path / "inter",
        hip_path=hip_path,
        device_lib_path=device_lib_path,
    )

    out = tmp_path / "out" / ARCH
    checked = 0
    for ukd_file in out.rglob("*.ukd.json"):
        doc = _read(ukd_file)
        ks = doc.get("kernel_source", {})
        if ks.get("kind") != "kpack":
            continue
        _assert_runtime_would_load(ukd_file, ks["library"], out)
        checked += 1
    assert checked, "no standalone kpack UKD shipped; the test asserted nothing"


def test_standalone_ukd_anchors_on_its_own_dir_not_the_kdps(
    tmp_path,
    main_fixture,
    hip_compiler,
    hip_path,
    device_lib_path,
    rocm_kpack_dir,
):
    """A standalone UKD in a different folder from the KDP that references it.

    Standalone UKDs resolve by global id, not co-location, so the two may live
    apart. Pins both consequences of the rel_dir the UKD is packed with: the
    shipped file keeps its authored subpath, and its `library` resolves from
    that subpath.

    The path assertion is the load-bearing one. rel_dir drives placement and
    depth together, so anchoring on the KDP moves the file and recomputes the
    climb-out to match -- the library still resolves, consistently wrong, and
    only the path reveals it.
    """
    root = tmp_path / "root"
    _nest(root, "hip/packs", main_fixture)

    # Relocate the standalone UKD (and only it) into a sibling subtree.
    ukd_src = root / "hip/packs/pointwise_add_b128.ukd.json"
    assert ukd_src.is_file(), "fixture no longer ships a standalone UKD"
    ukd_dest = root / "hip/kernels/deep/pointwise_add_b128.ukd.json"
    ukd_dest.parent.mkdir(parents=True, exist_ok=True)
    ukd_src.rename(ukd_dest)
    # Its hip source is resolved relative to the descriptor that names it.
    shutil.copy2(
        root / "hip/packs" / _read(ukd_dest)["kernel_source"]["source"],
        ukd_dest.parent,
    )

    run_pipeline(
        source_root=root,
        arches=[ARCH],
        out_root=tmp_path / "out",
        hip_compiler=hip_compiler,
        rocm_kpack_dir=rocm_kpack_dir,
        inter_root=tmp_path / "inter",
        hip_path=hip_path,
        device_lib_path=device_lib_path,
    )

    out = tmp_path / "out" / ARCH
    shipped = out / "hip/kernels/deep/pointwise_add_b128.ukd.json"
    assert shipped.is_file(), (
        "the standalone UKD did not keep its authored subpath; shipped tree holds "
        f"{sorted(p.relative_to(out).as_posix() for p in out.rglob('*.ukd.json'))}"
    )

    ks = _read(shipped)["kernel_source"]
    assert ks["kind"] == "kpack"
    _assert_runtime_would_load(shipped, ks["library"], out)


# A declarative launch in the shape of the conv_fwd pack: one thread per output
# element, three tensor pointers and seven int32 extents.
_DECLARATIVE_LAUNCH = {
    "grid": {
        "x": {
            "ceil_div": [
                {"*": ["$y.dims[0]", "$y.dims[1]", "$y.dims[2]", "$y.dims[3]"]},
                "$kernel.block_size",
            ]
        },
        "y": 1,
        "z": 1,
    },
    "block": {"x": "$kernel.block_size", "y": 1, "z": 1},
    "args_signature": [
        {"name": "x", "kind": "pointer", "source": {"from": "tensor", "ref": "$x"}},
        {"name": "w", "kind": "pointer", "source": {"from": "tensor", "ref": "$w"}},
        {"name": "y", "kind": "pointer", "source": {"from": "tensor", "ref": "$y"}},
        *(
            {
                "name": name,
                "kind": "scalar",
                "type": "i32",
                "source": {"from": "dim", "ref": ref, "axis": axis},
            }
            for name, ref, axis in (
                ("n", "$x", 0),
                ("c", "$x", 1),
                ("h", "$x", 2),
                ("width", "$x", 3),
                ("k", "$w", 0),
                ("r", "$w", 2),
                ("s", "$w", 3),
            )
        ),
    ],
}


def _declarative(**changes):
    """A `mutate` that swaps the native arm for _DECLARATIVE_LAUNCH plus @p changes."""
    return {"dispatch_symbol": None, **_DECLARATIVE_LAUNCH, **changes}


def _without_none(fields):
    """`None` means "delete this key", as it does in a `mutate`."""
    return {key: value for key, value in fields.items() if value is not None}


def _declarative_dim3(key, **axes):
    return _declarative(**{key: _without_none({**_DECLARATIVE_LAUNCH[key], **axes})})


def _declarative_arg(**fields):
    """A `mutate` whose only argument is a scalar `n` with @p fields overriding it."""
    arg = {
        "name": "n",
        "kind": "scalar",
        "type": "i32",
        "source": {"from": "dim", "ref": "$x", "axis": 0},
        **fields,
    }
    return _declarative(args_signature=[_without_none(arg)])


def _declarative_literal(scalar_type, value):
    return _declarative_arg(type=scalar_type, source={"from": "expr", "expr": value})


@pytest.mark.quick
@pytest.mark.parametrize(
    "filename,mutate,expected",
    [
        # The loader's enums. Without the packer-side check each of these packs
        # cleanly and is rejected at load, dropping the matcher, then the pack
        # naming it, then the engine -- at a log level that is off by default.
        ("pointwise.umd.json", {"scope": "Kernel"}, "invalid scope"),
        ("shared.uhd.json", {"adapter": "Native"}, "invalid adapter"),
        (
            "pointwise.kmd.json",
            {"fields": [{"name": "block_size", "type": "integer"}]},
            "invalid type",
        ),
        # Required keys the loader demands.
        ("pointwise.udd.json", {"dispatch_symbol": None}, "exactly one of"),
        # The UDD's two arms (RFC 0017 §6): one of them, and the declarative one
        # holds only what compileLaunch accepts.
        ("pointwise.udd.json", {"grid": {"x": 1, "y": 1, "z": 1}}, "exactly one of"),
        (
            "pointwise.udd.json",
            {"dispatch_symbol": "hipdnn.declarative_launch"},
            "reserved",
        ),
        (
            "pointwise.udd.json",
            {"dispatch_symbol": "hipdnn.declarative_launch.v1"},
            "reserved",
        ),
        ("pointwise.udd.json", _declarative(grids={}), "unknown fields"),
        ("pointwise.udd.json", _declarative(launches=[]), "not supported yet"),
        ("pointwise.udd.json", _declarative(intermediates={}), "not supported yet"),
        ("pointwise.udd.json", _declarative(block=None), "'block'"),
        ("pointwise.udd.json", _declarative(args_signature=None), "'args_signature'"),
        ("pointwise.udd.json", _declarative(args_signature={}), "must be an array"),
        ("pointwise.udd.json", _declarative_dim3("grid", z=None), "'z'"),
        ("pointwise.udd.json", _declarative_dim3("grid", w=1), "unknown fields"),
        # Literals are checked against their rule when the file is read.
        ("pointwise.udd.json", _declarative_dim3("block", x=0), "whole number"),
        ("pointwise.udd.json", _declarative_dim3("block", x=1.5), "whole number"),
        ("pointwise.udd.json", _declarative_dim3("grid", y=2**32), "whole number"),
        ("pointwise.udd.json", _declarative(shared_mem_bytes=-1), "whole number"),
        (
            "pointwise.udd.json",
            _declarative(workspace_bytes=2**53 + 2),
            "whole number",
        ),
        ("pointwise.udd.json", _declarative_literal("i32", 2**31), "whole number"),
        ("pointwise.udd.json", _declarative_literal("u32", -1), "whole number"),
        ("pointwise.udd.json", _declarative_literal("i64", 2**53 + 2), "whole number"),
        ("pointwise.udd.json", _declarative_literal("f32", 1e39), "finite f32"),
        ("pointwise.udd.json", _declarative_literal("i32", True), "not a formula"),
        ("pointwise.udd.json", _declarative_dim3("grid", x="$$x"), "not a formula"),
        ("pointwise.udd.json", _declarative_literal("u32", None), "not a formula"),
        # Argument entries.
        ("pointwise.udd.json", _declarative_arg(name=""), "nonempty string"),
        (
            "pointwise.udd.json",
            _declarative(args_signature=_DECLARATIVE_LAUNCH["args_signature"][:1] * 2),
            "repeats argument name",
        ),
        ("pointwise.udd.json", _declarative_arg(kind="buffer"), "invalid kind"),
        ("pointwise.udd.json", _declarative_arg(type=None), "'type'"),
        ("pointwise.udd.json", _declarative_arg(type="f16"), "invalid type"),
        ("pointwise.udd.json", _declarative_arg(offset=0), "not supported yet"),
        ("pointwise.udd.json", _declarative_arg(source=None), "'source'"),
        (
            "pointwise.udd.json",
            _declarative_arg(kind="pointer", type=None),
            "invalid from 'dim' for a pointer",
        ),
        (
            "pointwise.udd.json",
            _declarative_arg(source={"from": "tensor", "ref": "$x"}),
            "invalid from 'tensor' for a scalar",
        ),
        (
            "pointwise.udd.json",
            _declarative_arg(kind="pointer"),
            "takes no 'type'",
        ),
        (
            "pointwise.udd.json",
            _declarative_arg(kind="workspace", type=None),
            "takes no 'source'",
        ),
        (
            "pointwise.udd.json",
            _declarative_arg(source={"from": "scalar", "ref": "$x"}),
            "not supported yet",
        ),
        (
            "pointwise.udd.json",
            _declarative_arg(source={"from": "attribute", "ref": "$x"}),
            "not supported yet",
        ),
        (
            "pointwise.udd.json",
            _declarative_arg(source={"from": "workspace"}),
            "invalid from 'workspace'",
        ),
        (
            "pointwise.udd.json",
            _declarative_arg(source={"from": "dim", "ref": "x", "axis": 0}),
            "pattern variable",
        ),
        (
            "pointwise.udd.json",
            _declarative_arg(source={"from": "stride", "ref": "$x.dims", "axis": 0}),
            "pattern variable",
        ),
        (
            "pointwise.udd.json",
            _declarative_arg(source={"from": "dim", "ref": "$x", "axis": -1}),
            "non-negative integer",
        ),
        (
            "pointwise.udd.json",
            _declarative_arg(source={"from": "dim", "ref": "$x", "axis": True}),
            "non-negative integer",
        ),
        (
            "pointwise.udd.json",
            _declarative_arg(source={"from": "dim", "ref": "$x"}),
            "'axis'",
        ),
        (
            "pointwise.udd.json",
            _declarative_arg(
                kind="pointer",
                type=None,
                source={"from": "tensor", "ref": "$x", "axis": 0},
            ),
            "unknown fields",
        ),
        ("pointwise.umd.json", {"match_symbol": None}, "exactly one of"),
        (
            "pointwise.umd.json",
            {"criteria": {"==": ["$kernel.block_size", 128]}},
            "exactly one of",
        ),
        # A literal root is constant, so it states no check.
        ("pointwise.umd.json", {"match_symbol": None, "criteria": True}, "literal"),
        ("pointwise.umd.json", {"match_symbol": None, "criteria": "$$x"}, "literal"),
    ],
)
def test_generic_descriptors_are_validated_against_the_loader_schema(
    tmp_path, main_fixture, filename, mutate, expected
):
    """KMD/UMD/UDD/UHD are checked at pack time, not just by the runtime.

    A `None` value in `mutate` means "delete this key".
    """
    root = tmp_path / "root"
    _nest(root, "hip", main_fixture)
    target = root / "hip" / filename
    doc = _read(target)
    for key, value in mutate.items():
        if value is None:
            doc.pop(key, None)
        else:
            doc[key] = value
    target.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    with pytest.raises(HkpPackError, match=expected):
        load_flat_input(root, GENERIC_TARGETS)


@pytest.mark.quick
@pytest.mark.parametrize(
    "criteria", [{"==": ["$kernel.block_size", 128]}, "$kernel.is_supported"]
)
def test_umd_criteria_arm_replaces_match_symbol(tmp_path, main_fixture, criteria):
    """A UMD may state its check as an expression object or a `$`-reference
    instead of a native match_symbol."""
    root = tmp_path / "root"
    _nest(root, "hip", main_fixture)
    target = root / "hip" / "pointwise.umd.json"
    doc = _read(target)
    del doc["match_symbol"]
    doc["criteria"] = criteria
    target.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    load_flat_input(root, GENERIC_TARGETS)


@pytest.mark.quick
@pytest.mark.parametrize(
    "launch",
    [
        pytest.param(_DECLARATIVE_LAUNCH, id="conv_fwd"),
        pytest.param(
            {
                "grid": {"x": 2**32 - 1, "y": 1.0, "z": 1, "x-note": "max grid"},
                "block": {"x": "$kernel.block_size", "y": 1, "z": 1},
                "shared_mem_bytes": 2**32 - 1,
                "workspace_bytes": 2**53,
                "args_signature": [
                    {"name": "ws", "kind": "workspace", "_note": "scratch"},
                    {
                        "name": "stride",
                        "kind": "scalar",
                        "type": "i64",
                        "source": {"from": "stride", "ref": "$_in0", "axis": 3},
                    },
                    *(
                        {
                            "name": f"literal_{scalar_type}",
                            "kind": "scalar",
                            "type": scalar_type,
                            "source": {"from": "expr", "expr": value, "x-why": "edge"},
                        }
                        for scalar_type, value in (
                            ("i32", -(2**31)),
                            ("u32", 2**32 - 1),
                            ("i64", -(2**53)),
                            ("f32", -3.4e38),
                        )
                    ),
                ],
                "x-owner": "packaging tests",
                "provenance": {"tool": "hand-written"},
            },
            id="literal_bounds_and_extension_keys",
        ),
        pytest.param(
            {
                "grid": {"x": 1, "y": 1, "z": 1},
                "block": {"x": 1, "y": 1, "z": 1},
                "args_signature": [],
            },
            id="no_arguments",
        ),
    ],
)
def test_udd_declarative_arm_replaces_dispatch_symbol(tmp_path, main_fixture, launch):
    """A UDD may state its launch as formulas instead of a native dispatch_symbol,
    and every value at the edge of its rule is accepted."""
    root = tmp_path / "root"
    _nest(root, "hip", main_fixture)
    target = root / "hip" / "pointwise.udd.json"
    doc = _read(target)
    del doc["dispatch_symbol"]
    doc.update(launch)
    target.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    load_flat_input(root, GENERIC_TARGETS)


def _empty_arch_pattern_root(tmp_path, empty_arch_fixture, embedded=False):
    """The empty-arch fixture, its UED matching by a `nodes` pattern. An `embedded`
    root compiles nothing, so a full pack never runs the HIP compiler."""
    root = tmp_path / "root"
    folder = _nest(root, "hip", empty_arch_fixture)
    if embedded:
        _make_embedded(folder)
    path = folder / "solo.ued.json"
    document = _read(path)
    document["graph_match"] = {
        "nodes": [
            {
                "kind": "op",
                "id": "pointwise",
                "op": "pointwise",
                "operands": {"in_0": "$input_a", "in_1": "$input_b"},
                "results": {"out_0": "$output"},
            }
        ]
    }
    path.write_text(json.dumps(document), encoding="utf-8")
    return root


# `hkp_pack.py --op-schema-registry ""` must mean "not given", not the current
# directory.
@pytest.mark.quick
def test_an_empty_registry_argument_falls_back_to_the_repo_registry(
    tmp_path, empty_arch_fixture, monkeypatch
):
    root = _empty_arch_pattern_root(tmp_path, empty_arch_fixture)
    monkeypatch.delenv(OP_SCHEMA_REGISTRY_ENV, raising=False)

    load_flat_input(root, GENERIC_TARGETS, op_schema_registry="")


@pytest.mark.quick
def test_an_empty_registry_argument_falls_back_to_the_environment(
    tmp_path, empty_arch_fixture, monkeypatch
):
    root = _empty_arch_pattern_root(tmp_path, empty_arch_fixture)
    missing = tmp_path / "absent" / "op_schema_registry.json"
    monkeypatch.setenv(OP_SCHEMA_REGISTRY_ENV, str(missing))

    with pytest.raises(HkpPackError, match="cannot read op-schema registry") as exc:
        load_flat_input(root, GENERIC_TARGETS, op_schema_registry="")
    assert str(missing) in str(exc.value)


@pytest.mark.quick
def test_ued_publication_body_keeps_extensions(tmp_path, empty_arch_fixture):
    root = tmp_path / "root"
    folder = _nest(root, "hip", empty_arch_fixture)
    path = folder / "solo.ued.json"
    document = _read(path)
    document.update(
        graph_match={
            "native": "hipkernel.pointwise.graph_match",
            "x-producer": {"input_a": "tensor"},
        },
        knobs=[],
        behavior_notes=["runtime_compilation"],
        numerical_notes=["tensor_core"],
        provenance={"producer": "test"},
        _internal=7,
    )
    path.write_text(json.dumps(document), encoding="utf-8")

    flat = load_flat_input(root, GENERIC_TARGETS)
    ued = next(d for d in flat.descriptors if d.path == path)
    assert ued.doc == document


@pytest.mark.quick
@pytest.mark.parametrize("spelling", ["kpack", "KPACK", "Kpack"])
def test_reserved_kpack_folder_is_case_insensitive(
    tmp_path, empty_arch_fixture, spelling
):
    """Every spelling is reserved, because Windows cannot tell them apart.

    On Linux `KPACK/` and `kpack/` are distinct directories and coexist without
    colliding -- verified -- so a case-sensitive check would be correct here.
    But this tree is authored and consumed on Windows too, where they are the
    same directory and the collision returns. Rejecting all spellings keeps the
    rule identical on every platform and costs an author nothing.
    """
    root = tmp_path / "root"
    _nest(root, spelling, empty_arch_fixture)

    with pytest.raises(HkpPackError, match="reserved"):
        load_flat_input(root, GENERIC_TARGETS)


@pytest.mark.quick
def test_example_tree_cross_references_resolve_to_the_right_types():
    """Every id reference must exist AND name the correct descriptor kind.

    A dangling or mistyped reference is worse than a parse error: the tree loads
    and then fails to match, with a diagnostic that points at the runtime rather
    than at the descriptor that lied. Field-shape parity does not catch it.
    """
    by_id = {}
    for path in _descriptor_files(EXAMPLE_ROOT):
        doc = _read(path)
        by_id[doc["id"]] = (path.name.split(".")[-2], path.name)

    def expect(ref, kind, where):
        assert ref in by_id, f"{where}: reference {ref} resolves to nothing"
        actual = by_id[ref][0]
        assert (
            actual == kind
        ), f"{where}: reference {ref} is a .{actual}, expected a .{kind}"

    kdps = 0
    for path in EXAMPLE_ROOT.rglob("*.kdp.json"):
        doc = _read(path)
        for matcher in doc.get("matchers", []):
            expect(matcher, "umd", f"{path.name} matchers")
        expect(doc["engine"], "ued", f"{path.name} engine")
        expect(doc["dispatch"], "udd", f"{path.name} dispatch")
        kdps += 1

    ueds = 0
    for path in EXAMPLE_ROOT.rglob("*.ued.json"):
        doc = _read(path)
        for role in (
            "sort_kernel_catalog",
            "predict_engine",
            "predict_applicable_kernels",
        ):
            for value in doc.get(role, {}).values():
                # The scoring roles take one id or a list of them, one per metric.
                for ref in [value] if isinstance(value, str) else value:
                    expect(ref, "uhd", f"{path.name} {role}")
        expect(doc["metadata"], "kmd", f"{path.name} metadata")
        ueds += 1

    assert kdps and ueds, "no references were checked; the walk is broken"


@pytest.mark.quick
def test_example_tree_metadata_matches_its_kmd_schema():
    """A UKD's metadata keys and types must match what its KMD declares.

    Another failure that loads cleanly and breaks at match time: the loader does
    not reconcile the two, so an undeclared key or a wrong type is silent until
    something tries to select on it.
    """
    schemas = {
        _read(p)["id"]: {f["name"]: f["type"] for f in _read(p).get("fields", [])}
        for p in EXAMPLE_ROOT.rglob("*.kmd.json")
    }
    engines = {
        _read(p)["id"]: _read(p)["metadata"] for p in EXAMPLE_ROOT.rglob("*.ued.json")
    }
    py_type = {"int": int, "string": str, "bool": bool, "float": float}

    checked = 0
    for path in EXAMPLE_ROOT.rglob("*.kdp.json"):
        doc = _read(path)
        schema = schemas[engines[doc["engine"]]]
        for ukd in doc["kernelDescriptors"]:
            if isinstance(ukd, str):
                continue
            for key, value in ukd.get("metadata", {}).items():
                assert (
                    key in schema
                ), f"{path.name}: metadata '{key}' is not declared by its KMD"
                expected = py_type.get(schema[key])
                assert expected is None or isinstance(
                    value, expected
                ), f"{path.name}: metadata '{key}'={value!r} is not {schema[key]}"
                checked += 1
    assert checked, "no metadata was checked; the walk is broken"


@pytest.mark.quick
def test_example_tree_ids_do_not_collide_with_other_shipped_trees():
    """Ids must be unique against every tree that could share a catalog.

    The example tree and any in-tree ingestor set can be loaded into one
    process. A duplicate id across them is a load-time rejection that would look
    like a bug in whichever tree loaded second.

    Each ingestor set is compared against the example only. The two pointwise
    sets share ids with each other by design: one engine, two dialects, two
    discovery roots that never merge.
    """

    def ids(root):
        root = Path(root)
        if not root.is_dir():
            return set()
        out = set()
        for path in root.rglob("*.json"):
            try:
                out.add(_read(path)["id"])
            except (KeyError, json.JSONDecodeError):
                continue
        return out

    provider = EXAMPLE_ROOT.parent.parent.parent
    example = ids(EXAMPLE_ROOT)
    assert len(example) == len(
        list(_descriptor_files(EXAMPLE_ROOT))
    ), "the example tree has duplicate ids within itself"
    descriptors = provider / "src/engines/kernel_ingestor_engine/test_descriptors"
    others = [
        descriptors / "shared/conv_fwd",
        descriptors / "unit/pointwise",
        descriptors / "integration/pointwise",
        descriptors / "archive_fixture",
        descriptors / "multi_launch",
    ]
    assert any(
        ids(other) for other in others
    ), f"no ingestor descriptor ids found under {descriptors}"
    for other in others:
        clash = example & ids(other)
        assert not clash, (
            f"example ids collide with "
            f"{other.relative_to(descriptors).as_posix()}: {sorted(clash)}"
        )


def test_a_model_uhds_artifact_reaches_the_shipped_tree(
    tmp_path,
    main_fixture,
    hip_compiler,
    hip_path,
    device_lib_path,
    rocm_kpack_dir,
):
    """The model a UHD names ships in the arch output, not only the intermediate."""
    root = tmp_path / "root"
    dest = _nest(root, "hip/pointwise", main_fixture)

    # Make the shared UHD a trained one; both UEDs reference it, so it and its
    # sidecar survive pruning.
    (dest / "shared.uhd.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "id": "bb58374f-2972-57b1-a9cb-c358bddef2e5",
                "name": "Shared trained heuristic",
                "adapter": "tree_data",
                "features_signature": ["$kernel.block_size"],
                "features_hash": "sha256:" + "0" * 16,
                "trained_against": {
                    "ued": {
                        "id": "699a8b19-8e34-4f74-86d6-b6495a6483f3",
                        "revision": "1.0",
                    },
                    "kmd": {
                        "id": "799a8b19-8e34-4f74-86d6-b6495a6483f3",
                        "revision": "1.0",
                    },
                    "umd": [],
                },
                "objective": "max",
                "tree_data": {"artifact": "shared_model.bin"},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (dest / "shared_model.bin").write_bytes(b"HGBM-arch")

    _run(
        root,
        tmp_path,
        hip_compiler,
        rocm_kpack_dir,
        [ARCH],
        hip_path=hip_path,
        device_lib_path=device_lib_path,
    )

    shipped = tmp_path / "out" / ARCH / "hip" / "pointwise"
    assert (shipped / "shared.uhd.json").is_file(), "the UHD itself must ship"
    artifact = shipped / "shared_model.bin"
    assert artifact.is_file(), "a shipped UHD must be shipped with the model it names"
    assert artifact.read_bytes() == b"HGBM-arch"


# --- I. The embedded_source kind (quick, compile-free) ----------------------
_EMBEDDED_SOURCE = {
    "kind": "embedded_source",
    "source_file": "kernels/PointwiseAdd.cpp",
    "entry_point": "PointwiseAdd",
}


def _inline_ukd_root(tmp_path, fixture, mutate):
    """Nest `fixture` under one child folder and mutate its inline UKD; the fixture
    carries exactly one, so mutating it puts the whole root on the shape under test.
    """
    root = tmp_path / "root"
    _nest(root, "pointwise", fixture)
    kdp = root / "pointwise" / "solo.kdp.json"
    doc = _read(kdp)
    mutate(doc["kernelDescriptors"][0])
    kdp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return root


def _embedded_source_root(tmp_path, fixture, kernel_source):
    """A root whose one inline UKD carries `kernel_source`."""
    return _inline_ukd_root(
        tmp_path, fixture, lambda ukd: ukd.update(kernel_source=kernel_source)
    )


@pytest.mark.quick
def test_embedded_source_root_loads(tmp_path, empty_arch_fixture):
    """The walk accepts the kind and leaves the block unmodified."""
    root = _embedded_source_root(tmp_path, empty_arch_fixture, dict(_EMBEDDED_SOURCE))

    flat = load_flat_input(root, GENERIC_TARGETS)
    kdps = list(flat.kdps())
    assert len(kdps) == 1
    ukd = kdps[0].doc["kernelDescriptors"][0]
    assert ukd["kernel_source"] == _EMBEDDED_SOURCE


@pytest.mark.quick
@pytest.mark.parametrize("missing", ["source_file", "entry_point"])
def test_embedded_source_requires_source_file_and_entry_point(
    tmp_path, empty_arch_fixture, missing
):
    kernel_source = dict(_EMBEDDED_SOURCE)
    kernel_source.pop(missing)
    root = _embedded_source_root(tmp_path, empty_arch_fixture, kernel_source)

    with pytest.raises(HkpPackError, match=missing):
        load_flat_input(root, GENERIC_TARGETS)


@pytest.mark.quick
def test_unhandled_kind_aborts_the_walk_and_lists_the_accepted_kinds(
    tmp_path, empty_arch_fixture
):
    """A kind no producer handles is an error, and the message names the kinds
    that are handled.

    A misspelling is the common case, so the diagnostic must let an author see
    the intended spelling next to theirs.
    """
    root = _embedded_source_root(
        tmp_path, empty_arch_fixture, dict(_EMBEDDED_SOURCE, kind="embedded_sources")
    )

    with pytest.raises(HkpPackError) as excinfo:
        load_flat_input(root, GENERIC_TARGETS)

    message = str(excinfo.value)
    assert "unsupported kind 'embedded_sources'" in message
    for kind in ("hip", "rocke", "hsaco", "kpack", "embedded_source"):
        assert f"'{kind}'" in message, f"the accepted-kind list omits {kind}"


# A kind the walk accepts but no producer compiles: structurally valid per
# _validate_ukd_fields, and absent from the pass-through set.
_UNPRODUCED_SOURCES = {
    "kpack": {
        "kind": "kpack",
        "library": f"kpack/hip_kernel_provider_{ARCH}.kpack",
        "toc_key": "pointwise_add",
        "symbol": "PointwiseAdd",
        "sha256": "0" * 64,
        "signature": [{"kind": "global_buffer", "size": 8, "offset": 0}],
    },
}


@pytest.mark.quick
@pytest.mark.parametrize("kind", sorted(_UNPRODUCED_SOURCES))
def test_a_kind_no_producer_handles_fails_the_compile(
    tmp_path, empty_arch_fixture, kind
):
    """The compile dispatch refuses a kind it has no arm for.

    The message must NOT carry the accepted-kind list: that list belongs to the
    load-time raise, and matching it here would let this test pass green
    without the walk ever reaching the dispatch.
    """
    root = _embedded_source_root(
        tmp_path, empty_arch_fixture, _UNPRODUCED_SOURCES[kind]
    )
    flat = load_flat_input(root, GENERIC_TARGETS)

    with pytest.raises(HkpPackError) as excinfo:
        compile_intermediate(
            flat, root, ARCH, "compiler-not-invoked", tmp_path / "inter"
        )

    message = str(excinfo.value)
    assert f"kernel_source has unsupported kind '{kind}'" in message
    assert "expected" not in message, message


def _drop_specialization_contract(ukd):
    ukd["provenance"].pop("specialization_contract")


def _embedded_source_without_contract(ukd):
    ukd["kernel_source"] = dict(_EMBEDDED_SOURCE)
    _drop_specialization_contract(ukd)


@pytest.mark.quick
def test_a_passthrough_kind_carries_no_specialization_obligation(
    tmp_path, empty_arch_fixture
):
    """An embedded kernel packs carrying no specialization contract at all: no
    producer runs, so the walk collects neither a consumer record nor an
    observation request and carries the authored kernel_source through, while the
    KDP's engine and KMD still resolve -- so the exemption is the kind's, not a
    missing catalog's.
    """
    root = _inline_ukd_root(
        tmp_path, empty_arch_fixture, _embedded_source_without_contract
    )
    flat = load_flat_input(root, GENERIC_TARGETS)

    assert _agreement_inputs(flat, ARCH) == ({}, {})

    inter = compile_intermediate(
        flat, root, ARCH, "compiler-not-invoked", tmp_path / "inter"
    )
    [entry] = inter.kdps[0].entries
    assert entry.doc["kernel_source"] == _EMBEDDED_SOURCE
    assert inter.variant_co == {}


@pytest.mark.quick
def test_a_compiling_kind_without_a_contract_is_still_refused(
    tmp_path, empty_arch_fixture
):
    """The waiver is scoped to the pass-through kinds and nothing else: the same
    descriptor with the same contract removed, on a kind a producer compiles, stays
    refused before a compiler is reached.
    """
    root = _inline_ukd_root(tmp_path, empty_arch_fixture, _drop_specialization_contract)
    flat = load_flat_input(root, GENERIC_TARGETS)

    with pytest.raises(HkpPackError, match="missing/invalid specialization_contract"):
        compile_intermediate(
            flat, root, ARCH, "compiler-not-invoked", tmp_path / "inter"
        )


@pytest.mark.quick
@pytest.mark.parametrize(
    "source_file",
    ["../shared/PointwiseAdd.cpp", "kernels/../kernels/PointwiseAdd.cpp", ".."],
)
def test_embedded_source_rejects_a_parent_segment(
    tmp_path, empty_arch_fixture, source_file
):
    """source_file is the embedded source's identity and is never normalised.

    Two spellings of one file would take two keys, so the file would be
    embedded twice.
    """
    root = _embedded_source_root(
        tmp_path, empty_arch_fixture, dict(_EMBEDDED_SOURCE, source_file=source_file)
    )

    with pytest.raises(HkpPackError, match=re.escape(source_file)):
        load_flat_input(root, GENERIC_TARGETS)


@pytest.mark.quick
@pytest.mark.parametrize(
    "source_file", ["/etc/PointwiseAdd.cpp", "C:/kernels/PointwiseAdd.cpp"]
)
def test_embedded_source_rejects_an_absolute_path(
    tmp_path, empty_arch_fixture, source_file
):
    """The emitted key must be the same string on every machine.

    An absolute path passes through the key computation unchanged, so it would
    name one machine's filesystem in a shipped descriptor.
    """
    root = _embedded_source_root(
        tmp_path, empty_arch_fixture, dict(_EMBEDDED_SOURCE, source_file=source_file)
    )

    with pytest.raises(HkpPackError, match=re.escape(source_file)):
        load_flat_input(root, GENERIC_TARGETS)


# --- J. Emitting embedded_source through pass-through and pruning -----------
_STANDALONE_ID = "ukd-solo-mul-f32-b64"
_STANDALONE_FILE = "solo_mul.ukd.json"
_STANDALONE_SOURCE = {
    "kind": "embedded_source",
    "source_file": "kernels/PointwiseMul.cpp",
    "entry_point": "PointwiseMul",
}
_GENERICS = (
    "solo.umd.json",
    "solo.ued.json",
    "solo.udd.json",
    "solo.kmd.json",
    "solo.uhd.json",
)
OTHER_ARCH = "gfx90a"
_LABEL = "solo_label"


def _expected_provenance(
    rel_dir,
    kernel_source,
    authored_arch=(),
    label=_LABEL,
    rewritten=("arch",),
):
    provenance = {
        "origin_kind": kernel_source["kind"],
        "source_label": label,
    }
    provenance.update(
        {
            "rel_dir": rel_dir,
            "source_file": kernel_source["source_file"],
            "authored_arch": list(authored_arch),
            "rewritten": list(rewritten),
        }
    )
    return provenance


def _make_embedded(folder, arch=None):
    """Put every kernel in a copied `empty_arch` folder on the embedded kind.

    The KDP keeps one inline UKD and gains a reference to a standalone UKD, so
    both authoring forms travel the pass-through path. `arch` is the authored
    KDP arch list; None authors the wildcard. The kernel sources move into a
    `kernels/` child, which the packer must not carry into a shard.
    """
    kernels = folder / "kernels"
    kernels.mkdir()
    (folder / "PointwiseAdd.cpp").rename(kernels / "PointwiseAdd.cpp")
    (kernels / "PointwiseMul.cpp").write_text("// PointwiseMul\n", encoding="utf-8")

    kdp_path = folder / "solo.kdp.json"
    kdp = _read(kdp_path)
    kdp["arch"] = [] if arch is None else list(arch)
    inline = kdp["kernelDescriptors"][0]
    inline["kernel_source"] = dict(_EMBEDDED_SOURCE)
    kdp["kernelDescriptors"] = [inline, _STANDALONE_ID]
    kdp_path.write_text(json.dumps(kdp, indent=2) + "\n", encoding="utf-8")

    standalone = {
        "version": "0.1",
        "id": _STANDALONE_ID,
        "name": "PointwiseMul f32 block64 (solo)",
        "kernel_source": dict(_STANDALONE_SOURCE),
        "metadata": {"dtype": "FLOAT", "block_size": 64},
        "priority": 0,
    }
    if arch:
        standalone["arch"] = list(arch)
    (folder / _STANDALONE_FILE).write_text(
        json.dumps(standalone, indent=2) + "\n",
        encoding="utf-8",
    )
    return folder


def _embedded_root(tmp_path, fixture, arch=None):
    root = tmp_path / "root"
    _make_embedded(_nest(root, "pointwise", fixture), arch=arch)
    return root


def _add_wildcard_embedded_kdp(folder):
    """A second KDP on the same generics, wildcard arch, one inline UKD."""
    doc = _read(folder / "solo.kdp.json")
    doc["id"] = "kdp-solo-wild"
    doc["name"] = "Solo wildcard pack"
    doc["arch"] = []
    doc["kernelDescriptors"] = [
        {
            "version": "0.1",
            "id": "ukd-solo-wild-add-f32-b64",
            "name": "PointwiseAdd f32 block64 (wild)",
            "kernel_source": dict(_EMBEDDED_SOURCE),
            "metadata": {"dtype": "FLOAT", "block_size": 64},
            "priority": 0,
        }
    ]
    (folder / "solo_wild.kdp.json").write_text(
        json.dumps(doc, indent=2) + "\n", encoding="utf-8"
    )


def _add_sharing_embedded_kdp(folder):
    """A second KDP referencing the same standalone UKD and nothing else."""
    doc = _read(folder / "solo.kdp.json")
    doc["id"] = "kdp-solo-shared"
    doc["name"] = "Solo sharing pack"
    doc["arch"] = []
    doc["kernelDescriptors"] = [_STANDALONE_ID]
    (folder / "solo_shared.kdp.json").write_text(
        json.dumps(doc, indent=2) + "\n", encoding="utf-8"
    )


def _pack_embedded(root, tmp_path, rocm_kpack_dir, arches, log=print, out="out"):
    """Pack a root that compiles nothing, so the compiler must never be invoked."""
    return run_pipeline(
        source_root=root,
        arches=list(arches),
        out_root=tmp_path / out,
        hip_compiler="compiler-not-invoked",
        rocm_kpack_dir=rocm_kpack_dir,
        inter_root=tmp_path / f"inter-{out}",
        source_label=_LABEL,
        log=log,
    )


def test_embedded_source_shard_holds_the_authored_descriptors(
    tmp_path, empty_arch_fixture, rocm_kpack_dir
):
    """The shard carries the authored documents plus this shard's arch.

    The KDP and the standalone UKD are arch-stamped, they keep their authored
    kernel_source, and their provenance records what was authored. The generics
    are byte-identical to their files and carry no provenance.
    """
    root = _embedded_root(tmp_path, empty_arch_fixture)
    authored = root / "pointwise"

    _pack_embedded(root, tmp_path, rocm_kpack_dir, [ARCH])

    shard = tmp_path / "out" / ARCH / "pointwise"
    kdp = read_shipped(shard / "solo.kdp.json")
    assert kdp["arch"] == [ARCH]
    inline = kdp["kernelDescriptors"][0]
    assert inline["arch"] == [ARCH]
    assert inline["kernel_source"] == _EMBEDDED_SOURCE
    assert inline["provenance"] == _expected_provenance("pointwise", _EMBEDDED_SOURCE)
    assert "provenance" not in inline["kernel_source"]
    assert kdp["kernelDescriptors"][1] == _STANDALONE_ID

    standalone = read_shipped(shard / _STANDALONE_FILE)
    assert standalone["arch"] == [ARCH]
    assert standalone["kernel_source"] == _STANDALONE_SOURCE
    assert standalone["provenance"] == _expected_provenance(
        "pointwise", _STANDALONE_SOURCE
    )
    assert "provenance" not in standalone["kernel_source"]

    for name in _GENERICS:
        assert (shard / name).read_bytes() == (authored / name).read_bytes(), name
        assert "provenance" not in _read(shard / name), name

    # The authored KDP keeps the wildcard; only the emitted copy names an arch.
    assert _read(authored / "solo.kdp.json")["arch"] == []


def test_inline_embedded_ukd_is_narrowed_to_the_shard_arch(
    tmp_path, empty_arch_fixture, rocm_kpack_dir
):
    """An inline UKD must not reach past the arch of the KDP that holds it.

    A wildcard KDP admits a wider inline arch list, and the KDP narrows to the
    shard on emission. An inline list left wider makes the loader reject the
    whole KDP, so the emitted inline UKD names this shard alone.
    """
    root = _embedded_root(tmp_path, empty_arch_fixture)
    kdp_path = root / "pointwise" / "solo.kdp.json"
    kdp = _read(kdp_path)
    kdp["kernelDescriptors"][0]["arch"] = [ARCH, OTHER_ARCH]
    kdp_path.write_text(json.dumps(kdp, indent=2) + "\n", encoding="utf-8")

    _pack_embedded(root, tmp_path, rocm_kpack_dir, [ARCH])

    emitted = read_shipped(tmp_path / "out" / ARCH / "pointwise" / "solo.kdp.json")
    assert emitted["arch"] == [ARCH]
    inline = emitted["kernelDescriptors"][0]
    assert inline["arch"] == [ARCH]
    assert inline["kernel_source"] == _EMBEDDED_SOURCE
    assert inline["provenance"]["authored_arch"] == [ARCH, OTHER_ARCH]
    # The authored list is untouched; only the emitted copy is narrowed.
    assert _read(kdp_path)["kernelDescriptors"][0]["arch"] == [ARCH, OTHER_ARCH]


def test_embedded_source_shard_writes_no_archive_and_no_sources(
    tmp_path, empty_arch_fixture, rocm_kpack_dir
):
    root = _embedded_root(tmp_path, empty_arch_fixture)

    results = _pack_embedded(root, tmp_path, rocm_kpack_dir, [ARCH])

    shard = tmp_path / "out" / ARCH
    assert not (shard / "kpack").exists()
    assert not list(shard.rglob("*.kpack"))
    assert results[ARCH].kpack_path is None
    assert not results[ARCH].skipped
    assert not (shard / "pointwise" / "kernels").exists()
    assert not list(shard.rglob("*.cpp"))


def test_embedded_source_generics_are_identical_across_shards(
    tmp_path, empty_arch_fixture, rocm_kpack_dir
):
    """Two copies of a generic that differ poison the catalogue entry.

    The loader deduplicates untagged descriptors by content equality, so every
    shard's copy must be byte-identical to every other shard's.
    """
    root = _embedded_root(tmp_path, empty_arch_fixture)
    authored = root / "pointwise"
    ued_path = authored / "solo.ued.json"
    ued = _read(ued_path)
    # A declarative pattern is validated and shipped byte for byte, like any other
    # generic.
    ued["graph_match"] = {
        "nodes": [
            {
                "kind": "op",
                "id": "pointwise",
                "op": "pointwise",
                "operands": {"in_0": "$input_a", "in_1": "$input_b"},
                "results": {"out_0": "$output"},
            }
        ],
        "x-producer": {"build": "coherent"},
    }
    # Use unusual spacing to catch JSON rewriting.
    ued_path.write_text(json.dumps(ued, indent=4) + "\n\n", encoding="utf-8")

    _pack_embedded(root, tmp_path, rocm_kpack_dir, [ARCH, OTHER_ARCH])

    first = tmp_path / "out" / ARCH / "pointwise"
    second = tmp_path / "out" / OTHER_ARCH / "pointwise"
    for name in _GENERICS:
        data = (authored / name).read_bytes()
        assert (first / name).read_bytes() == data, name
        assert (second / name).read_bytes() == data, name


def test_arch_narrowed_embedded_kdp_is_pruned_from_the_other_shard(
    tmp_path, empty_arch_fixture, rocm_kpack_dir
):
    """An authored arch list narrows which shards an embedded KDP reaches.

    The standalone UKD prunes with the only KDP that references it.
    """
    root = _embedded_root(tmp_path, empty_arch_fixture, arch=[ARCH])
    _add_wildcard_embedded_kdp(root / "pointwise")

    _pack_embedded(root, tmp_path, rocm_kpack_dir, [ARCH, OTHER_ARCH])

    narrowed = tmp_path / "out" / ARCH / "pointwise"
    assert (narrowed / "solo.kdp.json").is_file()
    assert (narrowed / "solo_wild.kdp.json").is_file()
    assert (narrowed / _STANDALONE_FILE).is_file()

    other = tmp_path / "out" / OTHER_ARCH / "pointwise"
    assert (other / "solo_wild.kdp.json").is_file()
    assert not (other / "solo.kdp.json").exists()
    assert not (other / _STANDALONE_FILE).exists()


def test_embedded_only_shard_is_emitted_and_logged(
    tmp_path, empty_arch_fixture, rocm_kpack_dir
):
    """A shard whose surviving KDPs compile nothing is still written."""
    root = _embedded_root(tmp_path, empty_arch_fixture)
    logs = []

    results = _pack_embedded(root, tmp_path, rocm_kpack_dir, [ARCH], log=logs.append)

    assert not results[ARCH].skipped
    assert f"no kernels for {ARCH}, skipping" not in logs
    assert (tmp_path / "out" / ARCH / "pointwise" / "solo.kdp.json").is_file()
    passed_through = [m for m in logs if "emitting kind 'embedded_source'" in m]
    assert len(passed_through) == 2, logs


def test_standalone_passthrough_two_kdps_share_is_emitted_once(
    tmp_path, empty_arch_fixture, rocm_kpack_dir
):
    """A standalone pass-through UKD is processed once per arch, not once per ref.

    Processing it a second time is idempotent -- the same document lands under
    the same key -- so the shard is byte-identical either way and cannot witness
    the difference. The pass-through log line is the only observable, hence the
    count. Listing precedes the process-once check, so both KDPs still name the
    id.
    """
    root = _embedded_root(tmp_path, empty_arch_fixture)
    _add_sharing_embedded_kdp(root / "pointwise")
    logs = []

    _pack_embedded(root, tmp_path, rocm_kpack_dir, [ARCH], log=logs.append)

    emitted = (
        f"standalone UKD {_STANDALONE_FILE}: "
        "emitting kind 'embedded_source' as authored"
    )
    assert logs.count(emitted) == 1, logs

    shard = tmp_path / "out" / ARCH / "pointwise"
    assert [p.name for p in shard.glob("*.ukd.json")] == [_STANDALONE_FILE]
    assert _read(shard / _STANDALONE_FILE)["kernel_source"] == _STANDALONE_SOURCE

    for name in ("solo.kdp.json", "solo_shared.kdp.json"):
        assert _STANDALONE_ID in _read(shard / name)["kernelDescriptors"], name


def test_mixed_hip_and_embedded_source_root_packs_in_one_invocation(
    tmp_path,
    empty_arch_fixture,
    main_fixture,
    hip_compiler,
    hip_path,
    device_lib_path,
    rocm_kpack_dir,
):
    """One invocation over a root holding both dialects.

    The hip half produces an archive and kpack descriptors; the embedded half
    keeps its authored kernel_source.
    """
    root = tmp_path / "root"
    _nest(root, "hip/pointwise", main_fixture)
    _make_embedded(_nest(root, "embedded/pointwise", empty_arch_fixture))

    _run(
        root,
        tmp_path,
        hip_compiler,
        rocm_kpack_dir,
        [ARCH],
        hip_path=hip_path,
        device_lib_path=device_lib_path,
        source_label=_LABEL,
    )

    out = tmp_path / "out" / ARCH
    assert (out / "kpack" / f"hip_kernel_provider_{ARCH}.kpack").is_file()
    hip_kdp = _read(out / "hip" / "pointwise" / "pointwise.kdp.json")
    assert hip_kdp["kernelDescriptors"][0]["kernel_source"]["kind"] == "kpack"

    embedded = out / "embedded" / "pointwise"
    emb_kdp = read_shipped(embedded / "solo.kdp.json")
    assert emb_kdp["kernelDescriptors"][0]["kernel_source"] == _EMBEDDED_SOURCE
    assert emb_kdp["kernelDescriptors"][0]["provenance"]["source_label"] == _LABEL
    assert _read(embedded / _STANDALONE_FILE)["kernel_source"] == _STANDALONE_SOURCE
    assert not (embedded / "kpack").exists()


def test_every_directory_holding_a_packed_descriptor_holds_the_marker(
    tmp_path,
    empty_arch_fixture,
    main_fixture,
    hip_compiler,
    hip_path,
    device_lib_path,
    rocm_kpack_dir,
):
    """A reader takes a descriptor as packed only from the marker in its own
    directory, so the compiled and the pass-through halves both need one, and
    nothing else in the shard carries it."""
    root = tmp_path / "root"
    _nest(root, "hip/pointwise", main_fixture)
    _make_embedded(_nest(root, "embedded/pointwise", empty_arch_fixture))

    _run(
        root,
        tmp_path,
        hip_compiler,
        rocm_kpack_dir,
        [ARCH],
        hip_path=hip_path,
        device_lib_path=device_lib_path,
        source_label=_LABEL,
    )

    out = tmp_path / "out" / ARCH
    holding = {
        path.parent
        for path in out.rglob("*.json")
        if path.name.endswith((".kdp.json", ".ukd.json"))
    }
    assert {out / "hip" / "pointwise", out / "embedded" / "pointwise"} <= holding
    assert {marker.parent for marker in out.rglob(PACKED_MARKER)} == holding


def _embedded_copy(root, sub, fixture, suffix=""):
    """Copy the fixture to `root/sub`, put it on the embedded kind, re-stem it.

    `suffix` re-stems every file name and every id, so two copies of one fixture
    coexist under one root.
    """
    dest = root / sub if sub else root
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(fixture, dest)
    _make_embedded(dest)
    if suffix:
        for path in sorted(dest.glob("*.json")):
            text = path.read_text(encoding="utf-8").replace("solo", f"solo{suffix}")
            renamed = path.with_name(path.name.replace("solo", f"solo{suffix}", 1))
            renamed.write_text(text, encoding="utf-8")
            if renamed != path:
                path.unlink()
        _restem_uuid_ids(dest, f"solo{suffix}")
    return dest


def test_a_field_the_packer_left_alone_is_not_reported_as_rewritten(
    tmp_path, empty_arch_fixture, rocm_kpack_dir
):
    """A descriptor that needed no change says so.

    The block tells a reader what happened on the way here, so it must not
    claim a rewrite the packer did not make.
    """
    root = tmp_path / "root"
    folder = _embedded_copy(root, "", empty_arch_fixture)
    kdp_path = folder / "solo.kdp.json"
    kdp = _read(kdp_path)
    kdp["kernelDescriptors"][0]["arch"] = [ARCH]
    kdp_path.write_text(json.dumps(kdp, indent=2) + "\n", encoding="utf-8")

    _pack_embedded(root, tmp_path, rocm_kpack_dir, [ARCH])

    shipped = read_shipped(tmp_path / "out" / ARCH / "solo.kdp.json")
    inline = shipped["kernelDescriptors"][0]
    assert inline["provenance"]["rewritten"] == []


def test_embedded_source_shards_are_reproducible(
    tmp_path, empty_arch_fixture, rocm_kpack_dir
):
    """Two runs over one source tree write the same bytes, because the
    provenance block carries nothing that varies per invocation.
    """
    root = tmp_path / "root"
    _embedded_copy(root, "", empty_arch_fixture)
    _embedded_copy(root, "deep/child", empty_arch_fixture, suffix="2")

    _pack_embedded(root, tmp_path, rocm_kpack_dir, [ARCH], out="out-first")
    _pack_embedded(root, tmp_path, rocm_kpack_dir, [ARCH], out="out-second")

    first = sorted((tmp_path / "out-first").rglob("*"))
    second = sorted((tmp_path / "out-second").rglob("*"))
    assert [p.relative_to(tmp_path / "out-first") for p in first] == [
        p.relative_to(tmp_path / "out-second") for p in second
    ]
    for left, right in zip(first, second):
        if left.is_file():
            assert left.read_bytes() == right.read_bytes(), left


def test_packing_without_a_source_label_is_refused(
    tmp_path, empty_arch_fixture, rocm_kpack_dir
):
    """Every pass-through descriptor records the build rule that packs it.

    The message names the descriptor, so an author of a hand-run sees which
    document the packer stopped on.
    """
    root = _embedded_root(tmp_path, empty_arch_fixture)

    with pytest.raises(HkpPackError) as excinfo:
        run_pipeline(
            source_root=root,
            arches=[ARCH],
            out_root=tmp_path / "out",
            hip_compiler="compiler-not-invoked",
            rocm_kpack_dir=rocm_kpack_dir,
            inter_root=tmp_path / "inter",
        )

    message = str(excinfo.value)
    assert "source_label is required" in message
    assert "--source-label" in message
    assert "pointwise/kernels/PointwiseAdd.cpp" in message


# --- K. A pack with nothing to pack ------------------------------------------


@pytest.mark.quick
def test_a_root_that_prunes_for_every_arch_packs_nothing_cleanly(
    tmp_path, empty_arch_fixture, rocm_kpack_dir
):
    """Every arch skipping is a root with nothing to pack for this build: no
    error, no shard, and no compile is attempted."""
    root = tmp_path / "root"
    # The fixture's only KDP names gfx942, so neither requested arch keeps it.
    _nest(root, "hip/pointwise", empty_arch_fixture)

    results = _run(
        root, tmp_path, "compiler-not-invoked", rocm_kpack_dir, ["gfx90a", "gfx1100"]
    )

    assert all(r.skipped for r in results.values())
    assert not list((tmp_path / "out").glob("gfx*"))


@pytest.mark.quick
def test_a_shard_that_selected_a_compiling_ukd_but_wrote_no_archive_fails(
    tmp_path, empty_arch_fixture, rocm_kpack_dir, monkeypatch
):
    """A shipped shard whose compiling UKD produced no archive is an error, never a
    silently empty package. The producer is stubbed to write nothing, which is the
    only way to reach this state."""
    root = tmp_path / "root"
    _nest(root, "hip/pointwise", empty_arch_fixture)

    def pack_nothing(flat, inter, staging, *args, **kwargs):
        staging.mkdir(parents=True)
        return ArchResult(arch="gfx942", out_dir=staging, kpack_path=None)

    monkeypatch.setattr(pipeline, "compile_intermediate", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "pack_arch", pack_nothing)

    with pytest.raises(HkpPackError, match="wrote descriptors but no archive"):
        _run(root, tmp_path, "compiler-not-invoked", rocm_kpack_dir, ["gfx942"])


@pytest.mark.quick
def test_a_passthrough_only_root_passes_with_no_archive(
    tmp_path, empty_arch_fixture, rocm_kpack_dir
):
    """Zero archives is the correct outcome for a root that compiles nothing.

    The unit descriptor set is authored exactly this way, so the archive clause
    must stay off a root whose every UKD is a pass-through kind.
    """
    root = _embedded_root(tmp_path, empty_arch_fixture)

    results = _pack_embedded(root, tmp_path, rocm_kpack_dir, [ARCH])

    assert results[ARCH].kpack_path is None
    assert not results[ARCH].skipped
    assert not list((tmp_path / "out").rglob("*.kpack"))


# --- L. The build's filters through the real command line --------------------
def _hkp_pack_cli(root, tmp_path, arch, rocm_kpack_dir, *flags):
    """`tools/hkp_pack.py` as the build launches it. The compiler is a name
    nothing can run: every root here compiles nothing."""
    argv = [
        sys.executable,
        str(PACKAGING / "tools" / "hkp_pack.py"),
        "--source-root",
        str(root),
        "--out-root",
        str(tmp_path / "out"),
        "--arches",
        arch,
        "--hip-compiler",
        "compiler-not-invoked",
        "--generic-targets-json",
        str(GENERIC_TARGETS_JSON),
        "--inter-root",
        str(tmp_path / "inter"),
        "--source-label",
        _LABEL,
        *flags,
    ]
    if rocm_kpack_dir:
        argv += ["--kpack-python-dir", rocm_kpack_dir]
    return subprocess.run(argv, capture_output=True, text=True)


@pytest.mark.quick
def test_the_excluded_folder_flag_keeps_a_family_out_of_the_shipped_tree(
    tmp_path, empty_arch_fixture, rocm_kpack_dir
):
    """`--exclude-folder` is what a build without a family's producer passes: the
    family's descriptors are not shipped, and the same root without the flag ships
    them, so the flag is what kept them out."""
    root = tmp_path / "root"
    _embedded_copy(root, "embedded/pointwise", empty_arch_fixture)
    _embedded_copy(root, "rocKE/pointwise", empty_arch_fixture, suffix="2")

    control = _hkp_pack_cli(root, tmp_path, ARCH, rocm_kpack_dir)
    assert control.returncode == 0, control.stdout + control.stderr
    shipped = tmp_path / "out" / ARCH
    assert (shipped / "embedded").is_dir()
    assert (shipped / "rocKE").is_dir()

    shutil.rmtree(tmp_path / "out")
    result = _hkp_pack_cli(
        root, tmp_path, ARCH, rocm_kpack_dir, "--exclude-folder", "rocKE"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (shipped / "embedded").is_dir()
    assert not (shipped / "rocKE").exists()


_UNPULLED_UHD_ID = "133a8b19-8e34-4f74-86d6-b6495a6483f3"


def _root_with_model(tmp_path, fixture, *, pulled=False):
    """An embedded KDP (so an arch shard ships) beside a model UHD. With `pulled` False
    the model file was never pulled: only its `.dvc` pointer exists."""
    root = _embedded_root(tmp_path, fixture, arch=[ARCH])
    # Bound for ARCH, so the UED reaches the model UHD and it ships when it can.
    ued_path = root / "pointwise" / "solo.ued.json"
    ued = _read(ued_path)
    ued["sort_kernel_catalog"][ARCH] = _UNPULLED_UHD_ID
    ued_path.write_text(json.dumps(ued, indent=2) + "\n", encoding="utf-8")
    folder = root / "rocKE" / "bundle"
    folder.mkdir(parents=True)
    if pulled:
        (folder / "model.bin").write_bytes(b"model")
    else:
        (folder / "model.bin.dvc").write_text("outs:\n- size: 9\n", encoding="utf-8")
    (folder / "heuristic.uhd.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "id": _UNPULLED_UHD_ID,
                "name": "Trained heuristic",
                "adapter": "tree_data",
                "features_signature": ["$kernel.tile_m"],
                "features_hash": "sha256:" + "0" * 16,
                "trained_against": {"selector_revision": "hkp-2026.09"},
                "objective": "max",
                "tree_data": {"artifact": "model.bin"},
            }
        ),
        encoding="utf-8",
    )
    return root


@pytest.mark.quick
def test_the_command_packs_an_unpulled_model_without_it_and_warns(
    tmp_path, empty_arch_fixture, rocm_kpack_dir
):
    root = _root_with_model(tmp_path, empty_arch_fixture)

    result = _hkp_pack_cli(root, tmp_path, ARCH, rocm_kpack_dir)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "warning: not shipping UHD heuristic.uhd.json" in result.stdout
    assert (
        tmp_path / "out" / ARCH / "pointwise"
    ).is_dir(), "the premise: a shard ships"
    assert not list((tmp_path / "out").rglob("model.bin"))
    shipped_uhds = (tmp_path / "out").rglob("*.uhd.json")
    assert [p for p in shipped_uhds if _UNPULLED_UHD_ID in p.read_text()] == []


@pytest.mark.quick
def test_the_command_records_the_unpulled_model_in_the_packed_tree(
    tmp_path, empty_arch_fixture, rocm_kpack_dir
):
    """The record names the UHD the pack left out, with source-relative paths, so a
    census can accept its absence only when the pack did it on purpose."""
    root = _root_with_model(tmp_path, empty_arch_fixture)

    result = _hkp_pack_cli(root, tmp_path, ARCH, rocm_kpack_dir)

    assert result.returncode == 0, result.stdout + result.stderr
    record = tmp_path / "out" / ARCH / UNPULLED_RECORD
    assert json.loads(record.read_text(encoding="utf-8")) == {
        "version": "1.0",
        "unpulled_models": [
            {
                "uhd_id": _UNPULLED_UHD_ID,
                "uhd": "rocKE/bundle/heuristic.uhd.json",
                "pointer": "rocKE/bundle/model.bin.dvc",
            }
        ],
    }
    # Not a `.json`: the loader warns about a .json that names no descriptor type.
    assert record.suffix != ".json"


@pytest.mark.quick
def test_the_command_writes_no_record_when_the_model_is_pulled(
    tmp_path, empty_arch_fixture, rocm_kpack_dir
):
    root = _root_with_model(tmp_path, empty_arch_fixture, pulled=True)

    result = _hkp_pack_cli(root, tmp_path, ARCH, rocm_kpack_dir)

    assert result.returncode == 0, result.stdout + result.stderr
    assert list((tmp_path / "out").rglob("heuristic.uhd.json")), "the UHD ships"
    assert list((tmp_path / "out").rglob("model.bin")), "the model ships"
    assert not list((tmp_path / "out").rglob(UNPULLED_RECORD))


@pytest.mark.quick
def test_the_command_writes_no_record_for_a_root_with_no_model(
    tmp_path, empty_arch_fixture, rocm_kpack_dir
):
    root = _embedded_root(tmp_path, empty_arch_fixture, arch=[ARCH])

    result = _hkp_pack_cli(root, tmp_path, ARCH, rocm_kpack_dir)

    assert result.returncode == 0, result.stdout + result.stderr
    assert (
        tmp_path / "out" / ARCH / "pointwise"
    ).is_dir(), "the premise: a shard ships"
    assert not list((tmp_path / "out").rglob(UNPULLED_RECORD))


@pytest.mark.quick
def test_the_require_dvc_flag_fails_the_command_on_an_unpulled_model(
    tmp_path, empty_arch_fixture, rocm_kpack_dir
):
    root = _root_with_model(tmp_path, empty_arch_fixture)

    result = _hkp_pack_cli(root, tmp_path, ARCH, rocm_kpack_dir, "--require-dvc")

    assert result.returncode != 0
    assert "payload source not found: model.bin" in result.stderr
    assert "dvc pull -r ingestor" in result.stderr
    assert not list((tmp_path / "out").rglob(UNPULLED_RECORD))


@pytest.mark.quick
def test_the_disabled_kind_flag_leaves_a_rocke_only_root_with_nothing_to_pack(
    tmp_path, rocke_fixture, rocm_kpack_dir
):
    """A build with no rocKE producer packs a rocKE-only root as nothing, and says
    so; no compiler or rocke is reached."""
    root = tmp_path / "root"
    _nest(root, "rocKE/attention", rocke_fixture)

    result = _hkp_pack_cli(
        root, tmp_path, ROCKE_ARCH, rocm_kpack_dir, "--disable-kind", "rocke"
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "nothing to pack" in result.stdout
    assert not (tmp_path / "out" / ROCKE_ARCH).exists()


@pytest.mark.quick
def test_a_misspelled_disabled_kind_fails_the_command_naming_it(
    tmp_path, empty_arch_fixture, rocm_kpack_dir
):
    root = tmp_path / "root"
    _embedded_copy(root, "embedded/pointwise", empty_arch_fixture)

    result = _hkp_pack_cli(
        root, tmp_path, ARCH, rocm_kpack_dir, "--disable-kind", "rokce"
    )

    assert result.returncode == 1, result.stdout + result.stderr
    assert "rokce" in result.stderr


@pytest.mark.quick
def test_the_registry_flag_wins_over_the_environment_registry(
    tmp_path, empty_arch_fixture, rocm_kpack_dir, monkeypatch
):
    """`--op-schema-registry` reaches the UED check and wins over
    HKP_OP_SCHEMA_REGISTRY. The pattern's opcode resolves exactly when the flag's
    registry declares it, whatever the environment's registry declares."""
    root = _empty_arch_pattern_root(tmp_path, empty_arch_fixture, embedded=True)
    ops = json.loads(DEFAULT_OP_SCHEMA_REGISTRY.read_text(encoding="utf-8"))["ops"]
    declares = tmp_path / "declares.json"
    declares.write_text(json.dumps({"ops": {"pointwise": ops["pointwise"]}}))
    lacks = tmp_path / "lacks.json"
    lacks.write_text(json.dumps({"ops": {"convolution": ops["convolution"]}}))

    monkeypatch.setenv(OP_SCHEMA_REGISTRY_ENV, str(lacks))
    accepted = _hkp_pack_cli(
        root, tmp_path, ARCH, rocm_kpack_dir, "--op-schema-registry", str(declares)
    )
    assert accepted.returncode == 0, accepted.stdout + accepted.stderr

    shutil.rmtree(tmp_path / "out", ignore_errors=True)
    monkeypatch.setenv(OP_SCHEMA_REGISTRY_ENV, str(declares))
    refused = _hkp_pack_cli(
        root, tmp_path, ARCH, rocm_kpack_dir, "--op-schema-registry", str(lacks)
    )
    assert refused.returncode == 1, refused.stdout + refused.stderr
    assert "opcode 'pointwise' is not in the op-schema registry" in refused.stderr


def _separate_kdps_root(tmp_path, fixture):
    """A hip KDP pinned to ARCH beside a wildcard embedded KDP."""
    root = tmp_path / "root"
    _nest(root, "hip/pointwise", fixture)
    _embedded_copy(root, "embedded/pointwise", fixture, suffix="2")
    return root


def _one_kdp_root(tmp_path, fixture):
    """One wildcard KDP holding embedded UKDs and a hip UKD pinned to ARCH."""
    root = _embedded_root(tmp_path, fixture)
    kdp_path = root / "pointwise" / "solo.kdp.json"
    kdp = _read(kdp_path)
    kdp["kernelDescriptors"].append(
        {
            "version": "0.1",
            "id": "ukd-solo-hip-add-f32-b64",
            "name": "PointwiseAdd f32 block64 (hip)",
            "arch": [ARCH],
            "kernel_source": {
                "kind": "hip",
                "source": "kernels/PointwiseAdd.cpp",
                "entry": "PointwiseAdd",
                "build": {"defines": {"HIP_PLUGIN_POINTWISE_ADD_TYPE": "float"}},
            },
            "metadata": {"dtype": "FLOAT", "block_size": 64},
            "priority": 0,
        }
    )
    kdp_path.write_text(json.dumps(kdp, indent=2) + "\n", encoding="utf-8")
    return root


@pytest.mark.quick
@pytest.mark.parametrize(
    "build_root",
    [_separate_kdps_root, _one_kdp_root],
    ids=["separate-kdps", "one-kdp"],
)
def test_an_arch_pruned_compiling_ukd_beside_a_passthrough_shard_packs_cleanly(
    tmp_path, empty_arch_fixture, rocm_kpack_dir, build_root
):
    """A compiling UKD that prunes out of the one arch packed leaves that arch's
    pass-through shard whole and archive-less: nothing selected there needs a
    producer, so a missing archive is not an error."""
    root = build_root(tmp_path, empty_arch_fixture)

    results = _pack_embedded(root, tmp_path, rocm_kpack_dir, [OTHER_ARCH])

    assert not results[OTHER_ARCH].skipped
    assert results[OTHER_ARCH].kpack_path is None


# --- L. Disabled families and producer kinds (quick, compile-free) -------------
# The rocKE fixture's one UKD, scoped to ROCKE_ARCH, is read here as JSON only: the
# filters have to work in the build without rocKE that they exist for.
_ROCKE_UKD_ID = "ukd-attention-dense-gfx950"
_ROCKE_UKD_FILE = "attention_dense.ukd.json"
_AUTHORING_FORMS = ["inline", "standalone"]


def _add_rocke_ukd(kdp_path, ukd, form):
    """Append `ukd` to a KDP inline, or as a standalone `.ukd.json` beside it that
    the KDP references by id."""
    doc = _read(kdp_path)
    if form == "inline":
        doc["kernelDescriptors"].append(ukd)
    else:
        (kdp_path.parent / _ROCKE_UKD_FILE).write_text(
            json.dumps(ukd, indent=2), encoding="utf-8"
        )
        doc["kernelDescriptors"].append(ukd["id"])
    kdp_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


def _mixed_root(tmp_path, main_fixture, rocke_fixture, form):
    """The hip pointwise KDP carrying the rocKE fixture's UKD, re-scoped to both of
    the KDP's arches so that only the kind filter can remove it."""
    root = tmp_path / "mixed"
    kdp_path = _nest(root, "hip/pointwise", main_fixture) / "pointwise.kdp.json"
    (ukd,) = _read(rocke_fixture / "attention.kdp.json")["kernelDescriptors"]
    ukd["arch"] = [ARCH, ROCKE_ARCH]
    _add_rocke_ukd(kdp_path, ukd, form)
    return root, kdp_path


def _entry_ids(kdp):
    return [e if isinstance(e, str) else e["id"] for e in kdp.doc["kernelDescriptors"]]


@pytest.mark.quick
@pytest.mark.parametrize("form", _AUTHORING_FORMS)
def test_a_disabled_kind_is_pruned_from_its_kdp_and_the_rest_ships(
    tmp_path, main_fixture, rocke_fixture, form
):
    """A UKD of a kind the build has no producer for leaves its KDP, which keeps
    its other entries and still survives every arch they cover."""
    root, kdp_path = _mixed_root(tmp_path, main_fixture, rocke_fixture, form)

    enabled = load_flat_input(root, GENERIC_TARGETS, log=_silent)
    (kdp,) = [k for k in enabled.kdps() if k.path == kdp_path]
    assert _ROCKE_UKD_ID in _entry_ids(kdp), "the premise: rocKE UKD selected"

    logs = []
    flat = load_flat_input(
        root, GENERIC_TARGETS, log=logs.append, disabled_kinds=("rocke",)
    )
    assert any("pointwise.kdp.json" in m and "rocke" in m for m in logs)
    if form == "standalone":
        assert any(_ROCKE_UKD_ID in m and "rocke" in m for m in logs)
    (kdp,) = [k for k in flat.kdps() if k.path == kdp_path]
    assert _ROCKE_UKD_ID not in _entry_ids(kdp)
    assert _entry_ids(kdp), "the hip entries stay"
    assert _ROCKE_UKD_ID not in flat.ukd_by_id()
    arches = [ARCH, ROCKE_ARCH]
    assert shipped_engines(flat, arches) == shipped_engines(enabled, arches)
    assert all(
        "test_fixture:pointwise" in e for e in shipped_engines(flat, arches).values()
    )


@pytest.mark.quick
@pytest.mark.parametrize("form", _AUTHORING_FORMS)
def test_a_kdp_left_with_no_enabled_kind_does_not_ship(
    tmp_path, rocke_fixture, rocm_kpack_dir, form
):
    """A rocKE-only root has nothing to pack without rocKE: it ships no engine,
    and a pack of it skips cleanly without reaching any producer."""
    root = tmp_path / "root"
    kdp_path = _nest(root, "attention", rocke_fixture) / "attention.kdp.json"
    doc = _read(kdp_path)
    (ukd,) = doc["kernelDescriptors"]
    doc["kernelDescriptors"] = []
    kdp_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    _add_rocke_ukd(kdp_path, ukd, form)

    assert shipped_engines(
        load_flat_input(root, GENERIC_TARGETS, log=_silent), [ROCKE_ARCH]
    ) == {ROCKE_ARCH: ["test_fixture:attention"]}, "the premise: it ships with rocKE"
    flat = load_flat_input(
        root, GENERIC_TARGETS, log=_silent, disabled_kinds=("rocke",)
    )
    assert shipped_engines(flat, [ROCKE_ARCH]) == {ROCKE_ARCH: []}

    results = run_pipeline(
        source_root=root,
        arches=[ROCKE_ARCH],
        out_root=tmp_path / "out",
        hip_compiler="compiler-not-invoked",
        rocm_kpack_dir=rocm_kpack_dir,
        inter_root=tmp_path / "inter",
        disabled_kinds=("rocke",),
    )
    assert results[ROCKE_ARCH].skipped


@pytest.mark.quick
def test_an_excluded_folder_is_never_read(tmp_path, main_fixture):
    """A disabled family's folder is not content: even a descriptor that would
    fail validation there is not loaded. Only a top-level child is a family."""
    root = tmp_path / "root"
    _nest(root, "hip/pointwise", main_fixture)
    for family in (root / "rocKE", root / "hip" / "rocKE"):
        family.mkdir(parents=True)
        (family / "broken.kdp.json").write_text("{", encoding="utf-8")

    with pytest.raises(HkpPackError, match="malformed"):
        load_flat_input(root, GENERIC_TARGETS, log=_silent)
    with pytest.raises(HkpPackError, match="malformed"):
        load_flat_input(root, GENERIC_TARGETS, log=_silent, exclude_folders=("rocKE",))
    (root / "hip" / "rocKE" / "broken.kdp.json").unlink()
    flat = load_flat_input(
        root, GENERIC_TARGETS, log=_silent, exclude_folders=("rocKE",)
    )
    assert not any("rocKE" in k.path.parts for k in flat.kdps())
    assert flat.kdps()


@pytest.mark.quick
def test_an_excluded_bundle_path_is_never_read(tmp_path, main_fixture):
    """A `/`-separated entry excludes one bundle (a bundle whose DVC outputs were
    not pulled, so what git holds of it may name a missing descriptor), matched
    case-insensitively; a sibling that merely shares its name as a prefix is still
    read."""
    root = tmp_path / "root"
    _nest(root, "hip/pointwise", main_fixture)
    for bundle in ("unpulled", "unpulled2"):
        folder = root / "rocKE" / bundle
        folder.mkdir(parents=True)
        (folder / "broken.kdp.json").write_text("{", encoding="utf-8")

    with pytest.raises(HkpPackError, match="malformed"):
        load_flat_input(
            root, GENERIC_TARGETS, log=_silent, exclude_folders=("rocKE/unpulled",)
        )
    (root / "rocKE" / "unpulled2" / "broken.kdp.json").unlink()
    logged = []
    flat = load_flat_input(
        root, GENERIC_TARGETS, log=logged.append, exclude_folders=("rocke/UNPULLED/",)
    )
    assert flat.kdps()
    assert "excluding folder rocKE/unpulled/" in logged


@pytest.mark.quick
def test_disabling_an_unknown_kind_is_an_error(tmp_path, main_fixture):
    """A misspelled kind in the build's filter must not silently disable nothing."""
    root = tmp_path / "root"
    _nest(root, "hip/pointwise", main_fixture)
    with pytest.raises(HkpPackError, match="unknown kernel_source kind"):
        load_flat_input(root, GENERIC_TARGETS, log=_silent, disabled_kinds=("rokce",))


def _wildcard_solo(tmp_path, empty_arch_fixture, entry_arch):
    """A copy of `empty_arch` whose KDP is a wildcard and whose inline entry is
    scoped to `entry_arch` (a wildcard when None)."""
    root = tmp_path / "wildcard"
    shutil.copytree(empty_arch_fixture, root)
    kdp_path = root / "solo.kdp.json"
    doc = _read(kdp_path)
    doc["arch"] = []
    for entry in doc["kernelDescriptors"]:
        entry.pop("arch", None)
        if entry_arch is not None:
            entry["arch"] = entry_arch
    kdp_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return root


@pytest.mark.quick
@pytest.mark.parametrize(
    "root_kind", ["rocke", "all-wildcard", "wildcard-kdp-pinned-ukd"]
)
def test_offered_engines_ignores_the_build_arches_but_honours_the_filters(
    tmp_path, rocke_fixture, empty_arch_fixture, root_kind
):
    """What a root offers does not depend on the arches a build packs, so a
    host-side gate reading it is the same for every `GPU_TARGETS`; the family and
    kind filters still remove what they disable."""
    if root_kind == "rocke":
        root = tmp_path / "root"
        shutil.copytree(rocke_fixture, root)
        flat = load_flat_input(root, GENERIC_TARGETS, log=_silent)
        assert "test_fixture:attention" in offered_engines(flat)
        assert (
            "test_fixture:attention" not in shipped_engines(flat, ["gfx90a"])["gfx90a"]
        )

        flat = load_flat_input(
            root, GENERIC_TARGETS, log=_silent, disabled_kinds=("rocke",)
        )
        assert offered_engines(flat) == []

        fam = tmp_path / "fam"
        _nest(fam, "rocKE", rocke_fixture)
        flat = load_flat_input(
            fam, GENERIC_TARGETS, log=_silent, exclude_folders=("rocKE",)
        )
        assert offered_engines(flat) == []
        return

    entry_arch = None if root_kind == "all-wildcard" else [ROCKE_ARCH]
    root = _wildcard_solo(tmp_path, empty_arch_fixture, entry_arch)
    assert offered_engines(load_flat_input(root, GENERIC_TARGETS, log=_silent)) == [
        "test_fixture:solo"
    ]


@pytest.mark.quick
def test_offered_engines_by_arch_is_each_shards_answer_for_every_named_arch(
    tmp_path, rocke_fixture
):
    """A test binary built once for every target reads this table, so each entry must be
    what a build packing that arch would ship, whatever arches this build packs, and the
    filters still apply."""
    root = tmp_path / "root"
    shutil.copytree(rocke_fixture, root)
    flat = load_flat_input(root, GENERIC_TARGETS, log=_silent)
    by_arch = offered_engines_by_arch(flat)
    members = {m for g in GENERIC_TARGETS.names() for m in GENERIC_TARGETS.members(g)}
    assert ROCKE_ARCH in by_arch and members <= by_arch.keys()
    for arch in by_arch:
        assert by_arch[arch] == shipped_engines(flat, [arch])[arch], arch
    assert by_arch[ROCKE_ARCH] == ["test_fixture:attention"]

    disabled = load_flat_input(
        root, GENERIC_TARGETS, log=_silent, disabled_kinds=("rocke",)
    )
    assert not any(offered_engines_by_arch(disabled).values())
