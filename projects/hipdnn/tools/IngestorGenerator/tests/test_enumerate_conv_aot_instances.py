# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests for tools/enumerate_conv_aot_instances.py (no compile, no GPU)."""

import collections
import dataclasses
import itertools
import json
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy", reason="the rocKE builders need numpy")

_TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(_TOOLS))

import enumerate_conv_aot_instances as tool  # noqa: E402
import launch_surface  # noqa: E402

_REPO = launch_surface.find_repo_root(_TOOLS)
_ROCKE = _REPO / "dnn-providers" / "hip-kernel-provider" / "rocke"
_CONFIGS = Path(__file__).resolve().parent.parent / "configs"
#: Every architecture with a forward engine, and its committed lists.
_ARCHES = ("gfx950", "gfx942")
#: An architecture with no forward engine.
_NO_ENGINE_ARCH = "gfx90a"


@pytest.fixture(scope="module", autouse=True)
def _rocke_on_path():
    """Bind rocKE for this module only: test_dispatch_parity asserts what a provider
    root ADDS to sys.path, so a binding left behind at collection would hide it."""
    before = list(sys.path)
    tool._bind_rocke(_ROCKE)
    yield
    sys.path[:] = before


def _identity(**knobs):
    from kernels.conv.kernel_identity import KernelIdentity

    fields = dict(
        arch="gfx950",
        direction="fwd",
        algorithm="implicit_gemm",
        dtype_a="fp16",
        dtype_b="fp16",
        dtype_d="fp16",
        tile_m=64,
        tile_n=64,
        tile_k=64,
        warp_m=2,
        warp_n=2,
        warp_tile_m=32,
        warp_tile_n=32,
        warp_tile_k=16,
        pipeline="mem",
        epilogue="cshuffle",
        wave_size=64,
        vector_size_a=8,
        vector_size_b=8,
        vector_size_c=8,
        grouped=True,
        llvm_flavor="llvm22",
    )
    fields.update(knobs)
    return KernelIdentity(**fields).to_dict()


@pytest.fixture(scope="module")
def synthetic_grid():
    """Knob combinations on one geometry, each a valid identity of the forward grid."""
    grid = []
    for pipeline, vab, vc, (unroll, dma) in itertools.product(
        ("mem", "compv3", "compv4"),
        (1, 2, 4, 8),
        (1, 2, 4, 8),
        ((False, False), (True, False)),
    ):
        grid.append(
            _identity(
                pipeline=pipeline,
                vector_size_a=vab,
                vector_size_b=vab,
                vector_size_c=vc,
                unroll_k=unroll,
                async_dma=dma,
            )
        )
    return grid


def _label(identity):
    from kernels.conv.kernel_identity import KernelIdentity

    return KernelIdentity.from_dict(identity).label()


@pytest.fixture(scope="module")
def catalog():
    """The committed gfx950 catalog's identities: every one rocKE's gfx950 forward
    dispatcher lists."""
    return tool.read_dispatcher_instances(_ROCKE)


def _packaged(identities, arch):
    """``identities`` minus ``arch``'s committed :func:`tool.excludes_path`: what the pack
    actually ships, the same filtering :func:`tool.main` applies."""
    excludes = tool.read_excludes(tool.excludes_path(arch))
    return [i for i in identities if tool.identity_label(i) not in excludes]


@pytest.fixture(scope="module")
def packaged_catalog(catalog):
    """``catalog`` as the gfx950 pack ships it (:func:`_packaged`)."""
    return _packaged(catalog, "gfx950")


@pytest.fixture(scope="module", params=_ARCHES)
def arch_catalog(request):
    """``(arch, identities)``: every identity rocKE's forward dispatcher of each
    architecture lists."""
    return request.param, tool.read_dispatcher_instances(_ROCKE, request.param)


def _by_dtype(identities):
    by_dtype = collections.defaultdict(list)
    for identity in identities:
        by_dtype[identity["dtype_a"]].append(identity)
    return by_dtype


def _without_dtype(identity):
    return tuple(
        sorted((k, v) for k, v in identity.items() if not k.startswith("dtype_"))
    )


def test_the_catalog_lists_44_kernels_per_dtype_the_same_in_both(packaged_catalog):
    """13 implicit-GEMM and 31 direct kernels per dtype, and the two dtypes list the
    same kernels."""
    by_dtype = _by_dtype(packaged_catalog)
    assert sorted(by_dtype) == sorted(tool.DTYPES)
    for identities in by_dtype.values():
        families = collections.Counter(
            i["algorithm"] == "implicit_gemm" for i in identities
        )
        assert families == {True: 13, False: 31}

    assert sorted(map(_without_dtype, by_dtype["fp16"])) == sorted(
        map(_without_dtype, by_dtype["bf16"])
    )


def test_the_gfx942_catalog_lists_161_fp16_kernels_and_175_bf16_ones():
    """fp16: 64 implicit-GEMM kernels, 8 of them group-merged, and 97 direct ones, 18
    of them split-C non-grouped. bf16 lists the same kernels plus 5 implicit-GEMM and 9
    direct non-grouped ones with narrower swizzle groups."""
    by_dtype = _by_dtype(
        _packaged(tool.read_dispatcher_instances(_ROCKE, "gfx942"), "gfx942")
    )
    assert sorted(by_dtype) == sorted(tool.DTYPES)
    fp16 = set(map(_without_dtype, by_dtype["fp16"]))
    bf16 = set(map(_without_dtype, by_dtype["bf16"]))
    assert fp16 <= bf16
    assert len(bf16 - fp16) == 14
    per_dtype = {
        ("implicit_gemm", True): 8,
        ("implicit_gemm", False): 56,
        ("direct_nongrouped", False): 32,
        ("direct_depthwise_tiled", False): 38,
        ("direct_grouped_halo", False): 14,
        ("direct_grouped", False): 3,
        ("direct_depthwise", False): 6,
        ("direct_depthwise_col", False): 2,
        ("direct_depthwise_spatial", False): 2,
    }
    bf16_extra = {("implicit_gemm", False): 5, ("direct_nongrouped", False): 9}
    expected = {
        "fp16": per_dtype,
        "bf16": {k: v + bf16_extra.get(k, 0) for k, v in per_dtype.items()},
    }
    merged_degrees = {"fp16": {4: 1, 8: 5, 16: 2}, "bf16": {4: 1, 8: 5, 16: 2}}
    split_c = {"fp16": 18, "bf16": 18}
    for dtype, identities in by_dtype.items():
        assert {i["arch"] for i in identities} == {"gfx942"}
        kinds = collections.Counter(
            (i["algorithm"], i.get("group_merge", 1) > 1) for i in identities
        )
        assert kinds == expected[dtype], dtype
        merged = collections.Counter(
            i["group_merge"] for i in identities if i.get("group_merge", 1) > 1
        )
        assert merged == merged_degrees[dtype], dtype
        split = collections.Counter(
            i["algorithm"]
            for i in identities
            if json.loads(i.get("knobs") or "{}").get("split_c", 1) > 1
        )
        assert split == {"direct_nongrouped": split_c[dtype]}, dtype


def test_every_catalog_entry_is_a_forward_sweep_identity(arch_catalog, monkeypatch):
    """Each entry is a forward identity of its architecture's implicit-GEMM AOT grid
    or of its direct grid."""
    arch, catalog = arch_catalog
    flavor = catalog[0]["llvm_flavor"]
    monkeypatch.setenv("ROCKE_LLVM_FLAVOR", flavor)
    jobs = min(16, os.cpu_count() or 1)
    for dtype in tool.DTYPES:
        swept = tool.sweep_hashes(dtype, jobs, arch)
        listed = [i for i in catalog if i["dtype_a"] == dtype]
        assert all(tool.stable_hash(i) in swept for i in listed), dtype


def test_every_catalog_entry_converts(arch_catalog):
    """The packaged launch runs every listed kernel: the converter refuses none, and
    each converts to an instance of its architecture's engine."""
    import make_conv_aot_config

    arch, catalog = arch_catalog
    assert tool.validate(catalog, min(16, os.cpu_count() or 1)) == []
    for identity in catalog:
        spec, _ = make_conv_aot_config.instance_spec(identity)
        assert spec.TARGET.arch == arch
        assert spec.is_direct == (identity["algorithm"] != "implicit_gemm")


def test_read_labels_skips_comments_and_blank_lines(tmp_path, synthetic_grid):
    labels = tmp_path / "labels.txt"
    body = [_label(i) for i in synthetic_grid[:3]]
    labels.write_text("# a comment\n\n" + "\n".join(body) + "\n\n")
    assert tool.read_labels(labels) == synthetic_grid[:3]


def test_read_labels_refuses_a_repeated_kernel(tmp_path, synthetic_grid):
    labels = tmp_path / "labels.txt"
    labels.write_text(f"{_label(synthetic_grid[0])}\n{_label(synthetic_grid[0])}\n")
    with pytest.raises(ValueError, match="listed twice"):
        tool.read_labels(labels)


def test_read_labels_refuses_a_malformed_label(tmp_path):
    labels = tmp_path / "labels.txt"
    labels.write_text("fwd-implicit_gemm-fp16-not-a-label\n")
    with pytest.raises(ValueError):
        tool.read_labels(labels)


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"unroll_k": True, "vector_size_c": 1},
        {"waves_per_eu": 2, "lds_k_pad": 8, "chiplet_swizzle": True},
        {"ws_replicas": 2, "knobs": "x"},
        {"llvm_flavor": ""},
    ],
    ids=["defaults", "kept-knobs", "layout-knobs", "replicas", "empty-flavor"],
)
def test_compact_identity_round_trips_to_the_same_hash(change):
    from kernels.conv.kernel_identity import KernelIdentity

    full = _identity(**change)
    compact = tool.compact_identity(full)
    rebuilt = KernelIdentity.from_dict(compact)
    assert rebuilt.to_dict() == full
    assert rebuilt.stable_hash() == tool.stable_hash(full)
    # Only the fields without a plain default, and those that differ from it.
    fields = dataclasses.fields(KernelIdentity)
    assert set(compact) == {
        f.name
        for f in fields
        if f.default is dataclasses.MISSING or full[f.name] != f.default
    }


def test_compact_identity_keeps_a_default_value_of_another_type():
    full = dict(_identity(), unroll_k=0)
    assert tool.compact_identity(full)["unroll_k"] == 0


def test_written_instances_are_one_compact_entry_per_line(tmp_path, synthetic_grid):
    path = tmp_path / "instances.json"
    tool.write_instances(path, synthetic_grid[:5])
    lines = path.read_text().splitlines()
    assert lines[0] == "[" and lines[-1] == "]" and len(lines) == 7
    entries = json.loads(path.read_text())
    assert entries == [tool.compact_identity(i) for i in synthetic_grid[:5]]
    assert [tool.stable_hash(e) for e in entries] == [
        tool.stable_hash(i) for i in synthetic_grid[:5]
    ]


def _fake_main(tmp_path, monkeypatch, identities, swept=None, arch=tool.ARCH):
    """Run main() for ``arch`` over a label file of ``identities``, every one of them a
    sweep identity unless ``swept`` says otherwise, under their LLVM flavor. Returns
    main()'s status and the written lists, by dtype."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    labels = tmp_path / "labels.txt"
    labels.write_text("".join(f"{_label(i)}\n" for i in identities))
    hashes = {tool.stable_hash(i) for i in identities} if swept is None else swept
    monkeypatch.setattr(tool, "sweep_hashes", lambda dtype, jobs, arch: hashes)
    monkeypatch.setenv("ROCKE_LLVM_FLAVOR", identities[0]["llvm_flavor"])
    out = tmp_path / "lists"
    argv = ["--rocke-root", str(_ROCKE), "--arch", arch, "--labels", str(labels)]
    status = tool.main(argv + ["--output-dir", str(out), "--jobs", "1"])
    if not out.exists():
        return status, None
    return status, {
        dtype: json.loads(
            (out / tool.instance_list(arch).format(dtype=dtype)).read_text()
        )
        for dtype in tool.DTYPES
    }


def _both_dtypes(identities):
    return [
        dict(i, dtype_a=dtype, dtype_b=dtype, dtype_d=dtype)
        for dtype in tool.DTYPES
        for i in identities
    ]


def test_main_writes_one_list_per_dtype_ordered_by_family_then_hash(
    tmp_path, monkeypatch, synthetic_grid, catalog
):
    implicit = synthetic_grid[:12]
    # One dtype only: _both_dtypes reassigns dtype_a/b/d below, so two entries that
    # differ only by their original dtype would collide into the same label.
    direct = [
        i
        for i in catalog
        if i["algorithm"] != "implicit_gemm" and i["dtype_a"] == "bf16"
    ][:5]
    status, written = _fake_main(tmp_path, monkeypatch, _both_dtypes(implicit + direct))
    assert status == 0
    assert sorted(written) == sorted(tool.DTYPES)
    for dtype, entries in written.items():
        assert len(entries) == len(implicit) + len(direct)
        assert {e["dtype_a"] for e in entries} == {dtype}
        keys = [
            (e["algorithm"] != "implicit_gemm", tool.stable_hash(e)) for e in entries
        ]
        assert keys == sorted(keys)
        assert sum(1 for k in keys if k[0]) == len(direct)


def test_main_writes_the_same_lists_whatever_the_label_order(
    tmp_path, monkeypatch, synthetic_grid
):
    identities = _both_dtypes(synthetic_grid[:20])
    _, first = _fake_main(tmp_path / "a", monkeypatch, identities)
    _, second = _fake_main(tmp_path / "b", monkeypatch, list(reversed(identities)))
    assert first == second


def test_main_refuses_a_kernel_outside_the_sweeps(
    tmp_path, monkeypatch, synthetic_grid, capsys
):
    """The catalog names sweep kernels; anything else is an error, and nothing is
    written."""
    status, written = _fake_main(
        tmp_path, monkeypatch, _both_dtypes(synthetic_grid[:2]), swept=set()
    )
    assert status == 1 and written is None
    assert "not a gfx950 forward sweep identity" in capsys.readouterr().err


def test_main_refuses_a_kernel_the_converter_refuses(
    tmp_path, monkeypatch, synthetic_grid, capsys
):
    """A listed kernel the packaged launch cannot run is an error, never a silent
    omission."""
    unsupported = dict(synthetic_grid[0], split_k=2)
    status, written = _fake_main(tmp_path, monkeypatch, [unsupported])
    assert status == 1 and written is None
    assert "split_k" in capsys.readouterr().err


def test_main_refuses_a_dtype_the_catalog_does_not_package(
    tmp_path, monkeypatch, synthetic_grid, capsys
):
    fp32 = dict(synthetic_grid[0], dtype_a="fp32", dtype_b="fp32", dtype_d="fp32")
    status, written = _fake_main(tmp_path, monkeypatch, [fp32])
    assert status == 1 and written is None
    assert "fp32" in capsys.readouterr().err


def test_main_refuses_a_kernel_of_another_architecture(
    tmp_path, monkeypatch, synthetic_grid, capsys
):
    """A gfx950 kernel in the gfx942 engine's catalog is an error, named as such
    rather than as a sweep or converter refusal."""
    status, written = _fake_main(
        tmp_path, monkeypatch, synthetic_grid[:2], arch="gfx942"
    )
    assert status == 1 and written is None
    assert "is a gfx950 identity, not one of the gfx942 engine" in (
        capsys.readouterr().err
    )


def test_main_writes_the_lists_of_the_architecture_it_is_given(
    tmp_path, monkeypatch, synthetic_grid
):
    # gfx942's 32x32 MFMA atom is 32x32x8 (gfx950's is 32x32x16).
    gfx942 = [
        dict(i, arch="gfx942", warp_tile_k=8) for i in _both_dtypes(synthetic_grid[:4])
    ]
    status, written = _fake_main(tmp_path, monkeypatch, gfx942, arch="gfx942")
    assert status == 0
    for dtype, entries in written.items():
        assert {(e["arch"], e["dtype_a"]) for e in entries} == {("gfx942", dtype)}
        assert len(entries) == 4


def test_main_refuses_an_architecture_without_a_forward_engine(tmp_path, capsys):
    argv = ["--rocke-root", str(_ROCKE), "--arch", _NO_ENGINE_ARCH]
    with pytest.raises(SystemExit):
        tool.main(argv + ["--output-dir", str(tmp_path / "lists")])
    assert f"invalid choice: {_NO_ENGINE_ARCH!r}" in capsys.readouterr().err
    assert not (tmp_path / "lists").exists()


def test_main_names_the_llvm_flavor_the_catalog_needs(
    tmp_path, monkeypatch, synthetic_grid, capsys
):
    """Under another LLVM flavor every catalog entry would read as "not a sweep
    identity"; the run names the flavor instead, and writes nothing."""
    labels = tmp_path / "labels.txt"
    labels.write_text(f"{_label(synthetic_grid[0])}\n")
    monkeypatch.setenv("ROCKE_LLVM_FLAVOR", "llvm23")
    out = tmp_path / "lists"
    argv = ["--rocke-root", str(_ROCKE), "--labels", str(labels)]
    assert tool.main(argv + ["--output-dir", str(out), "--jobs", "1"]) == 1
    assert "rerun with ROCKE_LLVM_FLAVOR=llvm22" in capsys.readouterr().err
    assert not out.exists()


def test_main_refuses_a_stale_exclude_label(tmp_path, capsys):
    """An exclude naming a kernel the dispatcher no longer lists is an error, not a
    silently-ignored no-op: it would otherwise let a since-removed kernel's reason go
    stale without anyone noticing the exclusion stopped applying."""
    excludes = tmp_path / "excludes.json"
    excludes.write_text(
        json.dumps([{"label": "not-a-real-kernel-label", "reason": "stale"}])
    )
    out = tmp_path / "lists"
    argv = [
        "--rocke-root",
        str(_ROCKE),
        "--excludes",
        str(excludes),
        "--output-dir",
        str(out),
        "--jobs",
        "1",
    ]
    status = tool.main(argv)
    assert status == 1
    assert not out.exists()
    assert "not-a-real-kernel-label" in capsys.readouterr().err


def test_apply_excludes_drops_the_named_instance_and_keeps_the_rest(synthetic_grid):
    """Unlike test_main_refuses_a_stale_exclude_label, which only exercises the
    stale-label refusal and never reaches the filtering branch, this names a label
    the identities actually carry and checks it is gone from the result: a
    keep-all mutant of apply_excludes (returning every identity regardless of a
    matching exclude) must fail this."""
    identities = synthetic_grid[:5]
    dropped_label = _label(identities[2])
    excludes = {dropped_label: "a known bug"}
    kept = tool._common.apply_excludes(
        identities, excludes, Path("unused.json"), "synthetic grid"
    )
    assert kept is not None
    kept_labels = [_label(i) for i in kept]
    assert dropped_label not in kept_labels
    assert sorted(kept_labels) == sorted(
        _label(i) for i in identities if _label(i) != dropped_label
    )


def test_main_applies_a_real_exclude_to_the_dispatcher_source(
    tmp_path, monkeypatch, synthetic_grid, capsys
):
    """test_main_refuses_a_stale_exclude_label's label never matches an identity, so
    it never reaches apply_excludes's filtering branch; _fake_main's tests all pass
    --labels, which skips --excludes entirely (main() only applies it to the
    dispatcher-source default path). This drives that default path with a label the
    source actually carries, so a keep-all mutant of apply_excludes's filtering
    would still write the excluded instance and fail here."""
    identities = synthetic_grid[:3]
    dropped_label = _label(identities[0])
    monkeypatch.setattr(
        tool, "read_dispatcher_instances", lambda root, arch: identities
    )
    monkeypatch.setattr(
        tool,
        "sweep_hashes",
        lambda dtype, jobs, arch: {tool.stable_hash(i) for i in identities},
    )
    monkeypatch.setenv("ROCKE_LLVM_FLAVOR", identities[0]["llvm_flavor"])
    excludes = tmp_path / "excludes.json"
    excludes.write_text(json.dumps([{"label": dropped_label, "reason": "a known bug"}]))
    out = tmp_path / "lists"
    argv = [
        "--rocke-root",
        str(_ROCKE),
        "--excludes",
        str(excludes),
        "--output-dir",
        str(out),
        "--jobs",
        "1",
    ]
    status = tool.main(argv)
    assert status == 0
    written = json.loads(
        (out / tool.instance_list("gfx950").format(dtype="fp16")).read_text()
    )
    written_labels = {tool.identity_label(i) for i in written}
    assert dropped_label not in written_labels
    assert len(written) == len(identities) - 1
    assert f"excluded {dropped_label}" in capsys.readouterr().err


@pytest.mark.parametrize("arch", _ARCHES)
def test_committed_instance_lists_are_what_the_tool_enumerates(
    tmp_path, monkeypatch, arch
):
    """Each shipped catalog's lists are the tool's output for the rocKE tree beside
    them: a change to rocKE's list has to regenerate the lists (and the bundle
    make_conv_aot_config.py builds from them)."""
    committed = {
        dtype: _CONFIGS / tool.instance_list(arch).format(dtype=dtype)
        for dtype in tool.DTYPES
    }
    with committed["fp16"].open() as handle:
        handle.readline()
        flavor = json.loads(handle.readline().rstrip(",\n"))["llvm_flavor"]
    monkeypatch.setenv("ROCKE_LLVM_FLAVOR", flavor)
    out = tmp_path / "lists"
    jobs = str(min(16, os.cpu_count() or 1))
    argv = ["--rocke-root", str(_ROCKE), "--arch", arch, "--output-dir", str(out)]
    assert tool.main(argv + ["--jobs", jobs]) == 0
    for dtype, path in committed.items():
        written = out / tool.instance_list(arch).format(dtype=dtype)
        assert written.read_bytes() == path.read_bytes(), dtype
