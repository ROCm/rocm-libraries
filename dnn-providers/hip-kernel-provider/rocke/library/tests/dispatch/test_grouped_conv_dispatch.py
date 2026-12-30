# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The grouped-convolution dispatcher registers its instance lists and nothing else.

``dispatch.grouped_convolution`` registers one candidate per record of
``dispatch/grouped_convolution_instances/*.json`` -- shape-generic AOT
binaries, named by their lossless labels: forward, dgrad and (gfx950, gfx942)
wgrad. These tests pin down that:

* each registry is exactly its lists, as a set, and every instance has
  the AOT build job ``--compile-all`` makes its binary from;
* the dgrad and wgrad list files are canonical (sorted by label) and the
  loader refuses a broken one; fwd keeps its own hand-tuned on-disk priority
  order instead (``gc._SET_SEMANTICS_DIRECTIONS``);
* nothing outside the lists (another arch, another direction) dispatches;
* the dispatcher admits a shape exactly when the AOT cache's run path would
  launch that binary on it, with the same kernels, grids, blocks, signatures,
  buffers, kernarg values and scratch -- the binaries were built and verified
  through that path;
* pins behave, and the default-pick order is deterministic: sorted-label for
  dgrad and wgrad, on-disk file order for fwd.

CPU only: nothing is compiled or launched.
"""

from __future__ import annotations

import ctypes
import dataclasses
import json
from pathlib import Path

import pytest

from benchmarks.common import direct_kernel_sweep as dks
from benchmarks.common import kernel_sweep as ks
from benchmarks.common.grouped_conv import instance_list
from dispatch import grouped_convolution as gc
from kernels.conv import aot_jobs
from kernels.conv.direct_variants import (
    DIRECT_WGRAD_FOLDED,
    PER_AXIS_PAD_VARIANTS,
    direct_spec_takes_target_wave,
)
from kernels.conv.kernel_identity import KernelIdentity
from rocke.core.lower_llvm import LLVM_FLAVORS
from rocke.dispatch.core import PinRefused

_ARCH = "gfx950"
# The arch of the packaged gfx942 wgrad engine's list (gfx950 registers one too,
# tested at _ARCH).
_GFX942_WGRAD_ARCH = "gfx942"
_INSTANCE_DIR = Path(gc.__file__).resolve().with_name("grouped_convolution_instances")
_LIST = _INSTANCE_DIR / "gfx950_fwd.json"
_LISTS = {key: _INSTANCE_DIR / name for key, name in gc._INSTANCE_LISTS.items()}


def _listed_names(path: Path = _LIST) -> list[str]:
    return [i.label() for i in gc.load_instance_list(path).identities]


@pytest.fixture(autouse=True)
def _instance_flavor(request, monkeypatch):
    """Lower the flavor the test's arch's instances were named for (the
    test's ``arch``/``direction`` parameters, else :data:`_ARCH` and
    ``("fwd", "dgrad")``).

    Dispatch does not need it (a request carries its flavor); the AOT cache
    and job builders the tests compare against check the process's own.
    Scoped to the test's own ``direction`` when it parametrizes one: gfx950's
    wgrad catalog is llvm24 while its fwd/dgrad catalogs are llvm22, so
    scanning every direction for an arch (the old, direction-unaware default)
    would find more than one flavor on gfx950 once wgrad is registered.
    """
    callspec = getattr(request.node, "callspec", None)
    arch = callspec.params.get("arch", _ARCH) if callspec else _ARCH
    direction = callspec.params.get("direction") if callspec else None
    directions = (direction,) if direction in gc._FAMILIES else ("fwd", "dgrad")
    flavors = {
        s.identity.llvm_flavor
        for d in directions
        for s in gc.registered_conv_grouped_instances(arch, direction=d)
    }
    assert len(flavors) <= 1
    monkeypatch.setenv("ROCKE_LLVM_FLAVOR", flavors.pop() if flavors else "llvm22")


def _req(**kw) -> gc.ConvGroupedRequest:
    base = dict(N=2, C=64, K=64, Hi=28, Wi=28, Y=3, X=3, pad_h=1, pad_w=1, arch=_ARCH)
    base.update(kw)
    return gc.ConvGroupedRequest(**base)


# Shapes that reach every registered forward family: dense (implicit GEMM and
# direct_nongrouped), grouped cpg=16 and cpg=4 (direct_grouped), cpg=8 (the
# grouped LDS-halo kernel), depthwise 3x3 / 7x7 / 11x11 / stride 2 (the
# depthwise variants), the dilated non-grouped instances, a small deep map
# (split-C), a width-folded patch stem, odd channels (scalar-vector implicit
# GEMM) and bf16.
_SHAPES = {
    "dense3x3": dict(),
    "small_map_deep_c": dict(N=16, Hi=7, Wi=7, C=512, K=512),
    "grouped_cpg8": dict(C=256, K=256, G=32, Hi=56, Wi=56),
    "patch16_stem_folds_bf16": dict(
        C=3,
        K=768,
        Hi=224,
        Wi=224,
        Y=16,
        X=16,
        pad_h=0,
        pad_w=0,
        stride_h=16,
        stride_w=16,
        dtype="bf16",
    ),
    "dense1x1_bf16": dict(Y=1, X=1, pad_h=0, pad_w=0, C=256, K=128, dtype="bf16"),
    "dense_stride2": dict(stride_h=2, stride_w=2, K=128),
    "grouped_cpg16": dict(C=1024, K=1024, G=64, dtype="bf16"),
    # gfx942 ships its 16-channel direct grouped kernels in fp16 only.
    "grouped_cpg16_fp16": dict(C=128, K=128, G=8),
    "grouped_cpg4": dict(C=512, K=512, G=128),
    "depthwise3x3": dict(C=144, K=144, G=144),
    "depthwise7x7": dict(C=96, K=96, G=96, Y=7, X=7, pad_h=3, pad_w=3),
    "depthwise11x11": dict(C=256, K=256, G=256, Y=11, X=11, pad_h=5, pad_w=5),
    # The spatial depthwise kernel holds every channel in one wavefront.
    "depthwise11x11_g32": dict(C=32, K=32, G=32, Y=11, X=11, pad_h=5, pad_w=5),
    "depthwise11x11_g32_bf16": dict(
        C=32, K=32, G=32, Y=11, X=11, pad_h=5, pad_w=5, dtype="bf16"
    ),
    "depthwise_s2": dict(C=144, K=144, G=144, stride_h=2, stride_w=2),
    "dilated_h3": dict(Hi=32, Wi=32, C=128, K=128, dilation_h=3),
    "stem_c3": dict(
        C=3, K=64, Y=7, X=7, Hi=64, Wi=64, stride_h=2, stride_w=2, pad_h=3, pad_w=3
    ),
    # gfx1250's few-output-channel kernels (direct_fwd_smallk_wmma bakes K)
    # and its dilation-2 tap-outer kernels.
    "dense_k3": dict(N=1, C=64, K=3, Hi=64, Wi=64),
    # A 1-D filter padded along the row only (per-axis padding).
    "row_1x7_k1": dict(N=1, C=32, K=1, Hi=1, Wi=4096, Y=1, X=7, pad_h=0, pad_w=3),
    "dilated2": dict(
        N=1, C=256, K=256, Hi=32, Wi=32, pad_h=2, pad_w=2, dilation_h=2, dilation_w=2
    ),
}

# Shapes that reach every registered dgrad family: implicit GEMM with one
# tilde sub-GEMM and with several (stride 2, dilation 2), the depthwise dgrad
# filters and strides, every channel pair the MFMA dgrad instances bake, and
# gfx1250's WMMA dgrad families (dense, small-C, patch stem).
# The 2x2/s2 downsample and the 16x16/s16 stem run width-folded (fold_width).
_DGRAD_SHAPES = {
    "dense3x3": dict(),
    "dense_stride2": dict(stride_h=2, stride_w=2, K=128),
    "dense2x2_stride2_folds": dict(Y=2, X=2, pad_h=0, pad_w=0, stride_h=2, stride_w=2),
    "patch16_stem_folds_bf16": dict(
        N=2,
        C=3,
        K=768,
        Hi=224,
        Wi=224,
        Y=16,
        X=16,
        pad_h=0,
        pad_w=0,
        stride_h=16,
        stride_w=16,
        dtype="bf16",
    ),
    "dense_dilated2_bf16": dict(
        Hi=32, Wi=32, dilation_h=2, dilation_w=2, pad_h=2, pad_w=2, dtype="bf16"
    ),
    "grouped_cpg4": dict(C=512, K=512, G=128),
    "grouped_cpg8": dict(C=512, K=512, G=64),
    "grouped_cpg16_bf16": dict(C=1024, K=1024, G=64, dtype="bf16"),
    "grouped_cpg24": dict(C=384, K=384, G=16),
    "grouped_cpg48_kpg192": dict(C=384, K=1536, G=8),
    "grouped_cpg4_kpg320": dict(C=64, K=5120, G=16),
    # Dense with four input channels: gfx950's dense MFMA rows, gfx1250's small-C WMMA.
    "dense_c4_k320": dict(C=4, K=320),
    "depthwise3x3": dict(C=144, K=144, G=144),
    "depthwise3x3_s2": dict(C=144, K=144, G=144, stride_h=2, stride_w=2),
    "depthwise7x7": dict(C=96, K=96, G=96, Y=7, X=7, pad_h=3, pad_w=3),
}

#: The arches with a registered dgrad list: each is its own cohort of instances.
_DGRAD_ARCHES = sorted(
    arch for arch, direction in gc._INSTANCE_LISTS if direction == "dgrad"
)

# gfx942's wgrad list is the packaged gfx942 wgrad engine's catalog. Shapes
# that reach each family it registers -- implicit GEMM (one- and two-stage)
# and the stem's direct_wgrad_dw_cols (C=3 11x11) -- plus dense, grouped,
# depthwise and narrow-C shapes. Kept small (N=2..4, 28..56 spatial, but the
# stem) so the implicit-GEMM instances' resolved split-K stays comparable in
# scale to dgrad's shapes -- _cache_side_plan resolves the same degree
# independently (see _wgrad_degree below), so this is not a constraint on the
# degree itself, just on keeping the sweep CPU-cheap.
_GFX942_WGRAD_SHAPES = {
    "dense3x3": dict(N=2, C=64, K=64, Hi=28, Wi=28, Y=3, X=3, pad_h=1, pad_w=1),
    "dense_stride2": dict(
        N=2,
        C=64,
        K=128,
        Hi=28,
        Wi=28,
        Y=3,
        X=3,
        pad_h=1,
        pad_w=1,
        stride_h=2,
        stride_w=2,
    ),
    "grouped_cpg4": dict(
        N=2, C=512, K=512, G=128, Hi=28, Wi=28, Y=3, X=3, pad_h=1, pad_w=1
    ),
    "depthwise3x3": dict(
        N=4, C=64, K=64, G=64, Hi=56, Wi=56, Y=3, X=3, pad_h=1, pad_w=1
    ),
    "gather_c24": dict(N=4, C=24, K=128, Hi=56, Wi=56, Y=3, X=3, pad_h=1, pad_w=1),
    "grouped_mfma_cpg4": dict(
        N=4,
        C=16,
        K=16,
        G=4,
        Hi=56,
        Wi=56,
        Y=3,
        X=3,
        pad_h=1,
        pad_w=1,
    ),
    # The cases_wgrad.txt stem the shipped direct_wgrad_dw_cols instance serves.
    "stem_n42_c3_11x11_bf16": dict(
        N=42,
        C=3,
        K=3,
        G=3,
        Hi=480,
        Wi=640,
        Y=11,
        X=11,
        pad_h=5,
        pad_w=5,
        dtype="bf16",
    ),
}

# The families gfx942_wgrad.json registers.
_GFX942_WGRAD_FAMILIES = {"implicit_gemm", "direct_wgrad_dw_cols"}

# gfx950 wgrad reuses _DGRAD_SHAPES (test_the_shapes_reach_every_registered_family,
# test_admission_matches_the_aot_run_path) plus this one family niche none of
# those cover: direct_wgrad_dw_cols bakes channels == 3, a 3-channel
# depthwise-stem layer no other registered wgrad family needs this exact
# shape for either -- kept separate from _DGRAD_SHAPES so it is never used
# for fwd/dgrad, where no registered family serves an 11x11 depthwise filter.
_WGRAD_SHAPES = {
    **_DGRAD_SHAPES,
    # W*C (and the strip's Wo*C) must be a multiple of 8; C=3 forces W itself
    # to a multiple of 8.
    "depthwise_stem3": dict(C=3, K=3, G=3, Hi=32, Wi=32, Y=11, X=11, pad_h=5, pad_w=5),
}


def _shapes_for(direction: str, arch: str = _ARCH) -> dict:
    if direction == "fwd":
        return _SHAPES
    if direction == "wgrad":
        return _GFX942_WGRAD_SHAPES if arch == _GFX942_WGRAD_ARCH else _WGRAD_SHAPES
    return _DGRAD_SHAPES


_CASES = [
    pytest.param(arch, direction, shape, id=f"{arch}-{direction}-{shape}")
    for arch, direction in sorted(gc._INSTANCE_LISTS)
    for shape in sorted(_shapes_for(direction, arch))
]


def _case_req(arch: str, direction: str, shape: str) -> gc.ConvGroupedRequest:
    return _req(arch=arch, direction=direction, **_shapes_for(direction, arch)[shape])


# ---------------------------------------------------------------------------
# What is registered
# ---------------------------------------------------------------------------


def test_registry_is_exactly_the_instance_lists():
    """A registered list is a set: the registry holds exactly its names, with
    no dependence on their on-disk order."""
    for (arch, direction), path in _LISTS.items():
        names = _listed_names(path)
        got = gc.registered_conv_grouped_instances(arch, direction=direction)
        assert {s.name for s in got} == set(names)
        assert len(got) == len(names)
    for direction in ("fwd", "dgrad", "wgrad"):
        for candidate in gc.conv_grouped_candidates(direction):
            assert candidate.spec_id == candidate.name
            assert len(candidate.capability.arches) == 1


# The gfx950 dgrad sweep kernels LLVM 24 builds miscompile (LCOMPILER-3317,
# quarantined in rocke.tests.pending_lanes), as (tile, warps, warp tile, vector
# sizes, pipeline, epilogue, K-outer B tile): the dgrad sweep's spec of each
# failing tiling on the shape it fails on.
_LLVM24_MISCOMPILED_GFX950_DGRAD = (
    ((128, 16, 64), (4, 1), (16, 16, 32), (1, 1, 1), "compv4", "cshuffle", False),
    ((256, 16, 32), (4, 1), (16, 16, 32), (1, 1, 1), "compv4", "default", False),
    ((256, 128, 64), (4, 1), (32, 32, 16), (8, 8, 1), "compv3", "default", True),
    ((256, 16, 64), (2, 1), (16, 16, 32), (8, 8, 8), "compv4", "cshuffle", True),
    ((256, 64, 32), (4, 1), (32, 32, 16), (1, 1, 1), "compv4", "default", False),
)


def test_no_registered_gfx950_dgrad_instance_is_a_kernel_llvm24_miscompiles():
    """Dispatch selects only registered instances, so it cannot select a
    kernel LLVM 24 miscompiles while none is registered. Registering one needs
    a dispatch refusal on LLVM 24 first."""
    registered = {
        (
            (i.tile_m, i.tile_n, i.tile_k),
            (i.warp_m, i.warp_n),
            (i.warp_tile_m, i.warp_tile_n, i.warp_tile_k),
            (i.vector_size_a, i.vector_size_b, i.vector_size_c),
            i.pipeline,
            i.epilogue,
            i.lds_k_outer,
        )
        for i in (
            spec.identity
            for spec in gc.registered_conv_grouped_instances("gfx950", "dgrad")
        )
        if not i.is_direct
    }
    assert registered, "no implicit-GEMM gfx950 dgrad instance is registered"
    assert not registered & set(_LLVM24_MISCOMPILED_GFX950_DGRAD)


# The gfx950 dgrad bundle's KDPs (DVC-tracked: present after ``dvc pull`` of its
# artifacts.dvc).
_GFX950_DGRAD_KDPS = (
    Path(__file__).resolve().parents[4]
    / "src/engines/kernel_ingestor_engine/descriptors/rocKE/gfx950_conv_dgrad_aot/artifacts"
)


def test_no_shipped_gfx950_dgrad_kernel_is_a_tiling_llvm24_miscompiles():
    """Every kernel the gfx950 dgrad bundle ships, not only the dispatcher's
    registered instances: its catalog shards and its label, implicit-label,
    flex and native NCHW packs. LCOMPILER-3317 has hit different kernels with
    different LLVM 24 builds, so an implicit-GEMM kernel of any pack with a
    known miscompiled tiling fails here; the direct and native kernels carry no
    implicit-GEMM tiling (tile_m 0)."""
    kdps = sorted(_GFX950_DGRAD_KDPS.glob("*.kdp.json"))
    if not kdps:
        pytest.skip(
            f"shipped KDPs not in this checkout (dvc pull): {_GFX950_DGRAD_KDPS}"
        )
    shipped = {}
    for kdp in kdps:
        for kernel in json.loads(kdp.read_text())["kernelDescriptors"]:
            m = kernel["metadata"]
            if not m.get("tile_m"):
                continue
            tiling = (
                (m["tile_m"], m["tile_n"], m["tile_k"]),
                (m["warp_m"], m["warp_n"]),
                (m["warp_tile_m"], m["warp_tile_n"], m["warp_tile_k"]),
                (m["vector_size_a"], m["vector_size_b"], m["vector_size_c"]),
                m["pipeline"],
                m["epilogue"],
                bool(m["lds_k_outer"]),
            )
            shipped.setdefault(tiling, []).append(f"{kdp.name}:{kernel['name']}")
    assert shipped, "no implicit-GEMM kernel in the gfx950 dgrad bundle"
    hit = {t: shipped[t] for t in _LLVM24_MISCOMPILED_GFX950_DGRAD if t in shipped}
    assert not hit, f"the gfx950 dgrad bundle ships LLVM 24 miscompiled tilings: {hit}"


@pytest.mark.parametrize("direction", ["fwd", "dgrad", "wgrad"])
def test_every_instance_is_a_canonical_name(direction):
    arches = {arch for arch, d in gc._INSTANCE_LISTS if d == direction}
    for spec in gc.registered_conv_grouped_instances(direction=direction):
        assert KernelIdentity.from_label(spec.name) == spec.identity
        assert spec.identity.label() == spec.name
        assert spec.identity.arch in arches
        assert spec.direction == direction
        assert spec.identity.direction == (
            f"direct_{direction}" if spec.is_direct else direction
        )
        assert spec.algorithm == spec.identity.algorithm


@pytest.mark.parametrize("direction", ["fwd", "dgrad", "wgrad"])
def test_every_instance_has_the_aot_build_job_compile_all_uses(direction):
    """``--compile-all`` builds each instance (and the helpers it launches) from
    its family's job; a name the generators cannot reproduce would be an
    instance with no binary."""
    for spec in gc.registered_conv_grouped_instances(direction=direction):
        for ident in (*spec.helpers, spec.identity):
            if ident.is_direct:
                job = dks.direct_job_for_identity(ident)
            else:
                job = ks.job_for_identity(ident)
            assert job.identity == ident


def test_execution_registries_only_hold_buildable_candidates():
    """The sweep registries refuse a candidate without a ``build``, as
    attention's do, and every registered instance has one."""
    for registry in (
        gc.CONV_FWD_EXECUTION_REGISTRY,
        gc.CONV_DGRAD_EXECUTION_REGISTRY,
        gc.CONV_WGRAD_EXECUTION_REGISTRY,
    ):
        assert registry.require_build
        assert registry.candidates()
        assert all(c.build is not None for c in registry.candidates())


@pytest.mark.parametrize(
    "arch, direction",
    [
        (_ARCH, "fwd"),
        (_ARCH, "dgrad"),
        (_ARCH, "wgrad"),
        (_GFX942_WGRAD_ARCH, "wgrad"),
    ],
)
def test_every_swept_family_builds_the_kernel_compile_all_builds(arch, direction):
    """``result.build()`` of a sweep result is the IR of the cached binary: the
    kernel ``--compile-all`` builds from the identity's job. One result per
    family the shapes reach."""
    shapes = _shapes_for(direction, arch)
    picked = {}
    for kw in shapes.values():
        req = _req(arch=arch, direction=direction, **kw)
        for result in gc.iter_dispatch_conv_grouped_all(req):
            picked.setdefault(result.spec.algorithm, result)
    assert len(picked) > 1
    for result in picked.values():
        ident = result.spec.identity
        if ident.is_direct:
            want = dks.direct_kernel_for_job(
                dks.direct_job_for_identity(ident), arch, ident.dtype_a
            )[0]
        else:
            want = ks.kernel_for_job(ks.job_for_identity(ident), arch, ident.dtype_a)[0]
        assert result.build().name == want.name, result.spec.name


def test_an_instance_builds_only_for_its_own_arch():
    result = gc.dispatch_conv_grouped(_req())
    with pytest.raises(ValueError, match="gfx950 instance, not gfx942"):
        result.candidate.built(result.spec, "gfx942")


@pytest.mark.parametrize(
    "kw, match",
    [
        (dict(arch="gfx90a"), "arch 'gfx90a'"),
        (dict(arch="gfx1250", llvm_flavor="llvm23"), "built for LLVM flavor llvm24"),
        (dict(direction="idk"), "no 'idk' instances"),
        (dict(arch="gfx1250", direction="wgrad"), "arch 'gfx1250'"),
        (dict(dtype="fp32"), "fp16 or bf16 only"),
        (dict(C=63, G=2), "divisible by G"),
        (dict(Di=8, Z=3, stride_d=1, pad_d=1, dilation_d=1), "3-D capability"),
        (
            dict(direction="dgrad", Di=8, Z=3, stride_d=1, pad_d=1, dilation_d=1),
            "3-D capability",
        ),
        (
            dict(direction="wgrad", Di=8, Z=3, stride_d=1, pad_d=1, dilation_d=1),
            "3-D capability",
        ),
        (dict(direction="wgrad", dtype="fp32"), "fp16 or bf16 only"),
        (dict(direction="wgrad", layout="NCHW"), "NHWC only"),
    ],
)
def test_nothing_outside_the_lists_dispatches(kw, match):
    fields = dict(N=2, C=64, K=64, Hi=28, Wi=28, Y=3, X=3, pad_h=1, pad_w=1, G=1)
    fields.update(kw)
    fields.setdefault("arch", _ARCH)
    req = gc.ConvGroupedRequest(**fields)
    with pytest.raises(ValueError, match=match):
        gc.dispatch_conv_grouped(req)
    results = gc.dispatch_conv_grouped_all(req)
    if fields["arch"] == "gfx1250" and kw.get("llvm_flavor") == "llvm23":
        # Only the opt-in Winograd forward route (its 3x3 plans lower at
        # llvm23; the registered instances at llvm24); never an auto pick.
        assert results
        assert {r.spec.algorithm for r in results} == {"winograd"}
        assert all(r.candidate.opt_in for r in results)
    else:
        assert not results


def test_gfx942_wgrad_dispatches_its_registered_list():
    req = gc.ConvGroupedRequest(
        N=2,
        C=64,
        K=64,
        Hi=28,
        Wi=28,
        Y=3,
        X=3,
        pad_h=1,
        pad_w=1,
        arch="gfx942",
        direction="wgrad",
    )
    picked = gc.dispatch_conv_grouped(req)
    assert picked.spec.identity.arch == "gfx942"
    assert picked.spec.identity.direction == "wgrad"
    results = gc.dispatch_conv_grouped_all(req)
    assert results and all(r.spec.identity.arch == "gfx942" for r in results)
    assert {r.spec.identity.llvm_flavor for r in results} == {
        gc.default_llvm_flavor("gfx942", "wgrad")
    }


#: The spec knobs this branch carries that no request reaches: the register
#: prefetch (forward and dgrad; gfx942's wgrad list registers it on its
#: transpose-pack twins) and the forward patch identity flags (the dgrad
#: patch predates the branch and is registered), and the direct knobs of the
#: windowed, depthwise-wgrad, tiled-wgrad and flex kernels. The PR description
#: names them as unwired (no PR of the series makes them requestable). The
#: windowed kernels' xcd_tiles is checked on them alone: the generic direct
#: dgrad has a knob of that name of its own, which develop registers.
_UNREACHABLE_IDENTITY_FLAGS = ("prefetch_global_regs", "patch")
_UNREACHABLE_DIRECT_KNOBS = frozenset(
    {
        "dense", "lds_swz", "xcd_pair", "swz", "l64", "one_split",
        "dw16", "pk16", "gpack", "slab", "xcd", "kmaj", "c_tail", "wt", "ds",
        "h1", "zf", "k_tail", "flat", "xt8", "sw", "cs", "bx", "unfold", "dg",
    }
)  # fmt: skip
_REGISTERED_DIRECTIONS = (
    ("gfx950", "fwd"),
    ("gfx950", "dgrad"),
    ("gfx1250", "dgrad"),
    ("gfx942", "wgrad"),
)


def test_the_carried_knobs_are_reached_by_no_request():
    """A request has no field for these knobs, and no registered instance sets
    one, so the dispatcher can never select a kernel built with them. The one
    exception: the register prefetch of gfx942 wgrad, only with ``kgroup``."""
    from kernels.conv.direct_aot_jobs import PYTHON_ONLY_DIRECT_VARIANTS

    request_fields = {f.name for f in dataclasses.fields(gc.ConvGroupedRequest)}
    assert not request_fields & (
        set(_UNREACHABLE_IDENTITY_FLAGS) | _UNREACHABLE_DIRECT_KNOBS
    )
    seen = 0
    for arch, direction in _REGISTERED_DIRECTIONS:
        for inst in gc.registered_conv_grouped_instances(arch, direction=direction):
            ident = inst.identity
            seen += 1
            if (arch, direction) == ("gfx942", "wgrad"):
                assert not ident.prefetch_global_regs or ident.kgroup, ident.label()
            else:
                assert not ident.prefetch_global_regs, ident.label()
            if direction == "fwd":
                assert not ident.patch, ident.label()
            assert ident.algorithm not in PYTHON_ONLY_DIRECT_VARIANTS
            assert ident.algorithm != "direct_fwd_flex_mfma", ident.label()
            knobs = set(json.loads(ident.knobs) if ident.knobs else {})
            if "depthwise_win" in ident.algorithm:
                assert "xcd_tiles" not in knobs, ident.label()
            assert not knobs & _UNREACHABLE_DIRECT_KNOBS, ident.label()
    assert seen > 0


def test_an_unregistered_direction_has_no_candidates():
    assert gc.conv_grouped_candidates("idk") == ()
    assert gc.conv_grouped_candidates("dgrad")


def test_wgrad_has_candidates():
    assert gc.conv_grouped_candidates("wgrad")
    assert gc.registered_conv_grouped_instances(direction="wgrad")
    assert gc.conv_grouped_candidates("dgrad")
    assert gc.conv_grouped_candidates("wgrad")


def test_dispatch_stays_in_the_requested_direction():
    for arch, direction in (
        (_ARCH, "fwd"),
        (_ARCH, "dgrad"),
        (_ARCH, "wgrad"),
        (_GFX942_WGRAD_ARCH, "wgrad"),
    ):
        results = gc.dispatch_conv_grouped_all(_req(arch=arch, direction=direction))
        assert results
        assert {r.spec.direction for r in results} == {direction}
        assert {r.kernel_id.op for r in results} == {f"conv_{direction}"}


def test_another_llvm_flavor_admits_nothing():
    """Pin a real, differing flavor via the request -- not the environment.

    An unrecognized env value (e.g. "llvm-other") now raises immediately
    (see test_unrecognized_llvm_flavor_env_raises), so it can't be used here
    to force a mismatch. Picking a real flavor other than the instances' own
    guarantees the mismatch deterministically.
    """
    instance_flavor = next(
        iter(
            {
                s.identity.llvm_flavor
                for s in gc.registered_conv_grouped_instances(direction="fwd")
            }
        )
    )
    other_flavor = next(f for f in LLVM_FLAVORS if f != instance_flavor)
    with pytest.raises(ValueError, match="LLVM flavor"):
        gc.dispatch_conv_grouped(_req(llvm_flavor=other_flavor))


def test_default_llvm_flavor_is_the_registered_one():
    """Per arch and direction: a request that names no flavor is admitted
    against the one that list is built for (the arch's, or the direction's
    override)."""
    for arch, direction in sorted(gc._INSTANCE_LISTS):
        flavors = {
            s.identity.llvm_flavor
            for s in gc.registered_conv_grouped_instances(arch, direction=direction)
        }
        want = gc.default_llvm_flavor(arch, direction)
        assert flavors == {want}, (arch, direction)
        req = _req(arch=arch, direction=direction)
        assert req.resolved_llvm_flavor() == want
        assert req.normalized()["llvm_flavor"] == want
    for arch, direction in gc.DEFAULT_LLVM_FLAVORS_BY_DIRECTION:
        assert (arch, direction) in gc._INSTANCE_LISTS
    assert _req(arch="gfx90a").resolved_llvm_flavor() == gc.DEFAULT_LLVM_FLAVOR
    named = _req(arch="gfx1250", llvm_flavor="llvm23")
    assert named.resolved_llvm_flavor() == "llvm23"
    assert named.normalized()["llvm_flavor"] == "llvm23"


def test_direction_flavor_overrides_are_the_registered_ones():
    """Each DEFAULT_LLVM_FLAVORS_BY_DIRECTION entry names exactly the flavor its
    (arch, direction) list is built for (gfx950 wgrad's ``gfx950_wgrad.json``),
    and a request of that direction naming no flavor resolves to it."""
    assert gc.DEFAULT_LLVM_FLAVORS_BY_DIRECTION
    for (arch, direction), flavor in gc.DEFAULT_LLVM_FLAVORS_BY_DIRECTION.items():
        assert (arch, direction) in gc._INSTANCE_LISTS
        flavors = {
            s.identity.llvm_flavor
            for s in gc.registered_conv_grouped_instances(arch, direction=direction)
        }
        assert flavors == {flavor}, (arch, direction)
        request = _req(arch=arch, direction=direction)
        assert request.resolved_llvm_flavor() == flavor


def test_replace_across_arches_follows_the_new_arch_flavor():
    """A request that names no flavor keeps ``None`` and resolves its arch's
    default where it is read, so ``replace(req, arch=...)`` -- as the attention
    dispatcher does across arches -- admits the new arch's instances; a flavor
    the request names is kept across the replace."""
    gfx950 = _req(arch="gfx950", direction="dgrad")
    assert gfx950.llvm_flavor is None
    assert gfx950.resolved_llvm_flavor() == gc.DEFAULT_LLVM_FLAVORS["gfx950"]
    moved = dataclasses.replace(gfx950, arch="gfx1250")
    assert moved == _req(arch="gfx1250", direction="dgrad")
    assert moved.resolved_llvm_flavor() == gc.DEFAULT_LLVM_FLAVORS["gfx1250"]
    results = gc.dispatch_conv_grouped_all(moved)
    assert results
    assert {r.spec.identity.arch for r in results} == {"gfx1250"}
    assert {r.spec.identity.llvm_flavor for r in results} == {
        gc.DEFAULT_LLVM_FLAVORS["gfx1250"]
    }
    pinned = dataclasses.replace(gfx950, llvm_flavor=gc.DEFAULT_LLVM_FLAVORS["gfx950"])
    kept = dataclasses.replace(pinned, arch="gfx1250")
    assert kept.resolved_llvm_flavor() == gc.DEFAULT_LLVM_FLAVORS["gfx950"]
    assert not gc.dispatch_conv_grouped_all(kept)


def test_dispatch_does_not_read_the_process_flavor(monkeypatch):
    """Selection is a pure function of the request: ROCKE_LLVM_FLAVOR naming
    another flavor (or COMGR detecting one) changes nothing."""
    picks = {}
    for flavor in LLVM_FLAVORS:
        monkeypatch.setenv("ROCKE_LLVM_FLAVOR", flavor)
        picks[flavor] = [
            r.spec.name for r in gc.dispatch_conv_grouped_all(_req(direction="dgrad"))
        ] + [r.spec.name for r in gc.dispatch_conv_grouped_all(_req())]
    assert len({tuple(v) for v in picks.values()}) == 1
    assert next(iter(picks.values()))


def test_unknown_llvm_flavor_request_is_rejected():
    with pytest.raises(ValueError, match="unknown llvm_flavor"):
        gc.dispatch_conv_grouped(_req(llvm_flavor="llvm-other"))


def test_negative_padding_is_rejected():
    # pad_w=-1 is the internal "use row padding" sentinel; a negative request
    # padding must be refused before the sentinel encoding is applied.
    with pytest.raises(ValueError, match="pad_w"):
        gc.dispatch_conv_grouped(_req(pad_w=-1))
    with pytest.raises(ValueError, match="pad_h"):
        gc.dispatch_conv_grouped(_req(pad_h=-1))


def test_unrecognized_llvm_flavor_env_raises(monkeypatch):
    """A typo'd ROCKE_LLVM_FLAVOR must fail loudly, not fall back to auto-detect."""
    from rocke.core.lower_llvm import _detect_llvm_flavor

    monkeypatch.setenv("ROCKE_LLVM_FLAVOR", "llvm-other")
    with pytest.raises(ValueError, match="llvm-other"):
        _detect_llvm_flavor()


# ---------------------------------------------------------------------------
# Admission and the launch contract agree with the AOT cache's run path
# ---------------------------------------------------------------------------


def _implicit_problem(req):
    from kernels.common.conv_implicit_gemm import ConvProblem

    return ConvProblem(
        N=req.N,
        Hi=req.Hi,
        Wi=req.Wi,
        C=req.C,
        K=req.K,
        Y=req.Y,
        X=req.X,
        sH=req.stride_h,
        sW=req.stride_w,
        pH=req.pad_h,
        pW=req.pad_w,
        dH=req.dilation_h,
        dW=req.dilation_w,
        groups=req.G,
    )


def _direct_problem(req):
    from kernels.common.conv_direct_grouped import DirectConvProblem

    return DirectConvProblem(
        N=req.N,
        H=req.Hi,
        W=req.Wi,
        groups=req.G,
        cpg=req.C // req.G,
        kpg=req.K // req.G,
        KH=req.Y,
        KW=req.X,
        PAD=req.pad_h,
        stride=req.stride_h,
        dtype=req.dtype,
        dil_h=req.dilation_h,
        dil_w=req.dilation_w,
        # As benchmark_direct_conv builds a problem with a column padding.
        pad_w=-1 if req.pad_w == req.pad_h else req.pad_w,
    )


class _HelperCache:
    """Stands in for a kernel cache holding every helper kernel (the MFMA dgrad
    weight transforms, the split-C reduction); records which helper
    identities ``plan_for`` looks up."""

    def __init__(self):
        self.looked_up: list[KernelIdentity] = []

    def entry_meta(self, identity):
        self.looked_up.append(identity)
        return {"kernel_name": "helper"}

    def hsaco_path(self, identity):
        return Path("unused.hsaco")


def _direct_plan(spec, req):
    cache = _HelperCache()
    # The meta a fresh --compile-all entry carries: a wave-parametric build
    # records the wave size it was built at, the identity's.
    meta = {"kernel_name": "k"}
    knobs = json.loads(spec.identity.knobs) if spec.identity.knobs else {}
    if direct_spec_takes_target_wave(spec.algorithm, knobs):
        meta["spec_wave_size"] = spec.identity.wave_size
    plan, why = dks.plan_for(
        cache,
        spec.identity,
        Path("unused.hsaco"),
        meta,
        _direct_problem(req),
        req.arch,
    )
    return plan, why, cache.looked_up


def _cache_side_admits(spec, req) -> bool:
    """Would the AOT run path launch ``spec``'s binary on ``req``?

    Built the way the implicit-GEMM and direct benchmarks build their
    problems, and asked through ``KernelCache.supports_problem`` and
    ``direct_kernel_sweep.plan_for``.
    """
    from benchmarks.common.kernel_cache import KernelCache

    ident = spec.identity
    if ident.dtype_a != req.dtype:
        return False
    if not ident.is_direct:
        from benchmarks.common.benchmark_implicit_gemm_conv import _launch_problem

        problem = _launch_problem(spec.direction, _implicit_problem(req))
        if not KernelCache.supports_problem(ident, problem)[0]:
            return False
        if ident.direction == "wgrad" and ident.two_stage:
            # A two-stage binary launches only at a degree >= 2 into a scratch
            # its i32 ws_bytes can address; the resolution the run path calls
            # raises for any other shape.
            try:
                _wgrad_degree(ident, problem)
            except ValueError:
                return False
        if ident.direction == "wgrad" and ident.arch == _GFX942_WGRAD_ARCH:
            # The packaged engine's numerics rule: a binary the run path could
            # launch, but whose dW would miss the tolerance (or, for the f64
            # accumulators, one kept for longer reductions).
            return not gc.gfx942_wgrad_refused_on_long_reduction(ident, problem)
        return True
    if req.stride_h != req.stride_w:
        return False
    if ident.algorithm == "direct_nongrouped" and req.G != 1:
        return False
    if not KernelCache.supports_problem(ident, _direct_problem(req))[0]:
        return False
    return _direct_plan(spec, req)[0] is not None


@pytest.mark.parametrize("arch, direction, shape", _CASES)
def test_admission_matches_the_aot_run_path(arch, direction, shape):
    req = _case_req(arch, direction, shape)
    # The instances; gfx1250's opt-in Winograd routes are no list's records.
    admitted = [
        r.spec.name
        for r in gc.dispatch_conv_grouped_all(req)
        if isinstance(r.spec, gc.ConvInstanceSpec)
    ]
    expected = [
        s.name
        for s in gc.registered_conv_grouped_instances(arch, direction=direction)
        if _cache_side_admits(s, req)
    ]
    assert admitted == expected
    assert admitted, f"{arch} {shape}: no registered instance runs it"


@pytest.mark.parametrize("arch, direction", sorted(gc._INSTANCE_LISTS))
def test_the_shapes_reach_every_registered_family(arch, direction):
    shapes = _shapes_for(direction, arch)
    families = {
        s.algorithm
        for s in gc.registered_conv_grouped_instances(arch, direction=direction)
    }
    reached = {
        r.spec.algorithm
        for kw in shapes.values()
        for r in gc.dispatch_conv_grouped_all(
            _req(arch=arch, direction=direction, **kw)
        )
        if isinstance(r.spec, gc.ConvInstanceSpec)
    }
    assert reached == families


def _square_padded_direct_variants(arch: str, direction: str) -> set[str]:
    """The registered direct variants of ``arch``/``direction`` that take one
    padding for both axes (outside ``PER_AXIS_PAD_VARIANTS``)."""
    return {
        s.algorithm
        for s in gc.registered_conv_grouped_instances(arch, direction=direction)
        if s.is_direct and s.algorithm not in PER_AXIS_PAD_VARIANTS
    }


@pytest.mark.parametrize("arch, direction", sorted(gc._INSTANCE_LISTS))
def test_every_square_padded_direct_instance_refuses_a_column_padding(arch, direction):
    """``_direct_problem`` passes a column padding of its own on as ``pad_w``;
    every direct instance outside ``PER_AXIS_PAD_VARIANTS`` must refuse it in
    ``direct_spec_for_problem``, or it would launch with ``pad_h`` on both axes
    and write a ``Wo`` the caller did not allocate."""
    variants = _square_padded_direct_variants(arch, direction)
    assert variants, f"{arch} {direction}: no square-padded direct instance"
    # The guard itself, for every registered instance, past the identity's
    # baked-padding match (which may refuse first): it runs before any
    # variant's spec is built, so the reason is the guard's.
    req = _req(arch=arch, direction=direction, pad_h=1, pad_w=2)
    for spec in gc.registered_conv_grouped_instances(arch, direction=direction):
        if not spec.is_direct or spec.algorithm in PER_AXIS_PAD_VARIANTS:
            continue
        launch_spec, why = gc._direct_launch_spec(spec.identity, req)
        assert launch_spec is None, f"{spec.name} builds a spec for pad 1x2"
        assert "one padding for both axes" in why, (spec.name, why)
    # Through the dispatcher: every shape a square-padded instance admits with
    # pad_h == pad_w, re-asked with the column padding one larger (and one
    # smaller where it can be), admits none of them.
    shapes = _shapes_for(direction, arch)
    reached = set()
    for kw in shapes.values():
        base = _req(arch=arch, direction=direction, **kw)
        if base.pad_h != base.pad_w:
            continue
        admitted = {
            r.spec.algorithm
            for r in gc.dispatch_conv_grouped_all(base)
            if isinstance(r.spec, gc.ConvInstanceSpec) and r.spec.algorithm in variants
        }
        if not admitted:
            continue
        reached |= admitted
        for pad_w in (base.pad_w + 1, base.pad_w - 1):
            if pad_w < 0:
                continue
            req = dataclasses.replace(base, pad_w=pad_w)
            wrong = {
                r.spec.name
                for r in gc.dispatch_conv_grouped_all(req)
                if isinstance(r.spec, gc.ConvInstanceSpec)
                and r.spec.algorithm in variants
            }
            assert not wrong, f"pad {base.pad_h}x{pad_w} admitted by {sorted(wrong)}"
    assert reached == variants, f"not exercised: {sorted(variants - reached)}"


class _UploadRecorder:
    """Stands in for the HIP runtime: records the one table a dgrad run
    uploads, and the one scratch a two-stage wgrad run zeroes."""

    PTR = 0x9000

    def __init__(self):
        self.table: tuple[int, ...] = ()
        self.zeroed: tuple[int, int] | None = None

    def alloc(self, nbytes):
        return self.PTR

    def memcpy_h2d(self, dst, src, nbytes):
        import numpy as np

        raw = ctypes.string_at(src, nbytes)
        self.table = tuple(int(v) for v in np.frombuffer(raw, dtype=np.int32))

    def memset(self, ptr, value, nbytes):
        self.zeroed = (ptr, nbytes)


def _wgrad_degree(ident, problem) -> int:
    """The split-K degree the run path launches a split wgrad binary at,
    resolved here independently of gc._wgrad_split_k (not through it), so the
    comparison stays a cross-check of the dispatcher's wiring rather than a
    tautology."""
    from kernels.common.conv_split_k import resolve_conv_split_k

    return resolve_conv_split_k(
        "wgrad",
        problem,
        arch=ident.arch,
        dtype=ident.dtype_d,
        tile_m=ident.tile_m,
        tile_n=ident.tile_n,
        tile_k=ident.tile_k,
        block_size=ident.warp_m * ident.warp_n * ident.wave_size,
        group_merge=ident.group_merge,
        ws_replicas=ident.ws_replicas,
        reduction="workspace" if ident.two_stage else "atomic",
        epilogue=None if ident.two_stage else ident.epilogue,
        allow_unsplit=not ident.two_stage,
    ).split_k


def _stage2_step(ident, problem, ptrs, sizes):
    """The two-stage Stage 2 the implicit-GEMM run path launches after a cached
    two-stage binary (_stage2_reduce / _stage2_launch), with the cached
    shape-independent fold as its identity."""
    from benchmarks.common.benchmark_implicit_gemm_conv import (
        _stage2_launch,
        _ws_replicas_of,
    )
    from kernels.common.conv_wgrad_workspace_reduce import (
        WgradReduceSpec,
        wgrad_reduce_signature,
    )

    s2 = WgradReduceSpec(
        problem=problem,
        dtype_d=ident.dtype_d,
        groups=problem.groups,
        ws_replicas=_ws_replicas_of(ident),
    )
    values, config = _stage2_launch(
        s2,
        ws_ptr=ptrs["ws"],
        ws_bytes=sizes["ws"],
        dw_ptr=ptrs["dw"],
        dw_bytes=sizes["dw"],
    )
    (want,) = gc._instance_helpers(ident)
    assert (want.direction, want.algorithm, json.loads(want.knobs), want.dtype_d) == (
        "direct_wgrad_helper",
        "direct_wgrad_ws_reduce",
        {"ws_replicas": _ws_replicas_of(ident)},
        ident.dtype_d,
    )
    return (
        want,
        tuple(config.grid),
        tuple(config.block),
        [a["name"] for a in wgrad_reduce_signature(s2)],
        ("ws", None, "dw"),
        values,
    )


def _cache_side_plan(spec, req, ptrs, sizes):
    """``(steps, workspaces, table)`` the AOT run path launches, one step being
    ``(identity, grid, block, signature names, buffers, values)``."""
    from benchmarks.common.benchmark_implicit_gemm_conv import (
        _extras_and_grid,
        _launch_problem,
        _signature_for_identity,
    )

    ident = spec.identity
    direction = spec.direction
    if not ident.is_direct:
        problem = _launch_problem(direction, _implicit_problem(req))
        rt = _UploadRecorder()
        split_k = None
        if direction == "wgrad" and ident.arch == _GFX942_WGRAD_ARCH:
            # gfx942's packaged engine launches by its own rule
            # (gc.resolve_wgrad_split_k): a baked split_k == 1 instance has no
            # atomic-accumulate epilogue at all (WgradConvSpec's _needs_atomic)
            # and is held to degree 1; a baked split_k > 1 instance's real
            # launch degree is resolved from the shape, by the same cost model
            # the builder calls on split_k=-1 (a two-stage one may resolve to
            # 1). Resolved here independently of gc._wgrad_split_k (not
            # through it), so this stays a cross-check of the dispatcher's
            # wiring rather than a tautology. Every other arch: the run path's
            # own default (resolve_wgrad_identity_split_k).
            split_k = 1 if ident.split_k == 1 else _wgrad_degree(ident, problem)
        extras, grid = _extras_and_grid(
            direction, problem, ident, rt, ident.dtype_a, split_k=split_k
        )
        buffers = gc._OPERANDS[direction]
        workspaces = {}
        if ident.two_stage:
            # _extras_and_grid allocates and zeroes the real workspace through
            # ``rt`` (its own byte count, matching what the dispatcher's
            # wgrad_workspace_nbytes computes); the kernarg values compared
            # here instead use the fixture's ptrs/sizes, like every other
            # buffer in this test, so ws_ptr/ws_bytes are not tied to rt's
            # internal allocator.
            workspaces["ws"] = extras["ws_bytes"]
            extras = dict(extras, ws_ptr=ptrs["ws"], ws_bytes=sizes["ws"])
        values = ks._launch_values_for(
            direction,
            problem,
            ident,
            tuple(ptrs[b] for b in buffers),
            tuple(sizes[b] for b in buffers),
            extras,
        )
        # The block the AOT cache launches: its entry's recorded block_size
        # (kernel_for_job's meta; a wavelet kernel appends its load waves).
        block = aot_jobs.spec_launch_block_size(
            aot_jobs.spec_for_job(aot_jobs.job_for_identity(ident), ident.dtype_a)
        )
        step = (
            ident,
            tuple(grid),
            (block, 1, 1),
            [a["name"] for a in _signature_for_identity(ident, ident.dtype_a)],
            buffers,
            values,
        )
        if not ident.two_stage:
            return [step], {}, rt.table
        if ident.arch == _GFX942_WGRAD_ARCH:
            return (
                [step, _stage2_step(ident, problem, ptrs, sizes)],
                workspaces,
                rt.table,
            )
        # Stage 2: the reduce helper, built exactly as
        # benchmark_implicit_gemm_conv._stage2_reduce/_stage2_launch build it
        # for a real two-stage run, but without compiling it -- the plan
        # comparison only needs its spec/grid/signature/values.
        from kernels.common.conv_implicit_gemm_wgrad import _DEFAULT_WS_REPLICAS
        from kernels.common.conv_wgrad_workspace_reduce import (
            WgradReduceSpec,
            wgrad_reduce_grid,
            wgrad_reduce_signature,
        )
        from kernels.conv.direct_aot_jobs import wgrad_reduce_identity

        ws_replicas = ident.ws_replicas or _DEFAULT_WS_REPLICAS
        s2_spec = WgradReduceSpec(
            problem=problem,
            dtype_d=ident.dtype_d,
            groups=problem.groups,
            ws_replicas=ws_replicas,
        )
        s2_values = {
            "ws_ptr": ptrs["ws"],
            "dw_ptr": ptrs["dw"],
            "wg_M": s2_spec.wg_M,
            "wg_N": s2_spec.wg_N,
            "ws_bytes": sizes["ws"],
            "dw_bytes": sizes["dw"],
            "groups": s2_spec.groups,
        }
        reduce_id = dataclasses.replace(
            wgrad_reduce_identity(
                ident.arch,
                ident.wave_size,
                ws_replicas,
                ident.dtype_d,
                dtype_d=ident.dtype_d,
            ),
            llvm_flavor=ident.llvm_flavor,
        )
        s2_step = (
            reduce_id,
            tuple(wgrad_reduce_grid(s2_spec)),
            (s2_spec.block_size, 1, 1),
            [a["name"] for a in wgrad_reduce_signature(s2_spec)],
            ("ws", None, "dw"),
            s2_values,
        )
        return [step, s2_step], workspaces, rt.table
    plan, why, helpers = _direct_plan(spec, req)
    assert plan is not None, why
    run_steps = list(plan.steps)
    workspaces = dict(plan.workspaces)
    cast = None
    if (
        ident.arch == _GFX942_WGRAD_ARCH
        and ident.direction == "direct_wgrad"
        and ident.dtype_a != "fp32"
    ):
        # The run path times the fp32 dW the pipeline accumulates, written
        # straight into dw; gfx942's plans write the request's 16-bit dw:
        # that fp32 dW is a scratch (after a folded family's partial slots
        # in ws) and a one-slab Stage 2 casts it into dw, as the gfx942 AOT
        # adapter's plan does.
        dw32 = "ws_dw" if ident.algorithm in DIRECT_WGRAD_FOLDED else "ws"
        run_steps = [
            dataclasses.replace(
                st, buffers=tuple(dw32 if b == "dw" else b for b in st.buffers)
            )
            for st in run_steps
        ]
        cast = _direct_wgrad_cast(ident, _direct_problem(req), dw32, ptrs, sizes)
        workspaces[dw32] = cast[-1]
    steps = [
        (
            identity,
            tuple(step.grid),
            tuple(step.block),
            [a["name"] for a in step.signature],
            step.buffers,
            dks.launch_values(step, ptrs, sizes),
        )
        # The split-C reduction and a folded wgrad's fold both run after the
        # conv pass; every other helper (the MFMA dgrad weight transforms)
        # before it.
        for identity, step in zip(
            (
                (ident, *helpers)
                if gc._split_c(ident) > 1 or ident.algorithm in DIRECT_WGRAD_FOLDED
                else (*helpers, ident)
            ),
            run_steps,
            strict=True,
        )
    ]
    if cast is not None:
        steps.append(cast[:-1])
    return steps, workspaces, ()


def _direct_wgrad_cast(ident, problem, src, ptrs, sizes):
    """The cast step a 16-bit direct wgrad plan ends with, as the gfx942 AOT
    adapter builds it, plus its fp32 dW's byte size."""
    from kernels.common.conv_wgrad_workspace_reduce import (
        wgrad_reduce_aot_spec,
        wgrad_reduce_signature,
    )
    from kernels.conv.direct_aot_jobs import wgrad_ws_reduce_identity

    reduce_spec = wgrad_reduce_aot_spec(ident.dtype_a, 1)
    wg_m, wg_n = problem.total_k, problem.KH * problem.KW * problem.cpg
    cast_id = dataclasses.replace(
        wgrad_ws_reduce_identity(ident.arch, ident.wave_size, 1, ident.dtype_a),
        llvm_flavor=ident.llvm_flavor,
    )
    return (
        cast_id,
        (-(-wg_n // reduce_spec.tile_n), -(-wg_m // reduce_spec.tile_m), 1),
        (reduce_spec.block_size, 1, 1),
        [a["name"] for a in wgrad_reduce_signature(reduce_spec)],
        (src, None, "dw"),
        {
            "ws_ptr": ptrs[src],
            "dw_ptr": ptrs["dw"],
            "wg_M": wg_m,
            "wg_N": wg_n,
            "ws_bytes": sizes[src],
            "dw_bytes": sizes["dw"],
            "groups": 1,
        },
        4 * wg_m * wg_n,
    )


_PTRS = {
    name: 0x1000 * (i + 1)
    for i, name in enumerate(
        (
            "x", "w", "y", "dy", "dx", "dw", "dw16", "ws", "ws_dw",
            "ws_t", "ws_coa", "ws_split",
        )  # fmt: skip
    )
}
_PTRS["sub_gemms"] = _UploadRecorder.PTR
_SIZES = {name: 100 + i for i, name in enumerate(_PTRS)}


@pytest.mark.parametrize("arch, direction, shape", _CASES)
def test_launch_plan_matches_the_aot_run_path(arch, direction, shape):
    for result in gc.dispatch_conv_grouped_all(_case_req(arch, direction, shape)):
        if not isinstance(result.spec, gc.ConvInstanceSpec):
            continue  # an opt-in Winograd route (test_conv_winograd_*_dispatch)
        name = result.spec.name
        plan = gc.launch_plan_for(result.request, result.spec)
        got = [
            (
                s.identity,
                s.grid,
                s.block,
                [a["name"] for a in s.signature],
                s.buffers,
                plan.values(s, _PTRS, _SIZES),
            )
            for s in plan.steps
        ]
        want, workspaces, table = _cache_side_plan(
            result.spec, result.request, _PTRS, _SIZES
        )
        assert got == want, name
        assert dict(plan.workspaces) == workspaces, name
        assert plan.sub_gemm_table == table, name
        # The dispatch result describes the instance's own kernel: the last
        # step, but for a split-C instance, a two-stage wgrad instance, or a
        # direct wgrad instance (a folded one's fold, a gfx942 16-bit one's
        # cast), whose reduction/fold/cast runs after it (first step is the
        # instance's own kernel).
        _ident = result.spec.identity
        own_first = (
            gc._split_c(_ident) > 1
            or _ident.two_stage
            or _ident.direction == "direct_wgrad"
        )
        own = plan.steps[0 if own_first else -1]
        assert own.identity == result.spec.identity, name
        assert (result.grid, result.block) == (own.grid, own.block), name
        assert result.signature == own.signature, name
        for s in plan.steps:
            assert set(plan.values(s, _PTRS, _SIZES)) == {
                a["name"] for a in s.signature
            }, name


# The runtime-channel MFMA dgrad (direct_dgrad_mfma_rtc) runs its own pair of
# weight transforms, which take the per-group channel counts as kernargs. No
# list registers one yet, so the parametrized test above never meets it.
_RTC_DGRAD = (
    "dgrad-direct_dgrad_mfma_rtc-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-block_groups=1-"
    "block_h=8-block_q=16-fold_k32=true-k_atoms=10-m_tiles=1-persistent_grid=false-"
    "runtime_k_loop=false-waves_k=2-waves_q=1-wave64-gfx950-llvm22"
)


def test_launch_plan_of_the_runtime_channel_mfma_dgrad():
    identity = KernelIdentity.from_label(_RTC_DGRAD)
    spec = gc.ConvInstanceSpec(
        name=_RTC_DGRAD,
        identity=identity,
        block=gc._instance_block(identity),
        helpers=gc._instance_helpers(identity),
    )
    req = _case_req("gfx950", "dgrad", "grouped_cpg4_kpg320")
    ok, why = gc._admits(identity, req)
    assert ok, why
    assert [h.algorithm for h in spec.helpers] == [
        "direct_dgrad_transpose_rtc",
        "direct_dgrad_reorganize_rtc",
    ]
    plan = gc.launch_plan_for(req, spec)
    got = [
        (
            s.identity,
            s.grid,
            s.block,
            [a["name"] for a in s.signature],
            s.buffers,
            plan.values(s, _PTRS, _SIZES),
        )
        for s in plan.steps
    ]
    want, workspaces, _ = _cache_side_plan(spec, req, _PTRS, _SIZES)
    assert got == want
    assert dict(plan.workspaces) == workspaces


def test_launch_plan_of_an_fprop_single_instance_with_cpg_ne_kpg():
    """Every registered fused/4c row has cpg == kpg (direct_grouped_dgrad_4c
    fixes cpg == kpg == 4 by construction), where the transposed problem
    equals the original -- not enough to catch a launch plan reading the
    wrong one. Pin a fused instance with cpg != kpg against the AOT run path,
    which is unambiguous about which problem is transposed."""
    (base,) = [
        i.identity
        for i in gc.registered_conv_grouped_instances("gfx950", direction="dgrad")
        if i.identity.algorithm == "direct_grouped_dgrad_fused" and i.identity.cpg == 8
    ][:1]
    identity = dataclasses.replace(base, cpg=8, kpg=16)
    spec = gc.ConvInstanceSpec(
        name=identity.label(),
        identity=identity,
        block=gc._instance_block(identity),
        helpers=gc._instance_helpers(identity),
    )
    req = _req(arch="gfx950", direction="dgrad", N=2, C=32, K=64, G=4, Hi=56, Wi=56)
    ok, why = gc._admits(identity, req)
    assert ok, why
    assert not spec.helpers
    plan = gc.launch_plan_for(req, spec)
    got = [
        (
            s.identity,
            s.grid,
            s.block,
            [a["name"] for a in s.signature],
            s.buffers,
            plan.values(s, _PTRS, _SIZES),
        )
        for s in plan.steps
    ]
    want, workspaces, _ = _cache_side_plan(spec, req, _PTRS, _SIZES)
    assert got == want
    assert dict(plan.workspaces) == workspaces


@pytest.mark.parametrize(
    "direction,shape",
    [
        (d, s)
        for d, shapes in (("fwd", _SHAPES), ("dgrad", _DGRAD_SHAPES))
        for s in shapes
        if s.endswith(("_folds", "_folds_bf16"))
    ],
)
def test_the_folding_shapes_fold(direction, shape):
    from kernels.common.conv_implicit_gemm_dgrad import fold_width

    req = _case_req(_ARCH, direction, shape)
    p = _implicit_problem(req)
    assert fold_width(p) != p
    # Admission, grid and kernargs all read the folded problem.
    assert gc._gemm_problem(req) == fold_width(p)


# The patch-embedding dgrad (DgradConvSpec.patch) runs one record over the
# filter's (y, x, c). No list registers one yet, so the parametrized tests
# never meet it; the AOT run path must hand its binary that record too, not
# the Y*X tilde records of C columns each.
_PATCH_DGRAD = (
    "dgrad-implicit_gemm-bf16-2d-t128x256x64-w2x4-a16x16x32-v8x8x8-mem-"
    "cshuffle-kouter-ukd-patch-msg1024-wave64-gfx950-llvm22"
)


def test_launch_plan_of_the_patch_dgrad():
    from kernels.common.conv_implicit_gemm_dgrad import (
        fold_width,
        pack_sub_gemm_buffer,
        patch_sub_gemms,
    )

    identity = KernelIdentity.from_label(_PATCH_DGRAD)
    spec = gc.ConvInstanceSpec(
        name=_PATCH_DGRAD,
        identity=identity,
        block=gc._instance_block(identity),
    )
    req = _case_req("gfx950", "dgrad", "patch16_stem_folds_bf16")
    ok, why = gc._admits(identity, req)
    assert ok, why
    assert _cache_side_admits(spec, req)
    plan = gc.launch_plan_for(req, spec)
    (step,) = plan.steps
    got = (
        step.identity,
        step.grid,
        step.block,
        [a["name"] for a in step.signature],
        step.buffers,
        plan.values(step, _PTRS, _SIZES),
    )
    want, workspaces, table = _cache_side_plan(spec, req, _PTRS, _SIZES)
    assert [got] == want
    assert dict(plan.workspaces) == workspaces
    assert plan.sub_gemm_table == table
    # One record of all Y*X*C = 768 columns, on the folded problem.
    p = fold_width(_implicit_problem(req))
    (sg,) = patch_sub_gemms(p, identity.tile_m, identity.tile_n, identity.tile_k)
    assert sg.gemm_n == req.Y * req.X * req.C
    assert plan.num_sub_gemms == 1
    assert table == tuple(pack_sub_gemm_buffer([sg], identity.tile_m, identity.tile_n))


def test_dispatch_refuses_an_out_nchw_twin():
    """An NCHW-output twin (out_nchw) stores channels-first; dispatch runs
    NHWC requests only, so it is never admitted, though its base is."""
    identity = KernelIdentity.from_label(_PATCH_DGRAD)
    req = _case_req("gfx950", "dgrad", "patch16_stem_folds_bf16")
    assert gc._admits(identity, req)[0]
    ok, why = gc._admits(dataclasses.replace(identity, out_nchw=2), req)
    assert (ok, why) == (False, "out_nchw kernels store NCHW; dispatch is NHWC only")


# ---------------------------------------------------------------------------
# Selection and pins
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("arch", "direction"),
    sorted(k for k in gc._INSTANCE_LISTS if k[1] in ("dgrad", "wgrad")),
)
def test_default_pick_is_the_first_admitted_instance_by_label_order(arch, direction):
    """With no ranker, a set-semantics direction's default pick is
    deterministic (sorted by label), not dependent on the list file's on-disk
    order (a list is a set) -- see ``gc._SET_SEMANTICS_DIRECTIONS``. fwd is
    scoped out: its on-disk order is a hand-tuned family preference,
    exercised below. The dgrad engines rank their candidates themselves (a
    trained ranker, else the native fallback score), so no family outranks
    another here."""
    assert direction in gc._SET_SEMANTICS_DIRECTIONS
    order = {
        name: i
        for i, name in enumerate(sorted(_listed_names(_LISTS[(arch, direction)])))
    }
    for kw in _shapes_for(direction, arch).values():
        req = _req(arch=arch, direction=direction, **kw)
        admitted = [r.spec.name for r in gc.dispatch_conv_grouped_all(req)]
        assert admitted == sorted(admitted, key=order.__getitem__)
        assert gc.dispatch_conv_grouped(req).spec.name == admitted[0]
        assert [s.name for s in gc.conv_grouped_sweep_space(req)] == admitted


def test_fwd_default_pick_follows_the_list_files_on_disk_priority_order():
    """fwd is not in ``gc._SET_SEMANTICS_DIRECTIONS``: its default (no
    ``ranker``) pick is the first admitted instance in ``gfx950_fwd.json``'s
    own on-disk order, a hand-tuned family preference (e.g. the windowed
    depthwise kernel sorting first in its catalog) that label order does not
    reproduce."""
    order = {name: i for i, name in enumerate(_listed_names(_LISTS[(_ARCH, "fwd")]))}
    for kw in _SHAPES.values():
        req = _req(**kw)
        admitted = [r.spec.name for r in gc.dispatch_conv_grouped_all(req)]
        assert admitted == sorted(admitted, key=order.__getitem__)
        assert gc.dispatch_conv_grouped(req).spec.name == admitted[0]
        assert [s.name for s in gc.conv_grouped_sweep_space(req)] == admitted


@pytest.mark.parametrize(
    "shape",
    [
        s
        for s in _SHAPES
        if s.startswith("depthwise")
        # depthwise11x11 is a 11x11 depthwise shape the AOT-packaged
        # fwd dispatcher (gfx950_fwd.json, trimmed to the 233/dtype
        # instances the AOT catalog ships) carries no direct_depthwise
        # candidate for; it falls back to implicit_gemm, same as every
        # other non-depthwise shape. depthwise11x11_g32 still admits a
        # direct_depthwise candidate under the trim, but not the tiled one
        # this test otherwise expects for a non-windowed shape -- it picks
        # direct_depthwise_spatial instead. Both are covered instead by
        # test_fwd_default_pick_follows_the_list_files_on_disk_priority_order,
        # which asserts on whatever the on-disk order actually admits.
        # depthwise11x11_g32_bf16 is depthwise11x11_g32 in bf16.
        and s not in ("depthwise11x11", "depthwise11x11_g32", "depthwise11x11_g32_bf16")
    ],
)
def test_depthwise_shapes_default_to_the_direct_depthwise_kernel(shape):
    """A depthwise-shaped request must not fall back to a generic IGEMM tile
    just because it happens to come earlier in the list -- the direct
    depthwise candidates are admitted only for genuinely depthwise shapes
    (cpg=kpg=1), so they are listed ahead of implicit_gemm so they win
    whenever both are admitted. The windowed MFMA forward
    (direct_depthwise_win: stride 1, "same" padding, channels a multiple of 8)
    leads; the tiled kernel takes the rest. This pins fwd's hand-tuned
    priority order (gfx950_fwd.json's own file order): moving the tiled
    records ahead of the windowed ones changes the default pick and fails
    here.
    """
    kw = _SHAPES[shape]
    req = _req(**kw)
    windowed = kw.get("stride_h", 1) == 1 and kw.get("Y", 3) <= 9 and kw["C"] % 8 == 0
    want = "direct_depthwise_win" if windowed else "direct_depthwise_tiled"
    assert gc.dispatch_conv_grouped(req).spec.algorithm == want


def test_spec_id_pins_one_instance():
    req = _req(**_SHAPES["depthwise7x7"])
    admitted = [r.spec.name for r in gc.dispatch_conv_grouped_all(req)]
    last = admitted[-1]
    pinned = gc.dispatch_conv_grouped(_req(**_SHAPES["depthwise7x7"], spec_id=last))
    assert pinned.spec.name == last
    assert pinned.kernel_id.spec_id == last


def test_pin_to_an_instance_that_cannot_run_the_shape_is_refused():
    vec8 = next(
        s.name
        for s in gc.registered_conv_grouped_instances(_ARCH)
        if not s.is_direct and s.identity.vector_size_a == 8 and s.dtype == "fp16"
    )
    with pytest.raises(PinRefused, match="not divisible by vector_size_a"):
        gc.dispatch_conv_grouped(_req(C=3, K=64, spec_id=vec8))


def test_a_pin_no_candidate_matches_says_so():
    """A pinned algorithm no registered candidate has is refused with that reason,
    not as an empty registry."""
    with pytest.raises(
        ValueError,
        match=r"no candidate matches algorithm='no_such_family', spec_id='auto'",
    ):
        gc.dispatch_conv_grouped(_req(algorithm="no_such_family"))


def test_algorithm_pin_keeps_one_family():
    # depthwise_s2: the registered direct_depthwise_tiled instances are stride-2
    # only, so a stride-1 shape would admit none and the pin would prove nothing.
    req = _req(**_SHAPES["depthwise_s2"], algorithm="direct_depthwise_tiled")
    results = gc.dispatch_conv_grouped_all(req)
    assert results
    assert {r.spec.algorithm for r in results} == {"direct_depthwise_tiled"}
    assert gc.dispatch_conv_grouped(req).spec.algorithm == "direct_depthwise_tiled"


def _dgrad_families(arch: str) -> set[str]:
    return {
        s.algorithm
        for s in gc.registered_conv_grouped_instances(arch, direction="dgrad")
    }


def _dgrad_reqs_admitting(arch: str, **pins) -> list[gc.ConvGroupedRequest]:
    """The dgrad requests of :data:`_DGRAD_SHAPES` on ``arch`` (with ``pins``)
    some instance admits."""
    reqs = [
        _req(arch=arch, direction="dgrad", **pins, **kw)
        for kw in _DGRAD_SHAPES.values()
    ]
    return [r for r in reqs if gc.dispatch_conv_grouped_all(r)]


@pytest.mark.parametrize("arch", _DGRAD_ARCHES)
def test_each_dgrad_family_of_the_arch_can_be_pinned(arch):
    """``algorithm=`` keeps exactly the pinned family, on the request's arch only,
    for every dgrad family ``arch`` registers."""
    for family in sorted(_dgrad_families(arch)):
        reqs = _dgrad_reqs_admitting(arch, algorithm=family)
        assert reqs, f"no shape reaches {arch}'s {family}"
        for req in reqs:
            results = gc.dispatch_conv_grouped_all(req)
            assert {r.spec.algorithm for r in results} == {family}
            assert {r.spec.identity.arch for r in results} == {arch}
            assert gc.dispatch_conv_grouped(req).spec.algorithm == family


@pytest.mark.parametrize("arch", _DGRAD_ARCHES)
def test_a_dgrad_pin_outside_the_arch_cohort_is_refused(arch):
    """A family or an instance of another arch's cohort is never admitted, even on
    a shape it serves there: the pin is refused with the arch gate's reason."""
    foreign = {
        family: other
        for other in _DGRAD_ARCHES
        if other != arch
        for family in _dgrad_families(other) - _dgrad_families(arch)
    }
    assert foreign, f"every dgrad family is {arch}'s too"
    for family, other in sorted(foreign.items()):
        served = _dgrad_reqs_admitting(other, algorithm=family)
        assert served
        req = dataclasses.replace(served[0], arch=arch)
        assert not gc.dispatch_conv_grouped_all(req)
        with pytest.raises(ValueError, match=f"arch '{arch}' not in"):
            gc.dispatch_conv_grouped(req)
    for other in _DGRAD_ARCHES:
        if other == arch:
            continue
        req = _dgrad_reqs_admitting(other)[0]
        pinned = gc.dispatch_conv_grouped(req).spec.name
        with pytest.raises(PinRefused, match=f"arch '{arch}' not in"):
            gc.dispatch_conv_grouped(
                dataclasses.replace(req, arch=arch, spec_id=pinned)
            )


# A shape that reaches each gfx950 wgrad family.
_WGRAD_FAMILY_SHAPES = {
    "implicit_gemm": dict(),
    "direct_wgrad_tiled": dict(),
    "direct_wgrad_dw": dict(C=64, K=64, G=64, Hi=56, Wi=56),
    "direct_wgrad_dw_mfma": dict(C=64, K=64, G=64, Hi=56, Wi=56),
    "direct_wgrad_gather": dict(C=256, K=256, G=32, Hi=56, Wi=56),
    "direct_wgrad_grouped_mfma": dict(C=256, K=256, G=32, Hi=56, Wi=56),
    "direct_wgrad_dw_cols": dict(
        C=3, K=3, G=3, Hi=224, Wi=224, Y=11, X=11, pad_h=5, pad_w=5
    ),
}


def test_each_wgrad_family_can_be_pinned():
    """``algorithm=`` keeps exactly the pinned family, on gfx950 only, for every
    wgrad family gfx950 registers."""
    families = {
        e.identity.algorithm
        for e in gc.registered_conv_grouped_instances(_ARCH, direction="wgrad")
    }
    assert families == set(_WGRAD_FAMILY_SHAPES)
    for family, shape in sorted(_WGRAD_FAMILY_SHAPES.items()):
        req = _req(direction="wgrad", algorithm=family, **shape)
        results = gc.dispatch_conv_grouped_all(req)
        assert results, family
        assert {r.spec.algorithm for r in results} == {family}
        assert {r.spec.identity.arch for r in results} == {_ARCH}
        assert gc.dispatch_conv_grouped(req).spec.algorithm == family


def test_a_wgrad_spec_id_pin_selects_it_and_is_refused_off_gfx950():
    """A wgrad ``spec_id`` pin returns that instance; the same pin, or a family
    pin, on an arch with no wgrad list is refused with the arch gate's reason."""
    req = _req(direction="wgrad")
    pinned = gc.dispatch_conv_grouped(req).spec.name
    again = gc.dispatch_conv_grouped(dataclasses.replace(req, spec_id=pinned))
    assert again.spec.name == pinned
    elsewhere = dataclasses.replace(req, arch="gfx1250")
    with pytest.raises(PinRefused):
        gc.dispatch_conv_grouped(dataclasses.replace(elsewhere, spec_id=pinned))
    with pytest.raises(ValueError, match="arch 'gfx1250' not in"):
        gc.dispatch_conv_grouped(
            dataclasses.replace(elsewhere, algorithm="direct_wgrad_tiled")
        )


@pytest.mark.parametrize(
    "kw",
    [
        # One K tile (N*Ho*Wo = 1): no two-stage instance can split it.
        dict(N=1, C=64, K=64, G=64, Hi=1, Wi=1, Y=1, X=1, pad_h=0, pad_w=0),
        dict(N=1, C=64, K=64, G=64, Hi=2, Wi=2, Y=1, X=1, pad_h=0, pad_w=0),
    ],
)
def test_wgrad_two_stage_instance_that_cannot_split_is_not_admitted(kw):
    """A two-stage wgrad instance whose launch degree cannot be resolved is a
    refusal at admission, not a ValueError out of the dispatch."""
    req = _req(direction="wgrad", **kw)
    results = gc.dispatch_conv_grouped_all(req)
    assert not any(r.spec.identity.two_stage for r in results)
    refusals = [
        gc._admits(spec.identity, req)
        for spec in gc.registered_conv_grouped_instances(_ARCH, direction="wgrad")
        if spec.identity.two_stage
    ]
    assert not any(ok for ok, _ in refusals)
    # At least one is refused for the split alone (it passes rocKE's offer).
    assert any("no room to split" in why for _, why in refusals)
    if results:
        gc.dispatch_conv_grouped(req)
        for r in results:
            gc.launch_plan_for(req, r.spec)


def test_wgrad_two_stage_instance_whose_reduce_grid_overflows_is_not_admitted():
    """K=300000 at one group puts Stage 2's grid y (``ceil(K / tile_m)``) at
    75000, past 65535, while Stage 1 fits: no two-stage instance is admitted
    (each is refused naming the reduce grid), and every admitted plan builds."""
    req = _req(
        direction="wgrad",
        N=256,
        C=1,
        K=300000,
        G=1,
        Hi=2,
        Wi=2,
        Y=1,
        X=1,
        pad_h=0,
        pad_w=0,
    )
    results = gc.dispatch_conv_grouped_all(req)
    assert not any(r.spec.identity.two_stage for r in results)
    refusals = [
        gc._admits(spec.identity, req)[1]
        for spec in gc.registered_conv_grouped_instances(_ARCH, direction="wgrad")
        if spec.identity.two_stage
    ]
    assert any(why.startswith("wgrad reduce grid: grid y = 75000") for why in refusals)
    for r in results:
        gc.launch_plan_for(req, r.spec)


def test_every_wgrad_plan_states_the_dtype_of_the_dw_it_writes():
    """``dw`` is native for implicit GEMM, fp32 for this dispatcher's folded
    direct pipelines and for a direct_wgrad_tiled kernel at dw16=0 (which adds
    fp32 into it), and a dw16 tiled kernel writes ``dw16`` natively: a
    launcher sizes each from the plan, not from the request's dtype. A plan
    that accumulates into ``dw`` says so in ``zero_outputs``."""
    from kernels.conv.direct_variants import DIRECT_WGRAD_FOLDED, DIRECT_WGRAD_TILED

    seen = set()
    for kw in _WGRAD_SHAPES.values():
        req = _req(direction="wgrad", **kw)
        for result in gc.dispatch_conv_grouped_all(req):
            ident = result.spec.identity
            plan = gc.launch_plan_for(req, result.spec)
            written = {s.buffers[2] for s in plan.steps} & {"dw", "dw16"}
            assert written and written <= set(plan.buffer_dtypes), ident.label()
            zero = ()
            if not ident.is_direct:
                want, kind = {"dw": ident.dtype_d}, "implicit"
                if not ident.two_stage and (plan.split_k > 1 or ident.split_k > 1):
                    zero = ("dw",)
            elif ident.algorithm in DIRECT_WGRAD_FOLDED:
                want, kind = {"dw": "fp32"}, "folded"
            elif gc._instance_knobs(ident).get("dw16"):
                want, kind = {"dw16": ident.dtype_a}, "dw16"
            else:
                assert ident.algorithm == DIRECT_WGRAD_TILED, ident.label()
                want, kind, zero = {"dw": "fp32"}, "tiled_fp32_dw", ("dw",)
            assert dict(plan.buffer_dtypes) == want, ident.label()
            assert plan.zero_outputs == zero, ident.label()
            seen.add(kind)
    assert seen == {"implicit", "folded", "dw16", "tiled_fp32_dw"}


#: dgrad problems on which an implicit-GEMM instance's records cover dX or
#: leave rows or columns of it out: strides inside and past the filter, a
#: strided dilation, and 2x2 patch embeddings that tile dX, stop short of an
#: odd extent (a patch kernel skips the edge; a tilde kernel stores its zeros)
#: or leave gaps between the patches.
_DGRAD_DX_SHAPES = {
    "dense3x3_stride2": dict(stride_h=2, stride_w=2),
    "pointwise_stride2": dict(Y=1, X=1, pad_h=0, pad_w=0, stride_h=2, stride_w=2),
    "pointwise_stride3": dict(
        Hi=8, Wi=9, Y=1, X=1, pad_h=0, pad_w=0, stride_h=3, stride_w=3
    ),
    "dense3x3_stride2_dilated2": dict(
        Hi=9,
        Wi=10,
        pad_h=2,
        pad_w=2,
        stride_h=2,
        stride_w=2,
        dilation_h=2,
        dilation_w=2,
    ),
    "patch2_tiles": dict(
        Hi=8, Wi=16, Y=2, X=2, pad_h=0, pad_w=0, stride_h=2, stride_w=2
    ),
    "patch2_odd_extent": dict(
        Hi=9, Wi=17, Y=2, X=2, pad_h=0, pad_w=0, stride_h=2, stride_w=2
    ),
    "patch2_stride3": dict(
        Hi=9, Wi=12, Y=2, X=2, pad_h=0, pad_w=0, stride_h=3, stride_w=3
    ),
}


def _dx_pixels_stored(problem, sub_gemms, patch: bool) -> set:
    """The dX pixels the records of an implicit-GEMM dgrad launch store, by
    marking each: record rows ``d_h_offset + d_h_stride * t`` by columns
    ``d_w_offset + d_w_stride * t``, a ``Y x X`` patch from each for a patch
    kernel."""
    height, width = (problem.Y, problem.X) if patch else (1, 1)
    stored = set()
    for sg in sub_gemms:
        rows = {
            sg.d_h_offset + sg.d_h_stride * t + y
            for t in range(sg.h_tilde_slice)
            for y in range(height)
        }
        cols = {
            sg.d_w_offset + sg.d_w_stride * t + x
            for t in range(sg.w_tilde_slice)
            for x in range(width)
        }
        stored |= {(h, w) for h in rows for w in cols}
    return stored


@pytest.mark.parametrize("arch", _DGRAD_ARCHES)
def test_a_dgrad_plan_has_dx_zeroed_where_its_records_leave_it_unwritten(arch):
    """An implicit-GEMM dgrad kernel stores the dX rows and columns its
    sub-GEMM records map to and no others: where they leave part of dX out
    (its gradient is zero there), the plan names ``dx`` in ``zero_outputs``
    for the caller to clear, as the packaged plan's ``zero_dx`` does. A plan
    whose records cover dX, and every direct plan, has nothing cleared."""
    from kernels.common.conv_implicit_gemm_dgrad import fold_width
    from kernels.conv.kernel_identity import dgrad_sub_gemms

    seen = set()
    for kw in _DGRAD_DX_SHAPES.values():
        req = _req(arch=arch, direction="dgrad", **kw)
        problem = fold_width(_implicit_problem(req))
        every = {(h, w) for h in range(problem.Hi) for w in range(problem.Wi)}
        for result in gc.dispatch_conv_grouped_all(req):
            ident = result.spec.identity
            plan = gc.launch_plan_for(req, result.spec)
            if ident.is_direct:
                assert plan.zero_outputs == (), ident.label()
                continue
            stored = _dx_pixels_stored(
                problem, dgrad_sub_gemms(ident, problem), ident.patch
            )
            whole = every <= stored
            assert plan.zero_outputs == (() if whole else ("dx",)), ident.label()
            seen.add(("patch" if ident.patch else "tilde", whole))
    # Both answers for each form the arch ships (gfx1250 has no patch kernel).
    forms = {"tilde"} | ({"patch"} if arch in ("gfx942", "gfx950") else set())
    assert seen == {(form, whole) for form in forms for whole in (True, False)}


def test_wgrad_request_can_refuse_the_16bit_atomic_split_k():
    """``allow_16bit_atomic_split_k=False`` drops exactly the single-stage
    split-K implicit-GEMM instances (the packed 16-bit atomic) and keeps every
    other candidate, as the provider engine's opt-out does; the default keeps
    the request's hash."""
    seen_refused = False
    for kw in _WGRAD_SHAPES.values():
        req = _req(direction="wgrad", **kw)
        refusing = dataclasses.replace(req, allow_16bit_atomic_split_k=False)
        allowed = {r.spec.name for r in gc.dispatch_conv_grouped_all(req)}
        kept = {r.spec.name for r in gc.dispatch_conv_grouped_all(refusing)}
        assert kept <= allowed
        for result in gc.dispatch_conv_grouped_all(req):
            ident = result.spec.identity
            atomic = not ident.is_direct and ident.split_k > 1 and not ident.two_stage
            assert (result.spec.name in kept) == (not atomic), ident.label()
            seen_refused |= atomic
    assert seen_refused
    req = _req(direction="wgrad")
    assert "allow_16bit_atomic_split_k" not in req.normalized()
    assert (
        dataclasses.replace(req, allow_16bit_atomic_split_k=False).normalized()[
            "allow_16bit_atomic_split_k"
        ]
        is False
    )
    # fwd and dgrad never read the flag, so it never splits their hash.
    for direction in ("fwd", "dgrad"):
        fwd = _req(direction=direction)
        assert (
            dataclasses.replace(fwd, allow_16bit_atomic_split_k=False).normalized()
            == fwd.normalized()
        )


@pytest.mark.parametrize("bad", ["false", "", 0, 1, None])
def test_wgrad_request_rejects_non_bool_16bit_atomic_setting(bad):
    """A non-bool ``allow_16bit_atomic_split_k`` (a truthy string such as
    "false") cannot be built, directly or through ``dataclasses.replace``: it
    would otherwise be read by truthiness and admit the atomic instances the
    caller meant to opt out of."""
    with pytest.raises(ValueError, match="allow_16bit_atomic_split_k"):
        dataclasses.replace(_req(direction="wgrad"), allow_16bit_atomic_split_k=bad)


@pytest.mark.parametrize("first_bool", [True, False])
@pytest.mark.parametrize("value", [False, True])
def test_16bit_atomic_setting_int_twin_is_never_served_from_the_bool_cache(
    first_bool, value
):
    """0 == False and 1 == True hash alike, so the cached request check must
    not be able to answer for the int twin: dispatch the bool first, then
    build the int (and the reverse order); the int never builds."""
    base = _req(direction="wgrad")
    twin = int(value)

    def build_int():
        with pytest.raises(ValueError, match="allow_16bit_atomic_split_k"):
            dataclasses.replace(base, allow_16bit_atomic_split_k=twin)

    if not first_bool:
        build_int()
    gc.dispatch_conv_grouped_all(
        dataclasses.replace(base, allow_16bit_atomic_split_k=value)
    )
    build_int()


# ---------------------------------------------------------------------------
# The list file: canonical, and its loader refuses a broken one
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    sorted(_LISTS.values()),
    ids=lambda p: p.name,
)
def test_instance_list_file_is_canonical(path):
    """Fix with ``instance_list.py format``. Every direction is covered:
    ``format_instance_list`` sorts by label only for a set-semantics
    direction (dgrad) and otherwise preserves ``lst.identities``'s on-disk
    order, so running this (or ``format``) on fwd cannot destroy its
    hand-tuned priority order."""
    lst = gc.load_instance_list(path)
    assert path.read_text(encoding="utf-8") == gc.format_instance_list(lst)


def _implicit_record() -> dict:
    return {
        "algorithm": "implicit_gemm",
        "dtype": "fp16",
        "tile": [32, 32, 64],
        "warps": [2, 2],
        "warp_tile": [16, 16, 32],
        "vector": [8, 8, 8],
        "pipeline": "mem",
        "epilogue": "cshuffle",
        "unroll_k": True,
        "grouped": True,
    }


def _write_list(tmp_path, records, **header) -> Path:
    doc = {
        "arch": _ARCH,
        "direction": "fwd",
        "defaults": {"llvm_flavor": "llvm22", "wave_size": 64},
        "instances": records,
    }
    doc.update(header)
    path = tmp_path / "list.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_instance_record_spells_the_label(tmp_path):
    path = _write_list(tmp_path, [_implicit_record()])
    (identity,) = gc.load_instance_list(path).identities
    assert identity.label() == (
        "fwd-implicit_gemm-fp16-2d-t32x32x64-w2x2-a16x16x32-v8x8x8-mem-cshuffle"
        "-grp-unroll-wave64-gfx950-llvm22"
    )


def test_a_dgrad_list_gives_its_direct_records_the_direct_direction(tmp_path):
    direct = {
        "algorithm": "direct_depthwise_dgrad",
        "dtype": "fp16",
        "filter": [3, 3],
        "pad": [1, 1],
        "stride": [1, 1],
        "dilation": [1, 1],
        "cpg": 1,
        "kpg": 1,
        "knobs": {"block_w": 8, "block_waves": 1},
    }
    path = _write_list(tmp_path, [_implicit_record(), direct], direction="dgrad")
    implicit, depthwise = gc.load_instance_list(path).identities
    assert (implicit.direction, depthwise.direction) == ("dgrad", "direct_dgrad")


@pytest.mark.parametrize("path", sorted(_LISTS.values()), ids=lambda p: p.name)
def test_every_listed_instance_round_trips_through_its_record(path):
    lst = gc.load_instance_list(path)
    for identity in lst.identities:
        record = lst.record(identity)
        assert lst.identity(json.loads(json.dumps(record)), "rt") == identity


def _with(**kw) -> dict:
    record = _implicit_record()
    record.update(kw)
    return {k: v for k, v in record.items() if v is not None}


@pytest.mark.parametrize(
    "records, header, match",
    [
        ([_implicit_record()] * 2, {}, r"already instances\[0\]"),
        # Spelling a field at its baseline is the same kernel.
        ([_implicit_record(), _with(split_k=1)], {}, "already"),
        ([_with(arch="gfx942")], {}, "the list's"),
        ([_with(tile=[32, 32])], {}, "tile is a list of 3"),
        ([_with(tile=[32, 32, "64"])], {}, "tile_k must be int"),
        ([_with(unroll_k=1)], {}, "unroll_k must be bool"),
        ([_with(tlie=[1, 2, 3])], {}, "unknown key 'tlie'"),
        ([_with(pipeline=None)], {}, "lacks pipeline"),
        ([_with(algorithm=None)], {}, "no algorithm"),
        ([_implicit_record()], {"defaults": {}}, "lacks llvm_flavor, wave_size"),
        ([_implicit_record()], {"defaults": {"arch": _ARCH}}, "the list's"),
        ([_implicit_record()], {"instance": []}, "unknown keys"),
        # Other well-formed forward kernels are valid lists (wavelet included:
        # its block counts the load waves, see _instance_block).
        ([_with(unroll_k=None)], {}, None),
        ([_with(pipeline="wavelet")], {}, None),
    ],
)
def test_instance_list_loader_rejects_broken_lists(tmp_path, records, header, match):
    path = _write_list(tmp_path, records, **header)
    if match is None:
        assert len(gc.load_instance_list(path).identities) == 1
        return
    with pytest.raises(gc.InstanceListError, match=match):
        gc.load_instance_list(path)


def test_registered_list_must_declare_its_arch_and_direction(tmp_path, monkeypatch):
    _write_list(tmp_path, [_implicit_record()], arch="gfx942")
    monkeypatch.setattr(gc, "_INSTANCE_DIR", tmp_path)
    monkeypatch.setattr(gc, "_INSTANCE_LISTS", {(_ARCH, "fwd"): "list.json"})
    with pytest.raises(ValueError, match="registered as gfx950 fwd"):
        gc._read_instance_list(_ARCH, "fwd")


def test_instance_list_tool_adds_labels_and_rebuilds_lists(tmp_path, capsys):
    """fwd's list is a priority order: ``new`` keeps the labels' order, ``add``
    appends (lowest priority) or inserts at ``--at N``, and ``labels`` prints
    the file's order -- every write keeps it."""
    assert not gc.instance_list_is_set("fwd")
    names = _listed_names()
    labels = tmp_path / "labels.txt"
    labels.write_text(
        "# picked\n" + "\n".join(reversed(names[:3])) + "\n", encoding="utf-8"
    )
    path = tmp_path / "new.json"
    instance_list.main(["new", str(path), "--from", str(labels)])
    instance_list.main(["add", str(path), names[3], "--at", "1"])
    instance_list.main(["add", str(path), names[4]])
    instance_list.main(["add", str(path), names[5], "--at", "0"])
    with pytest.raises(SystemExit, match="already listed"):
        instance_list.main(["add", str(path), names[0]])
    with pytest.raises(SystemExit, match="already listed"):
        instance_list.main(["add", str(path), names[6], names[6]])
    with pytest.raises(SystemExit, match="not in 0..6"):
        instance_list.main(["add", str(path), names[6], "--at", "7"])
    capsys.readouterr()
    instance_list.main(["labels", str(path)])
    want = [names[5], names[2], names[3], names[1], names[0], names[4]]
    assert capsys.readouterr().out.split() == want
    instance_list.main(["format", "--check", str(path)])
    lst = gc.load_instance_list(path)
    assert [i.label() for i in lst.identities] == want
    assert lst.defaults == gc.load_instance_list(_LIST).defaults


def test_instance_list_tool_prints_fwd_labels_in_file_order(capsys):
    """``labels`` on the registered fwd list prints its priority order, not
    its labels sorted."""
    names = _listed_names(_LISTS[(_ARCH, "fwd")])
    assert names != sorted(names)
    capsys.readouterr()
    instance_list.main(["labels", str(_LISTS[(_ARCH, "fwd")])])
    assert capsys.readouterr().out.split() == names


def test_instance_list_tool_keeps_a_dgrad_list_sorted(tmp_path, capsys):
    """dgrad's list is a set: add order never matters, the written file and
    ``labels`` are sorted by label, and ``--at`` (a position) is refused."""
    assert gc.instance_list_is_set("dgrad")
    names = _listed_names(_LISTS[(_ARCH, "dgrad")])[:4]
    path = tmp_path / "dgrad.json"
    instance_list.main(["new", str(path), *reversed(names[:3])])
    instance_list.main(["add", str(path), names[3]])
    with pytest.raises(SystemExit, match="is a set"):
        instance_list.main(["add", str(path), names[0], "--at", "0"])
    capsys.readouterr()
    instance_list.main(["labels", str(path)])
    assert capsys.readouterr().out.split() == sorted(names)
    lst = gc.load_instance_list(path)
    assert [i.label() for i in lst.identities] == sorted(names)


# ---------------------------------------------------------------------------
# gfx942 wgrad (the packaged gfx942 wgrad engine's catalog)
# ---------------------------------------------------------------------------


def test_wgrad_catalog_is_the_pruned_gfx942_list():
    """gfx942_wgrad.json: the instances the hipkernel:Gfx942ConvWgradAot catalog
    keeps after its dnn-benchmark reduction on the brad corpus (every graph within
    5% of the full catalog's best, fp16/bf16 twins kept together, one instance per
    family left), plus the depthwise gap instances restored on realistic shapes and
    the generated other-dtype twins of those with none, 18 transpose-pack
    (``kgroup``) and 9 f64-accumulator (``acc_f64``) kernels (109: 108 implicit GEMM,
    85 of them two-stage, and 1 direct_wgrad_dw_cols), nothing silently dropped. The
    one pin of that census: the packaging tests and the IngestorGenerator lists
    derive theirs from this list. A re-pruned catalog updates it."""
    insts = gc.registered_conv_grouped_instances(_GFX942_WGRAD_ARCH, direction="wgrad")
    assert len(insts) == 109
    assert sum(1 for i in insts if i.identity.two_stage) == 85
    assert sum(1 for i in insts if i.identity.kgroup) == 18
    assert sum(1 for i in insts if i.identity.acc_f64) == 9
    assert {i.identity.algorithm for i in insts} == _GFX942_WGRAD_FAMILIES


def test_a_wgrad_request_resolves_for_each_registered_family():
    """Every wgrad family the catalog carries reaches a real, launchable
    instance for at least one representative shape -- the Phase 0 wiring
    this test file's shapes were picked to exercise."""
    reached = set()
    for kw in _GFX942_WGRAD_SHAPES.values():
        req = _req(arch=_GFX942_WGRAD_ARCH, direction="wgrad", **kw)
        for result in gc.dispatch_conv_grouped_all(req):
            reached.add(result.spec.algorithm)
            plan = gc.launch_plan_for(req, result.spec)
            assert plan.steps
    assert reached == _GFX942_WGRAD_FAMILIES


def test_wgrad_algorithm_and_spec_id_pins_on_gfx942():
    """The gfx942 wgrad catalog honours both pins: an algorithm pin keeps only
    that family (the stem's direct_wgrad_dw_cols instance, and no
    implicit-GEMM one on the stem nor a direct one on a dense shape), a
    spec_id pin selects exactly that instance, and a pin to an instance the
    shape cannot run is refused."""
    stem = dict(
        arch=_GFX942_WGRAD_ARCH,
        direction="wgrad",
        **_GFX942_WGRAD_SHAPES["stem_n42_c3_11x11_bf16"],
    )
    dense = dict(
        arch=_GFX942_WGRAD_ARCH, direction="wgrad", **_GFX942_WGRAD_SHAPES["dense3x3"]
    )
    pinned = gc.dispatch_conv_grouped_all(
        _req(**stem, algorithm="direct_wgrad_dw_cols")
    )
    assert len(pinned) == 1
    assert {r.spec.algorithm for r in pinned} == {"direct_wgrad_dw_cols"}
    assert gc.dispatch_conv_grouped_all(_req(**dense))
    for shape, family in ((stem, "implicit_gemm"), (dense, "direct_wgrad_dw_cols")):
        assert gc.dispatch_conv_grouped_all(_req(**shape, algorithm=family)) == ()

    admitted = [r.spec.name for r in gc.dispatch_conv_grouped_all(_req(**dense))]
    last = admitted[-1]
    chosen = gc.dispatch_conv_grouped(_req(**dense, spec_id=last))
    assert chosen.spec.name == last
    assert chosen.kernel_id.spec_id == last
    dw_cols = next(
        s.name
        for s in gc.registered_conv_grouped_instances(
            _GFX942_WGRAD_ARCH, direction="wgrad"
        )
        if s.identity.algorithm == "direct_wgrad_dw_cols"
    )
    with pytest.raises(PinRefused):
        gc.dispatch_conv_grouped(_req(**dense, spec_id=dw_cols))


@pytest.mark.parametrize("shape", sorted(_GFX942_WGRAD_SHAPES))
def test_wgrad_implicit_gemm_split_k_matches_resolve_conv_split_k(shape):
    """The split-K degree ``_grid`` / ``launch_plan_for`` use for an
    implicit-GEMM wgrad instance is exactly what calling the shared resolver
    directly, with the same arguments the dispatcher passes, returns --
    *except* for an instance whose catalog-baked ``split_k`` is ``1``: that
    binary was built with ``WgradConvSpec``'s ``_needs_atomic`` false, i.e. no
    atomic-accumulate epilogue compiled in at all (``kernels.conv.aot_jobs``:
    "split_k=1 (direct store, no atomics) is a structurally different
    kernel"), so it is held to degree 1 regardless of what the resolver would
    otherwise pick for the shape -- handing it a resolved degree > 1 would
    have every grid-z block overwrite ``dW`` instead of accumulating into it."""
    from kernels.common.conv_split_k import resolve_conv_split_k

    req = _case_req(_GFX942_WGRAD_ARCH, "wgrad", shape)
    problem = gc._conv_problem(req)
    for spec in gc.registered_conv_grouped_instances(
        _GFX942_WGRAD_ARCH, direction="wgrad"
    ):
        ident = spec.identity
        if ident.algorithm != "implicit_gemm":
            continue
        ok, _ = gc._admits(ident, req)
        if not ok:
            continue
        if ident.split_k == 1:
            assert gc._wgrad_split_k(ident, req) == 1
            plan = gc.launch_plan_for(req, spec)
            assert plan.split_k == 1
            continue
        want = resolve_conv_split_k(
            "wgrad",
            problem,
            arch=ident.arch,
            dtype=ident.dtype_d,
            tile_m=ident.tile_m,
            tile_n=ident.tile_n,
            tile_k=ident.tile_k,
            block_size=ident.warp_m * ident.warp_n * ident.wave_size,
            group_merge=ident.group_merge,
            ws_replicas=ident.ws_replicas,
            reduction="workspace" if ident.two_stage else "atomic",
            epilogue=None if ident.two_stage else ident.epilogue,
            allow_unsplit=not ident.two_stage,
        ).split_k
        assert gc._wgrad_split_k(ident, req) == want
        assert want >= 1
        plan = gc.launch_plan_for(req, spec)
        assert plan.split_k == want


def _two_stage_results(req):
    return [r for r in gc.dispatch_conv_grouped_all(req) if r.spec.identity.two_stage]


def test_two_stage_wgrad_serves_odd_and_even_dw_rows():
    """The two-stage scratch path has no dW-row parity rule (the packed 16-bit
    atomic does): it is admitted for odd C/groups and even alike, and every
    plan clears its scratch -- not dW -- and folds it with the shared reduce."""
    for C in (33, 64):
        req = _req(
            arch=_GFX942_WGRAD_ARCH,
            direction="wgrad",
            N=32,
            C=C,
            K=64,
            Hi=20,
            Wi=20,
            Y=3,
            X=3,
            pad_h=1,
            pad_w=1,
        )
        results = _two_stage_results(req)
        assert results, f"C={C}: no two-stage instance admitted"
        for r in results:
            plan = gc.launch_plan_for(r.request, r.spec)
            assert plan.split_k >= 2
            assert plan.zero_workspaces == ("ws",)
            conv, fold = plan.steps
            assert conv.ws_buffer == "ws" and fold.buffers == ("ws", None, "dw")
            assert fold.identity == r.spec.helpers[0]
            assert {a["name"] for a in conv.signature} >= {"ws_ptr", "ws_bytes"}


def test_direct_wgrad_plans_write_the_requests_16_bit_dw():
    """Every direct wgrad pipeline accumulates fp32; on a 16-bit request only
    the last step, the one-slab Stage 2 cast, writes ``dw`` (sized for the
    request's dtype), reading the fp32 dW from a scratch sized for fp32."""
    checked = 0
    for name in sorted(_GFX942_WGRAD_SHAPES):
        req = _case_req(_GFX942_WGRAD_ARCH, "wgrad", name)
        for r in gc.dispatch_conv_grouped_all(req):
            ident = r.spec.identity
            if not ident.is_direct:
                continue
            assert ident.dtype_a == req.dtype != "fp32"
            plan = gc.launch_plan_for(r.request, r.spec)
            *body, cast = plan.steps
            assert all(st.buffers[2] != "dw" for st in body), ident.label()
            assert cast.identity == r.spec.helpers[-1]
            assert (cast.identity.algorithm, json.loads(cast.identity.knobs)) == (
                "direct_wgrad_ws_reduce",
                {"ws_replicas": gc.DIRECT_WGRAD_CAST_WS_REPLICAS},
            )
            assert cast.identity.dtype_d == req.dtype
            assert cast.buffers[1:] == (None, "dw")
            k = req.K
            dw_elems = k * req.Y * req.X * (req.C // req.G)
            assert plan.workspaces[cast.buffers[0]] == 4 * dw_elems, ident.label()
            checked += 1
    assert checked


def test_one_stage_split_wgrad_zeroes_dw():
    req = _req(
        arch=_GFX942_WGRAD_ARCH,
        direction="wgrad",
        N=32,
        C=64,
        K=64,
        Hi=20,
        Wi=20,
        Y=3,
        X=3,
        pad_h=1,
        pad_w=1,
    )
    for r in gc.dispatch_conv_grouped_all(req):
        ident = r.spec.identity
        if ident.is_direct or ident.two_stage:
            continue
        plan = gc.launch_plan_for(r.request, r.spec)
        # Cleared whenever the binary is baked atomic (split_k > 1), whatever
        # degree it resolves to (gc.wgrad_clears_dw).
        assert plan.zero_outputs == (("dw",) if ident.split_k > 1 else ())
        assert not plan.workspaces


def test_one_stage_wgrad_baked_split_clears_dw_at_degree_1():
    """A one-stage binary baked split_k > 1 carries the packed-atomic
    epilogue, which adds into dW at every launch degree: on a problem whose
    split-K resolves to 1 its plan still clears dW. (The catalog's one-stage
    instances are all baked split_k == 1, so the test above never meets one.)"""
    (base,) = [
        i.identity
        for i in gc.registered_conv_grouped_instances(_GFX942_WGRAD_ARCH, "wgrad")
        if not i.identity.is_direct and not i.identity.two_stage
    ][:1]
    ident = dataclasses.replace(base, split_k=2)
    req = _req(
        arch=_GFX942_WGRAD_ARCH,
        direction="wgrad",
        N=2,
        C=2048,
        K=2048,
        Hi=7,
        Wi=7,
        Y=3,
        X=3,
        pad_h=1,
        pad_w=1,
        dtype=ident.dtype_a,
    )
    ok, why = gc._admits(ident, req)
    assert ok, why
    assert gc._wgrad_split_k(ident, req) == 1
    spec = gc.ConvInstanceSpec(
        name=ident.label(), identity=ident, block=gc._instance_block(ident)
    )
    plan = gc.launch_plan_for(req, spec)
    assert (plan.split_k, plan.zero_outputs) == (1, ("dw",))
    # Baked split_k == 1 stores dW whole: nothing to clear.
    unsplit = dataclasses.replace(spec, identity=base, name=base.label())
    assert gc.launch_plan_for(req, unsplit).zero_outputs == ()


def test_two_stage_wgrad_on_a_single_k_tile_follows_the_ck_formula():
    """N * Ho * Wo within one K tile: gfx942 has no fitted split-K cost model,
    so its degree is the CK formula's, which still splits (the extra slices
    add zeros) instead of refusing as the gfx950 cost model does. Whatever it
    picks, the plan is two-stage at that degree: scratch zeroed, Stage 2 last."""
    req = _req(
        arch=_GFX942_WGRAD_ARCH,
        direction="wgrad",
        N=1,
        C=64,
        K=64,
        Hi=2,
        Wi=2,
        Y=1,
        X=1,
        pad_h=0,
        pad_w=0,
    )
    results = _two_stage_results(req)
    assert results
    for r in results:
        plan = gc.launch_plan_for(r.request, r.spec)
        assert plan.split_k == gc._wgrad_split_k(r.spec.identity, r.request) > 1
        assert plan.zero_workspaces == ("ws",)
        assert plan.steps[-1].identity.algorithm == "direct_wgrad_ws_reduce"


def test_two_stage_workspace_matches_the_kernel_scratch_size():
    from kernels.common.conv_implicit_gemm_wgrad_two_stage import (
        wgrad_two_stage_workspace_nbytes,
    )
    from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

    req = _req(
        arch=_GFX942_WGRAD_ARCH,
        direction="wgrad",
        N=8,
        C=96,
        K=96,
        G=24,
        Hi=24,
        Wi=24,
        Y=3,
        X=3,
        pad_h=1,
        pad_w=1,
    )
    results = _two_stage_results(req)
    assert results
    for r in results:
        plan = gc.launch_plan_for(r.request, r.spec)
        spec = WgradConvSpec(
            problem=gc._conv_problem(r.request),
            split_k=plan.split_k,
            two_stage=True,
            ws_replicas=gc._ws_replicas(r.spec.identity),
        )
        assert plan.workspaces == {"ws": wgrad_two_stage_workspace_nbytes(spec)}
