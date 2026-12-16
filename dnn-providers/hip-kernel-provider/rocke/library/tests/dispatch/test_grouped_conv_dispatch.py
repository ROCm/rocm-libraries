# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The grouped-convolution dispatcher registers its instance lists and nothing else.

``dispatch.grouped_convolution`` registers one candidate per record of
``dispatch/grouped_convolution_instances/*.json`` -- shape-generic AOT
binaries, named by their lossless labels: forward, dgrad and (gfx950) wgrad.
These tests pin
down that:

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
    PER_AXIS_PAD_VARIANTS,
    direct_spec_takes_target_wave,
)
from kernels.conv.kernel_identity import KernelIdentity
from rocke.core.lower_llvm import LLVM_FLAVORS
from rocke.dispatch.core import PinRefused

_ARCH = "gfx950"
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

# wgrad reuses _DGRAD_SHAPES (test_the_shapes_reach_every_registered_family,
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


def _shapes_for(direction: str) -> dict:
    if direction == "fwd":
        return _SHAPES
    if direction == "wgrad":
        return _WGRAD_SHAPES
    return _DGRAD_SHAPES


_CASES = [
    pytest.param(arch, direction, shape, id=f"{arch}-{direction}-{shape}")
    for arch, direction in sorted(gc._INSTANCE_LISTS)
    for shape in sorted(_shapes_for(direction))
]


def _case_req(arch: str, direction: str, shape: str) -> gc.ConvGroupedRequest:
    return _req(arch=arch, direction=direction, **_shapes_for(direction)[shape])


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
    for direction in ("fwd", "dgrad"):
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
    for registry in (gc.CONV_FWD_EXECUTION_REGISTRY, gc.CONV_DGRAD_EXECUTION_REGISTRY):
        assert registry.require_build
        assert registry.candidates()
        assert all(c.build is not None for c in registry.candidates())


@pytest.mark.parametrize("direction", ["fwd", "dgrad", "wgrad"])
def test_every_swept_family_builds_the_kernel_compile_all_builds(direction):
    """``result.build()`` of a sweep result is the IR of the cached binary: the
    kernel ``--compile-all`` builds from the identity's job. One result per
    family the shapes reach."""
    shapes = _shapes_for(direction)
    picked = {}
    for kw in shapes.values():
        req = _req(direction=direction, **kw)
        for result in gc.iter_dispatch_conv_grouped_all(req):
            picked.setdefault(result.spec.algorithm, result)
    assert len(picked) > 1
    for result in picked.values():
        ident = result.spec.identity
        if ident.is_direct:
            want = dks.direct_kernel_for_job(
                dks.direct_job_for_identity(ident), _ARCH, ident.dtype_a
            )[0]
        else:
            want = ks.kernel_for_job(ks.job_for_identity(ident), _ARCH, ident.dtype_a)[
                0
            ]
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


def test_wgrad_has_candidates():
    assert gc.conv_grouped_candidates("wgrad")
    assert gc.registered_conv_grouped_instances(direction="wgrad")
    assert gc.conv_grouped_candidates("dgrad")


def test_dispatch_stays_in_the_requested_direction():
    for direction in ("fwd", "dgrad", "wgrad"):
        results = gc.dispatch_conv_grouped_all(_req(direction=direction))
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
    """Per arch: a request that names no flavor is admitted against the one
    that arch's lists are built for."""
    for arch in sorted({a for a, _ in gc._INSTANCE_LISTS}):
        flavors = {
            s.identity.llvm_flavor
            for direction in ("fwd", "dgrad")
            for s in gc.registered_conv_grouped_instances(arch, direction=direction)
        }
        assert flavors == {gc.DEFAULT_LLVM_FLAVORS[arch]}, arch
        assert _req(arch=arch).resolved_llvm_flavor() == gc.DEFAULT_LLVM_FLAVORS[arch]
        assert _req(arch=arch).normalized()["llvm_flavor"] == (
            gc.DEFAULT_LLVM_FLAVORS[arch]
        )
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
        return KernelCache.supports_problem(ident, problem)[0]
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
    shapes = _shapes_for(direction)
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
    shapes = _shapes_for(direction)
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
        extras, grid = _extras_and_grid(direction, problem, ident, rt, ident.dtype_a)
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
                if gc._split_c(ident) > 1 or ident.algorithm in gc.DIRECT_WGRAD_FOLDED
                else (*helpers, ident)
            ),
            plan.steps,
            strict=True,
        )
    ]
    return steps, dict(plan.workspaces), ()


_PTRS = {
    name: 0x1000 * (i + 1)
    for i, name in enumerate(
        ("x", "w", "y", "dy", "dx", "dw", "dw16", "ws", "ws_t", "ws_coa", "ws_split")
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
        # folded wgrad direct instance, whose reduction/fold runs after it
        # (first step is the instance's own kernel).
        own_first = (
            gc._split_c(result.spec.identity) > 1
            or result.spec.identity.two_stage
            or result.spec.identity.algorithm in gc.DIRECT_WGRAD_FOLDED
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
    for kw in _shapes_for(direction).values():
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
        for spec in gc.registered_conv_grouped_instances(direction="wgrad")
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
        for spec in gc.registered_conv_grouped_instances(direction="wgrad")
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
