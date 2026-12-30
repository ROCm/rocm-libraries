# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU tests for the shape-generic AOT backward-weight instances
(hipkernel:Gfx942ConvWgradAot).

An instance is packaged from a rocKE wgrad ``KernelIdentity``; these tests hold
the adapter (``builders/common/convolution_backward_filter_gfx942.py``) to the catalog
it comes from (the dispatcher's registered gfx942 wgrad instances --
``dispatch/grouped_convolution_instances/gfx942_wgrad.json``):

* every catalog instance converts to a valid ``Gfx942ConvWgradAotSpec`` that
  ``supports_gfx942_conv_wgrad_aot`` accepts;
* the launch plan (``gfx942_conv_wgrad_aot_plan``) serves exactly what Phase 0's
  dispatcher (``dispatch.grouped_convolution``) admits and plans, for a
  representative shape per family, including the resolved split-K degree for
  implicit-GEMM instances (cross-checked directly against
  ``dispatch.grouped_convolution.resolve_wgrad_split_k`` / ``resolve_conv_split_k``);
* a two-stage implicit-GEMM instance plans its Stage 2 fold
  (``direct_wgrad_ws_reduce``) and scratch exactly as the dispatcher does,
  on odd and even dW rows alike, and is refused by name only where K cannot
  split;
* on a 16-bit graph dW a direct instance runs the dispatcher's (fp32-dW)
  steps into a workspace and casts it into dW with the one-slab Stage 2; on an
  fp32 dW it runs them unchanged and implicit GEMM is refused;
* ``serialize()``/``digest()`` round-trip and are stable.
"""

from __future__ import annotations

from dataclasses import replace
from unittest import mock

import pytest
from dispatch.grouped_convolution import (
    ConvGroupedRequest,
    registered_conv_grouped_instances,
)
from kernels.common.conv_split_k import resolve_conv_split_k
from kernels.conv.kernel_identity import KernelIdentity

from builders.common.convolution_backward_filter_gfx942 import (
    AOT_WGRAD_DIRECT_ALGORITHMS,
    CAST_WS_REPLICAS,
    PACKAGED_LLVM_FLAVOR,
    Gfx942ConvWgradAotSpec,
    Gfx942ConvWgradProblem,
    aot_wgrad_direct_fields_from_knobs,
    gfx942_conv_wgrad_aot_plan,
    gfx942_conv_wgrad_aot_problem_for_request,
    gfx942_conv_wgrad_aot_serves,
    gfx942_conv_wgrad_aot_spec_for_identity,
    gfx942_conv_wgrad_aot_split_k,
    gfx942_conv_wgrad_aot_step_signature,
    gfx942_conv_wgrad_aot_cast_fields,
    gfx942_conv_wgrad_aot_ws_reduce_fields,
    supports_gfx942_conv_wgrad_aot,
    supports_gfx942_conv_wgrad_aot_problem,
)
import dispatch.grouped_convolution as gc

_ARCH = "gfx942"

# ---------------------------------------------------------------------------
# The catalog
# ---------------------------------------------------------------------------


def _spec(identity: KernelIdentity) -> Gfx942ConvWgradAotSpec:
    """The packaged instance of a wgrad catalog identity (what the IG
    converter makes), mirroring the dgrad packaging test's ``_spec``."""
    return gfx942_conv_wgrad_aot_spec_for_identity(identity)


@pytest.fixture(scope="module")
def catalog():
    """``[(identity, spec)]`` of the shipped wgrad catalog."""
    identities = [
        spec.identity
        for spec in registered_conv_grouped_instances(_ARCH, direction="wgrad")
    ]
    return [(ident, _spec(ident)) for ident in identities]


# The shipped gfx942 catalog's families. Its census (instance and two-stage
# counts) is pinned once, beside the list, in
# tests/dispatch/test_grouped_conv_dispatch.py.
_CATALOG_FAMILIES = {"implicit_gemm", "direct_wgrad_dw_cols"}


def test_wgrad_catalog_has_the_pruned_instances(catalog):
    assert catalog
    algorithms = {ident.algorithm for ident, _ in catalog}
    assert algorithms == _CATALOG_FAMILIES
    assert algorithms <= {"implicit_gemm"} | set(AOT_WGRAD_DIRECT_ALGORITHMS)


def test_the_catalog_converts_and_reproduces_its_identities(catalog):
    for ident, spec in catalog:
        assert supports_gfx942_conv_wgrad_aot(spec) == (True, "ok"), (
            ident.label(),
            supports_gfx942_conv_wgrad_aot(spec),
        )
        assert ident.llvm_flavor == PACKAGED_LLVM_FLAVOR, ident.label()
        identity = spec.to_identity()
        if spec.is_direct:
            assert replace(identity, knobs="") == replace(
                ident, knobs=""
            ), ident.label()
        else:
            assert identity.stable_hash() == spec.instance_id, ident.label()
            assert identity == ident, ident.label()


def test_two_stage_instances_are_valid_specs(catalog):
    two_stage = [spec for _, spec in catalog if spec.two_stage]
    assert two_stage
    for spec in two_stage:
        assert not spec.is_direct
        ok, why = supports_gfx942_conv_wgrad_aot(spec)
        assert ok, why


@pytest.mark.parametrize(
    "field, value",
    [
        ("ws_replicas", -1),
        ("ws_replicas", 2**40),
        ("ws_replicas", 8.0),
        ("split_k", 2**40),
        ("split_k", 0),
        ("group_merge", 2**40),
        ("lds_k_pad", -1),
        ("pipeline", "basic"),
        ("epilogue", "wmma"),
    ],
)
def test_the_preflight_refuses_what_the_native_parse_drops(catalog, field, value):
    """supports_gfx942_conv_wgrad_aot holds an implicit-GEMM instance to the
    ranges parseAotInstance (Gfx942ConvWgradGeometry.hpp) reads, so the
    generator never packages an instance the engine drops at load."""
    spec = next(s for _, s in catalog if not s.is_direct and s.two_stage)
    ok, why = supports_gfx942_conv_wgrad_aot(replace(spec, **{field: value}))
    assert not ok
    assert why.startswith(field), why


@pytest.mark.parametrize(
    "fields, want",
    [
        ({"filter_w": 3}, "a packaged direct instance is square"),
        ({"dilation_h": 2}, "the direct wgrad kernels have no dilation"),
        ({"stride_w": 2}, "the direct wgrad kernels compile one stride"),
        ({"pad_h": 0}, "the direct wgrad kernels compile one stride"),
    ],
)
def test_the_preflight_holds_a_direct_instance_to_the_packaging_scope(
    catalog, fields, want
):
    """A direct identity's capability row records one filter size, stride and
    padding and no dilation; the preflight refuses each other combination, as
    the native parse does."""
    spec = next(s for _, s in catalog if s.is_direct)
    assert supports_gfx942_conv_wgrad_aot(spec) == (True, "ok")
    ok, why = supports_gfx942_conv_wgrad_aot(replace(spec, **fields))
    assert not ok
    assert why.startswith(want), why


def test_a_negative_ws_replicas_is_not_the_default():
    from kernels.common.conv_implicit_gemm_wgrad import wgrad_ws_replicas

    assert wgrad_ws_replicas(0) == wgrad_ws_replicas(8) == 8
    assert wgrad_ws_replicas(2) == 2
    with pytest.raises(ValueError, match="ws_replicas must be >= 0"):
        wgrad_ws_replicas(-1)


def test_the_stage2_helpers_convert_and_reproduce_their_identities(catalog):
    """Every two-stage instance's Stage 2 is the dispatcher's own helper
    identity, packageable, and its fields are the ones the instance names."""
    helpers = {}
    for ident, spec in catalog:
        if not spec.two_stage:
            continue
        (helper,) = gc._instance_helpers(ident)
        helpers[helper.stable_hash()] = (helper, spec)
    assert len(helpers) == 2  # one per dtype: the catalog bakes ws_replicas=8
    for helper, instance in helpers.values():
        spec = _spec(helper)
        assert supports_gfx942_conv_wgrad_aot(spec) == (True, "ok")
        assert spec.to_identity() == helper
        assert spec.to_identity().stable_hash() == spec.instance_id
        fields = gfx942_conv_wgrad_aot_ws_reduce_fields(instance)
        assert {name: getattr(spec, name) for name in fields} == fields
        assert spec.kernel_name().startswith("rocke_conv_wgrad_ws_reduce")


# ---------------------------------------------------------------------------
# Problems
# ---------------------------------------------------------------------------


def _p(N, Hi, Wi, C, K, Y, X, s=(1, 1), p=(0, 0), groups=1, dtype="fp16"):
    return Gfx942ConvWgradProblem(
        N=N,
        Hi=Hi,
        Wi=Wi,
        C=C,
        K=K,
        Y=Y,
        X=X,
        sH=s[0],
        sW=s[1],
        pH=p[0],
        pW=p[1],
        groups=groups,
        dtype=dtype,
    )


#: Mirrors Phase 0's ``_WGRAD_SHAPES`` (``tests/dispatch/test_grouped_conv_dispatch.py``):
#: a shape reaching each of the 8 registered families.
_SHAPES = {
    "dense3x3": _p(2, 28, 28, 64, 64, 3, 3, p=(1, 1)),
    "dense_stride2": _p(2, 28, 28, 64, 128, 3, 3, s=(2, 2), p=(1, 1)),
    "grouped_cpg4": _p(2, 28, 28, 512, 512, 3, 3, p=(1, 1), groups=128),
    "depthwise3x3": _p(4, 56, 56, 64, 64, 3, 3, p=(1, 1), groups=64),
    "stem_c3_11x11": _p(4, 64, 64, 3, 3, 11, 11, p=(5, 5), groups=3),
    "gather_c24": _p(4, 56, 56, 24, 128, 3, 3, p=(1, 1)),
    "grouped_mfma_cpg4": _p(4, 56, 56, 16, 16, 3, 3, p=(1, 1), groups=4),
    # The one cases_wgrad.txt shape the shipped direct_wgrad_dw_cols instances
    # (channels=3, 11x11, pad 5) serve.
    "stem_n42_c3_11x11": _p(42, 480, 640, 3, 3, 11, 11, p=(5, 5), groups=3),
}
_SHAPES_BF16 = {f"{name}_bf16": replace(p, dtype="bf16") for name, p in _SHAPES.items()}


def _offered(ident, plan, problem: Gfx942ConvWgradProblem) -> bool:
    """Whether the engine offers the instance ``plan`` launches: the plan is what
    the native pack's instancePlan resolves, and the pack's candidate filter then
    drops what the long-reduction numerics rule refuses."""
    return plan is not None and (
        ident.is_direct
        or not gc.gfx942_wgrad_refused_on_long_reduction(ident, problem.to_problem())
    )


def _req(problem: Gfx942ConvWgradProblem) -> ConvGroupedRequest:
    return ConvGroupedRequest(
        N=problem.N,
        C=problem.C,
        K=problem.K,
        Hi=problem.Hi,
        Wi=problem.Wi,
        Y=problem.Y,
        X=problem.X,
        arch=_ARCH,
        G=problem.groups,
        stride_h=problem.sH,
        stride_w=problem.sW,
        pad_h=problem.pH,
        pad_w=problem.pW,
        dtype=problem.dtype,
        direction="wgrad",
    )


#: Problems past the 32-bit launch: dY past 2^31 bytes, and a depthwise one
#: whose X is.
_PAST_I32_SHAPES = {
    "dy_past_i32_bf16": _p(8, 768, 768, 256, 256, 3, 3, p=(1, 1), dtype="bf16"),
    "x_past_i32": _p(2, 4096, 4096, 64, 64, 3, 3, s=(2, 2), p=(1, 1), groups=64),
}


@pytest.mark.parametrize(
    "shape", sorted({**_SHAPES, **_SHAPES_BF16, **_PAST_I32_SHAPES})
)
def test_the_plan_serves_exactly_rockes_offer(catalog, shape):
    """The dispatcher's own offer (``_admits``) is the ground truth, two-stage
    instances, the 32-bit launch bounds and the long-reduction rule included."""
    problem = {**_SHAPES, **_SHAPES_BF16, **_PAST_I32_SHAPES}[shape]
    req = _req(problem)
    served_families = set()
    for ident, spec in catalog:
        if ident.dtype_a != problem.dtype:
            continue
        admits, why_admits = gc._admits(ident, req)
        plan, why_plan = gfx942_conv_wgrad_aot_plan(spec, problem)
        assert _offered(ident, plan, problem) == admits, (
            ident.label(),
            why_admits,
            why_plan,
        )
        if plan is not None:
            served_families.add(ident.algorithm)
    # Not every family necessarily reaches every shape; the parametrized set
    # together must still reach all 8.


def test_every_family_is_reached_by_the_parametrized_shapes(catalog):
    served = set()
    for name, problem in {**_SHAPES, **_SHAPES_BF16}.items():
        for ident, spec in catalog:
            if ident.dtype_a != problem.dtype:
                continue
            plan, _ = gfx942_conv_wgrad_aot_plan(spec, problem)
            if plan is not None:
                served.add(ident.algorithm)
    assert served == _CATALOG_FAMILIES


@pytest.mark.parametrize("shape", sorted(_SHAPES))
def test_implicit_gemm_split_k_matches_resolve_conv_split_k(catalog, shape):
    """The split-K degree the plan resolves is exactly
    ``kernels.common.conv_split_k.resolve_conv_split_k`` called with Phase 0's
    own arguments (``dispatch.grouped_convolution.resolve_wgrad_split_k``), cross-checked
    both directly and through the dispatcher's own ``launch_plan_for``.

    Not every shape is reached by an implicit-GEMM instance (``group_merge``
    is depthwise-only, and the catalog's merged rows only reach a handful of
    group counts), so this checks "every admitted instance agrees", not
    "every shape is admitted" -- the latter is
    ``test_every_family_is_reached_by_the_parametrized_shapes``.
    """
    problem = _SHAPES[shape]
    req = _req(problem)
    checked = 0
    for ident, spec in catalog:
        if ident.algorithm != "implicit_gemm":
            continue
        if ident.dtype_a != problem.dtype:
            continue
        admits, _ = gc._admits(ident, req)
        if not admits:
            continue
        if ident.split_k == 1:
            # A binary baked split_k == 1 was built with no atomic-accumulate
            # epilogue at all (WgradConvSpec's _needs_atomic), so it is held
            # to degree 1 regardless of what the resolver would otherwise
            # pick for this shape -- mirrors
            # dispatch.grouped_convolution.resolve_wgrad_split_k's same gate.
            want = 1
        else:
            want = resolve_conv_split_k(
                "wgrad",
                problem.to_problem(),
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
        got = gfx942_conv_wgrad_aot_split_k(spec, problem)
        assert got == want, ident.label()
        plan, why = gfx942_conv_wgrad_aot_plan(spec, problem)
        assert plan is not None, (ident.label(), why)
        assert plan.split_k == want
        theirs_plan = gc.launch_plan_for(
            req,
            next(
                s
                for s in registered_conv_grouped_instances(_ARCH, direction="wgrad")
                if s.identity == ident
            ),
        )
        assert theirs_plan.split_k == want
        checked += 1
    # dense3x3 / dense_stride2 reach implicit-GEMM instances; the grouped and
    # depthwise shapes above only reach direct families (see the docstring).
    if shape in ("dense3x3", "dense_stride2"):
        assert checked > 0


def test_direct_plans_match_the_dispatchers_grid_block_and_buffers():
    """The direct-family plan on the graph's 16-bit dW -- its pass, the fold of
    a folded family, the cast of the fp32 dW -- matches
    ``dispatch.grouped_convolution.launch_plan_for`` exactly (grid, block,
    buffers, every by-value argument, the scratch sizes and what is zeroed),
    for every shape and dtype reaching a direct instance: the dispatcher's
    direct plans write the request's 16-bit dW too."""
    checked = 0
    for name, problem in {**_SHAPES, **_SHAPES_BF16}.items():
        req = _req(problem)
        for inst_spec in registered_conv_grouped_instances(_ARCH, direction="wgrad"):
            ident = inst_spec.identity
            if not ident.is_direct or ident.dtype_a != problem.dtype:
                continue
            admits, _ = gc._admits(ident, req)
            spec = _spec(ident)
            plan, why = gfx942_conv_wgrad_aot_plan(spec, problem)
            if not admits:
                assert plan is None, (ident.label(), why)
                continue
            assert plan is not None, (ident.label(), why)
            theirs = gc.launch_plan_for(req, inst_spec)
            assert len(plan.steps) == len(theirs.steps), ident.label()
            assert {n: size for n, _, size in plan.workspaces} == dict(
                theirs.workspaces
            ), ident.label()
            zeroed = {"dw"} if plan.zero_dw else set()
            if plan.zero_ws:
                zeroed.add("ws")
            assert (
                set(theirs.zero_outputs + theirs.zero_workspaces) == zeroed
            ), ident.label()
            sizes = {
                n: plan.buffer_bytes(n)
                for n in ("dy", "x", "dw", *(n for n, _, _ in plan.workspaces))
            }
            ptrs = dict.fromkeys(sizes, 0)
            for mine, step in zip(plan.steps, theirs.steps):
                assert mine.grid == step.grid, (ident.label(), mine.grid, step.grid)
                assert (mine.block, 1, 1) == step.block, ident.label()
                assert mine.buffers == step.buffers, ident.label()
                values = theirs.values(step, ptrs, sizes)
                assert {n: values[n] for n, _ in mine.values} == dict(
                    mine.values
                ), ident.label()
            checked += 1
    assert checked > 0


def test_direct_plans_cast_their_fp32_dw_into_a_16_bit_one(catalog):
    """On a 16-bit graph dW a direct plan is its fp32-dW plan with that dW
    moved into the workspace (zeroed for the atomic pipelines, after the
    partial slots for the folded ones) and a last step, the one-slab Stage 2,
    casting it into dW over one ``[K, Y*X*cpg]`` slab."""
    checked = set()
    for name, problem in {**_SHAPES, **_SHAPES_BF16}.items():
        for ident, spec in catalog:
            if not ident.is_direct or ident.dtype_a != problem.dtype:
                continue
            fp32, _ = gfx942_conv_wgrad_aot_plan(spec, replace(problem, dw_fp32=True))
            half, why = gfx942_conv_wgrad_aot_plan(spec, problem)
            assert (fp32 is None) == (half is None), (ident.label(), why)
            if half is None:
                continue
            dw_f32 = problem.tensor_bytes(dw_bytes=4)[2]
            cast = half.steps[-1]
            assert len(half.steps) == len(fp32.steps) + 1, ident.label()
            assert (cast.kernel, cast.abi, cast.block) == (
                "direct_wgrad_ws_reduce",
                "ws_reduce",
                256,
            )
            wg_n = problem.Y * problem.X * problem.cpg
            assert cast.grid == (-(-wg_n // 64), -(-problem.K // 4), 1)
            assert cast.values == (
                ("wg_M", problem.K),
                ("wg_N", wg_n),
                ("ws_bytes", dw_f32),
                ("dw_bytes", problem.tensor_bytes(dw_bytes=2)[2]),
                ("groups", 1),
            )
            assert half.buffer_bytes("dw") == dw_f32 // 2
            assert not half.zero_dw
            if spec.is_folded:
                (slots,) = fp32.workspaces
                assert half.workspaces[0] == slots
                _, offset, size = half.workspaces[1]
                assert half.workspaces[1][0] == "ws_dw" and size == dw_f32
                assert offset >= slots[2] and offset % 256 == 0
                assert half.steps[0] == fp32.steps[0]
                assert half.steps[1] == replace(
                    fp32.steps[1], buffers=("ws", None, "ws_dw")
                )
                assert cast.buffers == ("ws_dw", None, "dw")
                assert not half.zero_ws
            else:
                assert half.workspaces == (("ws", 0, dw_f32),) and half.zero_ws
                assert half.steps[0] == replace(
                    fp32.steps[0], buffers=("dy", "x", "ws")
                )
                assert cast.buffers == ("ws", None, "dw")
            assert gfx942_conv_wgrad_aot_cast_fields(spec) == {
                "dtype": spec.dtype,
                "kernel_family": 2,
                "direct_variant": "direct_wgrad_ws_reduce",
                "ws_replicas": CAST_WS_REPLICAS,
            }
            checked.add(spec.is_folded)
    assert checked == {spec.is_folded for _, spec in catalog if spec.is_direct}


def test_implicit_gemm_is_refused_on_an_fp32_dw(catalog):
    problem = _SHAPES["dense3x3"]
    refused = 0
    for ident, spec in catalog:
        if spec.is_direct or ident.dtype_a != problem.dtype:
            continue
        plan, why = gfx942_conv_wgrad_aot_plan(spec, replace(problem, dw_fp32=True))
        assert plan is None, ident.label()
        if gfx942_conv_wgrad_aot_serves(spec, problem)[0]:
            assert "activation dtype" in why, (ident.label(), why)
            refused += 1
    assert refused > 0


# ---------------------------------------------------------------------------
# Two-stage
# ---------------------------------------------------------------------------

#: Shapes for the two-stage plan: odd and even dW rows (the packed 16-bit
#: atomic's parity rule does not apply to the f32 scratch), grouped, and a
#: depthwise one the group-merged two-stage rows reach.
_TWO_STAGE_SHAPES = {
    "odd_c": _p(32, 20, 20, 33, 64, 3, 3, p=(1, 1)),
    "even_c": _p(32, 20, 20, 64, 64, 3, 3, p=(1, 1)),
    "odd_c_bf16": _p(16, 17, 19, 33, 48, 3, 3, p=(1, 1), dtype="bf16"),
    "grouped": _p(8, 24, 24, 96, 96, 3, 3, p=(1, 1), groups=24),
    "depthwise": _p(128, 16, 16, 480, 480, 3, 3, p=(1, 1), groups=480),
    "dense3x3": _SHAPES["dense3x3"],
}


def test_one_stage_baked_split_clears_dw_at_degree_1():
    """A one-stage binary baked split_k > 1 adds into dW through its
    packed-atomic epilogue at every degree: on a problem resolving to degree 1
    the plan still zeroes dW, as dispatch.launch_plan_for does
    (dispatch.grouped_convolution.wgrad_clears_dw). The catalog's one-stage
    instances are all baked split_k == 1, so the sweeps above never meet one."""
    (base,) = [
        i.identity
        for i in gc.registered_conv_grouped_instances(_ARCH, "wgrad")
        if not i.identity.is_direct and not i.identity.two_stage
    ][:1]
    problem = _p(2, 7, 7, 2048, 2048, 3, 3, p=(1, 1), dtype=base.dtype_a)
    for baked, zero_dw in ((2, True), (1, False)):
        spec = _spec(replace(base, split_k=baked))
        plan, why = gfx942_conv_wgrad_aot_plan(spec, problem)
        assert plan is not None, why
        assert (plan.split_k, plan.zero_dw) == (1, zero_dw), baked
        req = _req(problem)
        theirs = gc.launch_plan_for(
            req,
            gc.ConvInstanceSpec(
                name=spec.to_identity().label(),
                identity=spec.to_identity(),
                block=gc._instance_block(spec.to_identity()),
            ),
        )
        assert theirs.zero_outputs == (("dw",) if zero_dw else ())


def test_direct_plan_refuses_an_instance_past_gfx942_lds():
    """rocKE's direct wgrad validators budget 160 KiB of LDS on every arch;
    gfx942 has 64 KiB, so a column-strip instance whose KW x C fp32 block
    reduction outgrows it is refused (as the native pack refuses it), while
    the shipped one fits."""
    import json

    from builders.common.convolution_backward_filter_gfx942 import (
        gfx942_lds_capacity_bytes,
    )

    (base,) = [
        i.identity
        for i in gc.registered_conv_grouped_instances(_ARCH, "wgrad")
        if i.identity.algorithm == "direct_wgrad_dw_cols"
    ][:1]
    problem = _SHAPES_BF16["stem_c3_11x11_bf16"]
    plan, why = gfx942_conv_wgrad_aot_plan(_spec(base), problem)
    assert plan is not None, why
    knobs = {**json.loads(base.knobs), "threads": 512}
    # 512 threads x KW 11 x C 3 x 4 B: past 64 KiB, inside rocKE's 160 KiB.
    assert gfx942_lds_capacity_bytes() < 512 * 11 * 3 * 4 <= 160 * 1024
    big = replace(base, knobs=json.dumps(knobs, sort_keys=True))
    plan, why = gfx942_conv_wgrad_aot_plan(_spec(big), problem)
    assert plan is None and "LDS" in why, why
    # The dispatcher holds the same instance to gfx942's LDS (its validators
    # budget 160 KiB on every arch).
    admits, why = gc._admits(big, _req(problem))
    assert not admits and "LDS" in why, why
    assert gc._admits(base, _req(problem))[0]


def test_direct_wgrad_reports_the_lds_its_row_strip_build_allocates():
    """``DirectConvWgradSpec.lds_bytes`` (which the gfx942 LDS refusal reads
    instead of a missing method as 0 B) is the ``addrspace(3)`` pool the
    row-strip build emits."""
    import re

    from kernels.common import conv_direct_grouped as dc
    from rocke.core.lower_llvm import lower_kernel_to_llvm

    pool = re.compile(r"addrspace\(3\)\s+global\s+\[(\d+) x i8\]")
    for dtype, mfma_k, waves_k, waves_q, kw in (
        ("fp16", 32, 1, 1, 3),
        ("bf16", 16, 2, 2, 5),
        ("fp16", 32, 4, 3, 7),
        ("fp32", 16, 2, 1, 1),
    ):
        problem = dc.DirectConvProblem(
            N=2, H=20, W=40, groups=1, cpg=64, kpg=64, KH=3, KW=kw,
            PAD=kw // 2, stride=1, dtype=dtype,
        )  # fmt: skip
        spec = dc.DirectConvWgradSpec(
            problem=problem, mfma_k=mfma_k, waves_k=waves_k, waves_q=waves_q
        )
        ir = lower_kernel_to_llvm(
            dc.build_direct_conv_wgrad(spec, arch="gfx950"), arch="gfx950"
        )
        assert [int(n) for n in pool.findall(ir)] == [spec.lds_bytes()], spec
    image = dc.DirectConvWgradSpec(problem=problem, image_per_block=True)
    with pytest.raises(ValueError, match="row-strip build only"):
        image.lds_bytes()


@pytest.mark.parametrize(
    ("variant", "knob"),
    [
        ("direct_wgrad_tiled", "dw16"),
        ("direct_wgrad_tiled", "pk16"),
        ("direct_wgrad_tiled", "gpack"),
        ("direct_wgrad_tiled", "slab"),
        ("direct_wgrad_tiled", "one_split"),
        ("direct_wgrad_dw", "xcd_pair"),
        ("direct_wgrad_dw", "swz"),
        ("direct_wgrad_dw", "lane_ch"),
    ],
)
def test_the_gfx950_only_direct_wgrad_knobs_are_not_packaged(variant, knob):
    """The gfx950 sweep's direct wgrad knobs with no instance field are refused
    by name, so no packaged gfx942 instance carries one."""
    with pytest.raises(ValueError, match=f"knobs \\['{knob}'\\] are not {variant}'s"):
        aot_wgrad_direct_fields_from_knobs(variant, {knob: 1})


#: A bf16 problem rocKE offers every dense instance for, whose dY is past the
#: signed 32-bit byte range (8 * 768 * 768 * 256 * 2 = 2415919104 B).
_DY_PAST_I32 = _p(8, 768, 768, 256, 256, 3, 3, p=(1, 1), dtype="bf16")


def test_the_dispatcher_refuses_what_the_32_bit_launch_cannot_address():
    """``_admits`` and ``launch_plan_for`` hold every gfx942 wgrad instance to
    the 32-bit launch bounds the adapter's plan holds it to: none runs a
    problem whose dY is past 2^31 bytes, though rocKE offers some."""
    problem = _DY_PAST_I32
    req = _req(problem)
    assert problem.tensor_bytes()[0] > (1 << 31) - 1
    offered = 0
    for inst in registered_conv_grouped_instances(_ARCH, direction="wgrad"):
        ident = inst.identity
        if ident.dtype_a != problem.dtype:
            continue
        plan, _ = gfx942_conv_wgrad_aot_plan(_spec(ident), problem)
        assert plan is None, ident.label()
        admits, why = gc._admits(ident, req)
        assert not admits, ident.label()
        if not gc._offers(ident, req)[0]:
            continue
        offered += 1
        assert "32-bit" in why, (ident.label(), why)
        with pytest.raises(ValueError, match="cannot launch this request"):
            gc.launch_plan_for(req, inst)
    assert offered > 0


def _byte_values(dispatch_values: dict, names: list) -> tuple:
    return tuple((name, dispatch_values[name]) for name in names)


@pytest.mark.parametrize("shape", sorted(_TWO_STAGE_SHAPES))
def test_two_stage_plans_match_the_dispatcher(shape):
    """A two-stage plan is the dispatcher's launch plan step for step: the
    grids, blocks, buffers and every by-value kernarg of Stage 1 and the
    Stage 2 fold, the workspace, the degree, and what each zeroes."""
    problem = _TWO_STAGE_SHAPES[shape]
    req = _req(problem)
    tensors = dict(zip(("dy", "x", "dw"), problem.tensor_bytes(dw_bytes=2)))
    checked = 0
    for inst in registered_conv_grouped_instances(_ARCH, direction="wgrad"):
        ident = inst.identity
        if not ident.two_stage or ident.dtype_a != problem.dtype:
            continue
        spec = _spec(ident)
        plan, why = gfx942_conv_wgrad_aot_plan(spec, problem)
        admits, why_admits = gc._admits(ident, req)
        assert _offered(ident, plan, problem) == admits, (
            ident.label(),
            why,
            why_admits,
        )
        if not admits:
            continue
        theirs = gc.launch_plan_for(req, inst)
        assert plan.split_k == theirs.split_k >= 2
        assert plan.zero_ws and not plan.zero_dw and theirs.zero_workspaces == ("ws",)
        assert plan.workspaces == (("ws", 0, theirs.workspaces["ws"]),)
        sizes = {**tensors, "ws": theirs.workspaces["ws"]}
        ptrs = {name: 0x1000 * (i + 1) for i, name in enumerate(sizes)}
        assert [s.kernel for s in plan.steps] == ["self", "direct_wgrad_ws_reduce"]
        for mine, step in zip(plan.steps, theirs.steps, strict=True):
            assert mine.grid == step.grid, ident.label()
            assert (mine.block, 1, 1) == step.block, ident.label()
            assert mine.buffers == step.buffers, ident.label()
            values = theirs.values(step, ptrs, sizes)
            names = [
                a["name"]
                for a in gfx942_conv_wgrad_aot_step_signature(mine.abi, spec.dtype)
                if not a["name"].endswith("_ptr") and a["name"] not in ("dY", "X", "dW")
            ]
            if mine.abi == "implicit_wgrad_two_stage":
                names = names[3:]
            assert mine.values == _byte_values(values, names), ident.label()
            assert [a["name"] for a in step.signature] == [
                a["name"]
                for a in gfx942_conv_wgrad_aot_step_signature(mine.abi, spec.dtype)
            ]
        assert theirs.steps[1].identity == gc._instance_helpers(ident)[0]
        checked += 1
    assert checked > 0, shape


def test_two_stage_follows_the_dispatcher_where_k_is_one_tile(catalog):
    """A K that fits one tile: gfx942 has no fitted split-K cost model, so its
    resolution is the CK formula, which still splits (the extra slices add
    zeros) rather than refusing -- the adapter must agree with the dispatcher
    either way, degree included."""
    problem = _p(1, 2, 2, 64, 64, 1, 1)
    req = _req(problem)
    checked = 0
    for ident, spec in catalog:
        if not spec.two_stage or ident.dtype_a != problem.dtype:
            continue
        admits, why_admits = gc._admits(ident, req)
        plan, why = gfx942_conv_wgrad_aot_plan(spec, problem)
        assert _offered(ident, plan, problem) == admits, (
            ident.label(),
            why_admits,
            why,
        )
        if plan is not None:
            assert plan.split_k == gc._wgrad_split_k(ident, req), ident.label()
        assert gfx942_conv_wgrad_aot_serves(spec, problem) == (
            (True, "ok") if plan is not None else (False, why)
        )
        checked += 1
    assert checked > 0


# ---------------------------------------------------------------------------
# serialize() / digest()
# ---------------------------------------------------------------------------


def test_the_digest_is_fnv1a_over_the_serialized_plan(catalog):
    plan = None
    for ident, spec in catalog:
        if spec.is_direct:
            continue
        plan, why = gfx942_conv_wgrad_aot_plan(spec, _SHAPES["dense3x3"])
        if plan is not None:
            break
    assert plan is not None
    values = plan.serialize()
    h = 0xCBF29CE484222325
    for value in values:
        for byte in (value & ((1 << 64) - 1)).to_bytes(8, "little"):
            h = ((h ^ byte) * 0x100000001B3) & ((1 << 64) - 1)
    assert plan.digest() == h


def test_serialize_and_digest_round_trip_and_are_stable(catalog):
    """Same spec + problem -> same digest across two independent calls, for
    an implicit-GEMM instance, a plain atomic direct instance and a folded
    direct instance."""
    checked = set()
    for ident, spec in catalog:
        for name, problem in {**_SHAPES, **_SHAPES_BF16}.items():
            if ident.dtype_a != problem.dtype:
                continue
            plan_a, why = gfx942_conv_wgrad_aot_plan(spec, problem)
            if plan_a is None:
                continue
            plan_b, _ = gfx942_conv_wgrad_aot_plan(spec, problem)
            assert plan_a.serialize() == plan_b.serialize(), ident.label()
            assert plan_a.digest() == plan_b.digest(), ident.label()
            checked.add(spec.is_direct)
        if len(checked) == 2:
            break
    assert checked == {True, False}


# ---------------------------------------------------------------------------
# Problem contract
# ---------------------------------------------------------------------------


def test_problem_for_request_is_the_wgrad_graph_contract():
    request = ConvGroupedRequest(
        N=2,
        C=64,
        K=32,
        Hi=28,
        Wi=28,
        Y=3,
        X=3,
        arch=_ARCH,
        G=2,
        pad_h=1,
        pad_w=1,
        direction="wgrad",
    )
    problem = gfx942_conv_wgrad_aot_problem_for_request(request)
    assert (problem.Hi, problem.Ho, problem.cpg, problem.kpg) == (28, 28, 32, 16)
    assert supports_gfx942_conv_wgrad_aot_problem(problem) == (True, "ok")
    with pytest.raises(ValueError, match="backward-weight"):
        gfx942_conv_wgrad_aot_problem_for_request(replace(request, direction="dgrad"))
    assert not supports_gfx942_conv_wgrad_aot_problem(replace(problem, groups=3))[0]
    assert not supports_gfx942_conv_wgrad_aot_problem(replace(problem, dtype="fp32"))[0]


# ---------------------------------------------------------------------------
# Every refusal arm of the 32-bit launch bounds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "problem, label",
    [
        (_DY_PAST_I32, "dY"),
        # X past 2^31 B (8 * 768 * 768 * 256 * 2), dY small (K = 8)
        (_p(8, 768, 768, 256, 8, 3, 3, p=(1, 1), dtype="bf16"), "X"),
        # dW at fp32 past 2^31 B (16384 * 9 * 16384 * 4), dY and X tiny
        (_p(1, 1, 1, 16384, 16384, 3, 3, p=(1, 1)), "dW"),
    ],
)
def test_the_plan_refuses_each_tensor_past_i32(problem, label):
    """The packaged plan's problem check refuses each tensor whose byte count
    leaves the signed 32-bit ABI (dW at its widest, fp32), so the direct plan
    needs no tensor guard of its own."""
    from builders.common.convolution_backward_filter_gfx942 import _problem_error

    want = f"{label} byte count exceeds the signed 32-bit kernel ABI"
    assert _problem_error(problem) == want
    ident = next(
        i.identity
        for i in registered_conv_grouped_instances(_ARCH, direction="wgrad")
        if i.identity.dtype_a == problem.dtype
    )
    assert gfx942_conv_wgrad_aot_plan(_spec(ident), problem) == (None, want)
    assert gc.gfx942_wgrad_launch_reason(ident, _req(problem)) == want


_I32 = 2**31 - 1


@pytest.mark.parametrize(
    "problem, want",
    [
        (replace(_p(2, 16, 16, 64, 64, 3, 3), N=2.0), "N must be a positive signed"),
        (replace(_p(2, 16, 16, 64, 64, 3, 3), Wi=_I32 + 1), "Wi must be a positive"),
        (replace(_p(2, 16, 16, 64, 64, 3, 3), pH=-1), "pH must be a nonnegative"),
        (_p(2, 16, 16, 65536, 65536, 1, 1, groups=65536), "groups must be an integer"),
        (_p(1, _I32, 1, 8, 8, 1, 1, p=(1, 0)), "padded height exceeds"),
        (_p(1, 1, _I32, 8, 8, 1, 1, p=(0, 1)), "padded width exceeds"),
        (
            replace(_p(1, 16, 16, 8, 8, 3, 1), dH=2**30),
            "effective filter height exceeds",
        ),
        (
            replace(_p(1, 16, 16, 8, 8, 1, 3), dW=2**30),
            "effective filter width exceeds",
        ),
        (_p(1, 2, 16, 8, 8, 5, 1), "convolution has nonpositive output"),
    ],
)
def test_each_problem_check_arm_refuses(problem, want):
    from builders.common.convolution_backward_filter_gfx942 import _problem_error

    assert _problem_error(problem).startswith(want), _problem_error(problem)
    assert supports_gfx942_conv_wgrad_aot_problem(problem)[0] is False


def _first_instance(predicate):
    return next(
        i for i in registered_conv_grouped_instances(_ARCH, direction="wgrad")
        if predicate(i.identity)
    )  # fmt: skip


#: A problem the dense instances serve, and the stem problem the direct
#: (folded, dW-casting) instances serve.
_DENSE_OK = _p(2, 16, 16, 64, 64, 3, 3, p=(1, 1))
_STEM_OK = _p(2, 64, 64, 3, 3, 11, 11, p=(5, 5), groups=3, dtype="bf16")


def _implicit(two_stage: bool):
    return _first_instance(
        lambda i: not i.is_direct
        and i.dtype_a == "fp16"
        and i.needs_stage2 == two_stage
    ).identity


def _direct():
    return _first_instance(lambda i: i.is_direct).identity


def test_the_launch_bounds_admit_the_base_problems():
    for ident, problem in (
        (_implicit(False), _DENSE_OK),
        (_implicit(True), _DENSE_OK),
        (_direct(), _STEM_OK),
    ):
        assert gc.gfx942_wgrad_launch_reason(ident, _req(problem)) == ""


def test_groups_past_the_grid_z_limit_are_refused():
    problem = _p(1, 1, 1, 65536, 65536, 1, 1, groups=65536)
    assert gc.gfx942_wgrad_launch_reason(_implicit(False), _req(problem)) == (
        "groups must be at most 65535 (grid z)"
    )


def test_a_request_that_is_not_a_convolution_shape_is_refused():
    # C = 8 does not split into 3 groups
    problem = _p(1, 16, 16, 8, 8, 3, 3, groups=3)
    assert gc.gfx942_wgrad_launch_reason(_implicit(False), _req(problem)) == (
        "not a convolution shape"
    )


def test_a_two_stage_workspace_past_i32_is_refused():
    """A 4096 x 4096 3x3 layer: its fp32 dW replicas pass the i32 ws_bytes
    kernarg, so the two-stage binary (which has no unsplit form) is refused,
    by the launch bounds and by rocKE's offer alike."""
    ident = _implicit(True)
    req = _req(_p(1, 14, 14, 4096, 4096, 3, 3, s=(2, 2), p=(1, 1)))
    why = gc.gfx942_wgrad_launch_reason(ident, req)
    assert why.startswith("two-stage wgrad: "), why
    assert "exceeds the i32 ws_bytes limit" in why, why
    assert gc._offers(ident, req) == (False, why)


def test_a_numerics_floor_past_the_z_budget_refuses_the_two_stage_instance():
    """128 groups leave 65535 // 128 = 511 slices of grid z. A reduction of
    2048 * 511 rows runs at the floor's 511 slices; one row more needs 512, and
    clamping it to the budget would run slices past the chain the floor bounds, so
    the instance is refused (the C++ resolveTwoStageSplitK returns no degree)."""
    ident = _implicit(True)
    at = _p(1, 511, 2048, 128, 128, 1, 1, groups=128)
    assert gc.resolve_wgrad_split_k(ident, at.to_problem()) == 511
    past = _p(1, 1, 2048 * 511 + 1, 128, 128, 1, 1, groups=128)
    with pytest.raises(ValueError, match="numerics floor"):
        gc.resolve_wgrad_split_k(ident, past.to_problem())


def test_a_direct_instance_off_its_baked_shape_is_refused():
    """The direct launch spec of a shape the binary does not bake is refused
    with rocKE's own reason."""
    ident = _direct()
    spec, want = gc._direct_launch_spec(ident, _req(_DENSE_OK))
    assert spec is None and want
    assert gc.gfx942_wgrad_launch_reason(ident, _req(_DENSE_OK)) == want


def test_a_direct_spec_with_no_lds_size_is_refused():
    ident = _direct()
    spec, _ = gc._direct_launch_spec(ident, _req(_STEM_OK))
    with mock.patch.object(type(spec), "lds_bytes", side_effect=ValueError("none")):
        why = gc.gfx942_wgrad_launch_reason(ident, _req(_STEM_OK))
    assert why == f"{type(spec).__name__} reports no LDS size"


def _grid_fails_on_call(n: int):
    """A grid_reason that refuses its n-th call (1-based) and is the real one
    otherwise, so one grid of the plan is past the HIP limits."""
    from kernels.common import launch_limits

    real = launch_limits.grid_reason
    calls = []

    def fake(grid, block, x_cap, **kw):
        calls.append(grid)
        if len(calls) == n:
            return "grid y = 65536 exceeds 65535"
        return real(grid, block, x_cap, **kw)

    return mock.patch.object(launch_limits, "grid_reason", fake)


@pytest.mark.parametrize(
    "which, call, prefix",
    [
        ("implicit", 1, "wgrad tile grid: "),
        ("two_stage", 1, "wgrad tile grid: "),
        ("two_stage", 2, "Stage 2: "),
        ("direct", 1, ""),
        ("direct", 2, "cast: "),
        ("direct", 3, "fold: "),
    ],
)
def test_each_grid_past_the_hip_limits_is_refused(which, call, prefix):
    ident, problem = {
        "implicit": (_implicit(False), _DENSE_OK),
        "two_stage": (_implicit(True), _DENSE_OK),
        "direct": (_direct(), _STEM_OK),
    }[which]
    with _grid_fails_on_call(call):
        why = gc.gfx942_wgrad_launch_reason(ident, _req(problem))
    assert why == f"{prefix}grid y = 65536 exceeds 65535"


@pytest.mark.parametrize("which", ["implicit", "two_stage", "direct"])
def test_a_launch_value_past_i32_is_refused(which):
    from kernels.common import launch_limits

    ident, problem = {
        "implicit": (_implicit(False), _DENSE_OK),
        "two_stage": (_implicit(True), _DENSE_OK),
        "direct": (_direct(), _STEM_OK),
    }[which]
    with mock.patch.object(launch_limits, "fits_i32", return_value=False):
        why = gc.gfx942_wgrad_launch_reason(ident, _req(problem))
    assert why == "a launch value leaves the signed 32-bit kernel ABI"


@pytest.mark.parametrize("knob", ["dw16", "pk16", "slab", "gpack", "one_split"])
def test_the_dispatcher_refuses_a_direct_wgrad_knob_its_plans_misread(knob):
    """A direct wgrad identity spelling a knob that changes what the kernel
    writes (a 16-bit dW, fp32 slabs, a packed layout) is not offered: the
    dispatcher's plans launch an fp32 dW or an fp32 scratch and a cast."""
    import json

    base = _direct()
    assert gc._admits(base, _req(_STEM_OK))[0]
    spelled = replace(
        base, knobs=json.dumps({**json.loads(base.knobs), knob: 1}, sort_keys=True)
    )
    ok, why = gc._offers(spelled, _req(_STEM_OK))
    assert not ok and knob in why and "no launch plan" in why, why


def test_a_direct_pass_over_the_lds_is_refused():
    from types import SimpleNamespace

    from rocke.core.arch import ArchTarget

    ident = _direct()
    small = SimpleNamespace(lds_capacity_bytes=1024)
    with mock.patch.object(ArchTarget, "from_gfx", return_value=small):
        why = gc.gfx942_wgrad_launch_reason(ident, _req(_STEM_OK))
    assert why.startswith("LDS of ") and why.endswith("exceeds gfx942's 1024 B"), why


def test_a_folded_scratch_past_i32_is_refused():
    ident = _direct()
    spec, _ = gc._direct_launch_spec(ident, _req(_STEM_OK))
    with mock.patch.object(type(spec), "workspace_bytes", return_value=1 << 31):
        why = gc.gfx942_wgrad_launch_reason(ident, _req(_STEM_OK))
    assert why == "the workspace exceeds the signed 32-bit kernel ABI"


@pytest.mark.parametrize(
    "rows, want",
    [
        (1, 1),
        (2048, 1),
        (2049, 2),
        (4096, 2),
        (4097, 3),
        (2048 * 1024, 1024),
        (2048 * 1024 + 1, 1024),
        (2048 * 4096, 1024),
    ],
)
def test_the_gfx942_two_stage_numerics_floor_at_its_boundaries(rows, want):
    """``gfx942_two_stage_numerics_floor``: the fewest slices of at most
    GFX942_TWO_STAGE_NUMERICS_CHAIN (2048) reduction rows, capped at
    GFX942_TWO_STAGE_NUMERICS_MAX_SPLIT_K (1024) slices. The C++ geometry
    (Gfx942ConvWgradGeometry.hpp's twoStageNumericsFloor) restates both constants;
    TestGfx942ConvWgradGeometry's floor test pins the same boundaries there."""
    from kernels.common.conv_implicit_gemm import ConvProblem

    assert gc.GFX942_TWO_STAGE_NUMERICS_CHAIN == 2048
    assert gc.GFX942_TWO_STAGE_NUMERICS_MAX_SPLIT_K == 1024
    # The reduction is N * Ho * Wo: a 1x1 filter over a rows-wide single-row image.
    problem = ConvProblem(N=1, Hi=1, Wi=rows, C=8, K=8, Y=1, X=1)
    assert problem.N * problem.Ho * problem.Wo == rows
    assert gc.gfx942_two_stage_numerics_floor(problem) == want


def test_the_gfx942_two_stage_numerics_floor_counts_a_3d_depth():
    """A 3-D problem's reduction is N * Do * Ho * Wo. The gfx942 wgrad engine
    serves 2-D problems only, so the C++ floor reads N * Ho * Wo."""
    from kernels.common.conv_implicit_gemm import ConvProblem

    flat = ConvProblem(N=1, Hi=1, Wi=2048, C=8, K=8, Y=1, X=1)
    deep = replace(flat, Di=3, Z=1, sD=1, pD=0, dD=1)
    assert gc.gfx942_two_stage_numerics_floor(flat) == 1
    assert gc.gfx942_two_stage_numerics_floor(deep) == 3


def test_the_gfx942_long_reduction_rule_refuses_single_stage_then_f32_two_stage():
    """``gfx942_wgrad_refused_on_long_reduction`` mirrors the C++ rule
    (Gfx942ConvWgradGeometry.hpp's refusedOnLongReduction): a single-stage
    implicit-GEMM instance is refused from GFX942_SINGLE_STAGE_NUMERICS_REDUCTION
    terms of N * Ho * Wo on (every measured failure starts at 73728), a two-stage
    one with f32 slice sums from GFX942_ACC_F64_REDUCTION on; below that the
    numerics floor bounds it."""
    from kernels.common.conv_implicit_gemm import ConvProblem

    base = dict(
        arch="gfx942",
        direction="wgrad",
        algorithm="implicit_gemm",
        dtype_a="bf16",
        dtype_b="bf16",
        dtype_d="bf16",
        tile_m=128,
        tile_n=128,
        tile_k=64,
        warp_m=2,
        warp_n=4,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=16,
        pipeline="mem",
        epilogue="cshuffle",
        wave_size=64,
        vector_size_a=8,
        vector_size_b=8,
        vector_size_c=8,
    )
    single = KernelIdentity(**base)
    two_stage = KernelIdentity(
        **{**base, "epilogue": "default"}, two_stage=True, split_k=2, ws_replicas=8
    )
    assert gc.GFX942_SINGLE_STAGE_NUMERICS_REDUCTION < 73728

    def problem(n, ho):
        return ConvProblem(N=n, Hi=ho, Wi=ho, C=64, K=64, Y=3, X=3, pH=1, pW=1)

    short, long, huge = problem(8, 64), problem(8, 96), problem(8, 768)
    assert not gc.gfx942_wgrad_refused_on_long_reduction(single, short)
    assert gc.gfx942_wgrad_refused_on_long_reduction(single, long)
    assert gc.gfx942_wgrad_refused_on_long_reduction(single, huge)
    for p in (short, long):
        assert not gc.gfx942_wgrad_refused_on_long_reduction(two_stage, p)
    assert gc.gfx942_wgrad_refused_on_long_reduction(two_stage, huge)
