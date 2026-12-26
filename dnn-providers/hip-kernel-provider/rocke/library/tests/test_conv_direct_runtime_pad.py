# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Runtime padding of the non-grouped direct forward kernel (CPU, no GPU).

``DirectNongroupedConvSpec(runtime_pad=True)`` reads ``p_pH`` / ``p_pW`` from
kernargs instead of baking ``PAD``. Checked here: the kernarg block and its
launch signature, that the padding no longer reaches the emitted IR, that the
baked kernel still does (so the check can fail), that the two forms cannot
share a kernel name, and the dispatch admission of a runtime-pad registry
identity for any padding.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from kernels.common.conv_abi import conv_direct_arg_names, conv_direct_args_signature
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_direct_nongrouped import (
    DirectNongroupedConvSpec,
    build_direct_conv_nongrouped,
)

_ARCH = "gfx950"
_BASE = {
    "tile_h": 8,
    "tile_w": 32,
    "tile_k": 64,
    "ck": 32,
    "waves_m": 2,
    "waves_n": 2,
    "iglp": 0,
}
_LIST = (
    Path(__file__).resolve().parents[1]
    / "dispatch"
    / "grouped_convolution_instances"
    / "gfx950_fwd.json"
)


@pytest.fixture(autouse=True)
def _registry_flavor(monkeypatch):
    """The gfx950 registry is built for one LLVM flavor. Pin the process to it,
    as the dispatch tests do, so admission does not depend on the flavor COMGR
    reports on the host."""
    from dispatch.grouped_convolution import load_instance_list

    flavors = {i.llvm_flavor for i in load_instance_list(_LIST).identities}
    assert len(flavors) == 1
    monkeypatch.setenv("ROCKE_LLVM_FLAVOR", flavors.pop())


def _problem(pad: int, dilation: int = 1) -> DirectConvProblem:
    return DirectConvProblem(
        N=2,
        H=16,
        W=32,
        groups=1,
        cpg=64,
        kpg=64,
        KH=3,
        KW=3,
        PAD=pad,
        dil_h=dilation,
        dil_w=dilation,
        dtype="bf16",
    )


def _fingerprint(kernel):
    """Param names plus the op sequence, constants included."""
    out = [p.name for p in kernel.params]

    def walk(op):
        if op.name == "arith.constant":
            out.append(f"{op.name}={op.attrs.get('value')!r}")
        else:
            out.append(op.name)
        for region in op.regions or []:
            for inner in region.ops:
                walk(inner)

    for op in kernel.body.ops:
        walk(op)
    return tuple(out)


def test_runtime_pad_kernarg_block_and_signature():
    spec = DirectNongroupedConvSpec(problem=_problem(1), runtime_pad=True, **_BASE)
    kernel = build_direct_conv_nongrouped(spec, arch=_ARCH)
    expected = [n for n, _ in conv_direct_arg_names(direction="fwd", runtime_pad=True)]
    assert expected[-2:] == ["p_pH", "p_pW"]
    assert [p.name for p in kernel.params] == expected
    sig = [a["name"] for a in conv_direct_args_signature("bf16", runtime_pad=True)]
    assert sig == expected
    baked = [n for n, _ in conv_direct_arg_names(direction="fwd")]
    assert baked == expected[:-2]


def test_runtime_pad_is_forward_only():
    with pytest.raises(ValueError):
        conv_direct_arg_names(direction="dgrad", runtime_pad=True)


def test_runtime_pad_ir_is_independent_of_the_padding():
    runtime = {
        pad: build_direct_conv_nongrouped(
            DirectNongroupedConvSpec(problem=_problem(pad), runtime_pad=True, **_BASE),
            arch=_ARCH,
        )
        for pad in (1, 2)
    }
    assert _fingerprint(runtime[1]) == _fingerprint(runtime[2])


def test_baked_pad_is_in_the_ir():
    baked = {
        pad: build_direct_conv_nongrouped(
            DirectNongroupedConvSpec(problem=_problem(pad), **_BASE), arch=_ARCH
        )
        for pad in (1, 2)
    }
    assert _fingerprint(baked[1]) != _fingerprint(baked[2])


def test_runtime_pad_names_differ_from_the_baked_names():
    spec = DirectNongroupedConvSpec(problem=_problem(1), **_BASE)
    runtime = replace(spec, runtime_pad=True)
    assert spec.kernel_name() != runtime.kernel_name()
    assert "_rp_" in runtime.kernel_name()


def _runtime_pad_identities():
    from dispatch.grouped_convolution import load_instance_list

    return [i for i in load_instance_list(_LIST).identities if i.runtime_pad]


def test_runtime_pad_registry_identity_admits_any_padding():
    from kernels.conv.kernel_identity import identity_supports_problem

    identities = _runtime_pad_identities()
    assert identities, "the registry carries no runtime-pad direct identity"
    for identity in identities:
        for pad in (0, 1, 2, 4):
            problem = _problem(pad, dilation=identity.dilation_h)
            problem = replace(
                problem,
                KH=identity.filter_h,
                KW=identity.filter_w,
                stride=identity.stride_h,
            )
            ok, why = identity_supports_problem(identity, problem)
            assert ok, f"{identity.label()} refused pad {pad}: {why}"


def test_baked_registry_identity_still_refuses_another_padding():
    from dispatch.grouped_convolution import load_instance_list
    from kernels.conv.kernel_identity import identity_supports_problem

    baked = next(
        i
        for i in load_instance_list(_LIST).identities
        if i.algorithm == "direct_nongrouped" and not i.runtime_pad and i.pad_h == 1
    )
    problem = replace(
        _problem(2, dilation=baked.dilation_h),
        KH=baked.filter_h,
        KW=baked.filter_w,
        stride=baked.stride_h,
    )
    ok, _ = identity_supports_problem(baked, problem)
    assert not ok


def test_runtime_pad_launch_passes_the_padding_kernargs():
    """Dispatch launches a runtime-pad registry binary with p_pH / p_pW set to
    the request's padding; a baked-pad launch keeps the baked ABI."""
    from dispatch import grouped_convolution as gc
    from kernels.conv.kernel_identity import current_llvm_flavor

    req = gc.ConvGroupedRequest(
        llvm_flavor=current_llvm_flavor(),
        direction="fwd",
        N=8,
        C=64,
        K=64,
        Hi=56,
        Wi=56,
        Y=3,
        X=3,
        arch=_ARCH,
        G=1,
        stride_h=1,
        stride_w=1,
        pad_h=2,
        pad_w=2,
        dilation_h=2,
        dilation_w=2,
        dtype="bf16",
    )
    runtime = [
        r for r in gc.dispatch_conv_grouped_all(req) if r.spec.identity.runtime_pad
    ]
    assert runtime, "no runtime-pad registry binary admitted a dilated pad-2 request"
    ptrs = {name: 0x1000 * (i + 1) for i, name in enumerate(("x", "w", "y"))}
    sizes = {name: 64 for name in ptrs}
    for result in runtime:
        plan = gc.launch_plan_for(result.request, result.spec)
        step = plan.steps[-1]
        assert [a["name"] for a in step.signature][-2:] == ["p_pH", "p_pW"]
        values = plan.values(step, ptrs, sizes)
        assert (values["p_pH"], values["p_pW"]) == (2, 2)
