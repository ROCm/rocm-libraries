# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU tests for the gfx1250 engine of the wgrad AOT adapter
(``builders/common/convolution_backward_filter.py``, ``TARGETS["gfx1250"]``) the
native pack mirrors.

The specs are packaged here from the dispatcher's registered gfx1250 wgrad
instances (``dispatch/grouped_convolution_instances/gfx1250_wgrad.json``) and the
helpers the adapter's plans launch, as the IngestorGenerator wgrad tools package
them (``--arch gfx1250``):

* every one is packageable as a ``Gfx1250ConvWgradAotSpec`` and its
  ``instance_id`` is its identity's hash;
* the fold and reduce helper fields name a helper the catalog ships, the reduce
  one at each direct instance's own fp32 replica count;
* every plan step follows its ABI's signature;
* the dispatcher and the adapter admit the same instances, with the 16-bit
  atomic opt-out on and off;
* a direct instance writing fp32 dW is planned into a zeroed workspace that the
  reduce helper folds into the native-width dW, where the dispatcher (like the
  AOT sweep's run path) binds an fp32 dW instead -- by design;
* the gfx950-only rules (wave64, the cshuffle packed atomic) do not apply.
"""

from __future__ import annotations

import dataclasses
import functools
import json

import pytest
from builders.common.convolution_backward_filter import (
    _DIRECT_PLACEHOLDERS,
    ABI_FOLD,
    ABI_WGRAD_REDUCE,
    HELPER_VARIANT_FOLD,
    HELPER_VARIANT_WGRAD_REDUCE,
    KERNEL_FAMILY_WGRAD_HELPER,
    TARGETS,
    ConvWgradAotProblem,
    Gfx1250ConvWgradAotSpec,
    Gfx950ConvWgradAotSpec,
    aot_wgrad_direct_instance_fields,
    conv_wgrad_aot_fold_fields,
    conv_wgrad_aot_plan,
    conv_wgrad_aot_reduce_fields,
    conv_wgrad_aot_runtime_candidates,
    conv_wgrad_aot_step_signature,
    fp32_dw_replicas,
    gfx1250_conv_wgrad_aot_problem_for_request,
    supports_conv_wgrad_aot,
    supports_gfx1250_conv_wgrad_aot,
    supports_gfx1250_conv_wgrad_aot_problem,
)
from dispatch import grouped_convolution as gc

_ARCH = "gfx1250"
_IMPLICIT_CARRIED = (
    "tile_m",
    "tile_n",
    "tile_k",
    "warp_m",
    "warp_n",
    "warp_tile_m",
    "warp_tile_n",
    "warp_tile_k",
    "pipeline",
    "epilogue",
    "vector_size_a",
    "vector_size_b",
    "vector_size_c",
    "group_merge",
    "ws_replicas",
    "split_k",
    "lds_k_pad",
    "lds_layout",
)
_IMPLICIT_FLAGS = (
    "lds_k_outer",
    "grouped",
    "prefetch_addr",
    "prefetch_global_regs",
    "two_stage",
    "async_dma",
    "unroll_k",
)


def _spec(identity) -> Gfx1250ConvWgradAotSpec:
    """The packaged instance of ``identity``, as make_conv_wgrad_aot_config
    builds it."""
    if not identity.is_direct:
        values = {name: getattr(identity, name) for name in _IMPLICIT_CARRIED}
        values.update({name: int(getattr(identity, name)) for name in _IMPLICIT_FLAGS})
        extra = Gfx1250ConvWgradAotSpec.IMPLICIT_EXTRA_FIELDS
        values.update({name: getattr(identity, name) for name in extra})
        if identity.async_dma:
            # The async copy picks its own A/B widths; the identity leaves them unset.
            for name in ("vector_size_a", "vector_size_b"):
                if values[name] is None:
                    values[name] = 0
        return Gfx1250ConvWgradAotSpec(
            dtype=identity.dtype_a,
            wave_size=identity.wave_size,
            instance_id=identity.stable_hash(),
            **values,
        )
    return Gfx1250ConvWgradAotSpec(
        dtype=identity.dtype_a,
        wave_size=identity.wave_size,
        instance_id=identity.stable_hash(),
        **_DIRECT_PLACEHOLDERS,
        **aot_wgrad_direct_instance_fields(identity),
    )


def _packaged_helpers(identity) -> list:
    """The helpers the adapter's plans launch for ``identity``, as the wgrad
    enumerate tool ships them: the fold at the native ``out``, the reduce at
    the instance's own replica count folding into the native dtype."""
    from kernels.conv.direct_aot_jobs import wgrad_launched_reduce_identity

    if not identity.is_direct:
        return [wgrad_launched_reduce_identity(identity)] if identity.two_stage else []
    knobs = json.loads(identity.knobs or "{}")
    replicas = fp32_dw_replicas(
        identity.algorithm, knobs.get("dw16", 0), knobs.get("ws_replicas", 0), _ARCH
    )
    if replicas:
        return [wgrad_launched_reduce_identity(identity, replicas)]
    out = []
    for helper in gc._instance_helpers(identity):
        if helper.algorithm == HELPER_VARIANT_FOLD:
            fold = dict(json.loads(helper.knobs), out=identity.dtype_a)
            helper = dataclasses.replace(helper, knobs=json.dumps(fold, sort_keys=True))
        out.append(helper)
    return out


@functools.lru_cache(maxsize=1)
def _catalog() -> tuple[Gfx1250ConvWgradAotSpec, ...]:
    registered = gc.registered_conv_grouped_instances(_ARCH, direction="wgrad")
    specs, helpers = [], {}
    for entry in registered:
        specs.append(_spec(entry.identity))
        for helper in _packaged_helpers(entry.identity):
            helpers.setdefault(helper.stable_hash(), _spec(helper))
    return (*specs, *helpers.values())


@pytest.fixture(autouse=True)
def _catalog_flavor(monkeypatch):
    flavors = {
        s.identity.llvm_flavor
        for s in gc.registered_conv_grouped_instances(_ARCH, direction="wgrad")
    }
    assert flavors == {TARGETS[_ARCH].llvm_flavor}
    monkeypatch.setenv("ROCKE_LLVM_FLAVOR", flavors.pop())


def _problem(n, c, k, hw, y, s=1, p=0, g=1, dtype="fp16", pw=None, x=None):
    return ConvWgradAotProblem(
        N=n,
        Hi=hw,
        Wi=hw,
        C=c,
        K=k,
        Y=y,
        X=y if x is None else x,
        sH=s,
        sW=s,
        pH=p,
        pW=p if pw is None else pw,
        groups=g,
        dtype=dtype,
    )


_PROBLEMS = (
    _problem(2, 64, 64, 14, 3, p=1),
    _problem(4, 64, 128, 28, 1, s=2),
    _problem(8, 64, 64, 56, 3, p=1, g=64, dtype="bf16"),
    _problem(8, 32, 32, 56, 3, p=1, g=4),
    _problem(16, 256, 256, 56, 3, p=1, dtype="bf16"),
    _problem(8, 128, 128, 28, 3, p=1, g=128),
    _problem(4, 3, 64, 112, 3, s=2, p=1),
    _problem(4, 64, 3, 64, 3, p=1),
    _problem(2, 128, 128, 14, 7, p=3, g=128),
    _problem(4, 16, 16, 28, 3, p=1, g=2),
    # 3-channel depthwise 11x11: the shape direct_wgrad_dw_cols bakes.
    _problem(2, 3, 3, 64, 11, p=5, g=3),
)


def test_every_catalog_instance_is_packageable():
    specs = _catalog()
    assert any(s.kernel_family == KERNEL_FAMILY_WGRAD_HELPER for s in specs)
    for spec in specs:
        ok, why = supports_gfx1250_conv_wgrad_aot(spec)
        assert ok, f"{spec.direct_variant} {spec.instance_id}: {why}"
        if not spec.is_helper:
            assert spec.to_identity().stable_hash() == spec.instance_id


def test_the_other_engines_spec_and_arch_are_refused():
    spec = next(s for s in _catalog() if not s.is_direct)
    ok, why = supports_conv_wgrad_aot(spec, arch="gfx950")
    assert not ok and "requires arch=gfx1250" in why
    fields = {
        f.name: getattr(spec, f.name)
        for f in dataclasses.fields(Gfx950ConvWgradAotSpec)
    }
    other = Gfx950ConvWgradAotSpec(**fields)
    ok, why = supports_conv_wgrad_aot(other)
    assert not ok and "wave_size must be 64 on gfx950" in why


def test_helper_fields_name_a_helper_the_catalog_ships():
    specs = _catalog()
    shipped = {
        (s.dtype, s.direct_variant, s.taps, s.fold_cols, s.reduce_ws_replicas)
        for s in specs
        if s.is_helper
    }
    reducing = [
        s
        for s in specs
        if (not s.is_direct and s.two_stage)
        or (
            s.is_direct
            and not s.is_helper
            and fp32_dw_replicas(s.direct_variant, s.dw16, s.direct_ws_replicas, _ARCH)
        )
    ]
    assert reducing
    for spec in reducing:
        fields = conv_wgrad_aot_reduce_fields(spec)
        assert fields["direct_variant"] == HELPER_VARIANT_WGRAD_REDUCE
        key = (
            spec.dtype,
            HELPER_VARIANT_WGRAD_REDUCE,
            0,
            0,
            fields["reduce_ws_replicas"],
        )
        assert key in shipped, spec.instance_id
    for spec in (s for s in specs if s.is_folded):
        fields = conv_wgrad_aot_fold_fields(spec)
        assert fields["direct_variant"] == HELPER_VARIANT_FOLD
        key = (
            spec.dtype,
            HELPER_VARIANT_FOLD,
            fields["taps"],
            fields.get("fold_cols", 0),
            0,
        )
        assert key in shipped, spec.instance_id


def test_every_plan_step_follows_its_abis_signature():
    """A step's ``values`` are by-value arguments of its ABI's signature, in
    its order."""
    seen = set()
    for problem in _PROBLEMS:
        for spec in _catalog():
            plan, _ = conv_wgrad_aot_plan(spec, problem)
            if plan is None:
                continue
            for step in plan.steps:
                names = [
                    a["name"]
                    for a in conv_wgrad_aot_step_signature(step.abi, spec.dtype)
                ]
                values = [name for name, _ in step.values]
                assert [n for n in names if n in values] == values, step.abi
                if step.abi not in (ABI_FOLD, ABI_WGRAD_REDUCE):
                    assert [n for n in names[6:] if n != "ws_ptr"] == values
                seen.add(step.abi)
    assert len(seen) >= 3


def test_problem_for_request_is_the_wgrad_graph_contract():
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
        G=1,
        dtype="bf16",
        arch=_ARCH,
        direction="wgrad",
    )
    problem = gfx1250_conv_wgrad_aot_problem_for_request(req)
    assert (problem.N, problem.C, problem.K, problem.dtype) == (2, 64, 64, "bf16")
    assert supports_gfx1250_conv_wgrad_aot_problem(problem) == (True, "ok")
    with pytest.raises(ValueError, match="requires arch=gfx1250"):
        gfx1250_conv_wgrad_aot_problem_for_request(
            dataclasses.replace(req, arch="gfx950")
        )


def _request_for(problem, allow):
    return gc.ConvGroupedRequest(
        N=problem.N,
        C=problem.C,
        K=problem.K,
        Hi=problem.Hi,
        Wi=problem.Wi,
        Y=problem.Y,
        X=problem.X,
        pad_h=problem.pH,
        pad_w=problem.pW,
        stride_h=problem.sH,
        stride_w=problem.sW,
        G=problem.groups,
        dtype=problem.dtype,
        arch=_ARCH,
        direction="wgrad",
        allow_16bit_atomic_split_k=allow,
    )


@pytest.mark.parametrize("allow", (True, False))
@pytest.mark.parametrize("problem", _PROBLEMS, ids=repr)
def test_dispatcher_and_adapter_admit_the_same_instances(problem, allow):
    """The dispatcher's admitted names are the adapter's candidates, with the
    16-bit atomic opt-out on and off."""
    req = _request_for(problem, allow)
    adapter_problem = gfx1250_conv_wgrad_aot_problem_for_request(req)
    registered = gc.registered_conv_grouped_instances(_ARCH, direction="wgrad")
    dispatcher = {
        e.identity.stable_hash()
        for e in registered
        if e.identity.dtype_a == problem.dtype and gc._admits(e.identity, req)[0]
    }
    adapter = {
        s.instance_id
        for s in conv_wgrad_aot_runtime_candidates(
            adapter_problem, [s for s in _catalog() if not s.is_helper]
        )
    }
    assert dispatcher == adapter


def test_some_problem_is_served_by_every_family():
    """Every family of the catalog plans on some problem of _PROBLEMS."""
    families = {s.algorithm for s in _catalog() if not s.is_helper}
    served = set()
    for spec in _catalog():
        if spec.is_helper:
            continue
        for problem in _PROBLEMS:
            if conv_wgrad_aot_plan(spec, problem)[0] is not None:
                served.add(spec.algorithm)
                break
    assert served == families, f"never planned: {sorted(families - served)}"


def test_fp32_dw_direct_plans_reduce_into_the_native_dw():
    """A direct instance writing fp32 dW adds into a zeroed workspace of its
    replica count; the reduce helper folds it into dW, written whole."""
    planned = 0
    for spec in _catalog():
        if not spec.is_direct or spec.is_helper or spec.is_folded:
            continue
        replicas = fp32_dw_replicas(
            spec.direct_variant, spec.dw16, spec.direct_ws_replicas, _ARCH
        )
        assert replicas >= 1, spec.direct_variant
        for problem in _PROBLEMS:
            plan, _ = conv_wgrad_aot_plan(spec, problem)
            if plan is None:
                continue
            planned += 1
            assert [s.kernel for s in plan.steps] == [
                "self",
                HELPER_VARIANT_WGRAD_REDUCE,
            ]
            assert plan.zero_ws and not plan.zero_dw
            assert plan.steps[0].buffers[2] == "ws"
            assert plan.steps[1].buffers == ("ws", None, "dw", None)
            reduce_values = dict(plan.steps[1].values)
            slab = (
                reduce_values["wg_M"] * reduce_values["wg_N"] * reduce_values["groups"]
            )
            assert plan.workspace_bytes == 4 * replicas * slab
    assert planned


@pytest.mark.parametrize("dtype", ("fp16", "bf16"))
def test_fp32_dw_replicas_past_the_i32_operand_are_refused_by_both(dtype):
    """A direct instance whose fp32 dW replicas exceed the signed 32-bit
    ws_bytes kernarg is refused by the adapter and by the dispatcher, for the
    same instances. A dense 3072-channel 3x3 layer reaches it."""
    problem = _problem(2, 3072, 3072, 14, 3, p=1, dtype=dtype)
    req = _request_for(problem, True)
    registered = {
        e.identity.stable_hash(): e.identity
        for e in gc.registered_conv_grouped_instances(_ARCH, direction="wgrad")
    }
    refused = 0
    for spec in _catalog():
        if not spec.is_direct or spec.is_helper or spec.is_folded:
            continue
        if spec.dtype != dtype:
            continue
        plan, why = conv_wgrad_aot_plan(spec, problem)
        too_big = plan is None and "2^31-byte" in why
        admitted, dispatcher_why = gc._admits(registered[spec.instance_id], req)
        if too_big:
            refused += 1
            assert not admitted
            assert "fp32 dW replicas exceed" in dispatcher_why, dispatcher_why
        elif plan is not None:
            assert admitted, dispatcher_why
    assert refused, "no instance reaches the i32 workspace bound"


def test_the_wmma_default_epilogue_needs_no_cshuffle_for_the_packed_atomic():
    """gfx950's rule (a single-stage split-K instance needs the cshuffle
    epilogue and a stated store width) is the MFMA epilogue's; the gfx1250
    WMMA default epilogue forms each packed pair itself."""
    split = [
        s
        for s in _catalog()
        if not s.is_direct
        and not s.two_stage
        and s.split_k > 1
        and s.epilogue == "default"
    ]
    assert split, "the catalog ships no single-stage split-K default-epilogue instance"
    assert TARGETS["gfx950"].packed_atomic_needs_cshuffle
    assert not TARGETS[_ARCH].packed_atomic_needs_cshuffle
    for spec in split:
        assert supports_gfx1250_conv_wgrad_aot(spec)[0]
