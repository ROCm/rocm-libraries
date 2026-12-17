# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Arch-neutral pieces of the on-GPU ``use_exp2_fast`` knob tests.

The gfx942 and gfx950 tiled 2D numeric tests share the ``exp2_fast`` contract
micro-kernel, the knob-on versus knob-off launch through the production factory
spec, and the equality and ULP-floor assertions. Each test file keeps its own case
lists, its arch pin and its test functions; this module holds only what does not
depend on the arch.
"""

from __future__ import annotations

import ctypes
import dataclasses

import kernels.common.attention_unified as au
import numpy as np
from rocke.numeric.compare import assert_within_tolerance

from ._attention_paged_cases import case_reference, make_inputs, run_case
from ._attention_tolerance import attention_tolerance

# The smallest normal f32: exp2_fast flushes every result below it to zero.
MIN_NORMAL = np.float32(2.0**-126)
# The positive-argument margin: how far above zero an exponent argument can be.
POSITIVE_MARGIN = 8.0

# Spacing of the output dtypes just above a power of two: one ULP at the value's
# own size, the loosest bound the stress floor needs.
EPSILON = {"fp16": 2.0**-10, "bf16": 2.0**-7}


def contract_inputs() -> np.ndarray:
    """Every 2^10-th bit pattern of the arguments in [-126, 0], a dense window of
    +-4096 ULP around -126, -125 and -1, the 4096 values on each side of zero
    (denormals included; a softmax row maximum lands just below zero), the
    positives up to the positive-argument margin, a sweep down to -150, and -inf."""
    magnitude = np.arange(0, np.float32(126.0).view(np.uint32) + 1, 1 << 10, np.uint32)
    grid = -magnitude.view(np.float32)
    windows = []
    for centre in (-126.0, -125.0, -1.0):
        bits = np.float32(centre).view(np.int32).astype(np.int64)
        near = np.arange(bits - 4096, bits + 4097)
        # Negative floats sort by magnitude in reverse; stepping the int pattern
        # still walks adjacent representable values.
        windows.append(near.astype(np.uint32).view(np.float32))
    # Around zero the two signs are separate bit patterns: +0.0 upward, -0.0 with
    # the sign bit set (stepping across zero by integer would wrap into NaNs).
    tiny = np.arange(0, 4097, dtype=np.uint32)
    windows.append(tiny.view(np.float32))
    windows.append((tiny | np.uint32(0x80000000)).view(np.float32))
    positives = np.linspace(0.0, POSITIVE_MARGIN, 2049, dtype=np.float32)
    below = np.linspace(-126.0, -150.0, 4097, dtype=np.float32)
    values = np.concatenate(
        [grid, *windows, positives, below, np.array([-np.inf], np.float32)]
    )
    values = values[np.isfinite(values) | np.isneginf(values)]
    pad = (-values.size) % 64
    return np.concatenate([values, np.zeros(pad, np.float32)])


def run_exp_pair(values: np.ndarray, arch: str) -> tuple[np.ndarray, np.ndarray]:
    """``(exp2(values), exp2_fast(values))`` from one kernel, so both see the
    compiler and the denormal mode of the same launch."""
    from rocke.core.ir import F32, IRBuilder, PtrType
    from rocke.helpers import compile_kernel
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.packing import pack_args

    b = IRBuilder(f"{arch}_exp2_fast_contract")
    b.kernel.attrs["max_workgroup_size"] = 64
    src = b.param("src", PtrType(F32, "global"), readonly=True, align=4)
    guarded = b.param("guarded", PtrType(F32, "global"), writeonly=True, align=4)
    fast = b.param("fast", PtrType(F32, "global"), writeonly=True, align=4)
    index = b.add(b.mul(b.block_id_x(), b.const_i32(64)), b.thread_id_x())
    x = b.global_load(src, index, F32, align=4)
    b.global_store(guarded, index, b.exp2(x), align=4)
    b.global_store(fast, index, b.exp2_fast(x), align=4)
    b.ret()

    arrays = {
        "src": values,
        "guarded": np.full(values.shape, np.nan, np.float32),
        "fast": np.full(values.shape, np.nan, np.float32),
    }
    rt = Runtime()
    pointers = {}
    module = None
    try:
        for name, array in arrays.items():
            pointers[name] = rt.alloc(array.nbytes)
            host = (ctypes.c_char * array.nbytes).from_address(array.ctypes.data)
            rt.memcpy_h2d(pointers[name], host, array.nbytes)
        artifact = compile_kernel(b.kernel, arch=arch, backend="python")
        module = rt.load_module(artifact.hsaco)
        signature = [
            {"name": param.name, "type": param.type.name} for param in b.kernel.params
        ]
        rt.launch(
            module.get_function(artifact.kernel_name),
            (values.size // 64, 1, 1),
            (64, 1, 1),
            pack_args(signature, pointers),
        )
        rt.sync()
        for name in ("guarded", "fast"):
            array = arrays[name]
            host = (ctypes.c_char * array.nbytes).from_address(array.ctypes.data)
            rt.memcpy_d2h(host, pointers[name], array.nbytes)
    finally:
        rt.sync()
        if module is not None:
            module.unload()
        for pointer in pointers.values():
            rt.free(pointer)
    return arrays["guarded"], arrays["fast"]


def check_exp2_fast_contract(arch: str) -> None:
    """Bit for bit equal at and above -126 (positives up to the bound included),
    zero below it, and nothing flushed is a normal f32."""
    values = contract_inputs()
    guarded, fast = run_exp_pair(values, arch)
    assert not np.isnan(guarded).any() and not np.isnan(fast).any()
    at_or_above = values >= -126.0
    assert at_or_above.sum() > 1 << 14
    np.testing.assert_array_equal(
        fast[at_or_above].view(np.uint32), guarded[at_or_above].view(np.uint32)
    )
    # Below -126 the result is zero, as is -inf's.
    below = values < -126.0
    assert below.any() and np.isneginf(values).any()
    assert (fast[below] == 0.0).all()
    # Whatever the guarded form keeps there is a denormal: nothing the flush
    # removes is a normal f32.
    assert (np.abs(guarded[below]) < MIN_NORMAL).all()


def launch_arm(monkeypatch, scenario, inputs, knob, arch):
    """O of the production tiled 2D spec for ``arch`` with ``use_exp2_fast=knob``, and
    the spec it launched (so an arm that did not build the spec asked for cannot
    pass)."""
    original = au._tiled_spec_from_problem
    built = []

    def with_knob(problem, arch, *, overrides=None):
        spec = original(
            problem, arch, overrides={**(overrides or {}), "use_exp2_fast": knob}
        )
        built.append(spec)
        return spec

    with monkeypatch.context() as patch:
        patch.setattr(au, "_tiled_spec_from_problem", with_knob)
        out = run_case(scenario, inputs, "2d", arch=arch)
    assert built, "the launch did not go through the factory spec"
    assert {s.use_exp2_fast for s in built} == {knob}
    assert all(("e2f" in s.kernel_name().split("_")) == knob for s in built)
    return out


def check_on_equals_off(monkeypatch, scenario, arch):
    inputs = make_inputs(scenario)
    off = launch_arm(monkeypatch, scenario, inputs, False, arch)
    on = launch_arm(monkeypatch, scenario, inputs, True, arch)
    ref = case_reference(scenario, inputs)
    tolerance = attention_tolerance(scenario.dtype)
    for label, out in (("off", off), ("on", on)):
        assert np.isfinite(out).all(), f"{label}: non-finite O"
        assert_within_tolerance(out, ref, tolerance, context=f"O knob {label}")
    # Arguments below -126 (ALiBi over a long range, keyless rows) change P only by
    # denormals the output rounding absorbs, so on these inputs the arms are bitwise
    # equal; the ULP-floor test covers inputs that move P further.
    np.testing.assert_array_equal(on, off, err_msg="the knob changed O")


def check_within_ulp_floor(monkeypatch, scenario, query_scale, arch):
    """Knob on and off both meet the repo tolerance on an input that drives
    exponent arguments below -126, and differ by at most one ULP of the output
    dtype."""
    inputs = make_inputs(scenario)
    # A power of two scale keeps the query exact in the output dtype.
    inputs = dataclasses.replace(inputs, query=inputs.query * np.float32(query_scale))
    off = launch_arm(monkeypatch, scenario, inputs, False, arch)
    on = launch_arm(monkeypatch, scenario, inputs, True, arch)
    ref = case_reference(scenario, inputs)
    tolerance = attention_tolerance(scenario.dtype)
    for label, out in (("off", off), ("on", on)):
        assert np.isfinite(out).all(), f"{label}: non-finite O"
        assert_within_tolerance(out, ref, tolerance, context=f"O knob {label}")
    # One ULP of the output dtype at the value's own size, with 2^-24 as the
    # absolute floor for outputs that round to about zero.
    size = np.maximum(np.abs(on), np.abs(off))
    floor = EPSILON[scenario.dtype] * size + 2.0**-24
    assert (np.abs(on - off) <= floor).all(), (
        f"{scenario.name}: knob on differs from off beyond one ULP, max "
        f"{float(np.abs(on - off).max()):.3e}"
    )
