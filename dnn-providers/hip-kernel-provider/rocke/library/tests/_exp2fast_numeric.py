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
from builders.gfx950.attention.prefill.unified_attention_cases import Scenario
from rocke.numeric.bf16 import bf16_to_f32, f32_to_bf16
from rocke.numeric.compare import assert_within_tolerance

from ._attention_paged_cases import case_reference, make_inputs, run_case
from ._attention_tolerance import attention_tolerance
from ._exp2fast_ulp import (
    dropped_mass_bound,
    ulp_distance,
    within_one_ulp_or_bound,
)

# The smallest normal f32: exp2_fast flushes every result below it to zero.
MIN_NORMAL = np.float32(2.0**-126)
# The positive-argument margin: how far above zero an exponent argument can be.
POSITIVE_MARGIN = 8.0

# ``exp2_fast`` drops the terms ``p * V`` with ``p < 2^-126``, so knob-on O differs
# from knob-off by at most ``keys * 2^-126 * max|V|`` (plus the rounding of the
# output); with one key carrying V, as here, by at most ``2^-126 * |V|``. The bf16
# bodies rely on that being negligible: it is below 2^-42 for ``|V| <= 2^64``. At
# ``|V| = 2^127`` and a key 127 log2 units below the row max the dropped term is
# O(1): the guarded form keeps it and the knob-on form flushes it to zero, which is
# the documented precondition (``|V| <= 2^64``), pinned here on the rows it hits.
V_BOUND = 2.0**64
V_AT_BF16_MAX = 2.0**127


def scenario(name, *, hq=32, hkv=8, d=128, bs=16, dtype="bf16", seq_lens, **kw):
    """A paged-attention case with the page count its sequence lengths need."""
    pages = sum(-(-kv // bs) for _, kv in seq_lens)
    return Scenario(
        name=name,
        seq_lens=seq_lens,
        num_query_heads=hq,
        num_kv_heads=hkv,
        head_size=d,
        block_size=bs,
        dtype=dtype,
        num_blocks=pages + 8,
        **kw,
    )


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


def run_exp_pair(
    values: np.ndarray, arch: str, route: str = "llvm"
) -> tuple[np.ndarray, np.ndarray]:
    """``(exp2(values), exp2_fast(values))`` from one kernel, so both see the
    compiler and the denormal mode of the same launch. ``route`` is the compile
    route: ``"llvm"`` (COMGR, the LLVM lowering) or ``"hip"`` (the HIP lowering,
    compiled by the system ``amdclang++``).

    The host-to-device copy reads ``nbytes`` from the array's data pointer, so the
    input is made a contiguous f32 array first (a strided or f64 view would copy the
    wrong bytes)."""
    values = np.ascontiguousarray(values, np.float32)
    from rocke.core.ir import F32, IRBuilder, PtrType
    from rocke.helpers import compile_kernel
    from rocke.helpers.compile import compile_kernel_via_hip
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
        if route == "hip":
            artifact = compile_kernel_via_hip(b.kernel, arch=arch)
        else:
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


def check_exp2_fast_contract(arch: str, route: str = "llvm") -> None:
    """Bit for bit equal at and above -126 (positives up to the bound included),
    zero below it, and nothing flushed is a normal f32, on the compile route
    ``route`` (see :func:`run_exp_pair`)."""
    values = contract_inputs()
    guarded, fast = run_exp_pair(values, arch, route)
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
    exponent arguments below -126, and every element of the two outputs is within one
    ULP of the output dtype, or within the mass the flush drops (``keys * 2^-126 *
    max|V|``, the documented bound), whichever is looser. The absolute bound decides
    for any element it covers, not only for an output below 2^-126; where it exceeds
    that output's ULP, the documented bound is the whole contract (an output made of
    terms the knob flushes is not comparable by the ULPs of a subnormal)."""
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
    # The neighbouring representable value of the output dtype at most, whatever
    # the size (signed zeros are one value).
    distance = ulp_distance(on, off, scenario.dtype)
    dropped = dropped_mass_bound(
        max(kv for _, kv in scenario.seq_lens), np.abs(inputs.value_pages).max()
    )
    within = within_one_ulp_or_bound(on, off, scenario.dtype, dropped)
    assert within.all(), (
        f"{scenario.name}: knob on differs from off by {int(distance.max())} "
        f"{scenario.dtype} ULPs, max abs {float(np.abs(on - off).max()):.3e}, over the "
        f"dropped-mass bound {dropped:.3e}"
    )


def _bf16(values):
    """``values`` rounded to the nearest bf16 (ties to even), as float32."""
    source = np.asarray(values, np.float32)
    return bf16_to_f32(f32_to_bf16(source)).reshape(source.shape)


def heavy_key(scenario, site):
    """The key ``large_v_inputs`` gives the larger logit: the last one for
    ``site="alpha"``, key 1 for ``site="p"``."""
    return scenario.seq_lens[0][1] - 1 if site == "alpha" else 1


def stressed_rows(scenario, site):
    """The output rows (query tokens) whose visible keys include the heavy key.
    Those are the only rows whose weights are rescaled by ``2^-127``, so the only
    rows the flush can change: with the bottom-right causal mask, query ``i`` sees
    the keys up to ``i + kv_len - q_len``. For ``site="alpha"`` of a causal square
    prefill that is the last row, for ``site="p"`` every row but the first; the
    one-token decode row is stressed at both sites."""
    q_len, kv_len = scenario.seq_lens[0]
    last_visible_key = np.arange(q_len) + (kv_len - q_len)
    return np.flatnonzero(last_visible_key >= heavy_key(scenario, site))


def large_v_inputs(scenario, v_big, site):
    """A softmax row whose first key has ``V = v_big`` at logit 0 and whose other
    keys have ``V = 0``, with one key (``heavy_key``) 127 log2 units above it:
    ``site="alpha"`` puts that key in the last KV tile (the running max moves
    there, so the accumulator is rescaled by ``alpha = 2^-127``), ``site="p"`` in
    the first tile next to the large-V key (its probability is ``2^-127``)."""
    inputs = make_inputs(scenario)
    kv_len = scenario.seq_lens[0][1]
    d, block = scenario.head_size, scenario.block_size
    # The logit gap of 88 (natural log) is 127 log2 units: the query's first
    # component is 1, so a key's logit is its first component over sqrt(d).
    gap = float(_bf16(88.0 * d**0.5))
    key_pages = np.zeros_like(inputs.key_pages)
    value_pages = np.zeros_like(inputs.value_pages)
    pages = inputs.pages_of(scenario, 0)

    def put(key, logit_numerator, value):
        page = pages[key // block]
        key_pages[page, key % block, :, 0] = logit_numerator
        value_pages[page, key % block] = value

    for key in range(kv_len):
        put(key, -gap, 0.0)
    put(0, 0.0, v_big)
    put(heavy_key(scenario, site), gap, 0.0)
    query = np.zeros_like(inputs.query)
    query[..., 0] = 1.0
    return dataclasses.replace(
        inputs,
        query=_bf16(query),
        key_pages=_bf16(key_pages),
        value_pages=_bf16(value_pages),
    )


def check_large_v_within_bound(monkeypatch, scenario, v_big, site, arch):
    """The flush on the rows it hits, and nowhere else. The guarded arm meets the
    FP64 reference on every row; on the stressed rows (``stressed_rows``) its output
    is nonzero and the knob-on output is exactly zero (the documented flush of a
    weight below 2^-126), every other row is bitwise equal, and the difference stays
    within ``2^-126 * v_big`` (one key carries V) plus the output rounding, and below
    2^-42 inside the precondition ``|V| <= 2^64``."""
    inputs = large_v_inputs(scenario, v_big, site)
    off = launch_arm(monkeypatch, scenario, inputs, False, arch)
    on = launch_arm(monkeypatch, scenario, inputs, True, arch)
    assert np.isfinite(off).all() and np.isfinite(on).all()
    # The guarded arm keeps the large-V key's term on every row, stressed or not:
    # it meets the FP64 reference, not only the knob-on arm.
    ref = case_reference(scenario, inputs)
    assert_within_tolerance(
        off, ref, attention_tolerance(scenario.dtype), context="O knob off"
    )
    stressed = stressed_rows(scenario, site)
    assert stressed.size, "no row is stressed"
    unstressed = np.setdiff1d(np.arange(off.shape[0]), stressed)
    # The kept term is V times a weight of 2^-127: nonzero on every stressed row of
    # the guarded arm.
    assert (off[stressed] != 0.0).all(), "the guarded arm lost the large-V term"
    # The flush: exp2_fast turns that weight (below 2^-126) into zero, so the
    # knob-on stressed rows are exactly zero; every other row is untouched.
    assert (on[stressed] == 0.0).all(), (
        f"{scenario.name}/{site}: knob-on rows {stressed[:4].tolist()}... are not "
        f"flushed, max {float(np.abs(on[stressed]).max()):.3e}"
    )
    np.testing.assert_array_equal(
        on[unstressed], off[unstressed], err_msg="the knob moved an unstressed row"
    )
    difference = np.abs(on - off)
    slack = 2.0**-7 * np.maximum(np.abs(on), np.abs(off))
    mass_bound = dropped_mass_bound(1, v_big)  # one key carries V
    assert (difference <= mass_bound + slack).all(), (
        f"{scenario.name}/{site}: knob on differs from off by "
        f"{float(difference.max()):.3e}, over the dropped-mass bound {mass_bound:.3e}"
    )
    if v_big <= V_BOUND:
        assert float(difference.max()) < 2.0**-42
