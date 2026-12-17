# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""On-GPU checks of the gfx950 tiled 2D ``use_exp2_fast`` knob.

``test_exp2_fast_contract`` pins what the knob relies on, on the compiler and
device the test runs with: ``exp2_fast`` equals the guarded ``exp2`` bit for bit
for every argument at or above -126 and returns zero below it, and arguments up
to the positive-argument margin are legal.

The kernel tests launch the production tiled 2D spec of each case twice, once with
the knob off and once with it on (the factory spec with only that field changed),
torch-free on ``rocke.runtime`` device arrays, against the FP64 numpy paged
reference. On inputs whose exponent arguments stay at or above -126 the two
outputs are bitwise equal; on a stress input that drives arguments far below it
(ALiBi over a long range, wide logits, a window that leaves whole tiles masked)
they stay within one ULP of the output dtype. Every arm also meets the repo
attention tolerance, so a knob-on run that is merely equal to a broken
knob-off run cannot pass.
"""

from __future__ import annotations

import ctypes
import dataclasses

import kernels.common.attention_unified as au
import numpy as np
import pytest
from builders.gfx950.attention.prefill.unified_attention_cases import Scenario
from rocke.helpers import compile as compile_helpers
from rocke.numeric.compare import assert_within_tolerance
from rocke.tests.compiler_tools import require_hip_compiler
from rocke.tests.gpu import current_device_arch_in

from . import _attention_paged_cases as paged_cases
from ._attention_paged_cases import (
    case_problem,
    case_reference,
    make_inputs,
    run_case,
)
from ._attention_tolerance import attention_tolerance

pytestmark = pytest.mark.gpu

_ARCH = "gfx950"
# The smallest normal f32: exp2_fast flushes every result below it to zero.
_MIN_NORMAL = np.float32(2.0**-126)
# The positive-argument margin: how far above zero an exponent argument can be.
_POSITIVE_MARGIN = 8.0


@pytest.fixture(autouse=True)
def _gfx950():
    current_device_arch_in((_ARCH,), "the gfx950 tiled 2D exp2_fast knob")


# ---------------------------------------------------------------------------
# The exp2_fast contract
# ---------------------------------------------------------------------------


def _contract_inputs() -> np.ndarray:
    """Every 2^10-th bit pattern of the arguments in [-126, 0], a dense window of
    +-4096 ULP around -126, -125, -1 and 0, the positives up to the
    positive-argument margin, a sweep down to -150, and -inf."""
    magnitude = np.arange(0, np.float32(126.0).view(np.uint32) + 1, 1 << 10, np.uint32)
    grid = -magnitude.view(np.float32)
    windows = []
    for centre in (-126.0, -125.0, -1.0, 0.0):
        bits = np.float32(centre).view(np.int32).astype(np.int64)
        near = np.arange(bits - 4096, bits + 4097)
        # Negative floats sort by magnitude in reverse; stepping the int pattern
        # still walks adjacent representable values, and crossing zero is harmless.
        windows.append(near.astype(np.uint32).view(np.float32))
    positives = np.linspace(0.0, _POSITIVE_MARGIN, 2049, dtype=np.float32)
    below = np.linspace(-126.0, -150.0, 4097, dtype=np.float32)
    values = np.concatenate(
        [grid, *windows, positives, below, np.array([-np.inf], np.float32)]
    )
    values = values[np.isfinite(values) | np.isneginf(values)]
    pad = (-values.size) % 64
    return np.concatenate([values, np.zeros(pad, np.float32)])


def _run_exp_pair(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(exp2(values), exp2_fast(values))`` from one kernel, so both see the
    compiler and the denormal mode of the same launch."""
    from rocke.core.ir import F32, IRBuilder, PtrType
    from rocke.helpers import compile_kernel
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.packing import pack_args

    b = IRBuilder("gfx950_exp2_fast_contract")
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
        artifact = compile_kernel(b.kernel, arch=_ARCH, backend="python")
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


def test_exp2_fast_contract():
    values = _contract_inputs()
    guarded, fast = _run_exp_pair(values)
    assert not np.isnan(guarded).any() and not np.isnan(fast).any()
    # Bit for bit equal at and above -126, positives up to the bound included.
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
    assert (np.abs(guarded[below]) < _MIN_NORMAL).all()


# ---------------------------------------------------------------------------
# Knob on versus off through the production factory spec
# ---------------------------------------------------------------------------


def _scenario(name, *, hq=32, hkv=8, d=128, bs=16, dtype="bf16", seq_lens, **kw):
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


def _cases():
    out = []
    for dtype in ("bf16", "fp16"):
        out += [
            _scenario(f"d128-gqa-{dtype}", seq_lens=[(1024, 1024)], dtype=dtype),
            _scenario(
                f"d128-mha-{dtype}", hq=8, hkv=8, seq_lens=[(512, 512)], dtype=dtype
            ),
            _scenario(
                f"d128-ragged-{dtype}",
                seq_lens=[(37, 37), (300, 812), (1, 900)],
                dtype=dtype,
            ),
            _scenario(
                f"d64-combo-{dtype}",
                hq=64,
                d=64,
                bs=32,
                seq_lens=[(512, 512)] * 4,
                dtype=dtype,
            ),
            _scenario(
                f"d64-window-sinks-{dtype}",
                hq=64,
                d=64,
                bs=64,
                seq_lens=[(1024, 1024)],
                sliding_window=128,
                use_sinks=True,
                dtype=dtype,
            ),
            _scenario(
                f"d128-softcap-{dtype}",
                seq_lens=[(512, 512)],
                softcap=30.0,
                dtype=dtype,
            ),
            _scenario(
                f"d128-alibi-{dtype}",
                seq_lens=[(512, 512)],
                use_alibi=True,
                dtype=dtype,
            ),
            _scenario(
                f"d128-qq-bias-{dtype}",
                seq_lens=[(256, 256)],
                use_qq_bias=True,
                qq_bias_stride_0=256,
                dtype=dtype,
            ),
            # Rows with no visible key (bottom-right causal, q_len > kv_len).
            _scenario(
                f"d128-keyless-rows-{dtype}",
                seq_lens=[(5, 3), (64, 64)],
                dtype=dtype,
            ),
        ]
    # Register-P decode, one token per sequence, at each head size.
    out += [
        _scenario(
            "decode-d64-bf16",
            hq=64,
            d=64,
            bs=16,
            seq_lens=[(1, 256)] * 64,
        ),
        _scenario("decode-d128-bf16", bs=64, seq_lens=[(1, 256)] * 64),
        _scenario(
            "decode-d256-bf16", hq=16, hkv=2, d=256, bs=64, seq_lens=[(1, 256)] * 64
        ),
    ]
    return out


def _launch_arm(monkeypatch, scenario, inputs, knob):
    """O of the production tiled 2D spec with ``use_exp2_fast=knob``, and the spec
    it launched (so an arm that did not build the spec asked for cannot pass)."""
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
        out = run_case(scenario, inputs, "2d")
    assert built, "the launch did not go through the factory spec"
    assert {s.use_exp2_fast for s in built} == {knob}
    assert all(("e2f" in s.kernel_name().split("_")) == knob for s in built)
    return out


def _check_on_equals_off(monkeypatch, scenario):
    inputs = make_inputs(scenario)
    off = _launch_arm(monkeypatch, scenario, inputs, False)
    on = _launch_arm(monkeypatch, scenario, inputs, True)
    ref = case_reference(scenario, inputs)
    tolerance = attention_tolerance(scenario.dtype)
    for label, out in (("off", off), ("on", on)):
        assert np.isfinite(out).all(), f"{label}: non-finite O"
        assert_within_tolerance(out, ref, tolerance, context=f"O knob {label}")
    # No exponent argument of these inputs is below -126: bitwise equal.
    np.testing.assert_array_equal(on, off, err_msg="the knob changed O")


@pytest.mark.parametrize("scenario", _cases(), ids=lambda s: s.name)
def test_knob_on_matches_knob_off(monkeypatch, scenario):
    _check_on_equals_off(monkeypatch, scenario)


def test_knob_on_matches_knob_off_through_hipcc(monkeypatch):
    """The head size 64 combo with many sequences is compiled through hipcc in
    production: the knob-on kernel is the HIP lowering of ``exp2_fast``, so its
    equality with knob-off is checked on that route too. The test skips where
    amdclang++ is absent, asserts the case is one the runner sends to hipcc and
    that both arms really compiled through ``compile_kernel_via_hip``."""
    require_hip_compiler()
    scenario = _scenario(
        "d64-combo-hipcc",
        hq=64,
        d=64,
        bs=32,
        seq_lens=[(1024, 1024)] * 16,
    )
    problem = dataclasses.replace(
        case_problem(scenario, make_inputs(scenario)), compile_backend=None
    )
    assert au._select_2d_compile_backend(problem, _ARCH) == "hipcc"

    monkeypatch.setattr(paged_cases, "_COMPILE_BACKEND", "hipcc")
    compiled = []
    real = compile_helpers.compile_kernel_via_hip

    def via_hip(kernel, **kwargs):
        compiled.append(kernel.name)
        return real(kernel, **kwargs)

    monkeypatch.setattr(compile_helpers, "compile_kernel_via_hip", via_hip)
    _check_on_equals_off(monkeypatch, scenario)
    assert len(compiled) == 2, "an arm did not compile through compile_kernel_via_hip"
    assert sum("e2f" in name.split("_") for name in compiled) == 1


# Exponent arguments far below -126: ALiBi over a long range, logits scaled by a
# power of two so softmax rows are close to one-hot, and a window that leaves
# whole leading tiles masked.
def _stress_cases():
    out = []
    for dtype in ("bf16", "fp16"):
        out += [
            (
                _scenario(
                    f"alibi-long-{dtype}",
                    seq_lens=[(2048, 2048)],
                    use_alibi=True,
                    dtype=dtype,
                ),
                1.0,
            ),
            (
                _scenario(f"wide-logits-{dtype}", seq_lens=[(512, 512)], dtype=dtype),
                32.0,
            ),
            (
                _scenario(
                    f"wide-logits-softcap-{dtype}",
                    seq_lens=[(512, 512)],
                    softcap=50.0,
                    dtype=dtype,
                ),
                32.0,
            ),
            (
                _scenario(
                    f"window-masked-tiles-{dtype}",
                    hq=64,
                    d=64,
                    bs=64,
                    seq_lens=[(1024, 1024)],
                    sliding_window=64,
                    use_sinks=True,
                    dtype=dtype,
                ),
                8.0,
            ),
        ]
    return out


# Spacing of the output dtypes just above a power of two: one ULP at the value's
# own size, the loosest bound the floor below needs.
_EPSILON = {"fp16": 2.0**-10, "bf16": 2.0**-7}


@pytest.mark.parametrize(
    "scenario, query_scale", _stress_cases(), ids=lambda v: getattr(v, "name", None)
)
def test_knob_on_stress_within_ulp_floor(monkeypatch, scenario, query_scale):
    inputs = make_inputs(scenario)
    # A power of two scale keeps the query exact in the output dtype.
    inputs = dataclasses.replace(inputs, query=inputs.query * np.float32(query_scale))
    off = _launch_arm(monkeypatch, scenario, inputs, False)
    on = _launch_arm(monkeypatch, scenario, inputs, True)
    ref = case_reference(scenario, inputs)
    tolerance = attention_tolerance(scenario.dtype)
    for label, out in (("off", off), ("on", on)):
        assert np.isfinite(out).all(), f"{label}: non-finite O"
        assert_within_tolerance(out, ref, tolerance, context=f"O knob {label}")
    # One ULP of the output dtype at the value's own size, with the smallest
    # subnormal of the dtype as the absolute floor.
    size = np.maximum(np.abs(on), np.abs(off))
    floor = _EPSILON[scenario.dtype] * size + 2.0**-24
    assert (np.abs(on - off) <= floor).all(), (
        f"{scenario.name}: knob on differs from off beyond one ULP, max "
        f"{float(np.abs(on - off).max()):.3e}"
    )
