# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""On-GPU checks of the gfx950 tiled 2D ``use_exp2_fast`` knob.

``test_exp2_fast_contract`` pins what the knob relies on, on the compiler and
device the test runs with, through the LLVM lowering (COMGR) and through the HIP
lowering (``amdclang++``, the route of the default-on head size 64 multi-sequence
kernels): ``exp2_fast`` equals the guarded ``exp2`` bit for bit for every
argument at or above -126 and returns zero below it, and arguments up to the
positive-argument margin are legal.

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
from rocke.numeric.bf16 import bf16_to_f32, f32_to_bf16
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
from ._exp2fast_ulp import ulp_distance

pytestmark = pytest.mark.gpu

_ARCH = "gfx950"
# The smallest normal f32: exp2_fast flushes every result below it to zero.
_MIN_NORMAL = np.float32(2.0**-126)
# The positive-argument margin: how far above zero an exponent argument can be.
_POSITIVE_MARGIN = 8.0


@pytest.fixture(autouse=True)
def _gfx950():
    current_device_arch_in(("gfx950",), "the gfx950 tiled 2D exp2_fast knob")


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


def _run_exp_pair(values: np.ndarray, route: str) -> tuple[np.ndarray, np.ndarray]:
    """``(exp2(values), exp2_fast(values))`` from one kernel, so both see the
    compiler and the denormal mode of the same launch. ``route`` is the compile
    route: ``"llvm"`` (COMGR, the LLVM lowering) or ``"hip"`` (the HIP lowering,
    compiled by ``amdclang++``)."""
    from rocke.core.ir import F32, IRBuilder, PtrType
    from rocke.helpers import compile_kernel
    from rocke.helpers.compile import compile_kernel_via_hip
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
        if route == "hip":
            artifact = compile_kernel_via_hip(b.kernel, arch=_ARCH)
        else:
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


@pytest.mark.parametrize("route", ["llvm", "hip"])
def test_exp2_fast_contract(route):
    """The contract on both compile routes: the default-on head size 64
    multi-sequence kernels compile through ``amdclang++``, where the guarded
    ``exp2f`` and ``__builtin_amdgcn_exp2f`` take different lowering paths than in
    the LLVM lowering. The ``hip`` case compiles with the system ``amdclang++``,
    not the COMGR the other cases load; it skips where that is absent."""
    if route == "hip":
        require_hip_compiler()
    values = _contract_inputs()
    guarded, fast = _run_exp_pair(values, route)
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


@pytest.mark.parametrize(
    "scenario, query_scale", _stress_cases(), ids=lambda v: getattr(v, "name", None)
)
def test_knob_on_stress_within_one_ulp(monkeypatch, scenario, query_scale):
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
    # The neighbouring representable value of the output dtype at most, whatever
    # the size (signed zeros are one value).
    distance = ulp_distance(on, off, scenario.dtype)
    assert (distance <= 1).all(), (
        f"{scenario.name}: knob on differs from off by {int(distance.max())} "
        f"{scenario.dtype} ULPs, max abs {float(np.abs(on - off).max()):.3e}"
    )


# ---------------------------------------------------------------------------
# bf16 V of large magnitude: what the flush drops, and the bound it keeps
# ---------------------------------------------------------------------------

# ``exp2_fast`` drops the terms ``p * V`` with ``p < 2^-126``, so knob-on O differs
# from knob-off by at most ``keys * 2^-126 * max|V|`` (plus the rounding of the
# output); with one key carrying V, as here, by at most ``2^-126 * |V|``. The bf16
# bodies rely on that being negligible: it is below 2^-42 for ``|V| <= 2^64``. At
# ``|V| = 2^127`` and a key 127 log2 units below the row max the dropped term is
# O(1): the guarded form keeps it and the knob-on form flushes it to zero, which is
# the documented precondition (``|V| <= 2^64``), pinned here on the rows it hits.
_V_BOUND = 2.0**64
_V_AT_BF16_MAX = 2.0**127


def _bf16(values):
    """``values`` rounded to the nearest bf16 (ties to even), as float32."""
    source = np.asarray(values, np.float32)
    return bf16_to_f32(f32_to_bf16(source)).reshape(source.shape)


def _large_v_scenarios():
    return [
        # head size 64 transposed combo (block size 32, more than 256 query rows)
        _scenario("d64-combo", hq=64, hkv=8, d=64, bs=32, seq_lens=[(512, 512)]),
        # head size 128 softmax-MFMA interleave body
        _scenario("d128-interleave", hq=32, hkv=8, d=128, bs=16, seq_lens=[(512, 512)]),
        # register-resident P, one-token decode
        _scenario("d64-decode", hq=64, hkv=8, d=64, bs=16, seq_lens=[(1, 256)]),
    ]


def _heavy_key(scenario, site):
    """The key ``_large_v_inputs`` gives the larger logit: the last one for
    ``site="alpha"``, key 1 for ``site="p"``."""
    return scenario.seq_lens[0][1] - 1 if site == "alpha" else 1


def _stressed_rows(scenario, site):
    """The output rows (query tokens) whose visible keys include the heavy key.
    Those are the only rows whose weights are rescaled by ``2^-127``, so the only
    rows the flush can change: with the bottom-right causal mask, query ``i`` sees
    the keys up to ``i + kv_len - q_len``. For ``site="alpha"`` of a causal square
    prefill that is the last row, for ``site="p"`` every row but the first; the
    one-token decode row is stressed at both sites."""
    q_len, kv_len = scenario.seq_lens[0]
    last_visible_key = np.arange(q_len) + (kv_len - q_len)
    return np.flatnonzero(last_visible_key >= _heavy_key(scenario, site))


def _large_v_inputs(scenario, v_big, site):
    """A softmax row whose first key has ``V = v_big`` at logit 0 and whose other
    keys have ``V = 0``, with one key (``_heavy_key``) at ``2^127`` times the
    first key's weight: ``site="alpha"`` puts it in the last KV tile (the running
    max moves there, so the accumulator is rescaled by ``alpha = 2^-127``),
    ``site="p"`` in the first tile next to the large-V key (its probability is
    ``2^-127``)."""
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
    put(_heavy_key(scenario, site), gap, 0.0)
    query = np.zeros_like(inputs.query)
    query[..., 0] = 1.0
    return dataclasses.replace(
        inputs,
        query=_bf16(query),
        key_pages=_bf16(key_pages),
        value_pages=_bf16(value_pages),
    )


@pytest.mark.parametrize("v_big", [_V_BOUND, _V_AT_BF16_MAX], ids=["2^64", "2^127"])
@pytest.mark.parametrize("site", ["alpha", "p"])
@pytest.mark.parametrize("scenario", _large_v_scenarios(), ids=lambda s: s.name)
def test_knob_on_large_bf16_v_stays_within_the_dropped_mass_bound(
    monkeypatch, scenario, site, v_big
):
    inputs = _large_v_inputs(scenario, v_big, site)
    off = _launch_arm(monkeypatch, scenario, inputs, False)
    on = _launch_arm(monkeypatch, scenario, inputs, True)
    assert np.isfinite(off).all() and np.isfinite(on).all()
    # The guarded arm keeps the large-V key's term on every row, stressed or not:
    # it meets the FP64 reference, not only the knob-on arm.
    ref = case_reference(scenario, inputs)
    assert_within_tolerance(
        off, ref, attention_tolerance(scenario.dtype), context="O knob off"
    )
    stressed = _stressed_rows(scenario, site)
    assert stressed.size, "no row is stressed"
    unstressed = np.setdiff1d(np.arange(off.shape[0]), stressed)
    # The kept term is V times a weight of 2^-127 (1.03 at |V| = 2^127, e^-88
    # being the weight): nonzero on every stressed row of the guarded arm.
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
    # Half a bf16 ULP of rounding on each arm's output, on top of the mass bound of
    # the one key that carries V.
    slack = 2.0**-7 * np.maximum(np.abs(on), np.abs(off))
    mass_bound = 2.0**-126 * v_big
    assert (difference <= mass_bound + slack).all(), (
        f"{scenario.name}/{site}: knob on differs from off by {float(difference.max()):.3e},"
        f" over the dropped-mass bound {mass_bound:.3e}"
    )
    if v_big <= _V_BOUND:
        # Inside the precondition the knob moves no output by more than 2^-42.
        assert float(difference.max()) < 2.0**-42
