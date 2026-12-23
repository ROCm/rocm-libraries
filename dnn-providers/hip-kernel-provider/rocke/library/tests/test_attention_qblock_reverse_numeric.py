# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The longest-first q-block order (``use_qblock_reverse``) on silicon: bitwise
identical outputs, from two different binaries.

Reordering independent workgroups does not change per-workgroup arithmetic, so a
tiled-2D launch with the knob toggled (and nothing else) must write exactly the
bytes the other order writes. Each arm launches into its own NaN-filled output,
so an element a remapped workgroup never stored (or stored twice with a
different value) shows. The launcher-cache entries of the two arms (code object
and kernel name) are asserted to differ: a cache alias would make the equality
vacuous.

No torch: runs on the CI GPU lane through the runtime's device arrays.
"""

import dataclasses
import math
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
from kernels.common import attention_unified as au
from kernels.common.attention_unified import run_unified_attention_torch
from rocke.numeric import storage
from rocke.numeric.compare import assert_within_tolerance
from rocke.tests.compiler_tools import require_hip_compiler
from rocke.tests.gpu import current_device_arch_in

from ._attention_tolerance import LSE_TOLERANCE, attention_tolerance
from .test_attention_unified_lse_numeric import (
    _case,
    _device_inputs,
    _forbid_split_kv,
    _lse_array,
    _new_out,
    _paged_reference,
)


@pytest.fixture
def cdna3_or_4():
    current_device_arch_in(("gfx942", "gfx950"), "the q-block order numeric lane")


# Geometries (dispatch/attention/gfx942_unified.py, gfx950_unified.py): spec_id
# suffix after ``{arch}_u2d_``.
_NARROW = "narrow_nw1_mw16_t1xb_llvm"
_GFX942_TRANSPOSED = "transposed_x8_nw1_mw32_t2xb_llvm"
_GFX942_GQA = "gfx942_4warp_nw1_mw32_t64_llvm"
_GFX950_TRANSPOSED = "transposed32_nw1_mw32_t2xb_llvm"

# The mask / length cases every route runs where its cohort allows. Each is
# (q_lens, kv_lens, sliding_window, causal_top_left).
_RAGGED_65 = (
    # 65 sequences: the per-workgroup sequence search runs its full 7 halvings.
    # Lengths include 1, non-multiples of every BLOCK_Q, and the longest last.
    [1 + (i * 37) % 97 for i in range(64)]
    + [600]
)
_CASES = {
    "causal": ([512], [512], 0, False),
    "bottom_right": ([300], [1100], 0, False),
    "window_64": ([1024], [1024], 64, False),
    "window_4096": ([1200], [1200], 4096, False),
    "ragged_65": (
        _RAGGED_65,
        [q + (i % 5) * 16 for i, q in enumerate(_RAGGED_65)],
        0,
        False,
    ),
    "top_left": ([512], [512], 0, True),
}
_WINDOW_CASES = ("window_64", "window_4096")
_DENSE_CASES = tuple(c for c in _CASES if c not in _WINDOW_CASES + ("top_left",))


@dataclasses.dataclass(frozen=True)
class _Route:
    arch: str
    spec_id: str
    knobs: dict
    dtypes: tuple
    hq: int = 32
    hkv: int = 8
    d: int = 128
    cases: tuple = tuple(_CASES)
    # The arm production launches. The tuned gfx950 D256 cohort has the order on.
    control_on: bool = False


_ROUTES = {
    # gfx942, main builder: kv-major grid, transposed (x8) geometry, q-major grid.
    "gfx942_narrow": _Route(
        "gfx942", _NARROW, {}, ("fp16", "bf16"), cases=_DENSE_CASES + _WINDOW_CASES
    ),
    "gfx942_transposed_x8": _Route(
        "gfx942",
        _GFX942_TRANSPOSED,
        {},
        ("fp16", "bf16"),
        cases=_DENSE_CASES + _WINDOW_CASES,
    ),
    "gfx942_q_major": _Route(
        "gfx942",
        _NARROW,
        {"use_q_major_grid": True},
        ("fp16", "bf16"),
        cases=_DENSE_CASES + _WINDOW_CASES,
    ),
    # gfx942 GQA builders: the D256 lean body (one workgroup per query head and
    # q-block), the D128 sliding-window head fold (one per KV head, 32-token
    # q-blocks; bf16), the D128 non-fold body.
    "gfx942_gqa_d256": _Route(
        "gfx942", _GFX942_GQA, {}, ("bf16",), hq=16, hkv=2, d=256, cases=_DENSE_CASES
    ),
    "gfx942_gqa_fold": _Route(
        "gfx942", _GFX942_GQA, {}, ("bf16",), cases=_WINDOW_CASES
    ),
    "gfx942_gqa_non_fold": _Route(
        "gfx942", _GFX942_GQA, {}, ("fp16",), cases=_DENSE_CASES + _WINDOW_CASES
    ),
    "gfx950_narrow": _Route(
        "gfx950",
        _NARROW,
        {},
        ("fp16", "bf16"),
        cases=_DENSE_CASES + _WINDOW_CASES + ("top_left",),
    ),
    "gfx950_transposed32": _Route(
        "gfx950",
        _GFX950_TRANSPOSED,
        {},
        ("fp16", "bf16"),
        cases=_DENSE_CASES + _WINDOW_CASES + ("top_left",),
    ),
    # The tuned D256 combo production launches with the order on: the control is
    # the order on, the treatment the order off.
    "gfx950_d256": _Route(
        "gfx950",
        _GFX950_TRANSPOSED,
        {},
        ("bf16",),
        hq=16,
        hkv=2,
        d=256,
        cases=_DENSE_CASES,
        control_on=True,
    ),
}


def _params():
    for name, route in _ROUTES.items():
        for dtype in route.dtypes:
            for case in route.cases:
                yield pytest.param(name, dtype, case, id=f"{name}-{dtype}-{case}")


def _variant(route):
    if route.arch == "gfx942":
        from dispatch.attention.gfx942_unified import (
            GFX942_TUNING_VARIANTS as variants,
        )
    else:
        from dispatch.attention.gfx950_unified import (
            GFX950_TUNING_VARIANTS as variants,
        )
    spec_id = f"{route.arch}_u2d_{route.spec_id}"
    return next(v for v in variants if v.spec_id == spec_id)


def _arm(problem, route, *, order_on):
    """The factory spec of ``route`` with the q-block order set to ``order_on``
    and nothing else changed."""
    from dispatch.attention.unified_rules import canonicalize_tuning_spec

    knobs = dict(route.knobs)
    if route.arch == "gfx950" and route.d == 256:
        # The tuned D256 constellation, with the order a knob of the arm.
        knobs.update(au._d256_gfx950_spec_overrides())
    knobs["use_qblock_reverse"] = order_on
    spec, why = canonicalize_tuning_spec(problem, _variant(route), knobs)
    assert spec is not None, f"{route.spec_id} {knobs}: {why}"
    assert spec.kernel_spec.use_qblock_reverse is order_on
    return spec


def _launch(problem, data, spec, lse=None):
    """One launch of ``spec`` into its own NaN-filled output: the O values and
    the code object that ran. ``lse`` is the caller's LSE array when the problem
    asks for the LSE output; the kernel fills it."""
    out = _new_out(data)
    launched = {}
    real = au._get_2d_launcher

    def spy(problem_, cache_key, *args, **kwargs):
        launcher = real(problem_, cache_key, *args, **kwargs)
        launched["binary"] = au._ATTN_TILED_CACHE[cache_key]
        return launcher

    with (
        mock.patch.object(au, "_get_2d_launcher", spy),
        mock.patch.object(au, "_run_3d_tiled", _forbid_split_kv),
    ):
        run_unified_attention_torch(
            problem=problem,
            **_device_inputs(data),
            out=out,
            softmax_scale=1.0 / math.sqrt(data.q.shape[-1]),
            softcap=0.0,
            backend="tiled",
            tuning_spec=spec,
            lse=lse,
        )
    assert "binary" in launched, "the tiled 2D launcher did not run"
    return storage.decode(out.values(), data.dtype), launched["binary"]


@pytest.mark.gpu
@pytest.mark.parametrize("route_name,dtype,case", list(_params()))
def test_order_knob_is_bitwise_identical(cdna3_or_4, route_name, dtype, case):
    route = _ROUTES[route_name]
    current_device_arch_in((route.arch,), route_name)
    q_lens, kv_lens, window, top_left = _CASES[case]
    problem, data = _case(
        q_lens,
        kv_lens,
        hq=route.hq,
        hkv=route.hkv,
        d=route.d,
        dtype=dtype,
        sliding_window=window,
    )
    # The GQA builders have no LSE output; the others are compared without it too.
    problem = dataclasses.replace(problem, emit_lse=False, causal_top_left=top_left)

    control_spec = _arm(problem, route, order_on=route.control_on)
    treatment_spec = _arm(problem, route, order_on=not route.control_on)
    assert control_spec.cache_key() != treatment_spec.cache_key()
    assert control_spec.kernel_name() != treatment_spec.kernel_name()
    assert control_spec.launch_grid(problem) == treatment_spec.launch_grid(problem)

    control, control_binary = _launch(problem, data, control_spec)
    treatment, treatment_binary = _launch(problem, data, treatment_spec)

    assert control_binary != treatment_binary, "both arms launched one cache entry"
    assert (
        not np.isnan(control).any() and not np.isnan(treatment).any()
    ), "an output element was left unwritten"
    # ``decode`` yields float32 values exactly representable in ``dtype``, so
    # equal float32 bits are equal stored bytes.
    assert np.array_equal(
        control.view(np.uint32), treatment.view(np.uint32)
    ), "the q-block order changed the output bytes"

    # The control also matches the independent fp64 reference: an order that is
    # bitwise stable but wrong for both arms would otherwise pass. The reference
    # masks bottom-right; the top-left case has q == kv, where both masks agree.
    if top_left:
        assert q_lens == kv_lens
    o_ref, _lse = _paged_reference(
        data, 1.0 / math.sqrt(route.d), 0.0, sliding_window=window
    )
    assert_within_tolerance(control, o_ref, attention_tolerance(dtype), context="O")


# Rows the launch carries past ``cu_seqlens_q[-1]`` (a padded or over-allocated
# grid): a multiple of every route's q-block size. Both orders must leave them
# unwritten and write the real rows identically; the longest-first remap keeps a
# grid row past the real q-blocks at its own index, where the padding check
# returns early.
_GRID_PAD_ROWS = 512
_PADDED_GRID_CASES = (
    ("gfx942_narrow", "bf16", "causal"),
    ("gfx942_narrow", "bf16", "ragged_65"),
    ("gfx942_transposed_x8", "fp16", "causal"),
    ("gfx942_gqa_d256", "bf16", "causal"),
    ("gfx942_gqa_non_fold", "fp16", "causal"),
    ("gfx942_gqa_fold", "bf16", "window_4096"),
    ("gfx950_narrow", "bf16", "causal"),
    ("gfx950_narrow", "fp16", "ragged_65"),
    ("gfx950_d256", "bf16", "causal"),
)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "route_name,dtype,case",
    [pytest.param(*c, id="-".join(c)) for c in _PADDED_GRID_CASES],
)
def test_over_launched_grid_leaves_the_padding_rows_alone(
    cdna3_or_4, route_name, dtype, case
):
    route = _ROUTES[route_name]
    current_device_arch_in((route.arch,), route_name)
    q_lens, kv_lens, window, _top_left = _CASES[case]
    problem, data = _case(
        q_lens,
        kv_lens,
        hq=route.hq,
        hkv=route.hkv,
        d=route.d,
        dtype=dtype,
        sliding_window=window,
    )
    real_rows = data.q.shape[0]
    data.q = np.concatenate(
        [data.q, np.zeros((_GRID_PAD_ROWS, *data.q.shape[1:]), np.float32)]
    )
    problem = dataclasses.replace(
        problem, emit_lse=False, total_q=real_rows + _GRID_PAD_ROWS
    )

    control_spec = _arm(problem, route, order_on=route.control_on)
    treatment_spec = _arm(problem, route, order_on=not route.control_on)
    # Both orders launch the same larger grid.
    assert control_spec.launch_grid(problem) == treatment_spec.launch_grid(problem)

    control, control_binary = _launch(problem, data, control_spec)
    treatment, treatment_binary = _launch(problem, data, treatment_spec)

    assert control_binary != treatment_binary, "both arms launched one cache entry"
    for name, out in (("control", control), ("treatment", treatment)):
        assert not np.isnan(out[:real_rows]).any(), f"{name}: a real row is unwritten"
        assert np.isnan(out[real_rows:]).all(), f"{name} wrote a padding row"
    assert np.array_equal(
        control[:real_rows].view(np.uint32), treatment[:real_rows].view(np.uint32)
    ), "the q-block order changed the output bytes"


# One shape per cohort whose production default is the longest-first order
# (``_enable_qblock_reverse``), each past the one-resident-wave bound:
# (arch, dtype, hq, hkv, d, seqlen).
_PRODUCTION_COHORTS = (
    ("gfx942", "bf16", 32, 8, 128, 1280),
    ("gfx942", "fp16", 32, 8, 128, 3072),
    ("gfx942", "bf16", 16, 2, 256, 6144),
    ("gfx950", "bf16", 32, 8, 128, 2048),
    ("gfx950", "fp16", 32, 8, 128, 2048),
)


def _sampled_rows(seqlen):
    """Query rows that expose the causal bound: both ends, every 128-token block
    boundary at both sides in the last blocks, and a seeded random spread."""
    rng = np.random.default_rng(1)
    rows = {0, 1, 15, 16, 31, 32, 127, 128, seqlen // 2, seqlen - 129, seqlen - 128}
    rows.update({seqlen - 17, seqlen - 16, seqlen - 2, seqlen - 1})
    rows.update(int(r) for r in rng.integers(0, seqlen, 24))
    return sorted(r for r in rows if 0 <= r < seqlen)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "arch,dtype,hq,hkv,d,seqlen",
    [pytest.param(*c, id="-".join(map(str, c))) for c in _PRODUCTION_COHORTS],
)
def test_production_default_runs_the_order_and_stays_bitwise_equal(
    cdna3_or_4, arch, dtype, hq, hkv, d, seqlen
):
    """End to end through the production selection (no tuning spec): the default
    launches the ``qrev`` kernel, the order switched off launches another one, the
    two write the same bytes, and sampled rows match the fp64 oracle."""
    current_device_arch_in((arch,), f"the {arch} production cohort")
    problem, data = _case([seqlen], [seqlen], hq=hq, hkv=hkv, d=d, dtype=dtype)
    problem = dataclasses.replace(problem, emit_lse=False)
    assert au._enable_qblock_reverse(problem, arch), "not a production cohort"

    on, on_binary = _launch(problem, data, None)
    with mock.patch.object(au, "_enable_qblock_reverse", return_value=False):
        off, off_binary = _launch(problem, data, None)

    assert "qrev" in on_binary[1] and "qrev" not in off_binary[1], (
        on_binary[1],
        off_binary[1],
    )
    assert on_binary != off_binary
    assert not np.isnan(on).any() and not np.isnan(off).any()
    assert np.array_equal(on.view(np.uint32), off.view(np.uint32))

    rows = _sampled_rows(seqlen)
    ref = _sampled_reference(data, rows, seqlen, 1.0 / math.sqrt(d))
    assert_within_tolerance(on[rows], ref, attention_tolerance(dtype), context="O")


def _sampled_reference_with_lse(data, rows, seqlen, scale):
    """fp64 O and natural-log LSE of the global query ``rows`` of a batch of equal
    ``seqlen`` causal sequences (q == kv)."""
    per_row = [
        # One query row against its causal prefix: kv_len = row + 1 puts the
        # bottom-right diagonal on the row itself.
        _paged_reference(
            SimpleNamespace(
                **{
                    **vars(data),
                    "q": data.q[r : r + 1],
                    "q_lens": [1],
                    "kv_lens": [r % seqlen + 1],
                    "block_table": data.block_table[r // seqlen : r // seqlen + 1],
                }
            ),
            scale,
            0.0,
        )
        for r in rows
    ]
    return np.concatenate([o for o, _ in per_row]), np.concatenate(
        [lse for _, lse in per_row]
    )


def _sampled_reference(data, rows, seqlen, scale):
    """fp64 O of the global query ``rows`` (see :func:`_sampled_reference_with_lse`)."""
    return _sampled_reference_with_lse(data, rows, seqlen, scale)[0]


# The same cohorts' D128 shapes with the LSE output on, which production serves
# with the order on too (``_enable_qblock_reverse`` does not read ``emit_lse``;
# the 4-wave D256 builder refuses LSE, so only the main route carries it).
_PRODUCTION_LSE_COHORTS = (
    ("gfx942", "bf16", 32, 8, 128, 1280),
    ("gfx950", "bf16", 32, 8, 128, 2048),
)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "arch,dtype,hq,hkv,d,seqlen",
    [pytest.param(*c, id="-".join(map(str, c))) for c in _PRODUCTION_LSE_COHORTS],
)
def test_production_default_with_lse_runs_the_order_and_stays_bitwise_equal(
    cdna3_or_4, arch, dtype, hq, hkv, d, seqlen
):
    """The production default of a D128 prefill that asks for the LSE output
    launches the ``qrev`` kernel; the order switched off launches another one;
    both write the same O and LSE bytes, and sampled rows match the fp64 oracle
    for both outputs."""
    current_device_arch_in((arch,), f"the {arch} production cohort with LSE")
    problem, data = _case([seqlen], [seqlen], hq=hq, hkv=hkv, d=d, dtype=dtype)
    assert problem.emit_lse, "the case must ask for the LSE output"
    assert au._enable_qblock_reverse(problem, arch), "not a production cohort"

    lse_on = _lse_array(problem, np.nan)
    on, on_binary = _launch(problem, data, None, lse=lse_on)
    lse_off = _lse_array(problem, np.nan)
    with mock.patch.object(au, "_enable_qblock_reverse", return_value=False):
        off, off_binary = _launch(problem, data, None, lse=lse_off)

    assert "qrev" in on_binary[1] and "qrev" not in off_binary[1], (
        on_binary[1],
        off_binary[1],
    )
    assert on_binary != off_binary
    lse_on_values, lse_off_values = lse_on.values(), lse_off.values()
    for name, values in (
        ("O (order on)", on),
        ("O (order off)", off),
        ("LSE (order on)", lse_on_values),
        ("LSE (order off)", lse_off_values),
    ):
        assert not np.isnan(values).any(), f"{name}: an element is unwritten"
    assert np.array_equal(on.view(np.uint32), off.view(np.uint32))
    assert np.array_equal(
        lse_on_values.view(np.uint32), lse_off_values.view(np.uint32)
    ), "the q-block order changed the LSE bytes"

    rows = _sampled_rows(seqlen)
    o_ref, lse_ref = _sampled_reference_with_lse(data, rows, seqlen, 1.0 / math.sqrt(d))
    assert_within_tolerance(on[rows], o_ref, attention_tolerance(dtype), context="O")
    assert_within_tolerance(lse_on_values[rows], lse_ref, LSE_TOLERANCE, context="LSE")


@pytest.mark.gpu
def test_gfx950_multi_sequence_d128_prefill_runs_the_order_through_hipcc(cdna3_or_4):
    """The production default of a multi-sequence gfx950 D128 prefill compiles
    through hipcc (the single-sequence cohorts above select LLVM-direct). Both
    orders launch a hipcc code object, differ in the ``qrev`` kernel, write the
    same bytes, and each matches the fp64 oracle on sampled rows of every sequence."""
    arch, dtype, seqlen, num_seqs = "gfx950", "bf16", 1024, 4
    current_device_arch_in((arch,), "the hipcc production cohort")
    require_hip_compiler()
    problem, data = _case(
        [seqlen] * num_seqs, [seqlen] * num_seqs, hq=32, hkv=8, d=128, dtype=dtype
    )
    problem = dataclasses.replace(problem, emit_lse=False)
    assert au._select_2d_compile_backend(problem, arch) == "hipcc"
    assert au._enable_qblock_reverse(problem, arch), "not a production cohort"

    on, on_binary = _launch(problem, data, None)
    with mock.patch.object(au, "_enable_qblock_reverse", return_value=False):
        assert au._select_2d_compile_backend(problem, arch) == "hipcc"
        off, off_binary = _launch(problem, data, None)

    assert "qrev" in on_binary[1] and "qrev" not in off_binary[1]
    assert on_binary != off_binary
    assert not np.isnan(on).any() and not np.isnan(off).any()
    assert np.array_equal(on.view(np.uint32), off.view(np.uint32))

    rows = sorted(
        s * seqlen + r for s in range(num_seqs) for r in _sampled_rows(seqlen)
    )
    ref = _sampled_reference(data, rows, seqlen, 1.0 / math.sqrt(128))
    for name, out in (("order on", on), ("order off", off)):
        assert_within_tolerance(
            out[rows], ref, attention_tolerance(dtype), context=f"O ({name})"
        )
