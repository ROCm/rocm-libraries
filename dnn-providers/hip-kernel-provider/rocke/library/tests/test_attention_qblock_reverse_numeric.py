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
from unittest import mock

import numpy as np
import pytest
from kernels.common import attention_unified as au
from kernels.common.attention_unified import run_unified_attention_torch
from rocke.numeric import storage
from rocke.numeric.compare import assert_within_tolerance
from rocke.tests.gpu import current_device_arch_in

from ._attention_tolerance import attention_tolerance
from .test_attention_unified_lse_numeric import (
    _arch,
    _case,
    _device_inputs,
    _forbid_split_kv,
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


def _launch(problem, data, spec):
    """One launch of ``spec`` into its own NaN-filled output: the O values and
    the code object that ran."""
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
        )
    assert "binary" in launched, "the tiled 2D launcher did not run"
    return storage.decode(out.values(), data.dtype), launched["binary"]


@pytest.mark.gpu
@pytest.mark.parametrize("route_name,dtype,case", list(_params()))
def test_order_knob_is_bitwise_identical(cdna3_or_4, route_name, dtype, case):
    route = _ROUTES[route_name]
    if route.arch != _arch():
        pytest.skip(f"{route_name} needs {route.arch}")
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

    if not top_left:
        # The control also matches the independent fp64 reference: an order that
        # is bitwise stable but wrong for both arms would otherwise pass.
        o_ref, _lse = _paged_reference(
            data, 1.0 / math.sqrt(route.d), 0.0, sliding_window=window
        )
        assert_within_tolerance(control, o_ref, attention_tolerance(dtype), context="O")
