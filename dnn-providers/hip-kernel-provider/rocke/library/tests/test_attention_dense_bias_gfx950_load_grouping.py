# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The gfx950 dense kernel's D128 bias loads (128/64 tile) come as one group before QK.

``stride_k`` is a runtime kernarg. On LLVM 20 and 22 the eight ``<4 x float>`` bias
loads of a KV tile were then each serialized behind their own ``s_waitcnt vmcnt(0)``
(8-9 per iteration of the steady loop). The kernel now issues all eight in one group
after the loop's ``vmcnt`` wait and barrier, before QK reads LDS, behind
``sched_barrier(0)`` (``HOIST_BIAS_LOADS`` in ``attention_dense.py``), for the
catalog's 128/64 tile only: the default 256/64 tile already waits for its loads once
and keeps them where they were.

This module guards the IR (no compiler): in every KV loop body of the D128 bias
kernels at the 128/64 tile the eight loads precede the first ``sched.barrier(i32 0)``,
which precedes the first LDS load; the kernels that must not change (D64, D128 LSE,
ragged, baked shape, the 256/64 and 128/128 tiles, an explicit ``iglp_opt`` mode) get
no extra ``sched.barrier(i32 0)``, and their x4 loads still come after QK. The x4
helpers keep their one-group-of-four contract.

Not here: the device numerics are
``test_attention_dense_bias_gfx950_last_tile_gpu.py``. The ISA effect (one
``s_waitcnt vmcnt(0)`` in the steady loop instead of eight or nine on LLVM 20 and 22)
is not asserted by any test: it needs comgr and a disassembler, which TESTING.md keeps
out of ``test_*.py`` host modules. Check it by hand, or enrol an explicit compiler gate
for it.

Without the change the IR guard fails, because the loads and the first
``sched.barrier(i32 0)`` come after QK's LDS reads.
"""

from __future__ import annotations

import re
from dataclasses import replace

import pytest
from rocke.core.ir import F32, IRBuilder, PtrType

from kernels.common._attention_additive_bias import (
    add_additive_bias_x4_at,
    apply_additive_bias_x4,
    load_additive_bias_x4_at,
)
from kernels.gfx950.attention_dense import (
    Gfx950AttentionDenseSpec,
    build_attention_dense,
    supports_attention_dense,
)

# The catalog candidate gfx950_dense_qbminor at the c8192 cohort shape: bf16 D128
# GQA-8, causal, the 128/64 tile hipDNN ships the bias at, runtime shape (one binary
# serves it).
_C8192 = Gfx950AttentionDenseSpec(
    batch=1,
    seqlen_q=8192,
    seqlen_kv=8192,
    num_query_heads=32,
    num_kv_heads=4,
    head_size=128,
    causal=True,
    dtype="bf16",
    block_m=128,
    block_n=64,
    nonpersist_decode="qb_minor",
    use_additive_bias=True,
)

# D128 bias kernels at the 128/64 tile whose KV loop bodies carry the grouped loads (all
# runtime-shape, non-ragged, non-LSE). Each loop phase of the body goes through the same
# emitter.
_GROUPED = {
    "c8192": {},
    "b2": {"batch": 2, "seqlen_q": 2048, "seqlen_kv": 2048},
    "noncausal": {"causal": False, "seqlen_q": 4096, "seqlen_kv": 4096},
    "sq_ne_skv": {"causal": False, "seqlen_q": 2048, "seqlen_kv": 4096},
    "fp16": {"dtype": "fp16", "seqlen_q": 4096, "seqlen_kv": 4096},
    "window": {"sliding_window": 128},
}

# Kernels the grouping must leave alone, and whether the bias there uses x4 loads:
# D64 (any dtype), D128 with LSE (scalar loads: the x4 form spills it), the ragged
# body (masked scalar loads), a baked shape (bottom-right with Sq != Skv), the
# default 256/64 tile of the library dispatch (the golden ``bias_sq512``) and a
# 128/128 tile, and an explicit ``iglp_opt`` mode (it owns the loop's scheduling),
# the last three runtime shape and D128 like the grouped kernels.
_UNTOUCHED = {
    "d128_default_tile_256_64": ({"block_m": 256}, True),
    "d128_default_tile_256_64_auto_decode": (
        {
            "block_m": 256,
            "nonpersist_decode": "auto",
            "seqlen_q": 512,
            "seqlen_kv": 512,
        },
        True,
    ),
    "d128_tile_128_128": ({"block_n": 128}, True),
    "d128_explicit_iglp": (
        {"iglp_mode": 1, "pv_sched_fence": False, "pv_sched_group_template": False},
        True,
    ),
    "d64_fp16": ({"head_size": 64, "dtype": "fp16"}, True),
    "d64_bf16": ({"head_size": 64}, True),
    "d128_lse": ({"emit_lse": True}, False),
    "d128_ragged": ({"seqlen_q": 8155, "seqlen_kv": 8155, "ragged": True}, False),
    "d128_baked_bottom_right": (
        {"seqlen_q": 4096, "seqlen_kv": 8192, "causal_bottom_right": True},
        True,
    ),
}

_BARRIER0 = "call void @llvm.amdgcn.sched.barrier(i32 0)"
_X4_GLOBAL = re.compile(r"= load <4 x float>, ptr addrspace\(1\)")
_LDS_LOAD = re.compile(r"= load [^\n]*ptr addrspace\(3\)")
_LABEL = re.compile(r"^([A-Za-z_][\w.]*):[ \t]*$", re.M)


def _spec(**kw) -> Gfx950AttentionDenseSpec:
    spec = replace(_C8192, **kw)
    ok, why = supports_attention_dense(spec, arch="gfx950")
    assert ok, why
    return spec


def _llvm(spec) -> str:
    from rocke.core.lower_llvm import lower_kernel_to_llvm

    return lower_kernel_to_llvm(
        build_attention_dense(spec, arch="gfx950"),
        arch="gfx950",
        llvm_flavor="llvm22",
    )


def _blocks(ll: str) -> dict[str, list[str]]:
    """The function's basic blocks by label, as lists of lines."""
    parts = _LABEL.split(ll)
    return {parts[i]: parts[i + 1].splitlines() for i in range(1, len(parts) - 1, 2)}


def _first(lines, needle) -> int | None:
    """Index of the first line containing the string ``needle`` or matching the
    compiled regex ``needle``."""
    for i, line in enumerate(lines):
        if needle.search(line) if isinstance(needle, re.Pattern) else needle in line:
            return i
    return None


def _positions(lines, pattern: re.Pattern) -> list[int]:
    return [i for i, line in enumerate(lines) if pattern.search(line)]


def _loop_bodies_with_bias_loads(ll: str) -> list[list[str]]:
    return [
        lines
        for label, lines in _blocks(ll).items()
        if label.startswith("for.body") and _positions(lines, _X4_GLOBAL)
    ]


@pytest.mark.parametrize("mode", list(_GROUPED))
def test_the_kv_loop_issues_its_bias_loads_as_one_group_before_qk(mode):
    spec = _spec(**_GROUPED[mode])
    assert spec.runtime_shape and not spec.ragged and spec.head_size == 128
    group = spec.block_n // 32 * 4
    bodies = _loop_bodies_with_bias_loads(_llvm(spec))
    assert bodies, "no KV loop body loads the bias"
    for lines in bodies:
        loads = _positions(lines, _X4_GLOBAL)
        barrier = _first(lines, _BARRIER0)
        lds = _first(lines, _LDS_LOAD)
        # Exactly one group of N_SUB * 4 loads per tile, all ahead of the fence, and
        # the fence ahead of the first LDS read of QK.
        assert len(loads) == group
        assert barrier is not None and lds is not None
        assert loads[-1] < barrier < lds


def test_c8192_has_one_group_per_loop_body_and_one_in_the_prologue():
    """No other bias load is in the kernel: two loop bodies (the steady one and the
    causal diagonal's) and the prologue's tile 0."""
    spec = _spec()
    ll = _llvm(spec)
    bodies = _loop_bodies_with_bias_loads(ll)
    assert len(bodies) == 2
    group = spec.block_n // 32 * 4
    assert len(_X4_GLOBAL.findall(ll)) == group * (len(bodies) + 1)
    prologue = _blocks(ll)["entry"]
    loads = _positions(prologue, _X4_GLOBAL)
    barrier = _first(prologue, _BARRIER0)
    assert len(loads) == group
    assert barrier is not None and loads[-1] < barrier


@pytest.mark.parametrize("mode", list(_UNTOUCHED))
def test_other_kernels_get_no_bias_load_fence(mode):
    """The fence count is the bias-off kernel's (the PV fence's), and where the bias
    is read with x4 loads they still come after QK reads LDS."""
    kw, x4 = _UNTOUCHED[mode]
    spec = _spec(**kw)
    assert spec.use_additive_bias
    ll = _llvm(spec)
    assert ll.count(_BARRIER0) == _llvm(replace(spec, use_additive_bias=False)).count(
        _BARRIER0
    )
    bodies = _loop_bodies_with_bias_loads(ll)
    assert bool(bodies) == x4
    for lines in bodies:
        assert _first(lines, _LDS_LOAD) < _positions(lines, _X4_GLOBAL)[0]


def test_bias_off_has_no_bias_loads_to_group():
    assert not _X4_GLOBAL.search(_llvm(replace(_spec(), use_additive_bias=False)))


def test_the_x4_bias_helpers_take_exactly_four_scores():
    b = IRBuilder("x4_probe")
    ptr = b.param("bias", PtrType(F32, "global"))
    scale = b.const_f32(1.0)
    score = b.const_f32(0.0)
    vec = load_additive_bias_x4_at(b, ptr, offset=0)
    with pytest.raises(ValueError, match="exactly 4 scores, got 3"):
        apply_additive_bias_x4(b, [score] * 3, vec, rcp_ln2=scale)
    with pytest.raises(ValueError, match="exactly 4 scores, got 5"):
        add_additive_bias_x4_at(b, [score] * 5, ptr, offset=0, rcp_ln2=scale)
    assert len(apply_additive_bias_x4(b, [score] * 4, vec, rcp_ln2=scale)) == 4
    assert (
        len(add_additive_bias_x4_at(b, [score] * 4, ptr, offset=0, rcp_ln2=scale)) == 4
    )


def test_a_refused_fused_bias_call_emits_nothing():
    """The fused helper checks the score count before it emits the load.

    The builder is side-effecting, so an arity check that ran after the load
    would leave that 16-byte load in the kernel: a caller that catches the
    ValueError gets an orphan load it never asked for, and no later pass
    removes it. Counting ops across the refusal is the only way to see this,
    because the exception is raised either way.
    """
    b = IRBuilder("x4_refusal_probe")
    ptr = b.param("bias", PtrType(F32, "global"))
    scale = b.const_f32(1.0)
    score = b.const_f32(0.0)
    ops = b._region_stack[-1].ops
    before = len(ops)
    with pytest.raises(ValueError, match="exactly 4 scores, got 3"):
        add_additive_bias_x4_at(b, [score] * 3, ptr, offset=0, rcp_ln2=scale)
    assert len(ops) == before, (
        f"the refused call emitted {len(ops) - before} op(s): the arity check "
        "must run before load_additive_bias_x4_at, not after it"
    )
