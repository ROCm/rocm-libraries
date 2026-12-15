# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The longest-first q-block order knob of the tiled-2D prefill kernels (host only).

``use_qblock_reverse`` changes which q-block a workgroup takes, nothing else, so
a comparison of the knob on and off is only meaningful if (a) the two resolve to
different binaries, (b) the knob changes the kernel by the one remap, and (c) the
launch grid it relies on is the one the launcher sizes.
"""

import dataclasses

import pytest
from dispatch.attention import (
    AttentionRequest,
    attention_problem,
    tuning_spec_with_knobs,
)
from dispatch.attention.common import DEFAULT_OFF_KERNEL_OPTIONS
from rocke.core.ir_serialize import canonicalize

_NARROW = "{arch}_u2d_narrow_nw1_mw16_t1xb_llvm"
# The gfx942 GQA builders that launch (query heads, q-blocks) without folding.
_GQA_BUILDERS = "gfx942_u2d_gfx942_4warp_nw1_mw32_t64_llvm"

_GQA_128 = dict(nhead_q=32, nhead_k=8, hdim_q=128, hdim_v=128, dtype="bf16")
_SEQ = 4096

# name -> (arch, spec_id, request fields, knobs of the control, grid axis that
# carries the q-block). The GQA builders are the D256 lean body, the D128
# sliding-window head-fold body (32-token q-blocks) and the D128 non-fold body.
_ROUTES = {
    "gfx942_main": ("gfx942", _NARROW.format(arch="gfx942"), _GQA_128, {}, "y"),
    "gfx942_main_q_major": (
        "gfx942",
        _NARROW.format(arch="gfx942"),
        _GQA_128,
        {"use_q_major_grid": True},
        "x",
    ),
    "gfx942_gqa_d256": (
        "gfx942",
        _GQA_BUILDERS,
        dict(nhead_q=16, nhead_k=2, hdim_q=256, hdim_v=256, dtype="bf16"),
        {},
        "y",
    ),
    "gfx942_gqa_fold": (
        "gfx942",
        _GQA_BUILDERS,
        dict(_GQA_128, sliding_window=4096),
        {},
        "y",
    ),
    "gfx942_gqa_non_fold": ("gfx942", _GQA_BUILDERS, _GQA_128, {}, "y"),
    "gfx950_main": ("gfx950", _NARROW.format(arch="gfx950"), _GQA_128, {}, "y"),
}


def _request(arch, fields):
    return AttentionRequest(
        batch=1,
        seqlen_q=_SEQ,
        seqlen_k=_SEQ,
        arch=arch,
        mask_type=1,  # causal
        **fields,
    )


def _arms(route):
    """The request, and the control and treatment tuning specs of ``route``: the
    treatment is the control with only the order knob added."""
    arch, spec_id, fields, knobs, _axis = _ROUTES[route]
    req = _request(arch, fields)
    control = tuning_spec_with_knobs(req, spec_id, knobs)
    treatment = tuning_spec_with_knobs(
        req, spec_id, {**knobs, "use_qblock_reverse": True}
    )
    return req, control, treatment


@pytest.mark.parametrize("route", sorted(_ROUTES))
def test_knob_on_resolves_to_a_distinct_kernel(route):
    """A cache alias (both arms launching one binary) would make every on/off
    comparison vacuous: the two arms must differ in kernel name, launcher cache
    key, spec identity and tuning id, and in nothing else the launcher reads."""
    req, control, treatment = _arms(route)
    assert control.kernel_spec.use_qblock_reverse is False
    assert treatment.kernel_spec == dataclasses.replace(
        control.kernel_spec, use_qblock_reverse=True
    )
    assert control.builder_kind == treatment.builder_kind
    assert treatment.kernel_name() == control.kernel_name() + "_qrev"
    assert treatment.cache_key() != control.cache_key()
    assert treatment.identity() != control.identity()
    assert treatment.tuning_id != control.tuning_id
    problem = attention_problem(req)
    assert treatment.launch_grid(problem) == control.launch_grid(problem)
    assert treatment.launch_block() == control.launch_block()


@pytest.mark.parametrize("route", ["gfx942_main", "gfx942_gqa_d256"])
def test_knob_off_leaves_the_gfx942_identities_as_stored(route):
    """The gfx942 specs gained a field after their tuning ids were stored: while
    it is off it stays out of the cache key and the defaults fingerprint, so
    every stored id and spec hash keeps resolving. (gfx950's own field predates
    this and is part of its keys.)"""
    _req, control, treatment = _arms(route)
    assert "use_qblock_reverse" in DEFAULT_OFF_KERNEL_OPTIONS["gfx942"]
    off_fields = {name for name, _ in control.cache_key()[4]}
    on_fields = {name for name, _ in treatment.cache_key()[4]}
    assert "use_qblock_reverse" not in off_fields
    assert on_fields - off_fields == {"use_qblock_reverse"}


def test_gfx950_keeps_the_knob_in_its_keys():
    _req, control, _treatment = _arms("gfx950_main")
    assert "use_qblock_reverse" not in DEFAULT_OFF_KERNEL_OPTIONS.get("gfx950", ())
    assert "use_qblock_reverse" in {name for name, _ in control.cache_key()[4]}


_REMAP_OPS = (
    "memref.global_load_typed",  # total_q = cu_q[num_seqs]
    "arith.constant",  # block_q
    "arith.div",
    "arith.add",  # + num_seqs: the grid's q-block extent
    "arith.constant",  # 1
    "arith.sub",
    "arith.sub",  # extent - 1 - row
)


def _find_remap(kernel):
    """Index of the one remap among the kernel's top-level ops."""
    ops = kernel.body.ops
    names = tuple(op.name for op in ops)
    starts = [
        i
        for i in range(len(ops) - len(_REMAP_OPS) + 1)
        if names[i : i + len(_REMAP_OPS)] == _REMAP_OPS
        and ops[i].operands[0].name == "%query_start_len_ptr"
        and ops[i].operands[1].name == "%num_seqs"
    ]
    assert len(starts) == 1, f"expected one q-block remap, found {len(starts)}"
    return starts[0]


def _replace_uses(ops, old, new):
    for op in ops:
        op.operands = [new if v is old else v for v in op.operands]
        for region in op.regions:
            _replace_uses(region.ops, old, new)


@pytest.mark.parametrize("route", sorted(_ROUTES))
def test_knob_on_adds_only_the_remap(route):
    """Dropping the remap and reading the grid row directly gives back the knob-off
    kernel exactly: no change anywhere else, the KV loop included. The remap
    reads the grid's q-block axis, divides by the q-block size the launcher
    sizes the grid with, and sits before the sequence search."""
    _arch, _spec_id, _fields, _knobs, axis = _ROUTES[route]
    req, control, treatment = _arms(route)
    off = control.build()
    on = treatment.build()
    assert on.name != off.name and "qrev" in on.name

    start = _find_remap(on)
    ops = on.body.ops
    remap = ops[start : start + len(_REMAP_OPS)]
    row = remap[-1].operands[1]
    assert row.op.name == "gpu.block_id" and row.op.attrs["axis"] == axis

    # The grid is (kv heads, q-blocks), or transposed with the q-block axis
    # first; its q-block extent is total_q // block_q + num_seqs, so the divisor
    # must be the block_q the extent was sized with.
    problem = attention_problem(req)
    grid = treatment.launch_grid(problem)
    extent = grid[0] if axis == "x" else grid[1]
    block_q = remap[1].attrs["value"]
    assert extent == problem.total_q // block_q + problem.num_seqs

    # Before the first loop, i.e. before the sequence search that consumes it.
    first_loop = next(i for i, op in enumerate(ops) if op.name == "scf.for")
    assert start + len(_REMAP_OPS) <= first_loop

    _replace_uses(ops, remap[-1].results[0], row)
    del ops[start : start + len(_REMAP_OPS)]
    # The kernel name differs by the tag; the canonical form renumbers SSA names.
    on.name = off.name
    assert canonicalize(on) == canonicalize(off)


def test_the_gqa_builders_take_the_order_knob_and_no_other():
    """The gfx942 GQA builders read one knob: it must be reachable through the
    factory (else the knob can never be compared there) and nothing else may
    open up on a builder that ignores it."""
    req = _request("gfx942", _GQA_128)
    spec = tuning_spec_with_knobs(req, _GQA_BUILDERS, {"use_qblock_reverse": True})
    assert spec.builder_kind == "gfx942_4warp_gqa"
    assert spec.kernel_spec.use_qblock_reverse is True
    with pytest.raises(ValueError):
        tuning_spec_with_knobs(req, _GQA_BUILDERS, {"use_q_major_grid": True})
