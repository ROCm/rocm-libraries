# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Milestone 0: the external emit RECORDER + `b`-witness gate + addressing round-trip.

Pure CPU (builds IR + inspects it; no compile/run), so it stays in the CPU suite. Target kernel is
the toy LDS-staged GEMM (single wave, single atom, single buffer, identity store/read, Python-unrolled
K-loop -> constant origins) -- the isolation boundary that proves the spine before CRC's symbolic
origins / cooperative scope / swizzle.
"""
from __future__ import annotations

import pytest

import rocke.helpers.tiling.emit as emit_mod
from rocke.core.ir import (
    F16,
    F32,
    FP4E2M1,
    FP6E2M3,
    FP8E4M3,
    I8,
    I32,
    IRBuilder,
    PtrType,
)
from rocke.core.storage import is_register_packed, storage_group
from rocke.helpers.tiling import (
    GlobalForm,
    explain_bounds_checks,
    lds_allocation,
    load_fragment,
    make_tensor_desc,
    make_tile_desc,
    make_window,
    store_fragment,
)
from rocke.helpers.tiling import tiling_recorder as tr
from rocke.helpers.tiling.kernels import tiling_gemm_interleaved_demo as demo
from rocke.helpers.tiling.mma.mma_operation import TileMma


def _record_toy():
    (kernel, _mma), pipeline = tr.record_build(demo.build_lds_staged_gemm, 64, 64, 64)
    return kernel, pipeline


def _serialize(region):
    """Structural fingerprint of an IR region: op name + attrs + operand/result names, recursive."""
    return [
        (
            op.name,
            tuple(sorted((k, repr(v)) for k, v in op.attrs.items())),
            tuple(v.name for v in op.operands),
            tuple(v.name for v in op.results),
            [_serialize(r) for r in op.regions],
        )
        for op in region.ops
    ]


def test_records_exact_node_sequence():
    _kernel, pipeline = _record_toy()
    got = [(n.kind, n.space) for n in pipeline.transactions]
    k_iter = [
        ("load", "global"),
        ("load", "global"),
        ("store", "lds"),
        ("store", "lds"),
        ("load", "lds"),
        ("load", "lds"),
    ]
    expected = [("fill", "reg")] + k_iter * 4 + [("store", "global")]
    assert got == expected
    assert (
        not pipeline.ops
    )  # the toy uses a raw b.mma, not the TileMma verb -> no recorded op

    store_a = pipeline.transactions[3]
    assert (
        store_a.space == "lds"
        and store_a.strides == (16, 1)
        and store_a.origin == (0, 0)
    )
    assert store_a.register_count == 4 and store_a.vw == 4 and store_a.op_fanout == 1
    assert store_a.dtype_name == "f16"

    c_store = pipeline.transactions[-1]
    assert (
        c_store.space == "global" and c_store.vw == 1 and c_store.op_fanout == 4
    )  # scalar global store


def test_witness_reconciles_memory_and_flags_direct_mma():
    kernel, pipeline = _record_toy()
    rep = tr.witness(pipeline, kernel, raise_on_gap=False)

    assert rep.mem_expected == rep.mem_counted == 28 and rep.mem_ok
    assert rep.histogram["memref.global_load_vN"] == 8
    assert rep.histogram["memref.global_store_typed"] == 4
    assert rep.histogram["tile.smem_store_vN"] == 8
    assert rep.histogram["tile.smem_load_vN"] == 8

    # The toy calls b.mma directly (bypassing the TileMma verb) -> 4 unaccounted tile.mma. The witness
    # must catch this LOUDLY rather than draw a silently-short pipeline.
    assert (
        rep.mma_counted == 4 and rep.mma_expected == 0 and not rep.mma_ok and not rep.ok
    )
    with pytest.raises(tr.CoverageError, match="mma expected=0 counted=4"):
        tr.witness(pipeline, kernel)


# A 16x16 f16 tile over 64 lanes: each lane holds one 4-element run along the contiguous axis.
_COPY_TILE = make_tile_desc(
    shape=[16, 16],
    thread_tile=[1, 4],
    thread_dist=[16, 4],
    thread_order=[1, 0],
    wave_size=64,
)


def _build_ragged_copy(*, raw_access: str | None = None):
    """Copy one 16x16 tile of a runtime-length (M, 64) f16 tensor per workgroup, at block origins
    nothing bounds, so every global access is checked: one wide load and one wide store per lane.
    With ``raw_access`` ``"load"`` or ``"store"``, the kernel also loads or stores one value
    through ``b.global_load`` or ``b.global_store`` itself, outside the verbs. Returns the kernel
    and the store's plan.
    """
    b = IRBuilder("recorded_ragged_copy")
    b.kernel.attrs["max_workgroup_size"] = 64
    x = b.param("X", PtrType(F16, "global"), align=16)
    y = b.param("Y", PtrType(F16, "global"), align=16)
    rows = b.param("M", I32, ge=0, le=1 << 20)
    origin = (
        b.mul(b.block_id_y(), b.const_i32(16)),
        b.mul(b.block_id_x(), b.const_i32(16)),
    )
    window = make_window(make_tensor_desc((rows, 64), (64, 1), F16), origin)
    lane = b.thread_id_x()
    store_fragment(b, y, window, load_fragment(b, x, window, _COPY_TILE, lane), lane)
    plan = explain_bounds_checks(b, y, window, _COPY_TILE)
    if raw_access is not None:
        flags = b.param("FLAGS", PtrType(F32, "global"), align=4)
        if raw_access == "load":
            b.global_load(flags, b.const_i32(0), F32, align=4)
        else:
            b.global_store(flags, b.const_i32(0), b.const_f32(1.0), align=4)
    b.ret()
    return b.kernel, plan


def test_checked_global_accesses_are_recorded_at_the_width_they_are_emitted():
    """A checked global store is one wide store per run, not one per register: the recorder takes
    the width from the access's plan, and the witness then accounts for every emitted op.
    """
    (kernel, plan), pipeline = tr.record_build(_build_ragged_copy)
    assert plan.form is GlobalForm.MASKED and plan.vector_width == 4
    load, store = pipeline.transactions
    assert (load.kind, load.space, load.vw, load.op_fanout) == ("load", "global", 4, 1)
    assert (store.kind, store.space, store.vw, store.op_fanout) == (
        "store",
        "global",
        4,
        1,
    )
    report = tr.witness(pipeline, kernel)
    assert report.mem_expected == report.mem_counted == 2
    assert report.histogram["memref.global_store_vN"] == 1
    # Recording reads each access's plan after the verb; the kernel stays byte-identical.
    plain, _ = _build_ragged_copy()
    assert _serialize(kernel.body) == _serialize(plain.body)


def _build_operand_copy(dtype, length: str):
    """Copy the A operand tile of a 16x16x128 gfx950 MMA of `dtype` (16 rows of 128, 32 elements
    per lane) from X to Y through a (16, K) tensor with rows 128 apart. ``length`` is ``"whole"``
    (K = 128: every access proven), ``"stated"`` (a kernel parameter stated a multiple of the
    dtype's whole-word group: the K side checked) or ``"unstated"`` (a parameter with no
    multiple-of fact: a vector may straddle K). Returns the kernel and the window."""
    a_desc = TileMma((16, 16, 128), a=dtype, b=dtype, c=F32, target="gfx950").a_desc
    rows, cols = a_desc.shape
    b = IRBuilder(f"recorded_copy_{dtype.name}_{length}")
    b.kernel.attrs["max_workgroup_size"] = 64
    pointee = I8 if is_register_packed(dtype.name) else dtype
    x = b.param("X", PtrType(pointee, "global"), noalias=True, align=16)
    y = b.param("Y", PtrType(pointee, "global"), noalias=True, align=16)
    if length == "whole":
        k = cols
    elif length == "stated":
        k = b.param("K", I32, ge=0, le=cols, multiple_of=storage_group(dtype.name)[0])
    else:
        k = b.param("K", I32, ge=0, le=cols)
    window = make_window(make_tensor_desc((rows, k), (cols, 1), dtype), (0, 0))
    lane = b.thread_id_x()
    store_fragment(b, y, window, load_fragment(b, x, window, a_desc, lane), lane)
    b.ret()
    return b.kernel, window, a_desc


# The memory instructions each verb of a recorded operand copy emits. A lane's 32-element run is,
# proven, one 4-word fp4 load or two 3-word fp6 loads, stored on the one-index form a word at a
# time (4 fp4 words, 6 fp6 words); checked, one word group per access (4 fp4 loads of one word,
# 2 fp6 loads of three), each fp6 group stored a word at a time. Two 16-byte fp8 vectors that may
# straddle K are each one wide access where wholly valid plus one access per element where partly
# valid: 2 + 32 of each.
_RECORDED_COPIES = {
    "fp4_proven": (FP4E2M1, "whole", 1, 4),
    "fp4_checked": (FP4E2M1, "stated", 4, 4),
    "fp6_proven": (FP6E2M3, "whole", 2, 6),
    "fp6_checked": (FP6E2M3, "stated", 2, 6),
    "fp8_straddling": (FP8E4M3, "unstated", 34, 34),
}


@pytest.mark.parametrize("case", list(_RECORDED_COPIES))
def test_the_witness_counts_every_memory_instruction_a_recorded_verb_emits(case):
    dtype, length, loads, stores = _RECORDED_COPIES[case]
    (kernel, window, a_desc), pipeline = tr.record_build(
        _build_operand_copy,
        dtype,
        length,
        declared_arch="gfx950",
        declared_wave_size=64,
    )
    report = tr.witness(pipeline, kernel)
    assert report.mem_expected == report.mem_counted == loads + stores
    load, store = pipeline.transactions
    assert (load.kind, load.memory_ops, store.kind, store.memory_ops) == (
        "load",
        loads,
        "store",
        stores,
    )
    b = IRBuilder("plan")
    plan = explain_bounds_checks(b, b.param("P", PtrType(I8, "global")), window, a_desc)
    assert (load.vw, store.vw) == (plan.vector_width, plan.store_width)


@pytest.mark.parametrize("raw_access", ["load", "store"])
def test_a_memory_access_outside_the_verbs_is_a_coverage_gap(raw_access):
    # A raw load or store beside the verbs' copy moves data the pipeline never recorded.
    (kernel, _), pipeline = tr.record_build(_build_ragged_copy, raw_access=raw_access)
    with pytest.raises(tr.CoverageError, match="mem expected=2 counted=3"):
        tr.witness(pipeline, kernel)


def _build_operand_copy_through_lds(dtype):
    """Copy the A operand tile of a 16x16x128 gfx950 MMA of `dtype` (16 rows of 128, 32 elements
    per lane) from X to Y through an LDS buffer of the same (16, 128) tensor: a global load, an
    LDS store, an LDS load and a global store, every access proven. Returns the kernel.
    """
    a_desc = TileMma((16, 16, 128), a=dtype, b=dtype, c=F32, target="gfx950").a_desc
    rows, cols = a_desc.shape
    b = IRBuilder(f"recorded_lds_copy_{dtype.name}")
    b.kernel.attrs["max_workgroup_size"] = 64
    x = b.param("X", PtrType(I8, "global"), noalias=True, align=16)
    y = b.param("Y", PtrType(I8, "global"), noalias=True, align=16)
    tensor = make_tensor_desc((rows, cols), (cols, 1), dtype)
    element, count = lds_allocation(tensor)
    lds = b.smem_alloc(element, [count], name_hint="lds")
    window = make_window(tensor, (0, 0))
    lane = b.thread_id_x()
    store_fragment(b, lds, window, load_fragment(b, x, window, a_desc, lane), lane)
    store_fragment(b, y, window, load_fragment(b, lds, window, a_desc, lane), lane)
    b.ret()
    return b.kernel


# The registers one LDS access of a lane's 32-element run covers, and the instructions the LDS
# load and store emit: fp4 moves the run as one 4-word access; fp6 as two 3-word groups, each
# loaded whole and stored a word at a time (no LDS vector store is 3 words wide).
_RECORDED_LDS_COPIES = {
    "fp4": (FP4E2M1, 32, 1, 1),
    "fp6": (FP6E2M3, 16, 2, 6),
}


@pytest.mark.parametrize("case", list(_RECORDED_LDS_COPIES))
def test_a_packed_lds_access_is_recorded_in_registers_as_a_global_one_is(case):
    # An LDS access of packed data moves whole 32-bit words of several elements each; its recorded
    # width is the registers it covers, the unit of every recorded width, not its words.
    dtype, registers, loads, stores = _RECORDED_LDS_COPIES[case]
    kernel, pipeline = tr.record_build(
        _build_operand_copy_through_lds,
        dtype,
        declared_arch="gfx950",
        declared_wave_size=64,
    )
    _, lds_store, lds_load, _ = pipeline.transactions
    for access, kind, memory_ops in (
        (lds_store, "store", stores),
        (lds_load, "load", loads),
    ):
        assert (
            access.kind,
            access.space,
            access.vw,
            access.op_fanout,
            access.memory_ops,
        ) == (kind, "lds", registers, 32 // registers, memory_ops)
    assert tr.witness(pipeline, kernel).mem_ok


def test_addressing_roundtrip_passes_on_toy():
    _kernel, pipeline = _record_toy()
    # The toy calls b.mma directly, so it records no TileMma and `pipeline.wave_size` is unset --
    # the wave must be stated rather than assumed (a wrong wave "verifies" a round-trip that never
    # happened). This toy is a 64-lane (CDNA) wave.
    verified = tr.verify_roundtrip(pipeline, n_lanes=64)
    names = sorted(pipeline.spaces[s] for s in verified)
    assert len(verified) == 2
    assert names[0].startswith("%lds_a") and names[1].startswith("%lds_b")


def test_roundtrip_catches_a_corrupted_read():
    """A read encoding that reads an address the store never wrote must be caught (the gate is real,
    not vacuous). Swap the lds_a read's tile_desc for the lds_b read's -> its addresses no longer
    match what the lds_a store wrote."""
    import dataclasses

    _kernel, pipeline = _record_toy()
    a_read = next(
        t
        for t in pipeline.transactions
        if t.space_name.startswith("%lds_a") and t.kind == "load"
    )
    # Corrupt the recorded lds_a read with a shifted origin so its addresses miss the store's set.
    bad = dataclasses.replace(a_read, origin=(1, 0))
    pipeline.nodes[pipeline.nodes.index(a_read)] = bad
    with pytest.raises(AssertionError, match="round-trip"):
        tr.verify_roundtrip(pipeline, n_lanes=64)


def test_recorded_build_is_byte_identical():
    kernel_rec, _pipeline = _record_toy()
    kernel_plain, _ = demo.build_lds_staged_gemm(64, 64, 64)
    assert _serialize(kernel_rec.body) == _serialize(kernel_plain.body)


def test_verbs_restored_after_normal_build():
    orig_emit = emit_mod.load_fragment
    orig_call = TileMma.__call__
    orig_demo = demo.load_fragment
    _record_toy()
    assert emit_mod.load_fragment is orig_emit
    assert TileMma.__call__ is orig_call
    assert (
        demo.load_fragment is orig_demo
    )  # the build fn's module globals are restored too


def test_verbs_restored_on_exception():
    orig_emit = emit_mod.load_fragment
    orig_call = TileMma.__call__

    def _boom():
        raise RuntimeError("boom during build")

    with pytest.raises(RuntimeError, match="boom during build"):
        tr.record_build(_boom)
    assert emit_mod.load_fragment is orig_emit
    assert TileMma.__call__ is orig_call


# --------------------------------------------------------------------------------------------------
# Declared target: the route for kernels with NO TileMma (reduction / scan / elementwise / epilogue),
# where a recorded MMA is otherwise the recording's only source of arch + wave size.
# --------------------------------------------------------------------------------------------------


def _build_taking_arch(n, *, arch="gfx90a", wave_size=64):
    """Stands in for the ~11 tiled build fns that take their OWN `arch=` keyword."""
    return f"built-with-{arch}"


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_declared_target_does_not_shadow_the_build_fns_own_arch(arch):
    """REGRESSION: naming these params `arch`/`wave_size` swallowed the build fn's own `arch=`, so the
    recording was labelled with the caller's target while the kernel was built at the fn's DEFAULT --
    silently, with nothing raised. `arch=` must reach the build fn untouched."""
    result, pipe = tr.record_build(_build_taking_arch, 4, arch=arch)
    assert result == f"built-with-{arch}"  # forwarded, NOT swallowed
    assert pipe.arch is None  # and it did NOT leak into the recording


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_declared_target_sets_the_recording_only(arch):
    result, pipe = tr.record_build(
        _build_taking_arch, 4, declared_arch=arch, declared_wave_size=32
    )
    assert (pipe.arch, pipe.wave_size, pipe.arch_declared) == (arch, 32, True)
    assert result == "built-with-gfx90a"  # the build fn kept its own default


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_declared_target_and_build_arch_are_independent(arch):
    result, pipe = tr.record_build(
        _build_taking_arch,
        4,
        arch=arch,
        declared_arch=arch,
        declared_wave_size=64,
    )
    assert result == f"built-with-{arch}" and pipe.arch == arch


@pytest.mark.parametrize(
    "kwargs",
    [
        {"declared_arch": "gfx942"},
        {"declared_arch": "gfx950"},
        {"declared_wave_size": 64},
    ],
)
def test_half_declared_target_is_rejected(kwargs):
    with pytest.raises(ValueError, match="TOGETHER"):
        tr.record_build(_build_taking_arch, 4, **kwargs)


def test_undeclared_is_unchanged():
    _result, pipe = tr.record_build(_build_taking_arch, 4)
    assert (pipe.arch, pipe.wave_size, pipe.arch_declared) == (None, None, False)


def test_roundtrip_driver_names_the_fix_when_no_target_is_available():
    from rocke.helpers.tiling.analysis.geometry import _arch_wave

    # The message must name the WORKING call: `arch=` would be forwarded to the build fn, not declared.
    with pytest.raises(ValueError, match="declared_arch=.*declared_wave_size="):
        _arch_wave(tr.RecordedPipeline())


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_declared_target_that_disagrees_with_the_recorded_mma_raises(arch):
    """A declared target is a claim about the kernel; a recorded TileMma that targets something else must
    fail loud, or every bank/width/residency number would be derived for the wrong GPU.
    """
    with pytest.raises(ValueError, match=f"record_build was told {arch}"):
        tr.record_build(
            demo.build_interleaved_gemm,
            64,
            64,
            64,  # its TileMma targets gfx90a
            declared_arch=arch,
            declared_wave_size=64,
        )


def test_declared_target_that_agrees_with_the_recorded_mma_is_accepted():
    _result, pipe = tr.record_build(
        demo.build_interleaved_gemm,
        64,
        64,
        64,
        declared_arch="gfx90a",
        declared_wave_size=64,
    )
    assert (pipe.arch, pipe.wave_size, pipe.arch_declared) == ("gfx90a", 64, True)
