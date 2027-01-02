# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A Fragment holds its registers in the storage type of its dtype.

The fragment's ``dtype`` is the logical number format an author names; its ``value`` holds the
registers in ``storage_type``, derived from the dtype and never supplied:

- every arithmetic dtype (f16, bf16, f32, f64, i8, i16, i32, fp8, bf8) is its own logical vector;
- tf32 has no arithmetic, so its registers are held as i32;
- a sub-byte dtype (fp4, fp6, i4) has no value type, so its registers are packed into whole i32
  words, low bit first.

The memory verbs move storage units: a packed fragment moves whole 32-bit words, so a layout or
window that would split a word is refused, and its LDS buffer holds i32 words. A runtime origin
or tensor length on a packed tensor's stride-1 axis is accepted when its facts prove it is on a
whole-word group, refused when they rule that out, and otherwise refused unless the caller states
it (``packed_runs_aligned=True``). ``storage_slots`` is the one rule for which storage registers
hold which logical registers. These tests check the storage table and that rule, the refusals and
their messages, the alignment each packed access claims, the bytes every lane's masked and placed
packed accesses reach, and that each engine lowers these kernels on the CPU, the C++ engine to the
Python engine's IR; on a gfx90a GPU, that tf32 payloads and packed operand tiles (in gfx950's
canonical operand layouts) round-trip bit-exactly through global memory and LDS, and that the
packed words a lane loads are exactly ``FragmentPacking.pack`` of the elements its layout places
there; and on any GPU, that a clipped packed window moves whole words.
"""

from __future__ import annotations

import math
import re

import numpy as np
import pytest

pytest.importorskip("rocke.core.ir", reason="rocke IR substrate required")

from rocke.core.ir import (
    BF8E5M2,
    BF16,
    F16,
    F32,
    F64,
    FP4E2M1,
    FP6E2M3,
    FP6E3M2,
    FP8E4M3,
    I4,
    I8,
    I16,
    I32,
    TF32,
    U8,
    IRBuilder,
    PtrType,
    VectorType,
)
from rocke.core.lower_llvm import _lower_kernel_to_llvm_python
from rocke.core.storage import BitPacking, register_packing, storage_group
from rocke.helpers.tiling import (
    Fragment,
    TensorDesc,
    TileMma,
    explain_bounds_checks,
    fill_fragment,
    lds_allocation,
    load_fragment,
    make_fragment,
    make_tensor_desc,
    make_tile_desc,
    make_window,
    store_fragment,
    transform_fragment,
)
from rocke.helpers.tiling.clipping import (
    GlobalForm,
    VectorValidity,
    check_packed_runs_aligned,
    contiguous_run,
)
from rocke.helpers.tiling.emit import emit_tensor_coordinates
from rocke.helpers.tiling.fragments import storage_slots
from rocke.helpers.tiling.lds_conflict import NumBuilder, addr_map
from rocke.tests.engines import ENGINES, lower_with_engine
from rocke.tests.gpu import launch_with_buffers
from rocke.tests.llvm_ir import KernelIR

from ._window_access_bytes import accessed_bytes_per_lane, expected_accessed_bytes

_WAVE = 64


def _flat_tile(registers: int):
    """A 1-D tile whose 64 lanes each hold `registers` consecutive elements."""
    return make_tile_desc(
        shape=[_WAVE * registers],
        thread_tile=[registers],
        thread_dist=[_WAVE],
        wave_size=_WAVE,
    )


def _operand_desc(dtype):
    """The canonical A-operand layout of gfx950's 16x16x128 f8f6f4 instruction for a 4-bit or 6-bit
    operand: each lane holds one run of 32 K elements."""
    return TileMma((16, 16, 128), a=dtype, b=dtype, c=F32, target="gfx950").a_desc


# ---- the storage type ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dtype,registers,storage",
    [
        (F16, 8, "vec<f16x8>"),
        (BF16, 8, "vec<bf16x8>"),
        (F32, 4, "vec<f32x4>"),
        (F64, 2, "vec<f64x2>"),
        (I8, 16, "vec<i8x16>"),
        (U8, 16, "vec<u8x16>"),
        (I16, 8, "vec<i16x8>"),
        (I32, 4, "vec<i32x4>"),
        (FP8E4M3, 16, "vec<fp8e4m3x16>"),
        (BF8E5M2, 16, "vec<bf8e5m2x16>"),
        (TF32, 8, "vec<i32x8>"),
        (FP4E2M1, 32, "vec<i32x4>"),
        (I4, 32, "vec<i32x4>"),
        (FP6E2M3, 32, "vec<i32x6>"),
        (FP6E3M2, 16, "vec<i32x3>"),
    ],
)
def test_storage_type_is_derived_from_the_dtype(dtype, registers, storage) -> None:
    fragment = make_fragment(_flat_tile(registers), dtype)
    assert fragment.dtype == dtype
    assert fragment.tile_desc.register_count == registers
    assert fragment.storage_type.name == storage


def test_a_packed_fragment_must_fill_whole_words() -> None:
    # 4 fp4 elements are 16 bits: half a register, which no lane can own alone.
    with pytest.raises(ValueError, match="not a whole number of 32-bit registers"):
        make_fragment(_flat_tile(4), FP4E2M1)


def test_a_tf32_fragment_takes_its_i32_registers() -> None:
    b = IRBuilder("tf32_value")
    value = b.zero_vec(I32, 8)
    fragment = Fragment(_flat_tile(8), TF32, value)
    assert fragment.value is value


def test_a_tf32_value_must_be_reinterpreted_to_its_storage_type() -> None:
    tile = make_tile_desc(
        shape=[64, 8], thread_tile=[1, 8], thread_dist=[64, 1], wave_size=_WAVE
    )
    b = IRBuilder("tf32_logical_value")
    ptr = b.param("IN", PtrType(TF32, "global"))
    logical = b.global_load_vN(ptr, b.const_i32(0), TF32, 8)
    expected = (
        "Fragment value expected vec<i32x8> for TileDesc(shape=(64, 8)), got vec<tf32x8> -- "
        "tf32 registers are held as their storage type i32; reinterpret them with "
        "b.bitcast(value, VectorType(I32, 8))"
    )
    with pytest.raises(ValueError) as raised:
        Fragment(tile, TF32, logical)
    assert str(raised.value) == expected
    # The fix the message names is accepted.
    Fragment(tile, TF32, b.bitcast(logical, VectorType(I32, 8)))


def test_a_packed_value_must_be_its_words() -> None:
    a_desc = _operand_desc(FP4E2M1)
    b = IRBuilder("fp4_bytes_value")
    expected = (
        "Fragment value expected vec<i32x4> for TileDesc(shape=(16, 128)), got vec<i8x32> -- "
        "fp4e2m1 registers are held packed, 32 elements of 4 bits in 4 i32 words; build them "
        "with load_fragment or fill_fragment"
    )
    with pytest.raises(ValueError) as raised:
        Fragment(a_desc, FP4E2M1, b.zero_vec(I8, 32))
    assert str(raised.value) == expected


@pytest.mark.parametrize(
    "dtype,start,length,slots",
    [
        (F16, 3, 2, range(3, 5)),  # one register per slot
        (TF32, 4, 4, range(4, 8)),  # held as i32, still one register per slot
        (FP4E2M1, 16, 8, range(2, 3)),  # 8 registers per word
        (FP4E2M1, 0, 32, range(4)),
        (FP6E2M3, 16, 16, range(3, 6)),  # 16 registers per 3 words
    ],
)
def test_storage_slots_name_the_registers_that_hold_a_range(
    dtype, start, length, slots
) -> None:
    assert storage_slots(dtype, 32, start, length) == slots


@pytest.mark.parametrize(
    "dtype,start,length,message",
    [
        (
            FP4E2M1,
            4,
            8,
            (
                "elements [4, 12) of a fragment packed at 4 bits per element do not start and end "
                "on a register boundary (32 bits) -- start and length must be multiples of 8 "
                "elements"
            ),
        ),
        (
            F16,
            30,
            4,
            (
                "storage_slots failed - registers [30, 34), expected a non-empty range "
                "inside the fragment's 32 registers"
            ),
        ),
        (
            F16,
            0,
            0,
            (
                "storage_slots failed - registers [0, 0), expected a non-empty range "
                "inside the fragment's 32 registers"
            ),
        ),
    ],
)
def test_storage_slots_refuse_a_range_that_is_not_whole_slots(
    dtype, start, length, message
) -> None:
    with pytest.raises(ValueError) as raised:
        storage_slots(dtype, 32, start, length)
    assert str(raised.value) == message


@pytest.mark.parametrize(
    "dtype,group",
    [
        (F16, (1, 1)),
        (TF32, (1, 1)),
        (FP8E4M3, (1, 1)),
        (FP4E2M1, (8, 1)),
        (I4, (8, 1)),
        (FP6E2M3, (16, 3)),
    ],
)
def test_storage_group_is_the_fewest_registers_filling_whole_slots(
    dtype, group
) -> None:
    registers, slots = storage_group(dtype.name)
    assert (registers, slots) == group
    # The group's registers are exactly the slots storage_slots names for them.
    assert len(storage_slots(dtype, 64, 0, registers)) == slots


@pytest.mark.parametrize("dtype,words", [(FP4E2M1, 4), (FP6E2M3, 6), (TF32, 32)])
def test_a_zero_fill_is_all_zero_storage_words(dtype, words) -> None:
    b = IRBuilder("zero_fill")
    fragment = make_fragment(_operand_desc(FP4E2M1), dtype)
    fill_fragment(b, fragment, 0)
    assert fragment.value.type == VectorType(I32, words)
    (fill,) = [op for op in b.kernel.body.ops if op.name == "arith.constant_vec"]
    assert fill.attrs["elem"] == "i32" and fill.attrs["fill"] == 0.0


# ---- u8: a byte fragment like any other ----------------------------------------------------------------

_U8_TILE = make_tile_desc(
    shape=[64, 16], thread_tile=[1, 16], thread_dist=[64, 1], wave_size=_WAVE
)
_U8_TENSOR = make_tensor_desc((64, 16), (16, 1), U8)


def test_a_u8_fragment_is_filled_with_u8_zeros() -> None:
    b = IRBuilder("u8_fill")
    fragment = make_fragment(_U8_TILE, U8)
    fill_fragment(b, fragment, 0)
    assert fragment.value.type == VectorType(U8, 16)
    (fill,) = [op for op in b.kernel.body.ops if op.name == "arith.constant_vec"]
    assert fill.attrs["elem"] == "u8" and fill.attrs["fill"] == 0.0


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("dest", ["global", "lds"])
def test_a_u8_fragment_loads_from_global_and_stores(dest, engine) -> None:
    b = IRBuilder(f"u8_to_{dest}")
    tid = b.thread_id_x()
    src = b.param("IN", PtrType(U8, "global"))
    window = make_window(_U8_TENSOR, (0, 0))
    fragment = load_fragment(b, src, window, _U8_TILE, tid)
    assert fragment.storage_type == VectorType(U8, 16)
    if dest == "global":
        dst = b.param("OUT", PtrType(U8, "global"))
    else:
        dst = b.smem_alloc(U8, [_U8_TENSOR.element_span], name_hint="lds")
    store_fragment(b, dst, window, fragment, tid)
    b.ret()
    text = lower_with_engine(b.kernel, "gfx90a", engine=engine)
    # The registers start from a u8 zero vector, which LLVM spells as i8.
    assert "<16 x i8> zeroinitializer" in text


def _u8_round_trip_kernel():
    """A u8 tile loaded from IN, staged through LDS and stored to OUT."""
    from rocke.helpers.spec import SignatureBuilder

    b = IRBuilder("u8_round_trip")
    b.kernel.attrs["max_workgroup_size"] = _WAVE
    src = _param(b, "IN", U8, readonly=True)
    out = _param(b, "OUT", U8, writeonly=True)
    tid = b.thread_id_x()
    lds = b.smem_alloc(U8, [_U8_TENSOR.element_span], name_hint="lds")
    window = make_window(_U8_TENSOR, (0, 0))
    fragment = load_fragment(b, src, window, _U8_TILE, tid)
    assert fragment.storage_type == VectorType(U8, 16)
    store_fragment(b, lds, window, fragment, tid)
    b.sync()
    staged = load_fragment(b, lds, window, _U8_TILE, tid)
    store_fragment(b, out, window, staged, tid)
    b.ret()
    signature = SignatureBuilder().ptr("IN", "u8").ptr("OUT", "u8").build()
    return b.kernel, signature


@pytest.mark.parametrize("engine", ENGINES)
def test_a_u8_round_trip_tile_lowers_with_each_engine(engine) -> None:
    kernel, _ = _u8_round_trip_kernel()
    text = lower_with_engine(kernel, "gfx90a", engine=engine)
    # The registers start from a u8 zero vector, which LLVM spells as i8.
    assert "<16 x i8> zeroinitializer" in text


# ---- refusals: a packed access moves whole words --------------------------------------------------------


def _lds_buffer(b, td):
    """An LDS buffer for `td`, allocated as lds_allocation says."""
    element, count = lds_allocation(td)
    return b.smem_alloc(element, [count], name_hint="lds")


def _load(td, tile, *, origin=None, lds_elem=None):
    b = IRBuilder("packed_load")
    tid = b.thread_id_x()
    if lds_elem is None:
        src = b.param("IN", PtrType(I8, "global"))
    else:
        src = b.smem_alloc(lds_elem, [td.element_span], name_hint="lds")
    origin = (0,) * td.rank if origin is None else origin
    return load_fragment(b, src, make_window(td, origin), tile, tid)


def test_a_k_major_strided_packed_tensor_is_refused() -> None:
    # The operand layout's K runs lie along axis 1, but this tensor is M-contiguous, so each lane's
    # registers would be single 4-bit elements 16 apart.
    td = make_tensor_desc((16, 128), (1, 16), FP4E2M1)
    with pytest.raises(ValueError) as raised:
        _load(td, _operand_desc(FP4E2M1))
    assert str(raised.value) == (
        "load_fragment of fp4e2m1 needs each lane's registers to form runs of whole 32-bit "
        "words along the tensor's stride-1 axis (multiples of 8 elements, starting on an "
        "8-element boundary); this layout gives runs of 1 element -- choose a layout whose "
        "innermost register run lies along the stride-1 axis"
    )


def test_runs_shorter_than_a_word_group_are_refused() -> None:
    # Runs of 4 fp6 elements are 24 bits; whole words start every 16 fp6 elements.
    tile = make_tile_desc(
        shape=[32, 32], thread_tile=[4, 4], thread_dist=[8, 8], wave_size=_WAVE
    )
    td = make_tensor_desc((32, 32), (32, 1), FP6E2M3)
    with pytest.raises(ValueError) as raised:
        _load(td, tile)
    assert str(raised.value) == (
        "load_fragment of fp6e2m3 needs each lane's registers to form runs of whole 32-bit "
        "words along the tensor's stride-1 axis (multiples of 16 elements, starting on a "
        "16-element boundary); this layout gives runs of 4 elements -- choose a layout whose "
        "innermost register run lies along the stride-1 axis"
    )


def test_a_row_stride_that_splits_a_word_is_refused() -> None:
    td = make_tensor_desc((16, 128), (132, 1), FP4E2M1)
    with pytest.raises(ValueError, match="tensor axis 0 steps by 132 elements"):
        _load(td, _operand_desc(FP4E2M1))


def test_an_origin_inside_a_word_is_refused() -> None:
    td = make_tensor_desc((16, 256), (256, 1), FP4E2M1)
    with pytest.raises(ValueError, match="the window origin on the stride-1 axis is 4"):
        _load(td, _operand_desc(FP4E2M1), origin=(0, 4))


@pytest.mark.parametrize("verb", ["load", "store"])
def test_a_packed_tensor_in_global_memory_needs_a_whole_word_length(verb) -> None:
    a_desc = _operand_desc(FP4E2M1)
    td = make_tensor_desc((16, 100), (128, 1), FP4E2M1)
    window = make_window(td, (0, 0))
    b = IRBuilder("packed_clip")
    tid = b.thread_id_x()
    ptr = b.param("P", PtrType(I8, "global"))
    with pytest.raises(ValueError) as raised:
        if verb == "load":
            load_fragment(b, ptr, window, a_desc, tid)
        else:
            fragment = make_fragment(a_desc, FP4E2M1)
            fill_fragment(b, fragment, 0)
            store_fragment(b, ptr, window, fragment, tid)
    assert str(raised.value) == (
        f"{verb}_fragment of fp4e2m1 in global memory needs the tensor length along the "
        "stride-1 axis to be a multiple of 8 elements (whole 32-bit words) -- got 100"
    )


# The entry point each verb of _packed_verb calls, as its refusals name it.
_ENTRY_POINTS = {
    "load": "load_fragment",
    "store": "store_fragment",
    "explain": "explain_bounds_checks",
}

# The refusal of a runtime origin or length of fp4e2m1 data whose facts decide nothing, and the
# fix it names.
_UNPROVEN_REFUSAL = (
    "{entry}: the {what} on the stride-1 axis is a runtime value the build cannot prove is a "
    "multiple of 8 elements (whole 32-bit words of fp4e2m1) -- {fix}, or pass "
    "packed_runs_aligned=True if it always is one (the build does not check that)"
)

# The refusal of a runtime origin of fp4e2m1 data whose facts rule a whole word group out. (A
# length's facts cannot: no public call states a length's residue.)
_RULED_OUT_REFUSAL = (
    "{entry} of fp4e2m1 needs the {what} on the stride-1 axis to be a multiple of 8 elements "
    "(whole 32-bit words), and its facts rule that out: it is 4 more than a multiple of 8, so "
    "packed_runs_aligned=True cannot state it"
)


def _packed_verb(verb, b, ptr, window, tile, tid, **flags):
    """Call the entry point ``verb`` names (:data:`_ENTRY_POINTS`) on an fp4e2m1 ``window``: a load,
    a store of a zero fragment, or the plan of the access."""
    if verb == "load":
        load_fragment(b, ptr, window, tile, tid, **flags)
    elif verb == "store":
        fragment = make_fragment(tile, FP4E2M1)
        fill_fragment(b, fragment, 0)
        store_fragment(b, ptr, window, fragment, tid, **flags)
    else:
        explain_bounds_checks(b, ptr, window, tile, **flags)


# Every entry point that places a window: the verbs in global memory and in LDS, and the plan of a
# global access (LDS accesses have none).
_VERB_SPACES = [
    ("load", "global"),
    ("store", "global"),
    ("explain", "global"),
    ("load", "lds"),
    ("store", "lds"),
]


def _packed_origin_window(space, origin_of):
    """A builder, the pointer of `space` and a window of a (16, 256) fp4e2m1 tensor at the K origin
    ``origin_of(b)`` returns."""
    td = make_tensor_desc((16, 256), (256, 1), FP4E2M1)
    b = IRBuilder("packed_runtime_origin")
    if space == "global":
        ptr = b.param("P", PtrType(I8, "global"))
    else:
        ptr = _lds_buffer(b, td)
    return b, ptr, make_window(td, (0, origin_of(b)))


@pytest.mark.parametrize("verb,space", _VERB_SPACES)
def test_a_runtime_packed_origin_needs_its_alignment_stated(verb, space) -> None:
    # A runtime origin off a word group would be rounded down to the group. A parameter with no
    # multiple-of fact decides nothing: refused unless stated, and the fix names its declaration.
    b, ptr, window = _packed_origin_window(space, lambda b: b.param("K0", I32))
    tid = b.thread_id_x()
    with pytest.raises(ValueError) as raised:
        _packed_verb(verb, b, ptr, window, _operand_desc(FP4E2M1), tid)
    assert str(raised.value) == _UNPROVEN_REFUSAL.format(
        entry=_ENTRY_POINTS[verb],
        what="window origin",
        fix="state multiple_of=8 on K0's b.param declaration",
    )
    _packed_verb(
        verb, b, ptr, window, _operand_desc(FP4E2M1), tid, packed_runs_aligned=True
    )


# Runtime K origins whose facts prove a whole word group: the walk's residue of a block origin, and
# a parameter's stated multiple-of fact.
_PROVEN_ORIGINS = {
    "block_origin": lambda b: b.mul(b.block_id_x(), b.const_i32(32)),
    "stated_parameter": lambda b: b.param("K0", I32, ge=0, le=128, multiple_of=8),
}


@pytest.mark.parametrize("verb,space", _VERB_SPACES)
@pytest.mark.parametrize("origin", list(_PROVEN_ORIGINS))
def test_a_runtime_packed_origin_its_facts_prove_on_a_word_group_needs_no_statement(
    verb, space, origin
) -> None:
    b, ptr, window = _packed_origin_window(space, _PROVEN_ORIGINS[origin])
    _packed_verb(verb, b, ptr, window, _operand_desc(FP4E2M1), b.thread_id_x())


@pytest.mark.parametrize("verb,space", _VERB_SPACES)
def test_a_runtime_packed_origin_its_facts_rule_off_a_word_group_is_refused(
    verb, space
) -> None:
    # block_id * 32 + 4 is 4 more than a multiple of 8 for every block: stating it aligned cannot
    # make it so.
    b, ptr, window = _packed_origin_window(
        space, lambda b: b.add(b.mul(b.block_id_x(), b.const_i32(32)), b.const_i32(4))
    )
    with pytest.raises(ValueError) as raised:
        _packed_verb(
            verb,
            b,
            ptr,
            window,
            _operand_desc(FP4E2M1),
            b.thread_id_x(),
            packed_runs_aligned=True,
        )
    assert str(raised.value) == _RULED_OUT_REFUSAL.format(
        entry=_ENTRY_POINTS[verb], what="window origin"
    )


@pytest.mark.parametrize("verb", ["load", "store"])
def test_a_packed_lds_origin_from_the_thread_id_needs_a_stated_workgroup_size(
    verb,
) -> None:
    # A runtime origin in LDS is decided by the residue the IR range walk proves for it, and the
    # walk bounds a value computed from the thread id only by the workgroup size the kernel
    # states. One origin per wave, (tid / 64) * 128, is refused until that size is stated,
    # packed_runs_aligned=True or not; once it is, the walk proves a multiple of 128, so the
    # origin needs no statement.
    def per_wave_origin(b):
        return b.mul(b.div(b.thread_id_x(), b.const_i32(_WAVE)), b.const_i32(128))

    b, ptr, window = _packed_origin_window("lds", per_wave_origin)
    tile, tid = _operand_desc(FP4E2M1), b.thread_id_x()
    for packed_runs_aligned in (False, True):
        with pytest.raises(ValueError) as raised:
            _packed_verb(
                verb, b, ptr, window, tile, tid, packed_runs_aligned=packed_runs_aligned
            )
        assert str(raised.value) == (
            f"IR range walk: {window.origin[1].name} depends on gpu.thread_id but the kernel "
            'states no workgroup size -- set b.kernel.attrs["workgroup_size"] to the launch '
            "block size right after creating the builder"
        )
    b.kernel.attrs["workgroup_size"] = 2 * _WAVE
    _packed_verb(verb, b, ptr, window, tile, tid)


def _packed_length_window(length_of):
    """A builder, a global pointer and a window at the origin of a (16, K) fp4e2m1 tensor whose
    length K ``length_of(b)`` returns, in rows 128 elements apart."""
    b = IRBuilder("packed_runtime_length")
    ptr = b.param("P", PtrType(I8, "global"))
    td = make_tensor_desc((16, length_of(b)), (128, 1), FP4E2M1)
    return b, ptr, make_window(td, (0, 0))


@pytest.mark.parametrize("verb", list(_ENTRY_POINTS))
@pytest.mark.parametrize("stated_multiple", [1, 4])
def test_a_runtime_packed_length_needs_its_alignment_stated(
    verb, stated_multiple
) -> None:
    # A runtime length inside a word group would leave the rest of the group unmasked. A length
    # stated a multiple of 1 or of 4 is not proven a multiple of 8: refused unless stated, and the
    # fix names the multiple to state.
    b, ptr, window = _packed_length_window(
        lambda b: b.param("KB", I32, ge=0, le=128, multiple_of=stated_multiple)
    )
    tid = b.thread_id_x()
    with pytest.raises(ValueError) as raised:
        _packed_verb(verb, b, ptr, window, _operand_desc(FP4E2M1), tid)
    assert str(raised.value) == _UNPROVEN_REFUSAL.format(
        entry=_ENTRY_POINTS[verb],
        what="tensor length",
        fix="state multiple_of=8 on KB's b.param declaration",
    )
    _packed_verb(
        verb, b, ptr, window, _operand_desc(FP4E2M1), tid, packed_runs_aligned=True
    )


def _length_checked_on_the_gpu(b):
    """A length read from memory and checked on the GPU, stated a multiple of 8 there."""
    sizes = b.param("SIZES", PtrType(I32, "global"), readonly=True, noalias=True)
    loaded = b.readfirstlane(b.global_load(sizes, b.const_i32(0), I32))
    return b.gpu_checked_value(loaded, ge=0, le=128, multiple_of=8)


# Runtime lengths whose facts prove a whole word group: a parameter's stated multiple-of fact, and
# one stated where the value is checked on the GPU.
_PROVEN_LENGTHS = {
    "stated_parameter": lambda b: b.param("KB", I32, ge=0, le=128, multiple_of=8),
    "checked_on_the_gpu": _length_checked_on_the_gpu,
}


@pytest.mark.parametrize("verb", list(_ENTRY_POINTS))
@pytest.mark.parametrize("length", list(_PROVEN_LENGTHS))
def test_a_runtime_packed_length_its_facts_prove_on_a_word_group_needs_no_statement(
    verb, length
) -> None:
    b, ptr, window = _packed_length_window(_PROVEN_LENGTHS[length])
    _packed_verb(verb, b, ptr, window, _operand_desc(FP4E2M1), b.thread_id_x())


@pytest.mark.parametrize("verb,space", _VERB_SPACES)
@pytest.mark.parametrize("dtype", [F16, I8, TF32])
def test_packed_runs_aligned_is_refused_for_a_dtype_that_is_not_packed(
    verb, space, dtype
) -> None:
    # The flag states a fact about whole words of a sub-byte dtype; with any other dtype nothing
    # would read it, so the caller is told to drop it -- by the plan exactly as by the verbs.
    tile = make_tile_desc(
        shape=[64, 16], thread_tile=[1, 16], thread_dist=[64, 1], wave_size=_WAVE
    )
    td = make_tensor_desc((64, 16), (16, 1), dtype)
    b = IRBuilder("not_packed_flag")
    tid = b.thread_id_x()
    if space == "global":
        ptr = b.param("P", PtrType(dtype, "global"))
    else:
        ptr = _lds_buffer(b, td)
    window = make_window(td, (0, 0))
    with pytest.raises(ValueError) as raised:
        if verb == "load":
            load_fragment(b, ptr, window, tile, tid, packed_runs_aligned=True)
        elif verb == "store":
            fragment = make_fragment(tile, dtype)
            fill_fragment(b, fragment, 0)
            store_fragment(b, ptr, window, fragment, tid, packed_runs_aligned=True)
        else:
            explain_bounds_checks(b, ptr, window, tile, packed_runs_aligned=True)
    assert str(raised.value) == (
        f"{_ENTRY_POINTS[verb]} failed - packed_runs_aligned=True with {dtype.name}, expected a "
        f"packed sub-byte dtype (fp4, fp6, i4); {dtype.name} runtime origins and lengths need no "
        "statement, so drop the argument"
    )


def test_check_packed_runs_aligned_returns_for_a_layout_with_no_stride_1_run() -> None:
    # Lanes along the stride-1 axis, one element each: no register run lies along it. The width
    # rule refuses that layout; the check of a runtime origin answers only its own question and
    # returns for it, so it may be asked before the width rule as well as after.
    tile = make_tile_desc(
        shape=[64, 8], thread_tile=[8, 1], thread_dist=[8, 8], wave_size=_WAVE
    )
    b = IRBuilder("packed_no_run")
    window = make_window(
        make_tensor_desc((64, 8), (8, 1), FP4E2M1), (0, b.param("K0", I32))
    )
    check_packed_runs_aligned(
        "load_fragment", b, window, tile, lds=False, packed_runs_aligned=False
    )
    with pytest.raises(ValueError) as raised:
        contiguous_run(tile, window, FP4E2M1, verb="load_fragment")
    assert str(raised.value) == (
        "load_fragment of fp4e2m1 needs each lane's registers to form runs of whole 32-bit words "
        "along the tensor's stride-1 axis (multiples of 8 elements, starting on an 8-element "
        "boundary); this layout gives runs of 1 element -- choose a layout whose innermost "
        "register run lies along the stride-1 axis"
    )


# ---- packed data through the bound-check rule ----------------------------------------------------


def _ragged_packed_copy(dtype, *, runtime_length: bool):
    """A copy of the operand tile of `dtype` through a tensor whose rows end at K = 64 inside a row
    stride of 128 (a compile-time length, or a kernel parameter stated to be on a word group), the
    plan of its accesses and the window both verbs access."""
    a_desc = _operand_desc(dtype)
    rows, cols = a_desc.shape
    b = IRBuilder(f"ragged_packed_{dtype.name}")
    b.kernel.attrs["max_workgroup_size"] = _WAVE
    src = _param(b, "IN", I8, readonly=True)
    dst = _param(b, "OUT", I8, writeonly=True)
    length = b.param("KB", I32, ge=0, le=cols) if runtime_length else 64
    window = make_window(make_tensor_desc((rows, length), (cols, 1), dtype), (0, 0))
    tid = b.thread_id_x()
    plan = explain_bounds_checks(
        b, src, window, a_desc, packed_runs_aligned=runtime_length
    )
    fragment = load_fragment(
        b, src, window, a_desc, tid, packed_runs_aligned=runtime_length
    )
    store_fragment(b, dst, window, fragment, tid, packed_runs_aligned=runtime_length)
    b.ret()
    return b.kernel, plan, window


_GLOBAL_LOADS = r"= load ([^,]+), ptr addrspace\(1\)"
_GLOBAL_STORES = r"store (<[^>]+>|\S+) \S+, ptr addrspace\(1\)"


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "runtime_length", [False, True], ids=["compile_time", "runtime"]
)
@pytest.mark.parametrize(
    "dtype,group,load,words",
    [(FP4E2M1, 8, "i32", 4), (FP6E2M3, 16, "<3 x i32>", 6)],
    ids=["fp4", "fp6"],
)
def test_a_ragged_packed_tensor_moves_one_masked_word_group_per_access(
    dtype, group, load, words, runtime_length, engine
) -> None:
    # The K side is checked, and packed data has no access of one element, so each access moves
    # one whole-word group under the validity of its first element, which the whole group shares:
    # the length is a whole number of groups. A lane's 32-element K run is 4 fp4 groups of one
    # word, or 2 fp6 groups of 3 words, each stored a word at a time.
    kernel, plan, _ = _ragged_packed_copy(dtype, runtime_length=runtime_length)
    assert plan.form is GlobalForm.MASKED
    assert plan.vector_width == group
    assert plan.vector_validity is VectorValidity.FIRST_ELEMENT
    text = lower_with_engine(kernel, "gfx950", engine=engine)
    assert re.findall(_GLOBAL_LOADS, text) == [load] * (32 // group)
    assert re.findall(_GLOBAL_STORES, text) == ["i32"] * words


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "runtime_length", [False, True], ids=["compile_time", "runtime"]
)
@pytest.mark.parametrize("dtype", [FP4E2M1, FP6E2M3], ids=["fp4", "fp6"])
def test_each_masked_packed_access_reaches_the_bytes_of_its_word_group(
    dtype, runtime_length, engine
) -> None:
    # Every lane's masked loads and stores, in order, reach exactly the bytes of the word groups
    # its registers hold: an fp4 group is one word, an fp6 group three, stored a word at a time.
    # The offsets are evaluated from the IR for every lane, against the golden address in
    # elements turned into words; an access of fp6 placed at a third of its bytes fails here.
    kernel, plan, window = _ragged_packed_copy(dtype, runtime_length=runtime_length)
    assert plan.form is GlobalForm.MASKED
    ir = KernelIR(lower_with_engine(kernel, "gfx950", engine=engine))
    expected = expected_accessed_bytes(
        _operand_desc(dtype), window, plan.vector_width, _WAVE
    )
    for param in ("%IN", "%OUT"):
        np.testing.assert_array_equal(
            accessed_bytes_per_lane(ir, param, _WAVE), expected, err_msg=param
        )


# A row of one whole-word group per lane: 8 fp4 elements in one word, 16 fp6 elements in three.
# The row stride, in elements, is 2**32, or -2**32 for a reversed view, whose row 1 lies before
# the pointer; the row offset the placed form adds is that stride in bytes.
_FAR_ROW_CASES = {
    "fp4": (FP4E2M1, 8, "i32", 2**32, 2**31),
    "fp6": (FP6E2M3, 16, "<3 x i32>", 2**32, 3 * 2**30),
    "fp4_reversed": (FP4E2M1, 8, "i32", -(2**32), -(2**31)),
    "fp6_reversed": (FP6E2M3, 16, "<3 x i32>", -(2**32), -3 * 2**30),
}


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name", list(_FAR_ROW_CASES))
def test_a_packed_row_past_i32_elements_is_placed_on_the_pointer(name, engine) -> None:
    # Rows 2**32 elements apart, forward or in a reversed view: the window at row 1 is proven
    # inside its tensor, but its offsets do not fit one i32 index, so the placed form adds the row
    # to the 64-bit pointer, in bytes: 2**32 elements of 4 bits are 2**31 bytes, of 6 bits
    # 3 * 2**30, before the pointer in a reversed view. Each lane moves one group, and the store to
    # the near row is on the one-index form, a word at a time.
    dtype, group, load, row_stride, row_bytes = _FAR_ROW_CASES[name]
    tile = make_tile_desc(
        shape=[group * _WAVE], thread_tile=[group], thread_dist=[_WAVE], wave_size=_WAVE
    )
    far = make_tensor_desc((2, group * _WAVE), (row_stride, 1), dtype)
    near = make_tensor_desc((group * _WAVE,), (1,), dtype)
    b = IRBuilder(f"far_packed_row_{name}")
    b.kernel.attrs["max_workgroup_size"] = _WAVE
    src = _param(b, "IN", I8, readonly=True)
    dst = _param(b, "OUT", I8, writeonly=True)
    tid = b.thread_id_x()
    window = make_window(far, (1, 0))
    near_window = make_window(near, (0,))
    plan = explain_bounds_checks(b, src, window, tile)
    assert plan.form is GlobalForm.PLACED
    near_plan = explain_bounds_checks(b, dst, near_window, tile)
    assert near_plan.form is GlobalForm.INDEX32
    fragment = load_fragment(b, src, window, tile, tid)
    store_fragment(b, dst, near_window, fragment, tid)
    b.ret()
    text = lower_with_engine(b.kernel, "gfx950", engine=engine)
    assert re.findall(_GLOBAL_LOADS, text) == [load], text
    assert re.search(rf"ptr addrspace\(1\) %IN, i64 {row_bytes}\b", text), text
    ir = KernelIR(text)
    np.testing.assert_array_equal(
        accessed_bytes_per_lane(ir, "%IN", _WAVE),
        expected_accessed_bytes(tile, window, plan.vector_width, _WAVE),
    )
    np.testing.assert_array_equal(
        accessed_bytes_per_lane(ir, "%OUT", _WAVE),
        expected_accessed_bytes(tile, near_window, near_plan.store_width, _WAVE),
    )


@pytest.mark.parametrize(
    "dtype,group,words", [(FP4E2M1, 8, 4), (FP6E2M3, 16, 6)], ids=["fp4", "fp6"]
)
def test_a_packed_store_on_the_one_index_form_writes_a_word_group_per_access(
    dtype, group, words
) -> None:
    # A window proven inside its tensor stores one whole-word group per access, a word at a time,
    # so the backend may merge the words as it merges the one-element stores of other dtypes.
    a_desc = _operand_desc(dtype)
    rows, cols = a_desc.shape
    b = IRBuilder(f"packed_index32_store_{dtype.name}")
    tid = b.thread_id_x()
    ptr = _param(b, "P", I8)
    window = make_window(make_tensor_desc((rows, cols), (cols, 1), dtype), (0, 0))
    plan = explain_bounds_checks(b, ptr, window, a_desc)
    assert plan.form is GlobalForm.INDEX32
    assert plan.store_width == group
    fragment = make_fragment(a_desc, dtype)
    fill_fragment(b, fragment, 0)
    store_fragment(b, ptr, window, fragment, tid)
    b.ret()
    text = _lower_kernel_to_llvm_python(b.kernel, arch="gfx950")
    assert re.findall(_GLOBAL_STORES, text) == ["i32"] * words


@pytest.mark.parametrize("verb", list(_ENTRY_POINTS))
def test_a_runtime_stride_on_packed_data_is_refused(verb) -> None:
    b = IRBuilder("packed_runtime_stride")
    tid = b.thread_id_x()
    ptr = b.param("P", PtrType(I8, "global"))
    lda = b.param("LDA", I32, ge=128, le=4096, multiple_of=8)
    window = make_window(make_tensor_desc((16, 128), (lda, 1), FP4E2M1), (0, 0))
    with pytest.raises(NotImplementedError) as raised:
        _packed_verb(verb, b, ptr, window, _operand_desc(FP4E2M1), tid)
    assert str(raised.value) == (
        f"{_ENTRY_POINTS[verb]} of fp4e2m1: tensor axis 0 has a runtime stride -- packed "
        "sub-byte data takes int strides -- TODO: not implemented yet"
    )


@pytest.mark.parametrize("verb", list(_ENTRY_POINTS))
@pytest.mark.parametrize("begin", ["constant", "runtime"])
def test_a_packed_slice_whose_stride_1_begin_is_not_the_constant_0_is_refused(
    verb, begin
) -> None:
    # A begin of one whole word group is refused, and so is a runtime begin, whatever it holds.
    b = IRBuilder("packed_slice")
    tid = b.thread_id_x()
    ptr = b.param("P", PtrType(I8, "global"))
    start = (
        8 if begin == "constant" else b.param("K0", I32, ge=0, le=128, multiple_of=8)
    )
    window = make_window(
        TensorDesc((16, 128), (256, 1), FP4E2M1, begin=(0, start)), (0, 0)
    )
    with pytest.raises(NotImplementedError) as raised:
        _packed_verb(verb, b, ptr, window, _operand_desc(FP4E2M1), tid)
    assert str(raised.value) == (
        f"{_ENTRY_POINTS[verb]} of fp4e2m1: the tensor is a slice whose begin on the stride-1 "
        "axis is not the constant 0 -- a slice of packed sub-byte data begins at 0 on that axis "
        "-- TODO: not implemented yet"
    )


@pytest.mark.parametrize("verb", list(_ENTRY_POINTS))
def test_a_checked_packed_window_at_a_per_lane_origin_is_refused(verb) -> None:
    # The K origin is the lane id, which the build cannot prove is a whole number of word groups,
    # and the masked form turns the per-lane part of an address into bytes of its own.
    b = IRBuilder("packed_lane_origin")
    b.kernel.attrs["workgroup_size"] = _WAVE
    tid = b.thread_id_x()
    ptr = b.param("P", PtrType(I8, "global"))
    window = make_window(make_tensor_desc((16, 128), (128, 1), FP4E2M1), (0, tid))
    with pytest.raises(NotImplementedError) as raised:
        _packed_verb(
            verb,
            b,
            ptr,
            window,
            _operand_desc(FP4E2M1),
            tid,
            packed_runs_aligned=True,
        )
    assert str(raised.value) == (
        f"{_ENTRY_POINTS[verb]} of fp4e2m1: the window origin on the stride-1 axis has a "
        f"per-lane part ({tid.name}) the build cannot prove is a multiple of 8 elements (whole "
        "32-bit words) -- place the window at a per-wave origin on that axis -- "
        "TODO: not implemented yet"
    )


def _accesses(kernel, arch: str, space: int) -> list[str]:
    """Every distinct load and store of address space `space`, as ``"load <type>, align <n>"``."""
    ir = _lower_kernel_to_llvm_python(kernel, arch=arch)
    loads = re.findall(
        rf"= load ([^,]+), ptr addrspace\({space}\) [^,]+, align (\d+)", ir
    )
    stores = re.findall(
        rf"store (<[^>]+>|\S+) \S+, ptr addrspace\({space}\) [^,]+, align (\d+)", ir
    )
    return sorted(
        {f"load {t}, align {a}" for t, a in loads}
        | {f"store {t}, align {a}" for t, a in stores}
    )


@pytest.mark.parametrize(
    "origin,access",
    [(8, "i32, align 4"), (16, "<2 x i32>, align 8"), (32, "<4 x i32>, align 16")],
)
def test_a_packed_lds_access_is_no_wider_than_the_origin_alignment(
    origin, access
) -> None:
    # Each lane moves a 32-element fp4 run (4 words). The run starts `origin` elements into the
    # buffer row, so an access may be only as wide as the word alignment that start has.
    td = make_tensor_desc((64, 64), (64, 1), FP4E2M1)
    tile = make_tile_desc(
        shape=[64, 32], thread_tile=[1, 32], thread_dist=[64, 1], wave_size=_WAVE
    )
    b = IRBuilder("packed_lds_origin")
    tid = b.thread_id_x()
    lds = _lds_buffer(b, td)
    window = make_window(td, (0, origin))
    fragment = load_fragment(b, lds, window, tile, tid)
    store_fragment(b, lds, window, fragment, tid)
    b.ret()
    assert _accesses(b.kernel, "gfx942", 3) == [f"load {access}", f"store {access}"]


@pytest.mark.parametrize(
    "dtype,run,access",
    [(FP4E2M1, 32, "<4 x i32>, align 16"), (FP6E2M3, 16, "<3 x i32>, align 4")],
)
def test_a_packed_global_load_claims_the_alignment_of_its_start(
    dtype, run, access
) -> None:
    # On a pointer stated 16-byte aligned, a 4-word fp4 run starts on 16 bytes; a 3-word fp6 run
    # (one 16-element group) only on 4.
    td = make_tensor_desc((64, run), (run, 1), dtype)
    tile = make_tile_desc(
        shape=[64, run], thread_tile=[1, run], thread_dist=[64, 1], wave_size=_WAVE
    )
    b = IRBuilder("packed_global_align")
    tid = b.thread_id_x()
    src = b.param("IN", PtrType(I8, "global"), align=16)
    load_fragment(b, src, make_window(td, (0, 0)), tile, tid)
    b.ret()
    assert _accesses(b.kernel, "gfx942", 1) == [f"load {access}"]


@pytest.mark.parametrize(
    "dtype,run,pointee", [(FP4E2M1, 32, I8), (TF32, 4, TF32)], ids=["fp4", "tf32"]
)
def test_a_pointer_without_stated_alignment_claims_one_storage_unit(
    dtype, run, pointee
) -> None:
    # A pointer parameter declared without align= claims the size of one storage unit, a 32-bit
    # word for packed data and for tf32, however wide the access and however its start lies.
    td = make_tensor_desc((64, run), (run, 1), dtype)
    tile = make_tile_desc(
        shape=[64, run], thread_tile=[1, run], thread_dist=[64, 1], wave_size=_WAVE
    )
    b = IRBuilder(f"unstated_align_{dtype.name}")
    tid = b.thread_id_x()
    src = b.param("IN", PtrType(pointee, "global"))
    load_fragment(b, src, make_window(td, (0, 0)), tile, tid)
    b.ret()
    assert _accesses(b.kernel, "gfx942", 1) == ["load <4 x i32>, align 4"]


def test_a_packed_lds_buffer_must_hold_words() -> None:
    td = make_tensor_desc((16, 128), (128, 1), FP4E2M1)
    with pytest.raises(ValueError) as raised:
        _load(td, _operand_desc(FP4E2M1), lds_elem=F16)
    assert str(raised.value) == (
        "load_fragment: LDS buffer element f16, expected i32 (the storage element of fp4e2m1 "
        "data) -- allocate the buffer with lds_allocation"
    )


def test_a_tf32_lds_buffer_must_hold_i32() -> None:
    # tf32 is held as i32 in LDS as in registers, so a buffer of tf32 elements is refused.
    td = make_tensor_desc((_WAVE * 8,), (1,), TF32)
    with pytest.raises(ValueError) as raised:
        _load(td, _flat_tile(8), lds_elem=TF32)
    assert str(raised.value) == (
        "load_fragment: LDS buffer element tf32, expected i32 (the storage element of tf32 "
        "data) -- allocate the buffer with lds_allocation"
    )


def test_a_swizzled_packed_lds_access_is_refused() -> None:
    td = make_tensor_desc((16, 128), (128, 1), FP4E2M1)
    b = IRBuilder("packed_swizzle")
    tid = b.thread_id_x()
    lds = _lds_buffer(b, td)
    with pytest.raises(NotImplementedError) as raised:
        load_fragment(
            b,
            lds,
            make_window(td, (0, 0)),
            _operand_desc(FP4E2M1),
            tid,
            lds_swizzle=True,
        )
    assert str(raised.value) == (
        "load_fragment: an LDS swizzle of packed fp4e2m1 data -- a swizzle moves elements, and "
        "fp4e2m1 elements are addressed in whole 32-bit words -- TODO: not implemented yet"
    )


def test_a_packed_lds_buffer_is_sized_in_words() -> None:
    # 16 x 128 fp4 elements are 256 words: a buffer of 255 words is refused, one of 256 accepted.
    td = make_tensor_desc((16, 128), (128, 1), FP4E2M1)
    a_desc = _operand_desc(FP4E2M1)
    for words, ok in ((255, False), (256, True)):
        b = IRBuilder("packed_lds_size")
        tid = b.thread_id_x()
        lds = b.smem_alloc(I32, [words], name_hint="lds")
        if ok:
            load_fragment(b, lds, make_window(td, (0, 0)), a_desc, tid)
        else:
            with pytest.raises(
                ValueError,
                match=(
                    "spans 2048 fp4e2m1 elements, held in 256 i32 elements, but the buffer "
                    "holds 255"
                ),
            ):
                load_fragment(b, lds, make_window(td, (0, 0)), a_desc, tid)


class _I32Arithmetic:
    """Evaluates the index arithmetic the memory verbs emit the way the GPU computes it: in
    two's-complement i32, so a product past the i32 range wraps instead of growing."""

    @staticmethod
    def _wrap(value: int) -> int:
        return (value + (1 << 31)) % (1 << 32) - (1 << 31)

    def const_i32(self, value: int) -> int:
        return self._wrap(value)

    def mul(self, a: int, b: int) -> int:
        return self._wrap(a * b)

    def div(self, a: int, b: int) -> int:
        return self._wrap(int(a / b))


@pytest.mark.parametrize("dtype,bits", [(FP6E2M3, 6), (FP4E2M1, 4), (I4, 4)])
def test_a_packed_word_index_is_exact_for_every_i32_element_index(dtype, bits) -> None:
    # The word an access starts at, for the largest whole-group element index i32 can hold: the
    # element index is in range, so its word index must be too. A 6-bit index multiplied by 3
    # before the division by 16 would wrap here (the product is about 6.4e9).
    from rocke.helpers.mma_io import emit_offset_to_storage

    arithmetic = _I32Arithmetic()
    group = 32 // math.gcd(bits, 32)
    element_index = (2**31 - 1) // group * group
    assert (
        emit_offset_to_storage(arithmetic, dtype, element_index, arithmetic.const_i32)
        == element_index * bits // 32
    )


# ---- the LDS bank model ----------------------------------------------------------------------------------


def test_the_lds_bank_model_refuses_packed_data() -> None:
    # The bank model addresses whole elements of a byte or more; fp4 elements share 32-bit words.
    td = make_tensor_desc((16, 128), (128, 1), FP4E2M1)
    with pytest.raises(NotImplementedError) as raised:
        addr_map(
            _operand_desc(FP4E2M1), td, origin=(0, 0), n_lanes=_WAVE, lds_swizzle=False
        )
    assert str(raised.value) == (
        "addr_map: the LDS bank model addresses whole elements of a byte or more, and fp4e2m1 "
        "elements are packed into 32-bit words -- TODO: not implemented yet"
    )


# ---- GPU ----------------------------------------------------------------------------------------------


def _run(
    kernel, arch: str, signature, buffers: dict, scalars: dict | None = None
) -> None:
    """Compile `kernel` for `arch`, the current GPU's (the value of the test's GPU fixture), and
    launch one wave on the host arrays `buffers` (and `scalars`), copying every buffer back.
    """
    from rocke.helpers.compile import compile_kernel

    launch_with_buffers(
        compile_kernel(kernel, arch=arch),
        signature,
        buffers,
        grid=(1, 1, 1),
        block=(_WAVE, 1, 1),
        scalars=scalars,
    )


def _param(b, name, elem, **flags):
    return b.param(name, PtrType(elem, "global"), noalias=True, align=16, **flags)


def _tf32_round_trip_kernel():
    """A tf32 tile loaded from IN, staged transposed through LDS and stored to OUT."""
    from rocke.helpers.spec import SignatureBuilder

    rows, cols = 16, 32
    global_td = make_tensor_desc((rows, cols), (cols, 1), TF32)
    lds_td = make_tensor_desc((rows, cols), (1, rows), TF32)
    load_tile = make_tile_desc(
        shape=[rows, cols], thread_tile=[1, 8], thread_dist=[16, 4], wave_size=_WAVE
    )
    read_tile = make_tile_desc(
        shape=[rows, cols], thread_tile=[8, 1], thread_dist=[2, 32], wave_size=_WAVE
    )
    b = IRBuilder("tf32_round_trip")
    b.kernel.attrs["max_workgroup_size"] = _WAVE
    src = _param(b, "IN", TF32, readonly=True)
    out = _param(b, "OUT", TF32, writeonly=True)
    tid = b.thread_id_x()
    lds = _lds_buffer(b, lds_td)
    window = make_window(global_td, (0, 0))
    fragment = load_fragment(b, src, window, load_tile, tid)
    assert fragment.storage_type == VectorType(I32, 8)
    store_fragment(b, lds, make_window(lds_td, (0, 0)), fragment, tid)
    b.sync()
    staged = load_fragment(b, lds, make_window(lds_td, (0, 0)), read_tile, tid)
    store_fragment(b, out, window, staged, tid)
    b.ret()
    signature = SignatureBuilder().ptr("IN", "tf32").ptr("OUT", "tf32").build()
    return b.kernel, signature, (rows, cols)


def test_tf32_payload_round_trips_through_lds(gfx90a_gpu: str) -> None:
    # A tf32 tile is loaded from global memory with 4-element runs, stored into an LDS buffer that
    # holds it transposed, read back with runs along the other axis and stored to OUT. tf32 has no
    # arithmetic, so every 32-bit pattern, NaN payloads included, must come back unchanged.
    kernel, signature, (rows, cols) = _tf32_round_trip_kernel()
    rng = np.random.default_rng(0)
    data = rng.integers(0, 2**32, size=(rows, cols), dtype=np.uint64).astype(np.uint32)
    result = np.zeros_like(data)
    _run(kernel, gfx90a_gpu, signature, {"IN": data, "OUT": result})
    np.testing.assert_array_equal(result, data)


def _packed_bytes(patterns: np.ndarray, bits: int) -> np.ndarray:
    """Row-major `patterns` packed low-bit-first at `bits` per element."""
    packed = BitPacking(bits).pack([int(p) for p in patterns.reshape(-1)])
    return np.frombuffer(packed, dtype=np.uint8).copy()


def _expected_words(tile, patterns: np.ndarray, dtype_name: str) -> np.ndarray:
    """Per lane, the words ``FragmentPacking.pack`` makes of the elements the layout gives it."""
    packing = register_packing(dtype_name, tile.register_count)
    words = []
    for lane in range(_WAVE):
        elements = [
            int(
                patterns[
                    tuple(
                        emit_tensor_coordinates(NumBuilder(lane), tile.layout, lane, r)
                    )
                ]
            )
            for r in range(tile.register_count)
        ]
        words.append(packing.pack(elements))
    return np.array(words, dtype=np.uint32)


_PACKED = [("fp4e2m1", FP4E2M1, 4), ("fp6e2m3", FP6E2M3, 6), ("i4", I4, 4)]


def _packed_round_trip_kernel(name, dtype, bits):
    """An A-operand tile of a packed dtype loaded from IN, its lanes' words dumped to WORDS, and the
    fragment stored to OUT directly and to OUT_LDS through an LDS buffer of i32 words.
    """
    from rocke.helpers.spec import SignatureBuilder

    a_desc = _operand_desc(FP4E2M1 if bits == 4 else dtype)
    rows, cols = a_desc.shape
    td = make_tensor_desc((rows, cols), (cols, 1), dtype)
    words = register_packing(name, a_desc.register_count).carrier_count

    b = IRBuilder(f"packed_round_trip_{name}")
    b.kernel.attrs["max_workgroup_size"] = _WAVE
    src = _param(b, "IN", I8, readonly=True)
    out = _param(b, "OUT", I8, writeonly=True)
    out_lds = _param(b, "OUT_LDS", I8, writeonly=True)
    dump = _param(b, "WORDS", I32, writeonly=True)
    tid = b.thread_id_x()
    lds = _lds_buffer(b, td)
    window = make_window(td, (0, 0))
    fragment = load_fragment(b, src, window, a_desc, tid)
    assert fragment.storage_type == VectorType(I32, words)
    lane_base = b.mul(tid, b.const_i32(words))
    for j in range(words):
        b.global_store(
            dump,
            b.add(lane_base, b.const_i32(j)),
            b.vec_extract(fragment.value, j),
            align=4,
        )
    store_fragment(b, out, window, fragment, tid)
    store_fragment(b, lds, window, fragment, tid)
    b.sync()
    staged = load_fragment(b, lds, window, a_desc, tid)
    store_fragment(b, out_lds, window, staged, tid)
    b.ret()
    signature = (
        SignatureBuilder()
        .ptr("IN", "i8")
        .ptr("OUT", "i8")
        .ptr("OUT_LDS", "i8")
        .ptr("WORDS", "i32")
        .build()
    )
    return b.kernel, signature, a_desc, words


def test_a_u8_tile_round_trips_through_lds(gfx90a_gpu: str) -> None:
    # Every byte value, the high bit included, must come back unchanged through global memory and
    # LDS: a u8 fragment is a byte vector, never sign-extended.
    kernel, signature = _u8_round_trip_kernel()
    data = (np.arange(64 * 16, dtype=np.uint32) * 37 % 256).astype(np.uint8)
    out = np.zeros_like(data)
    _run(kernel, gfx90a_gpu, signature, {"IN": data, "OUT": out})
    np.testing.assert_array_equal(out, data)


@pytest.mark.parametrize("name,dtype,bits", _PACKED, ids=[p[0] for p in _PACKED])
def test_packed_operand_tile_round_trips(name, dtype, bits, gfx90a_gpu: str) -> None:
    # An A-operand tile (16 x 128, K contiguous) in gfx950's canonical f8f6f4 layout is loaded from a
    # packed tensor. WORDS receives every lane's registers, which must be the packing of the
    # elements the layout places there. The fragment is stored back to OUT directly, and to OUT_LDS
    # through an LDS buffer of i32 words; both must equal the input bytes.
    kernel, signature, a_desc, words = _packed_round_trip_kernel(name, dtype, bits)
    rows, cols = a_desc.shape
    rng = np.random.default_rng(bits)
    patterns = rng.integers(0, 1 << bits, size=(rows, cols))
    data = _packed_bytes(patterns, bits)
    result, result_lds = np.zeros_like(data), np.zeros_like(data)
    lane_words = np.zeros((_WAVE, words), np.uint32)
    _run(
        kernel,
        gfx90a_gpu,
        signature,
        {"IN": data, "OUT": result, "OUT_LDS": result_lds, "WORDS": lane_words},
    )
    np.testing.assert_array_equal(lane_words, _expected_words(a_desc, patterns, name))
    np.testing.assert_array_equal(result, data)
    np.testing.assert_array_equal(result_lds, data)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("name", [p[0] for p in _PACKED] + ["tf32"])
def test_storage_word_kernels_lower_with_each_engine(name, engine) -> None:
    # The kernels above move packed words (whole i32 words, <N x i32> vectors) and tf32 held as
    # i32; each engine must lower them, and the C++ engine to the same IR as the Python engine.
    if name == "tf32":
        kernel = _tf32_round_trip_kernel()[0]
    else:
        kernel = _packed_round_trip_kernel(*next(p for p in _PACKED if p[0] == name))[0]
    lower_with_engine(kernel, "gfx90a", engine=engine)


@pytest.mark.parametrize(
    "runtime_bound", [False, True], ids=["compile_time", "runtime"]
)
@pytest.mark.parametrize(
    "name,dtype,bits", _PACKED[:2], ids=[p[0] for p in _PACKED[:2]]
)
def test_clipped_packed_window_masks_whole_words(
    name, dtype, bits, runtime_bound, any_gpu: str
) -> None:
    # The tensor's rows end at K = 64, a compile-time length or a kernel argument stated to be
    # on a word group, inside a row stride of 128. A load through it reads zero words past its end
    # (OUT_FULL stores the whole tile unclipped), and a store through it drops the words past its
    # end (OUT keeps its 0xff fill there); before the end both equal the input.
    from rocke.helpers.spec import SignatureBuilder

    a_desc = _operand_desc(dtype)
    rows, cols = a_desc.shape
    bound = 64
    td = make_tensor_desc((rows, cols), (cols, 1), dtype)
    b = IRBuilder(f"packed_clip_{name}")
    b.kernel.attrs["max_workgroup_size"] = _WAVE
    src = _param(b, "IN", I8, readonly=True)
    out_full = _param(b, "OUT_FULL", I8, writeonly=True)
    out = _param(b, "OUT", I8, writeonly=True)
    kb = b.param("KB", I32, ge=0, le=cols) if runtime_bound else bound
    tid = b.thread_id_x()
    clipped = make_window(make_tensor_desc((rows, kb), (cols, 1), dtype), (0, 0))
    fragment = load_fragment(
        b, src, clipped, a_desc, tid, packed_runs_aligned=runtime_bound
    )
    store_fragment(b, out_full, make_window(td, (0, 0)), fragment, tid)
    whole = load_fragment(b, src, make_window(td, (0, 0)), a_desc, tid)
    store_fragment(b, out, clipped, whole, tid, packed_runs_aligned=runtime_bound)
    b.ret()
    signature = (
        SignatureBuilder().ptr("IN", "i8").ptr("OUT_FULL", "i8").ptr("OUT", "i8")
    )
    if runtime_bound:
        signature = signature.scalar("KB", "i32")
    signature = signature.build()

    rng = np.random.default_rng(bits + 1)
    patterns = rng.integers(1, 1 << bits, size=(rows, cols))
    data = _packed_bytes(patterns, bits)
    result_full = np.full_like(data, 0xFF)
    result = np.full_like(data, 0xFF)
    _run(
        b.kernel,
        any_gpu,
        signature,
        {"IN": data, "OUT_FULL": result_full, "OUT": result},
        {"KB": bound} if runtime_bound else None,
    )
    row_bytes = cols * bits // 8
    kept = bound * bits // 8
    expected = data.reshape(rows, row_bytes)
    result_full = result_full.reshape(rows, row_bytes)
    result = result.reshape(rows, row_bytes)
    np.testing.assert_array_equal(result_full[:, :kept], expected[:, :kept])
    np.testing.assert_array_equal(result_full[:, kept:], 0)
    np.testing.assert_array_equal(result[:, :kept], expected[:, :kept])
    np.testing.assert_array_equal(result[:, kept:], 0xFF)


# ---- transform_fragment moves storage registers ------------------------------------------------

# A (2, 2, 512) tile whose 64 lanes each hold 2 x 2 x 8 registers: register 16 * i + 8 * j + r holds
# element (i, j, 8 * lane + r). Making j the most significant register axis instead moves registers
# 8-15 to 16-23 and back, whole runs of 8; making the run axis r the middle one splits every run.
_REORDER_TILE = make_tile_desc(
    shape=[2, 2, 8 * _WAVE],
    thread_tile=[2, 2, 8],
    thread_dist=[1, 1, _WAVE],
    wave_size=_WAVE,
)
_RUNS_SWAPPED = _REORDER_TILE.reorder_registers((1, 0, 2))
_RUNS_SPLIT = _REORDER_TILE.reorder_registers((0, 2, 1))


def _filled(b, dtype):
    """A zero-filled `_REORDER_TILE` fragment of `dtype`; a u8 one is the i8 zero reinterpreted."""
    if dtype == U8:
        zero = b.bitcast(b.zero_vec(I8, 32), VectorType(U8, 32))
        return Fragment(_REORDER_TILE, U8, zero)
    fragment = make_fragment(_REORDER_TILE, dtype)
    fill_fragment(b, fragment, 0)
    return fragment


@pytest.mark.parametrize(
    "dtype", [TF32, U8, FP4E2M1, FP6E2M3], ids=["tf32", "u8", "fp4e2m1", "fp6e2m3"]
)
def test_transform_fragment_keeps_the_storage_type(dtype) -> None:
    # The identity transform and, for every dtype whose runs of registers stay whole, the swap of
    # runs return a fragment of the source's storage type: i32 for tf32, u8 for u8, packed words for
    # the sub-byte dtypes.
    b = IRBuilder("transform_storage")
    fragment = _filled(b, dtype)
    targets = [_REORDER_TILE] + ([_RUNS_SWAPPED] if dtype != FP6E2M3 else [])
    for target in targets:
        moved = transform_fragment(b, fragment, target)
        assert (moved.dtype, moved.storage_type) == (dtype, fragment.storage_type)
        assert moved.value.type == fragment.storage_type


@pytest.mark.parametrize(
    "dtype,target,message",
    [
        (
            FP4E2M1,
            _RUNS_SPLIT,
            (
                "transform_fragment cannot move fp4e2m1 registers 0..7 to [0, 2, 4, 6, 8, 10, "
                "12, 14]: fp4e2m1 registers are held packed, so a reorder must move each run of "
                "8 registers (1 i32 word) whole and in order onto another such run -- TODO: not "
                "implemented yet; repacking the bits of a packed fragment"
            ),
        ),
        (
            FP6E2M3,
            _RUNS_SWAPPED,
            (
                "transform_fragment cannot move fp6e2m3 registers 0..15 to [0, 1, 2, 3, 4, 5, 6, "
                "7, 16, 17, 18, 19, 20, 21, 22, 23]: fp6e2m3 registers are held packed, so a "
                "reorder must move each run of 16 registers (3 i32 words) whole and in order onto "
                "another such run -- TODO: not implemented yet; repacking the bits of a packed "
                "fragment"
            ),
        ),
    ],
    ids=["fp4-split-runs", "fp6-half-runs"],
)
def test_a_packed_reorder_inside_a_word_group_is_refused(
    dtype, target, message
) -> None:
    b = IRBuilder("transform_packed_refusal")
    with pytest.raises(NotImplementedError) as excinfo:
        transform_fragment(b, _filled(b, dtype), target)
    assert str(excinfo.value) == message


_TRANSFORMED = [
    ("tf32", TF32, "tf32"),
    ("u8", U8, "i8"),
    ("fp4e2m1", FP4E2M1, "i8"),
]


@pytest.mark.parametrize(
    "name,dtype,carrier", _TRANSFORMED, ids=[t[0] for t in _TRANSFORMED]
)
def test_transform_fragment_round_trips_on_the_gpu(
    name, dtype, carrier, gfx90a_gpu: str
) -> None:
    # The tile is loaded in `_REORDER_TILE`'s layout, transformed to `_RUNS_SWAPPED` (registers
    # 8-15 and 16-23 trade places) and stored in that layout: OUT equals IN only if every storage
    # register moved with its elements. A u8 tile is loaded as i8 and reinterpreted.
    from rocke.helpers.spec import SignatureBuilder

    shape = tuple(_REORDER_TILE.shape)
    load_dtype = I8 if dtype == U8 else dtype
    load_td = make_tensor_desc(shape, (2 * 8 * _WAVE, 8 * _WAVE, 1), load_dtype)
    store_td = make_tensor_desc(shape, (2 * 8 * _WAVE, 8 * _WAVE, 1), dtype)
    elem = {"tf32": TF32, "i8": I8}[carrier]
    b = IRBuilder(f"transform_round_trip_{name}")
    b.kernel.attrs["max_workgroup_size"] = _WAVE
    src = _param(b, "IN", elem, readonly=True)
    out = _param(b, "OUT", U8 if dtype == U8 else elem, writeonly=True)
    tid = b.thread_id_x()
    fragment = load_fragment(
        b, src, make_window(load_td, (0, 0, 0)), _REORDER_TILE, tid
    )
    if dtype == U8:
        fragment = Fragment(
            _REORDER_TILE, U8, b.bitcast(fragment.value, VectorType(U8, 32))
        )
    moved = transform_fragment(b, fragment, _RUNS_SWAPPED)
    store_fragment(b, out, make_window(store_td, (0, 0, 0)), moved, tid)
    b.ret()
    signature = (
        SignatureBuilder()
        .ptr("IN", carrier)
        .ptr("OUT", "u8" if dtype == U8 else carrier)
        .build()
    )

    rng = np.random.default_rng(7)
    count = 2 * 2 * 8 * _WAVE
    if dtype == TF32:
        data = rng.integers(0, 2**32, size=count, dtype=np.uint64).astype(np.uint32)
    elif dtype == U8:
        data = rng.integers(0, 256, size=count, dtype=np.uint16).astype(np.uint8)
    else:
        data = _packed_bytes(rng.integers(0, 16, size=count), 4)
    result = np.zeros_like(data)
    _run(b.kernel, gfx90a_gpu, signature, {"IN": data, "OUT": result})
    np.testing.assert_array_equal(result, data)
