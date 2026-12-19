# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Independent bit-stream fixtures for matrices and scales, and register packing.

The C++ engine's register packing answers through the ``rocke_storage`` test
binary (``ROCKE_STORAGE_TEST``); the native tests require its answers and its
refusal texts to equal ``core/storage.py``'s.
"""

import os
import re
import subprocess

import pytest
from rocke.core.ir import BF8E5M2, BF16, F16, F32, FP8E4M3, IRBuilder, PtrType
from rocke.core.ir_serialize import serialize
from rocke.core.lower_llvm import _lower_kernel_to_llvm_python
from rocke.helpers.attention import dequant_bf8x8_to_dtype, dequant_fp8x8_to_dtype
from rocke.helpers.quant import quant_ir_type, quantize_prescaled_f32
from rocke.core.arch.wmma_scale import ScalePacking, scaled_matrix_layout
from rocke.core.storage import (
    REGISTER_BITS,
    BitPacking,
    FragmentPacking,
    element_bytes,
    elements_to_storage,
    is_register_packed,
    offset_to_storage,
    packed_word_range,
    register_packing,
    storage_dtype,
    storage_group,
    storage_to_elements,
)


@pytest.mark.parametrize("bits", [4, 6, 8, 16, 32, 64])
@pytest.mark.parametrize("offset", [0, 1, 7, 9])
def test_dense_patterns_against_integer_oracle(bits, offset):
    patterns = list(range(1 << bits)) if bits <= 8 else [0, 1, (1 << bits) - 1, 0x1234]
    packing = BitPacking(bits)
    encoded = packing.pack(patterns, bit_offset=offset)
    expected = sum(v << (offset + i * bits) for i, v in enumerate(patterns))
    assert int.from_bytes(encoded, "little") == expected
    assert packing.unpack(encoded, len(patterns), bit_offset=offset) == patterns
    with pytest.raises(ValueError, match="too small"):
        packing.unpack(encoded[:-1], len(patterns), bit_offset=offset)


def test_fp6_crosses_words_without_per_word_padding():
    packing = BitPacking(6)
    assert packing.pack([], bit_offset=7) == b""
    assert packing.group(8) == (4, 3)
    assert packing.group(32) == (16, 3)
    patterns = [0] * 16
    patterns[5] = patterns[10] = 63
    # slot 5 occupies bits 30..35; slot 10 occupies bits 60..65.
    expected = (0xC0000000, 0xF000000F, 0x00000003)
    assert FragmentPacking(packing, 16, 32, 3).pack(patterns) == expected
    assert BitPacking(6, 8).pack(patterns) == bytes(patterns)
    assert packing.pack([1, 2, 3, 4]) == bytes([0x81, 0x30, 0x10])


@pytest.mark.parametrize(
    "dtype,live", [("fp8", 16), ("fp6", 12), ("bf6", 12), ("fp4", 8)]
)
def test_matrix_payload_and_padding(dtype, live):
    layout = scaled_matrix_layout(dtype, 16)
    assert layout.fragment.count == 64
    assert layout.fragment.live_carriers == live
    assert layout.fragment.padding_bits == (16 - live) * 32
    patterns = [(1 << layout.fragment.packing.element_bits) - 1] * 64
    assert layout.fragment.pack(patterns) == (0xFFFFFFFF,) * live + (0,) * (16 - live)
    for lane in range(32):
        coords = [layout.coord(lane, slot) for slot in range(64)]
        assert all(row == lane % 16 and 0 <= k < 128 for row, k in coords)
        other = {layout.coord(lane ^ 16, slot)[1] for slot in range(64)}
        assert {k for _, k in coords}.isdisjoint(other)
        assert {k for _, k in coords} | other == set(range(128))


@pytest.mark.parametrize(
    "count,block_k,word",
    [(1, 32, 0x01), (2, 32, 0x0201), (4, 32, 0x04030201), (8, 16, 0x0807060504030201)],
)
def test_scales_use_common_bit_packing(count, block_k, word):
    scales = ScalePacking(count, block_k)
    assert scales.block_k == block_k
    assert scales.fragment.pack(list(range(1, count + 1))) == (word,)
    assert scales.packing == BitPacking(8)
    assert scales.word_bits == count * 8
    assert scales.fragment.carrier_bits == count * 8


@pytest.mark.parametrize(
    "count,block_k", [(0, 32), (-1, 32), (3, 32), (16, 32), (4.0, 32), (4, 0)]
)
def test_invalid_scale_packing(count, block_k):
    with pytest.raises(ValueError):
        ScalePacking(count, block_k)


def test_invalid_packing_and_overflow():
    for bits, slots in [(0, None), (65, None), (6, 4)]:
        with pytest.raises(ValueError):
            BitPacking(bits, slots)
    with pytest.raises(ValueError, match="capacity"):
        FragmentPacking(BitPacking(6), 16, 32, 2)
    with pytest.raises(ValueError, match="uint64"):
        BitPacking(6).byte_size(1 << 63)
    with pytest.raises(ValueError, match="fit"):
        BitPacking(6).pack([64])


_PACKED = [
    ("fp4e2m1", 32, 4),
    ("fp6e2m3", 32, 6),
    ("fp6e3m2", 16, 3),
    ("i4", 16, 2),
    ("u4", 8, 1),
]
_NOT_PACKED = ["fp8e4m3", "i8", "fp16", "bf16", "fp32", "fp64"]
_WORD_RANGES = [
    ("fp4e2m1", 32, 32, range(4, 8)),
    ("fp6e2m3", 32, 32, range(6, 12)),
    ("fp6e2m3", 16, 16, range(3, 6)),
    ("i4", 0, 8, range(1)),
]
_FRAGMENT_OVERRUNS = [
    (-8, 8, "^start must be at least 0, got -8$"),
    (8, 0, "^length must be at least 1, got 0$"),
    (56, 16, "^elements \\[56, 72\\) run past the fragment's 64 elements$"),
]


@pytest.mark.parametrize(("dtype", "count", "registers"), _PACKED)
def test_sub_byte_elements_pack_densely_into_whole_registers(dtype, count, registers):
    packing = register_packing(dtype, count)
    assert packing.carrier_bits == 32
    assert packing.carrier_count == registers
    assert packing.padding_bits == 0


@pytest.mark.parametrize("dtype", _NOT_PACKED)
def test_byte_or_wider_elements_are_not_packed(dtype):
    assert register_packing(dtype, 8) is None


@pytest.mark.parametrize("dtype", [dtype for dtype, _count, _registers in _PACKED])
def test_sub_byte_dtypes_are_register_packed(dtype):
    assert is_register_packed(dtype)


@pytest.mark.parametrize("dtype", _NOT_PACKED)
def test_byte_or_wider_dtypes_are_not_register_packed(dtype):
    assert not is_register_packed(dtype)


@pytest.mark.parametrize(
    ("dtype", "group"),
    [("fp4e2m1", (8, 1)), ("i4", (8, 1)), ("fp6e2m3", (16, 3)), ("fp6e3m2", (16, 3))],
)
def test_a_packed_storage_group_is_the_fewest_elements_filling_whole_registers(
    dtype, group
):
    elements, registers = storage_group(dtype)
    assert (elements, registers) == group
    # The group's elements fill exactly its registers, with no bits to spare.
    packing = register_packing(dtype, elements)
    assert packing.carrier_count == registers
    assert packing.carrier_bits == REGISTER_BITS
    assert packing.padding_bits == 0


@pytest.mark.parametrize("dtype", _NOT_PACKED + ["tf32", "e8m0"])
def test_a_dtype_held_one_to_one_has_a_storage_group_of_one(dtype):
    assert storage_group(dtype) == (1, 1)


@pytest.mark.parametrize(
    ("dtype", "storage"),
    [
        ("fp4e2m1", "i32"),
        ("fp6e3m2", "i32"),
        ("i4", "i32"),
        ("u4", "i32"),
        ("tf32", "i32"),
        ("e8m0", "i8"),
        ("e5m3", "i8"),
        ("fp8e4m3", "fp8e4m3"),
        ("i8", "i8"),
        ("fp16", "fp16"),
        ("bf16", "bf16"),
        ("fp32", "fp32"),
        ("fp64", "fp64"),
    ],
)
def test_storage_dtype_is_the_one_rule_for_registers_and_lds(dtype, storage):
    assert storage_dtype(dtype) == storage


def test_a_predicate_has_no_storage_dtype():
    with pytest.raises(ValueError, match="^i1 is a predicate, not register data$"):
        storage_dtype("i1")


@pytest.mark.parametrize(
    ("dtype", "elements", "storage"),
    [
        ("fp4e2m1", 512, 64),
        ("fp6e2m3", 32, 6),
        ("fp6e2m3", 17, 4),  # a partly filled last word counts
        ("fp6e2m3", 0, 0),
        ("tf32", 8, 8),
        ("fp16", 496, 496),
    ],
)
def test_elements_to_storage_counts_the_storage_elements_that_hold_them(
    dtype, elements, storage
):
    assert elements_to_storage(dtype, elements) == storage


@pytest.mark.parametrize(
    ("dtype", "storage", "elements"),
    [("fp4e2m1", 4, 32), ("fp6e2m3", 3, 16), ("fp6e2m3", 6, 32), ("i8", 16, 16)],
)
def test_storage_to_elements_inverts_whole_groups(dtype, storage, elements):
    assert storage_to_elements(dtype, storage) == elements
    assert elements_to_storage(dtype, elements) == storage


@pytest.mark.parametrize(
    ("dtype", "offset", "storage"),
    [
        ("fp4e2m1", 64, 8),
        ("fp4e2m1", -64, -8),  # a reversed view's stride moves back by whole words
        ("fp6e2m3", -32, -6),
        ("fp6e2m3", 0, 0),
        ("tf32", -8, -8),
        ("fp16", -496, -496),
    ],
)
def test_offset_to_storage_moves_by_whole_storage_elements_either_way(
    dtype, offset, storage
):
    assert offset_to_storage(dtype, offset) == storage


@pytest.mark.parametrize("offset", [4, -4, 17])
def test_offset_to_storage_refuses_an_offset_that_splits_a_group(offset):
    message = (
        f"offset_to_storage failed - offset={offset} fp4e2m1 elements, expected a multiple "
        "of 8: a packed offset moves by whole groups of 32-bit words"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        offset_to_storage("fp4e2m1", offset)


@pytest.mark.parametrize("offset", [8.0, True])
def test_offset_to_storage_refuses_an_offset_that_is_not_an_integer(offset):
    with pytest.raises(TypeError, match=f"^offset must be an integer, got {offset!r}$"):
        offset_to_storage("fp4e2m1", offset)


@pytest.mark.parametrize(
    ("convert", "message"),
    [
        (elements_to_storage, "^element count must be at least 0, got -1$"),
        (storage_to_elements, "^storage element count must be at least 0, got -1$"),
    ],
)
def test_unit_conversions_refuse_a_negative_count(convert, message):
    with pytest.raises(ValueError, match=message):
        convert("fp4e2m1", -1)


@pytest.mark.parametrize(
    ("dtype", "size"), [("fp64", 8), ("fp16", 2), ("fp8e4m3", 1), ("e8m0", 1)]
)
def test_element_bytes_is_the_byte_width_of_a_dtype(dtype, size):
    assert element_bytes(dtype) == size


def test_a_sub_byte_dtype_has_no_byte_width():
    message = (
        "element_bytes failed - dtype='fp4e2m1' is 4 bits, expected a whole number of "
        "bytes; a sub-byte dtype is addressed in the 32-bit words of its storage_dtype"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        element_bytes("fp4e2m1")


def test_register_packing_lays_out_bits_like_a_hand_built_fragment():
    patterns = [(3 * i + 1) % 64 for i in range(16)]
    by_hand = FragmentPacking(BitPacking(6), 16, 32, 3)
    assert register_packing("fp6e2m3", 16).pack(patterns) == by_hand.pack(patterns)


def test_a_payload_that_leaves_a_register_partly_filled_raises():
    message = (
        "3 fp6e2m3 elements occupy 18 bits, not a whole number of 32-bit registers "
        "-- packed operands must fill whole registers"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        register_packing("fp6e2m3", 3)


@pytest.mark.parametrize("count", [2.0, True])
def test_register_packing_needs_an_integer_count(count):
    with pytest.raises(TypeError, match="^element count must be an integer"):
        register_packing("fp4e2m1", count)


@pytest.mark.parametrize("count", [0, -4])
def test_register_packing_needs_a_positive_count(count):
    with pytest.raises(ValueError, match="^element count must be at least 1"):
        register_packing("fp4e2m1", count)


def test_a_predicate_is_not_register_data():
    with pytest.raises(ValueError, match="^i1 is a predicate, not register data$"):
        register_packing("i1", 32)
    with pytest.raises(ValueError, match="^i1 is a predicate, not register data$"):
        is_register_packed("i1")


@pytest.mark.parametrize(("dtype", "start", "length", "words"), _WORD_RANGES)
def test_an_element_range_maps_to_the_registers_that_hold_it(
    dtype, start, length, words
):
    assert packed_word_range(register_packing(dtype, 64), start, length) == words


def test_an_element_range_off_a_register_boundary_raises():
    message = (
        "elements [3, 35) of a fragment packed at 4 bits per element do not start "
        "and end on a register boundary (32 bits) -- start and length must be "
        "multiples of 8 elements"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        packed_word_range(register_packing("fp4e2m1", 64), 3, 32)


@pytest.mark.parametrize(("start", "length", "message"), _FRAGMENT_OVERRUNS)
def test_an_element_range_must_lie_inside_the_fragment(start, length, message):
    with pytest.raises(ValueError, match=message):
        packed_word_range(register_packing("fp4e2m1", 64), start, length)


@pytest.mark.parametrize(("start", "length"), [(True, 8), (8.0, 8), (0, 8.0)])
def test_an_element_range_needs_integer_ends(start, length):
    with pytest.raises(TypeError, match="must be an integer"):
        packed_word_range(register_packing("fp4e2m1", 64), start, length)


def test_the_boundary_error_names_the_step_for_fp6():
    with pytest.raises(ValueError, match="multiples of 16 elements$"):
        packed_word_range(register_packing("fp6e2m3", 64), 8, 16)


def _native(*arguments: str) -> str:
    """One answer of the ``rocke_storage`` binary, or skip when it is not built."""
    executable = os.environ.get("ROCKE_STORAGE_TEST")
    if not executable:
        pytest.skip("set ROCKE_STORAGE_TEST to the built native storage test")
    return subprocess.run(
        [executable, *arguments], check=True, capture_output=True, text=True
    ).stdout.rstrip("\n")


def _python_register_packing(dtype: str, count: int) -> str:
    """The twin of ``rocke_storage --register-packing``."""
    try:
        packing = register_packing(dtype, count)
    except ValueError as error:
        return f"error: {error}"
    if packing is None:
        return "none"
    return (
        f"element_bits={packing.packing.element_bits} "
        f"slot_bits={packing.packing.slot_bits} count={packing.count} "
        f"carrier_bits={packing.carrier_bits} carrier_count={packing.carrier_count}"
    )


def _python_packed_word_range(dtype: str, count: int, start: int, length: int) -> str:
    """The twin of ``rocke_storage --packed-word-range``."""
    try:
        words = packed_word_range(register_packing(dtype, count), start, length)
    except ValueError as error:
        return f"error: {error}"
    return f"{words.start} {words.stop}"


@pytest.mark.parametrize(
    ("dtype", "count"),
    [(dtype, count) for dtype, count, _ in _PACKED]
    + [(dtype, 8) for dtype in _NOT_PACKED]
    + [
        ("fp6e2m3", 3),
        ("fp4e2m1", 0),
        ("fp4e2m1", -4),
        ("i1", 32),
        ("custom_format", 8),
    ],
)
def test_native_register_packing_matches(dtype, count):
    native = _native("--register-packing", dtype, str(count))
    assert native == _python_register_packing(dtype, count)


@pytest.mark.parametrize(
    ("dtype", "start", "length"),
    [(dtype, start, length) for dtype, start, length, _ in _WORD_RANGES]
    + [("fp4e2m1", start, length) for start, length, _ in _FRAGMENT_OVERRUNS]
    + [("fp4e2m1", 3, 32), ("fp6e2m3", 8, 16)],
)
def test_native_packed_word_range_matches(dtype, start, length):
    native = _native("--packed-word-range", dtype, "64", str(start), str(length))
    assert native == _python_packed_word_range(dtype, 64, start, length)


def _quantize_prescaled_kernel(qdtype: str, arch: str):
    """Y[lane] = quantize_prescaled_f32(X[lane], qdtype, arch): the twin of
    ``rocke_storage --quantize-prescaled``."""
    b = IRBuilder("quantize_prescaled")
    x = b.param("X", PtrType(F32, "global"))
    y = b.param("Y", PtrType(quant_ir_type(qdtype), "global"))
    lane = b.thread_id_x()
    value = b.global_load_f32(x, lane)
    b.global_store(
        y, lane, quantize_prescaled_f32(b, value, qdtype=qdtype, arch=arch), align=1
    )
    b.ret()
    return b.kernel


def _dequant_x8_kernel(kind: str, dtype: str, arch: str):
    """Y[lane] = dequant_{fp8,bf8}x8_to_dtype(X[lane], scale, dtype): the twin
    of ``rocke_storage --dequant-x8``."""
    source = BF8E5M2 if kind == "bf8" else FP8E4M3
    out = BF16 if dtype == "bf16" else F16
    dequant = dequant_bf8x8_to_dtype if kind == "bf8" else dequant_fp8x8_to_dtype
    b = IRBuilder("dequant_x8")
    x = b.param("X", PtrType(source, "global"))
    scale = b.param("scale", F32)
    y = b.param("Y", PtrType(out, "global"))
    lane = b.thread_id_x()
    vec = b.global_load_vN(x, lane, source, 8)
    b.global_store_vN(y, lane, dequant(b, vec, scale, out), 8)
    b.ret()
    return b.kernel


def _python_text(kernel, arch: str, route: str) -> str:
    """The Python engine's serialized IR or llvm23 lowering of ``kernel``."""
    if route == "ir":
        return serialize(kernel).rstrip("\n")
    return _lower_kernel_to_llvm_python(kernel, arch=arch, llvm_flavor="llvm23").rstrip(
        "\n"
    )


@pytest.mark.parametrize("route", ["ir", "llvm"])
@pytest.mark.parametrize("arch", ["gfx942", "gfx950", "gfx1250"])
@pytest.mark.parametrize("qdtype", ["fp8e4m3", "bf8e5m2", "i8"])
def test_native_quantize_prescaled_f32_matches(qdtype, arch, route):
    """The C++ engine's rocke_b_quantize_prescaled_f32 builds the same kernel
    as quantize_prescaled_f32, and it lowers to the same LLVM."""
    native = _native("--quantize-prescaled", qdtype, arch, route)
    assert native == _python_text(_quantize_prescaled_kernel(qdtype, arch), arch, route)


@pytest.mark.parametrize("route", ["ir", "llvm"])
@pytest.mark.parametrize("arch", ["gfx942", "gfx950", "gfx1250"])
@pytest.mark.parametrize("dtype", ["bf16", "f16"])
@pytest.mark.parametrize("kind", ["fp8", "bf8"])
def test_native_dequant_x8_to_dtype_matches(kind, dtype, arch, route):
    """rocke_dequant_{fp8,bf8}x8_to_dtype build the same kernel as their Python
    twins, and it lowers to the same LLVM."""
    native = _native("--dequant-x8", kind, dtype, arch, route)
    assert native == _python_text(_dequant_x8_kernel(kind, dtype, arch), arch, route)
