# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A global load_fragment that moves one element per load addresses it as store_fragment does.

When the layer does not emit one wide load per run (a dtype it keeps scalar, or a stride the run
width does not divide) through a window the bound-check rule proves inside its tensor,
``load_fragment`` issues one load per element and leaves merging them to the backend. The backend
vectorizers can merge only loads whose addresses they can relate, so the lane's base index is
computed once and every other element's index is that base plus a compile-time constant
(``add nsw base, C``), exactly the form ``store_fragment`` gives its stores. Rebuilding the full
address per element instead left the backend merging the loads partly or not at all, differently
per LLVM version. A window the rule does not prove inside keeps its vector width instead and masks
each access by its validity (``test_masked_global_access.py``); the copies here guard their block
origins, so the rule proves them.

These tests lower a tile copy (``load_fragment`` then ``store_fragment``) with each engine and
check, in the LLVM IR, that every per-element load reads the base or ``add nsw base, C`` off one
shared base, and that the index each load reads is the element the layout puts in that register,
for every lane. Two edges of that form are checked the same way, loads and stores both: a packed
sub-byte tile over a reversed view, whose constant is a negative number of 32-bit words, and a
tile whose registers lie further apart than an i32 constant reaches, whose far register is
addressed from its own position instead. The reversed view is checked masked as well, where the
address is placed on the 64-bit pointer, with its lanes across the columns and along the reversed
rows: every lane's loads and stores reach exactly the bytes of the elements its registers hold.
Host only: nothing is compiled or launched.
"""

from __future__ import annotations

import numpy as np
import pytest

from rocke.core.ir import F16, FP4E2M1, FP6E2M3, I8, I32, U8, IRBuilder, PtrType
from rocke.core.storage import is_register_packed
from rocke.helpers.tiling import (
    GlobalForm,
    explain_bounds_checks,
    make_tensor_desc,
    make_tile_desc,
    make_window,
)
from rocke.tests.engines import ENGINES, Engine, lower_with_engine
from rocke.tests.llvm_ir import KernelIR

from ._copy_kernels import LANES_PER_ROW, CopyCase, copy_kernel, window_copy_kernel
from ._window_access_bytes import accessed_bytes_per_lane, expected_accessed_bytes

_CASES = [
    # u8 is outside the dtypes the layer moves with wide loads, so its run stays scalar.
    CopyCase("u8_scalar_dtype", U8, run=8),
    # Row stride 257 is odd: no run width divides it, so the f16 run stays scalar.
    CopyCase("f16_odd_row_stride", F16, run=4, row_stride=257),
    # A negative row stride (a reversed view): the later row blocks sit at negative constants.
    CopyCase("u8_reversed_rows", U8, run=8, row_stride=-256),
]


def _lowered(case: CopyCase, engine: Engine) -> KernelIR:
    kernel, _, _ = copy_kernel(case)
    return KernelIR(lower_with_engine(kernel, "gfx942", engine=engine))


def _access_indices(ir: KernelIR, pointer: str) -> list[str]:
    """The i32 element index of every access through the parameter ``pointer``, in IR order."""
    indices = []
    for gep in ir.find("getelementptr"):
        # getelementptr inbounds <type>, ptr <pointer>, i32 <index>
        _, base, index = ir.operands(gep)
        if base == pointer:
            indices.append(index)
    return indices


def _load_indices(ir: KernelIR) -> list[str]:
    """The i32 element index of every load from ``%src``, in IR order (the copy only loads
    through it)."""
    return _access_indices(ir, "%src")


def _expected_indices(case: CopyCase, lanes: np.ndarray) -> list[np.ndarray]:
    """The element index the layout puts in each register, per lane, for the tile at block 0:
    register ``r * run + i`` holds row ``lane_row + lane_rows * r`` and column
    ``lane_column * run + i``."""
    lane_row, lane_column = lanes // LANES_PER_ROW, lanes % LANES_PER_ROW
    return [
        (lane_row + case.lane_rows * repeat) * case.stride
        + lane_column * case.run
        + column_offset
        for repeat in range(case.rows_per_lane)
        for column_offset in range(case.run)
    ]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("case", _CASES, ids=lambda case: case.name)
def test_every_per_element_load_is_one_lane_base_plus_a_constant(
    case: CopyCase, engine: Engine
) -> None:
    ir = _lowered(case, engine)
    indices = _load_indices(ir)
    assert (
        len(indices) == case.rows_per_lane * case.run
    ), "expected one load per element"
    base = indices[0]
    for index in indices[1:]:
        definition = ir.definitions[index]
        assert definition.startswith("add nsw i32 "), definition
        assert ir.operands(index)[0] == base, definition
        assert ir.operands(index)[1].lstrip("-").isdigit(), definition


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("case", _CASES, ids=lambda case: case.name)
def test_every_per_element_load_reads_its_registers_element(
    case: CopyCase, engine: Engine
) -> None:
    ir = _lowered(case, engine)
    lanes = np.arange(case.wave_size)
    inputs = {
        ir.call_named("llvm.amdgcn.workitem.id.x"): lanes,
        ir.call_named("llvm.amdgcn.workgroup.id.x"): 0,
        ir.call_named("llvm.amdgcn.workgroup.id.y"): 0,
    }
    read = [ir.evaluate(index, inputs) for index in _load_indices(ir)]
    for register, (got, want) in enumerate(zip(read, _expected_indices(case, lanes))):
        np.testing.assert_array_equal(got, want, err_msg=f"register {register}")


# A packed tile over a view whose rows run backward: each lane holds one run of `run` elements
# (whole 32-bit word groups) in each of the tile's two rows, so the second row's accesses sit a
# negative number of words from the first's. Three rows at origin 1 put the two-row tile off the
# tile grid and four rows at origin 2 on it; the bound-check rule proves both inside the tensor,
# and the accesses take the one-index form. Three rows at origin 2 put the tile's second row past
# the tensor: every access is masked, its address placed on the 64-bit pointer.
_REVERSED_VIEW_PLACEMENTS = {
    "off_the_tile_grid": (3, 1, GlobalForm.INDEX32),
    "on_the_tile_grid": (4, 2, GlobalForm.INDEX32),
    "masked": (3, 2, GlobalForm.MASKED),
}


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("placement", list(_REVERSED_VIEW_PLACEMENTS))
@pytest.mark.parametrize("dtype,run", [(FP4E2M1, 8), (FP6E2M3, 16)], ids=["fp4", "fp6"])
def test_a_packed_reversed_view_addresses_each_run_by_whole_words(
    dtype, run, placement, engine: Engine
) -> None:
    rows, origin_row, form = _REVERSED_VIEW_PLACEMENTS[placement]
    tile = make_tile_desc(
        shape=[2, 64 * run],
        thread_tile=[1, run],
        thread_dist=[1, 64],
        block_repeat=[2, 1],
        wave_size=64,
    )
    tensor = make_tensor_desc((rows, 64 * run), (-64 * run, 1), dtype)
    _check_reversed_view_copy(
        f"packed_reversed_{dtype.name}", tile, tensor, origin_row, form, engine
    )


# A masked reversed view whose lanes run along its reversed rows: lane l copies row 1 + l, and row
# 64 lies past the 64 rows. The per-lane part of the row times the negative row stride would be
# negative, so the address reflects it; each lane still reaches exactly its own row's bytes.
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "dtype,run", [(FP4E2M1, 8), (FP6E2M3, 16), (U8, 8)], ids=["fp4", "fp6", "u8"]
)
def test_a_masked_reversed_view_with_lanes_along_its_reversed_rows_reaches_each_lanes_row(
    dtype, run, engine: Engine
) -> None:
    tile = make_tile_desc(
        shape=[64, run], thread_tile=[1, run], thread_dist=[64, 1], wave_size=64
    )
    tensor = make_tensor_desc((64, run), (-run, 1), dtype)
    _check_reversed_view_copy(
        f"lanes_along_reversed_rows_{dtype.name}",
        tile,
        tensor,
        1,
        GlobalForm.MASKED,
        engine,
    )


def _check_reversed_view_copy(
    name, tile, tensor, origin_row, form, engine: Engine
) -> None:
    """Copy `tile` of the reversed `tensor` at row `origin_row` (column 0) and require the form
    the bound-check rule gives the window, and that every lane's loads and stores reach exactly
    the bytes of the elements its registers hold."""
    window = make_window(tensor, (origin_row, 0))
    b = IRBuilder(f"{name}_plan")
    plan = explain_bounds_checks(b, b.param("P", PtrType(I8, "global")), window, tile)
    assert plan.form is form
    element_type = I32 if is_register_packed(tensor.dtype.name) else tensor.dtype
    kernel = window_copy_kernel(name, tile, tensor, (origin_row, 0), element_type)
    ir = KernelIR(lower_with_engine(kernel, "gfx950", engine=engine))
    for pointer, access_elements in (
        ("%src", plan.vector_width),
        ("%dst", plan.store_width),
    ):
        np.testing.assert_array_equal(
            accessed_bytes_per_lane(ir, pointer, 64),
            expected_accessed_bytes(tile, window, access_elements, 64),
            err_msg=pointer,
        )


# Rows 2**31 elements apart, and in the 2x2 tile rows 2**30 apart and columns 2**30 + 1 (so no
# two positions reach one element, which a store through the view would race on): the tile at row
# 1 spans element indices -2**31 to 1, all inside i32, but its last register lies 2**31 + 1
# elements past its first, which no i32 constant holds. Every lane holds the whole 2x2 tile (64
# lanes broadcast).
@pytest.mark.parametrize("engine", ENGINES)
def test_a_register_beyond_i32_reach_of_the_base_is_addressed_from_its_position(
    engine: Engine,
) -> None:
    tile = make_tile_desc(
        shape=[1, 2, 2],
        thread_tile=[1, 2, 2],
        thread_dist=[1, 1, 1],
        thread_broadcast=64,
        wave_size=64,
    )
    tensor = make_tensor_desc((2, 2, 2), (-(2**31), 2**30, 2**30 + 1), U8)
    kernel = window_copy_kernel("far_registers", tile, tensor, (1, 0, 0), U8)
    ir = KernelIR(lower_with_engine(kernel, "gfx942", engine=engine))
    expected = [
        -(2**31) + row * 2**30 + column * (2**30 + 1)
        for row in range(2)
        for column in range(2)
    ]
    inputs = {ir.call_named("llvm.amdgcn.workitem.id.x"): np.arange(64)}
    for pointer in ("%src", "%dst"):
        indices = _access_indices(ir, pointer)
        # evaluate fails on an nsw step whose operands or result leave the i32 range.
        assert [
            int(ir.evaluate(index, inputs)) for index in indices
        ] == expected, pointer
