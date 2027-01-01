# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Shared test helper: the bytes a tile's global accesses through a window reach, per lane.

:func:`expected_accessed_bytes` derives them from the tile's layout and the golden address
(``tensor_transforms.address_of``); :func:`accessed_bytes_per_lane` reads them from a lowered
kernel (:meth:`rocke.tests.llvm_ir.KernelIR.accessed_bytes`), whatever form the verbs gave the
accesses -- one 32-bit element index, or an address placed on the 64-bit pointer, masked or not.
A test compares the two, so each lane's loads and stores, in order, reach exactly the bytes of the
elements its registers hold.
"""

from __future__ import annotations

import numpy as np

from rocke.core.storage import elements_to_storage, offset_to_storage
from rocke.helpers.mma_io import storage_unit_bytes
from rocke.helpers.tiling import TensorWindow, TileDesc
from rocke.helpers.tiling.emit import emit_tensor_coordinates
from rocke.helpers.tiling.lds_conflict import NumBuilder
from rocke.helpers.tiling.tensor_transforms import address_of
from rocke.tests.llvm_ir import KernelIR

__all__ = ["accessed_bytes_per_lane", "expected_accessed_bytes"]


def expected_accessed_bytes(
    tile: TileDesc, window: TensorWindow, access_elements: int, lanes: int
) -> np.ndarray:
    """Per lane (one row each, ``lanes`` rows), the bytes from the window's tensor pointer that
    the accesses of ``access_elements`` registers each reach, in register order: an access starts
    at the storage unit of its first register's element -- the golden ``address_of``, in elements,
    turned into units by ``offset_to_storage`` -- and covers the units of ``access_elements``
    elements."""
    tensor = window.tensor
    dtype = tensor.dtype.name
    unit_bytes = storage_unit_bytes(tensor.dtype)
    access_bytes = np.arange(elements_to_storage(dtype, access_elements) * unit_bytes)
    lead = tensor.rank - len(tile.shape)
    accesses = []
    for register in range(0, tile.register_count, access_elements):
        starts = []
        for lane in range(lanes):
            coords = emit_tensor_coordinates(
                NumBuilder(lane), tile.layout, lane, register
            )
            position = tuple(window.origin[:lead]) + tuple(
                origin + coord for origin, coord in zip(window.origin[lead:], coords)
            )
            element = address_of(tensor, position)
            starts.append(offset_to_storage(dtype, element) * unit_bytes)
        accesses.append(np.array(starts)[:, None] + access_bytes)
    return np.concatenate(accesses, axis=1)


def accessed_bytes_per_lane(ir: KernelIR, param: str, lanes: int) -> np.ndarray:
    """Per lane (one row each, ``lanes`` rows, the work-item id of lane ``i`` being ``i``), the
    bytes from the pointer parameter ``param`` that the global loads and stores through it reach,
    in IR order (:meth:`~rocke.tests.llvm_ir.KernelIR.accessed_bytes`)."""
    inputs = {ir.call_named("llvm.amdgcn.workitem.id.x"): np.arange(lanes)}
    return np.concatenate(
        [
            np.broadcast_to(reached, (lanes, reached.shape[-1]))
            for reached in ir.accessed_bytes(param, inputs)
        ],
        axis=1,
    )
