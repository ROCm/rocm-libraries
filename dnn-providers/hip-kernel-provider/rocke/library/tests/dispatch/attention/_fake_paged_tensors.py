# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host-only device arrays for the explicit paged binding tests.

``stand_in`` makes a :class:`rocke.tests.host_arrays.HostArray` with the layout
knobs these tests vary; ``paged_arrays`` is a valid paged decode set for the
1024-token, 32/8-head, d128 request.
"""

from __future__ import annotations

from rocke.tests.host_arrays import HostArray


def stand_in(
    shape,
    dtype,
    values=None,
    *,
    device=0,
    contiguous=True,
    strides=None,
    backed_elements=None,
):
    """A host-only stand-in for a device array of rocKE element type ``dtype``.
    ``contiguous=False`` without ``strides`` pads the outer axis (a strided
    view); ``backed_elements`` sets the allocation instead of what the strides
    reach."""
    if strides is None and not contiguous:
        dense = HostArray(shape, dtype).info().strides
        strides = (dense[0] * 2, *dense[1:])
    return HostArray(
        shape,
        dtype,
        values=values,
        strides=strides,
        device=device,
        backed_elements=backed_elements,
    )


def paged_arrays(*, num_blocks=64):
    return {
        "q": stand_in((1024, 32, 128), "bf16"),
        "out": stand_in((1024, 32, 128), "bf16"),
        "k": stand_in((num_blocks, 16, 8, 128), "bf16"),
        "v": stand_in((num_blocks, 16, 8, 128), "bf16"),
        "cu_seqlens_q": stand_in((2,), "i32", [0, 1024]),
        "seqused_k": stand_in((1,), "i32", [1024]),
        "block_table": stand_in((1, 64), "i32", [list(range(64))]),
    }
