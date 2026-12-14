# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Whether a strided view of one tensor can address the same element twice.

The one home of the sorted-strides proof that a view does not overlap itself,
which the dense forward stride admission
(``kernels.common._attention_dense_strides``) and the backward's output check
(``kernels.common.attention_bwd_plan``) both ask. Standard library only, so the
provider build can import it.
"""

from __future__ import annotations

from collections.abc import Sequence

__all__ = ["sorted_strides_prove_disjoint"]


def sorted_strides_prove_disjoint(dims: Sequence[int], strides: Sequence[int]) -> bool:
    """Whether the strides prove that no two index tuples of the view with
    extents ``dims`` share an element: walking the axes of extent > 1 by
    increasing stride, each stride clears the span of the axes before it.

    The test is sufficient, not exact: ``True`` proves the view disjoint, while
    ``False`` also covers views that only interleave (rows of one axis placed
    between the rows of another without sharing an element), which a caller
    either declines conservatively or checks exactly.
    """
    span = 1
    for stride, extent in sorted((s, n) for n, s in zip(dims, strides) if n > 1):
        if stride < span:
            return False
        span += (extent - 1) * stride
    return True
