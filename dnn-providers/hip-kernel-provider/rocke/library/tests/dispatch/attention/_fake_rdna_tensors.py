# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A fake torch tensor for the gfx1151 binding tests (host metadata only).

``FakeTensor`` carries what ``_rdna_validate_and_collect`` reads from a torch
tensor: ``shape``, ``stride()``, ``dtype``, ``device`` and ``data_ptr()``. The
shape and strides are stored as given, fractional entries included.
"""

from __future__ import annotations

from types import SimpleNamespace


class FakeTensor:
    """``stride`` defaults to the packed row-major strides of ``shape``."""

    def __init__(self, shape, stride=None, dtype="torch.float16", ptr=0):
        self.shape = tuple(shape)
        if stride is None:
            stride, running = [], 1
            for extent in reversed(self.shape):
                stride.append(running)
                running *= extent
            stride = tuple(reversed(stride))
        self._stride = tuple(stride)
        self.dtype = dtype
        self.device = SimpleNamespace(type="cuda")
        self._ptr = ptr

    def stride(self, axis=None):
        return self._stride if axis is None else self._stride[axis]

    def data_ptr(self):
        return self._ptr
