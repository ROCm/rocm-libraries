# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host <-> device buffers for the gfx1151 attention dispatch tests, without torch."""

from __future__ import annotations

import ctypes
import dataclasses

import numpy as np


def _host_bytes(array):
    if not array.flags.c_contiguous:
        raise ValueError("GPU input storage must be contiguous")
    # ml_dtypes scalars do not expose a ctypes-compatible buffer format.
    # A byte view preserves the exact BF16/FP8 storage without conversion.
    return (ctypes.c_ubyte * array.nbytes).from_buffer(array.reshape(-1).view(np.uint8))


class DeviceBuffers:
    def __init__(self, rt, inputs):
        self.rt = rt
        self.arrays = {}
        self.ptrs = {}
        try:
            for field in dataclasses.fields(inputs):
                value = getattr(inputs, field.name)
                if value is not None:
                    self.add(field.name, np.ascontiguousarray(value))
            self.add("rocke_out", np.full_like(inputs.q, np.nan))
        except BaseException:
            self.close()
            raise

    def add(self, name, array):
        ptr = self.rt.alloc(array.nbytes)
        self.ptrs[name] = ptr
        self.arrays[name] = array
        if array.nbytes:  # newer HIP rejects zero-byte copies to a null allocation
            self.rt.memcpy_h2d(ptr, _host_bytes(array), array.nbytes)

    def read_output(self, name):
        array = self.arrays[name]
        if array.nbytes:
            self.rt.memcpy_d2h(_host_bytes(array), self.ptrs[name], array.nbytes)
        return array.astype(np.float32)

    def close(self):
        self.rt.sync()
        for ptr in self.ptrs.values():
            self.rt.free(ptr)
        self.ptrs.clear()
