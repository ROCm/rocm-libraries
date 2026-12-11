# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Element types of descriptor params, and their host encoding with NumPy (bf16 = RNE on the f32 bits)."""
import re

import numpy as np

_NP = {
    "f16": np.float16,
    "f32": np.float32,
    "f64": np.float64,
    "i8": np.int8,
    "i16": np.int16,
    "i32": np.int32,
    "i64": np.int64,
    "u8": np.uint8,
    "u16": np.uint16,
    "u32": np.uint32,
    "u64": np.uint64,
    "bf16": np.uint16,
}
FLOATS = ("f16", "bf16", "f32", "f64")


def pointee(type_str):
    """'ptr<f16,global>' -> 'f16'; None for a by-value param."""
    m = re.match(r"ptr<\s*([^,>]+)\s*(?:,[^>]*)?>", type_str)
    return m.group(1).strip() if m else None


def itemsize(t):
    return np.dtype(_NP[t]).itemsize


def encode(values, t):
    """float64/int array -> storage bytes of element type t (bf16: round to nearest even)."""
    if t == "bf16":
        f = np.ascontiguousarray(values, dtype=np.float32)
        bits = f.view(np.uint32)
        out = ((bits + np.uint32(0x7FFF) + ((bits >> 16) & np.uint32(1))) >> 16).astype(
            np.uint16
        )
        nan = np.isnan(f)
        out[nan] = 0x7FC0
        return out.tobytes()
    return np.ascontiguousarray(values, dtype=_NP[t]).tobytes()


def decode(raw, t, shape=None):
    """storage bytes -> float64 (floats) or int64 array."""
    if t == "bf16":
        a = (
            (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16)
            .view(np.float32)
            .astype(np.float64)
        )
    elif t in FLOATS:
        a = np.frombuffer(raw, dtype=_NP[t]).astype(np.float64)
    else:
        a = np.frombuffer(raw, dtype=_NP[t]).astype(np.int64)
    return a.reshape(shape) if shape is not None else a


def round_to(values, t):
    """The values as stored in type t, back as float64 (what the kernel actually reads)."""
    return decode(encode(values, t), t, np.shape(values))
