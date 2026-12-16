# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Byte spans of device memory and the one test of whether two of them meet.

A span is a ``[start, end)`` pair of byte addresses, such as
:meth:`rocke.runtime.device_array.ArrayInfo.byte_span` gives. Standard library
only, so a host check that may not import numpy (a ``kernels`` module the
provider build imports) can use it too.
"""

from __future__ import annotations

__all__ = ["ByteSpan", "byte_spans_overlap"]

#: ``[start, end)`` byte addresses; ``end == start`` is an empty span.
ByteSpan = tuple[int, int]


def byte_spans_overlap(first: ByteSpan, second: ByteSpan) -> bool:
    """Whether the spans ``first`` and ``second`` share a byte. An empty span
    shares none, even one that lies inside the other: it names no byte."""
    (start, end), (other_start, other_end) = first, second
    if start >= end or other_start >= other_end:
        return False
    return start < other_end and other_start < end
