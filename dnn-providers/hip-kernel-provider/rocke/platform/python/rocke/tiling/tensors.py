# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Global tensor atoms of the attention kernels (AICK-3607, F8 step 8).

`HeadMatrix` is a `[batch, seq, heads, dim]` tensor whose extents (`batch`, `seq`, `heads`) are kernel
parameters. A token is one `[heads, dim]` row; `token_stride` is `heads * dim` elements. The atom gives the
element offsets of a head, of a token row, and the byte size of the tensor for a buffer resource. It holds
index arithmetic only: no decision, no instruction-level fact.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["HeadMatrix"]


@dataclass(frozen=True)
class HeadMatrix:
    """A `[batch, seq, heads, dim]` global tensor of `dtype`; extents are IR values at the use."""

    dim: int
    dtype: Any

    @property
    def elem_bytes(self) -> int:
        from ..core.ir import type_bytes

        return type_bytes(self.dtype)

    def token_stride(self, b: Any, heads: Any) -> Any:
        """Elements between two tokens: `heads * dim`."""
        return b.mul(heads, b.const_i32(self.dim))

    def head_base(
        self, b: Any, batch: Any, seq: Any, head: Any, token_stride: Any
    ) -> Any:
        """Element offset of `(batch, token 0, head)`."""
        return b.add(
            b.mul(b.mul(batch, seq), token_stride), b.mul(head, b.const_i32(self.dim))
        )

    def row(self, b: Any, base: Any, token: Any, token_stride: Any) -> Any:
        """Element offset of token `token` of the head at `base`."""
        return b.add(base, b.mul(token, token_stride))

    def nbytes(
        self, b: Any, batch: Any, seq: Any, token_stride: Any = None, heads: Any = None
    ) -> Any:
        """The size in bytes, for the buffer resource. Two forms of the same product: from the token stride
        (`batch * seq * (stride * bytes)`), or from the head count (`batch * seq * heads * (dim * bytes)`).
        The kernels of the control use one each; the value is the same."""
        c = b.const_i32
        if heads is None and token_stride is None:
            raise ValueError("nbytes needs token_stride or heads")
        if heads is not None:
            return b.mul(b.mul(b.mul(batch, seq), heads), c(self.dim * self.elem_bytes))
        return b.mul(b.mul(batch, seq), b.mul(token_stride, c(self.elem_bytes)))

    def resource(self, b: Any, ptr: Any, nbytes: Any) -> Any:
        """The buffer resource of the tensor at `ptr`."""
        return b.buffer_rsrc(ptr, nbytes)
