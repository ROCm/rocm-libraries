# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Host-side problem bindings for the RCR UniversalGemm families.

One binding serves fp16 and bf16: the two families share an args signature
(``A, B, C, M, N, K``, then ``lda, ldb`` for a kernel that takes row strides)
and an RCR reference (``C = A @ B.T``), differing only in element encoding.
Keeping them together means a change to the calling convention cannot land
for one dtype and miss the other.

The launch geometry is taken from the :class:`DispatchResult` rather than
recomputed from tile fields. The legacy manifest runner re-derives it from
``block_m`` / ``block_n`` / ``grid_order``, which is the same arithmetic
written a second time and free to drift from the candidate's ``grid``.

The output buffer follows the selected spec's
:attr:`~rocke.instances.common.gemm_universal.UniversalGemmSpec.output`. When
the dispatcher picks split-K, that is an f32 workspace the kernel adds into:
the binding sizes it as f32, resets it to zero before the launch it checks,
and converts the f32 sums to the 16-bit result on the host when it checks
them. Host encodings come from :mod:`rocke.numeric.storage`.
"""

from __future__ import annotations

import struct
from typing import Any, Tuple

from ..core import ProblemBinding

# The legacy GEMM manifest runner's corpus, reused verbatim so a binding and
# the adapter it replaces verify against the same numbers.
_SEED = 0xC0FFEE

# Relative tolerance per output encoding. fp16 keeps the legacy 1e-2. bf16 has
# 8 significand bits (eps 2^-8 ~= 3.9e-3), so output rounding alone can consume
# most of a 1e-2 budget on unlucky values; 5e-2 leaves headroom without hiding
# a real miscompute, which shows up as a wrong magnitude rather than a last-bit
# difference.
_TOLERANCE = {"fp16": 1e-2, "bf16": 5e-2}

# Position of the output buffer in the packed args and the device pointers.
_OUTPUT_PTR_INDEX = 2


def gemm_rcr_binding(result: Any, verify: bool, *, dtype: str) -> ProblemBinding:
    """Bind an RCR UniversalGemm selection to a runnable problem."""
    from ...numeric import storage
    from ...runtime.host_buffers import as_u8_buffer, nbytes, require_numpy

    np = require_numpy()
    if dtype not in _TOLERANCE:
        raise ValueError(f"unsupported gemm binding dtype {dtype!r}")
    output = result.spec.output
    if output.result_dtype != dtype:
        raise ValueError(
            f"gemm binding failed - spec.output.result_dtype="
            f"{output.result_dtype!r}, expected the binding dtype {dtype!r}"
        )

    req = result.request
    M, N, K = int(req.M), int(req.N), int(req.K)
    lda, ldb = req.row_strides()
    takes_strides = bool(result.spec.trait.row_strides)
    if not takes_strides and not req.packed():
        raise ValueError("the selected kernel reads packed A and B (row stride K)")

    # Small integers are exact in both encodings, so the reference is limited
    # by the output rounding and the device's accumulate order, not by the
    # inputs.
    rng = np.random.default_rng(_SEED)
    a_int = rng.integers(-5, 6, size=(M, K), dtype=np.int16)
    b_int = rng.integers(-5, 6, size=(N, K), dtype=np.int16)

    def strided(values, stride):
        """``values`` in rows of ``stride`` elements; the padding is not zero,
        so a kernel that reads it gets a wrong answer."""
        out = np.full((values.shape[0], stride), 3, dtype=np.int16)
        out[:, :K] = values
        return out

    a_host = storage.encode(strided(a_int, lda), dtype)
    b_host = storage.encode(strided(b_int, ldb), dtype)
    # The buffer the kernel writes, in the dtype the spec declares: the result
    # itself, or the f32 workspace a split-K kernel adds into (twice the bytes
    # of a 16-bit C).
    out_host = np.empty((M, N), dtype=storage.host_dtype(output.dtype))
    out_bytes = nbytes(out_host)

    def make_args(rt: Any) -> Tuple[bytes, Tuple[int, ...]]:
        a_dev = rt.alloc(nbytes(a_host))
        b_dev = rt.alloc(nbytes(b_host))
        out_dev = rt.alloc(out_bytes)
        rt.memcpy_h2d(a_dev, as_u8_buffer(a_host), nbytes(a_host))
        rt.memcpy_h2d(b_dev, as_u8_buffer(b_host), nbytes(b_host))
        rt.memset(out_dev, 0, out_bytes)
        args = struct.pack("<QQQiii", a_dev, b_dev, out_dev, M, N, K)
        if takes_strides:
            args += struct.pack("<ii", lda, ldb)
        return args, (a_dev, b_dev, out_dev)

    def zero_output(rt: Any, ptrs: tuple[int, ...], stream: int) -> None:
        rt.memset_async(ptrs[_OUTPUT_PTR_INDEX], 0, out_bytes, stream)

    def check(rt: Any, ptrs: Tuple[int, ...]) -> Tuple[float, int, int]:
        if not verify:
            return 0.0, 0, out_host.size
        rt.memcpy_d2h(as_u8_buffer(out_host), ptrs[_OUTPUT_PTR_INDEX], out_bytes)
        # Read the buffer in the dtype the kernel wrote, then round to the
        # result dtype: a no-op for C, and for the f32 workspace the cast to
        # the 16-bit result that the spec leaves to the host.
        got = storage.round_to(
            storage.decode(out_host, output.dtype), output.result_dtype
        )
        ref = a_int.astype(np.float32) @ b_int.astype(np.float32).T
        tol = _TOLERANCE[dtype]
        err = np.abs(got - ref)
        bad = err > tol + tol * np.abs(ref)
        return float(err.max()), int(np.count_nonzero(bad)), out_host.size

    return ProblemBinding(
        grid=tuple(int(x) for x in result.grid),
        block=tuple(int(x) for x in result.block),
        make_args=make_args,
        check=check,
        flop=2.0 * M * N * K,
        bytes_moved=2.0 * (M * K + N * K + M * N),
        reset_outputs=zero_output if output.accumulates else None,
    )
