# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Manifest-runner problem builders for GEMM-family kernels."""

from __future__ import annotations

import struct
from typing import Optional, Tuple

from ....numeric.fp8 import bf8e5m2_encode, fp8e4m3_encode
from ....runtime.hip_module import Runtime
from .utils import as_u8_buffer, nbytes, require_numpy


def _gemm_is_bf16(manifest: dict) -> bool:
    """Whether the GEMM operands are bf16, per the ``A`` ptr type.

    The manifest ``kind`` is ``gemm_fp16`` for every GEMM, so the element
    type is carried by ``args_signature`` (``ptr<bf16, global>`` vs
    ``ptr<f16, global>``, emitted by ``helpers.manifest.gemm_args_signature``).
    Both are 2 bytes wide, so only the interpretation differs.
    """
    sig = manifest.get("args_signature", [])
    ptr_type = next((a.get("type", "") for a in sig if a.get("name") == "A"), "")
    return "bf16" in ptr_type


def _gemm_output_ptr_type(manifest: dict) -> str:
    """Type of the output pointer, the third ``args_signature`` entry (``C``,
    or ``Cf32`` for a split-K GEMM); ``""`` when the manifest has none."""
    sig = manifest.get("args_signature", [])
    return sig[2].get("type", "") if len(sig) > 2 else ""


def _gemm_output_is_f32(manifest: dict) -> bool:
    """Whether the kernel writes an f32 output: the ``Cf32`` workspace of a
    split-K GEMM."""
    return _gemm_output_ptr_type(manifest) == "ptr<f32, global>"


def run_gemm_manifest_problem(
    manifest: dict, shape: Optional[Tuple[int, int, int]], verify: bool
) -> tuple:
    """RCR fp16/bf16 GEMM: ``C = A @ B.T``.

    A split-K kernel (``split_k > 1``) launches ``split_k`` K-slices along
    grid z and adds f32 partial sums into an f32 workspace: the runner
    allocates the output in the dtype ``args_signature`` declares, returns a
    ``reset_outputs`` that zeroes it when the manifest says ``c_accumulates``,
    and rounds an f32 output to the operand dtype on the host before checking
    it. ``split_k > 1`` without ``c_accumulates`` is refused: several K-slices
    can only share an output they add into.
    """
    from ....numeric import storage

    np = require_numpy()
    split_k = int(manifest.get("split_k", 1))
    c_accumulates = bool(manifest.get("c_accumulates", False))
    if split_k > 1 and not c_accumulates:
        raise ValueError(
            f"gemm manifest failed - split_k={split_k} with c_accumulates=False, "
            "expected c_accumulates=True: K-slices can only share an output "
            "they add into"
        )
    if shape is None:
        ds = manifest.get("default_shape", [3328, 4096, 4096])
        M, N, K = int(ds[0]), int(ds[1]), int(ds[2])
    else:
        M, N, K = shape
    is_bf16 = _gemm_is_bf16(manifest)
    rng = np.random.default_rng(0xC0FFEE)
    A_f32 = None  # float32 inputs for bf16 reference, set when is_bf16
    B_f32 = None
    if is_bf16:
        # Small integers (-5..5) are exactly representable in bf16; their fp32
        # lower 16 bits are zero so truncation == RNE for the inputs.
        A_f32 = rng.integers(-5, 6, size=(M, K), dtype=np.int16).astype(np.float32)
        B_f32 = rng.integers(-5, 6, size=(N, K), dtype=np.int16).astype(np.float32)
        # Encode as bf16 raw bytes stored behind a float16 view for device transfer.
        A = (A_f32.view(np.uint32) >> 16).astype(np.uint16).view(np.float16)
        B = (B_f32.view(np.uint32) >> 16).astype(np.uint16).view(np.float16)
    else:
        A = rng.integers(-5, 6, size=(M, K), dtype=np.int16).astype(np.float16)
        B = rng.integers(-5, 6, size=(N, K), dtype=np.int16).astype(np.float16)
    result_dtype = "bf16" if is_bf16 else "fp16"
    output_dtype = "fp32" if _gemm_output_is_f32(manifest) else result_dtype
    C = np.empty((M, N), dtype=storage.host_dtype(output_dtype))
    gx = (N + int(manifest["block_n"]) - 1) // int(manifest["block_n"])
    gy = (M + int(manifest["block_m"]) - 1) // int(manifest["block_m"])
    if manifest.get("grid_order") == "MN":
        gx, gy = gy, gx
    grid = (gx, gy, split_k)
    block = (int(manifest["threads_per_block"]), 1, 1)
    flop = 2.0 * M * N * K
    bytes_xfer = 2.0 * (M * K + N * K + M * N)

    def make_args(rt: Runtime):
        A_dev = rt.alloc(nbytes(A))
        B_dev = rt.alloc(nbytes(B))
        C_dev = rt.alloc(nbytes(C))
        rt.memcpy_h2d(A_dev, as_u8_buffer(A), nbytes(A))
        rt.memcpy_h2d(B_dev, as_u8_buffer(B), nbytes(B))
        rt.memset(C_dev, 0, nbytes(C))
        return struct.pack("<QQQiii", A_dev, B_dev, C_dev, M, N, K), (
            A_dev,
            B_dev,
            C_dev,
        )

    def zero_output(rt: Runtime, ptrs, stream: int) -> None:
        rt.memset_async(ptrs[2], 0, nbytes(C), stream)

    def check(rt: Runtime, ptrs):
        if not verify:
            return 0.0, 0, C.size
        rt.memcpy_d2h(as_u8_buffer(C), ptrs[2], nbytes(C))
        if is_bf16:
            from ....numeric.bf16 import bf16_to_f32, f32_to_bf16

            # Reference: fp32 accumulation (exact for small-integer inputs),
            # then round-to-nearest-even to bf16 matching the kernel's fptrunc.
            ref_u16 = f32_to_bf16(A_f32 @ B_f32.T)
            ref_f32 = bf16_to_f32(ref_u16)
        else:
            ref = (A.astype(np.float32) @ B.astype(np.float32).T).astype(np.float16)
            ref_f32 = ref.astype(np.float32)
        # Read the output in the dtype the kernel wrote (bf16 as bf16, not
        # fp16), then round to the result dtype: a no-op for C, and for an f32
        # workspace the cast the kernel leaves to the host.
        out_f32 = storage.round_to(storage.decode(C, output_dtype), result_dtype)
        tol = 1e-2
        err = np.abs(out_f32 - ref_f32)
        bad = err > tol + tol * np.abs(ref_f32)
        return float(err.max()), int(np.count_nonzero(bad)), C.size

    reset_outputs = zero_output if c_accumulates else None
    return make_args, grid, block, flop, bytes_xfer, check, reset_outputs


def run_gemm_iu8_manifest_problem(
    manifest: dict, shape: Optional[Tuple[int, int, int]], verify: bool
) -> tuple:
    """Native integer WMMA GEMM (int8 in / i32 out): ``C = A @ B.T``, exact."""
    np = require_numpy()
    if shape is None:
        ds = manifest.get("default_shape", [256, 256, 256])
        M, N, K = int(ds[0]), int(ds[1]), int(ds[2])
    else:
        M, N, K = shape
    if K % 4:
        raise ValueError(f"iu8 GEMM needs K multiple of 4 (i32 packing), got K={K}")
    rng = np.random.default_rng(0xC0FFEE)
    A = rng.integers(-128, 128, size=(M, K), dtype=np.int8)
    B = rng.integers(-128, 128, size=(N, K), dtype=np.int8)
    A_p = np.ascontiguousarray(A).view(np.int32)
    B_p = np.ascontiguousarray(B).view(np.int32)
    C = np.empty((M, N), dtype=np.int32)
    gx = (N + int(manifest["block_n"]) - 1) // int(manifest["block_n"])
    gy = (M + int(manifest["block_m"]) - 1) // int(manifest["block_m"])
    if manifest.get("grid_order") == "MN":
        gx, gy = gy, gx
    grid = (gx, gy, 1)
    block = (int(manifest["threads_per_block"]), 1, 1)
    flop = 2.0 * M * N * K
    bytes_xfer = 1.0 * (M * K + N * K) + 4.0 * (M * N)

    def make_args(rt: Runtime):
        A_dev = rt.alloc(nbytes(A_p))
        B_dev = rt.alloc(nbytes(B_p))
        C_dev = rt.alloc(nbytes(C))
        rt.memcpy_h2d(A_dev, as_u8_buffer(A_p), nbytes(A_p))
        rt.memcpy_h2d(B_dev, as_u8_buffer(B_p), nbytes(B_p))
        rt.memset(C_dev, 0, nbytes(C))
        return struct.pack("<QQQiii", A_dev, B_dev, C_dev, M, N, K), (
            A_dev,
            B_dev,
            C_dev,
        )

    def check(rt: Runtime, ptrs):
        if not verify:
            return 0.0, 0, C.size
        rt.memcpy_d2h(as_u8_buffer(C), ptrs[2], nbytes(C))
        ref = A.astype(np.int32) @ B.astype(np.int32).T
        err = np.abs(C.astype(np.int64) - ref.astype(np.int64)).astype(np.float64)
        bad = err > 0.0
        return float(err.max()), int(np.count_nonzero(bad)), C.size

    return make_args, grid, block, flop, bytes_xfer, check


# The 8-bit operand dtype (as spelled in the manifest's ``A`` pointer type) ->
# its exact encoder. The kernel decodes the bytes in its own format, so feeding
# a bf8 kernel e4m3 bytes fails every element of a correct kernel.
_F8_ENCODERS = {"fp8e4m3": fp8e4m3_encode, "bf8e5m2": bf8e5m2_encode}


def _gemm_f8_dtype(manifest: dict) -> str:
    """The 8-bit A/B dtype of a ``gemm_fp8`` manifest, per the ``A`` ptr type.

    Raises on anything else rather than guessing: the encoder must match what
    the kernel decodes.
    """
    sig = manifest.get("args_signature", [])
    ptr_type = next((a.get("type", "") for a in sig if a.get("name") == "A"), "")
    for dtype in _F8_ENCODERS:
        if dtype in ptr_type:
            return dtype
    raise ValueError(
        f"gemm_fp8 manifest: A pointer type {ptr_type!r} is not one of "
        f"{', '.join(_F8_ENCODERS)}"
    )


def _gemm_c_dtype(manifest: dict) -> str:
    """The 16-bit C dtype of a ``gemm_fp8`` manifest, per the ``C`` ptr type.

    ``bf16`` is tested first: its name contains ``f16``. Raises on anything else,
    since decoding C in the wrong format makes a correct kernel fail.
    """
    ptr_type = _gemm_output_ptr_type(manifest)
    if "bf16" in ptr_type:
        return "bf16"
    if "f16" in ptr_type:
        return "fp16"
    raise ValueError(
        f"gemm_fp8 manifest: C pointer type {ptr_type!r} is neither bf16 nor f16"
    )


def run_gemm_fp8_manifest_problem(
    manifest: dict, shape: Optional[Tuple[int, int, int]], verify: bool
) -> tuple:
    """8-bit WMMA GEMM (fp8 e4m3 or bf8 e5m2 A/B in, bf16 or f16 C out):
    ``C = A @ B.T``, exact.

    The operand format comes from the manifest's ``A`` pointer type and the
    output format from its ``C`` pointer type. Inputs are integers in -5..5,
    every one of which is exact in e4m3 (four significand bits) and in e5m2
    (three). With ``|sum| <= 25 * K`` the fp32 accumulator is exact for any K
    below ~670k, so summation order cannot change the result and the only
    rounding left is the kernel's final deterministic RNE to the C format --
    which the reference reproduces. Hence an exact compare rather than a
    tolerance. An f16 C overflows to inf on both sides past 65504, which still
    compares equal; a NaN never does.
    """
    np = require_numpy()
    if shape is None:
        ds = manifest.get("default_shape", [4096, 4096, 8192])
        M, N, K = int(ds[0]), int(ds[1]), int(ds[2])
    else:
        M, N, K = shape
    if 25 * K >= (1 << 24):
        raise ValueError(
            f"gemm_fp8 verify: K={K} overflows the exact-fp32-accumulate "
            f"argument (25*K must stay below 2^24); lower K or widen the check"
        )
    encode = _F8_ENCODERS[_gemm_f8_dtype(manifest)]
    c_dtype = _gemm_c_dtype(manifest)
    rng = np.random.default_rng(0xC0FFEE)
    A_f32 = rng.integers(-5, 6, size=(M, K), dtype=np.int16).astype(np.float32)
    B_f32 = rng.integers(-5, 6, size=(N, K), dtype=np.int16).astype(np.float32)
    A = encode(A_f32)
    B = encode(B_f32)
    # C is bf16 or f16; carry the raw halves as uint16 so no float16 view lies
    # about the encoding on the way to and from the device.
    C = np.empty((M, N), dtype=np.uint16)
    gx = (N + int(manifest["block_n"]) - 1) // int(manifest["block_n"])
    gy = (M + int(manifest["block_m"]) - 1) // int(manifest["block_m"])
    if manifest.get("grid_order") == "MN":
        gx, gy = gy, gx
    grid = (gx, gy, 1)
    block = (int(manifest["threads_per_block"]), 1, 1)
    flop = 2.0 * M * N * K
    bytes_xfer = 1.0 * (M * K + N * K) + 2.0 * (M * N)

    def make_args(rt: Runtime):
        A_dev = rt.alloc(nbytes(A))
        B_dev = rt.alloc(nbytes(B))
        C_dev = rt.alloc(nbytes(C))
        rt.memcpy_h2d(A_dev, as_u8_buffer(A), nbytes(A))
        rt.memcpy_h2d(B_dev, as_u8_buffer(B), nbytes(B))
        rt.memset(C_dev, 0, nbytes(C))
        return struct.pack("<QQQiii", A_dev, B_dev, C_dev, M, N, K), (
            A_dev,
            B_dev,
            C_dev,
        )

    def check(rt: Runtime, ptrs):
        if not verify:
            return 0.0, 0, C.size
        rt.memcpy_d2h(as_u8_buffer(C), ptrs[2], nbytes(C))
        from ....numeric.bf16 import bf16_to_f32, f32_to_bf16

        dot = A_f32 @ B_f32.T
        if c_dtype == "bf16":
            ref_f32 = bf16_to_f32(f32_to_bf16(dot))
            out_f32 = bf16_to_f32(C)
        else:
            ref_f32 = dot.astype(np.float16).astype(np.float32)
            out_f32 = C.view(np.float16).astype(np.float32)
        # Exact: an element is bad unless it equals the reference. A NaN equals
        # nothing, so it is always bad; `err > 0.0` would have let it through.
        bad = ~(out_f32 == ref_f32)
        with np.errstate(invalid="ignore"):
            err = np.where(bad, np.abs(out_f32 - ref_f32), 0.0)
        err = np.nan_to_num(err, nan=np.inf)
        return float(err.max()), int(np.count_nonzero(bad)), C.size

    return make_args, grid, block, flop, bytes_xfer, check


def run_batched_gemm_manifest_problem(
    manifest: dict, _shape: Optional[Tuple[int, int, int]], verify: bool
) -> tuple:
    """Batched RCR GEMM: A[B,M,K] x Bmat[B,N,K] -> C[B,M,N]."""
    np = require_numpy()
    ds = manifest.get("default_shape", [8, 1024, 1024, 1024])
    if len(ds) != 4:
        raise ValueError("batched_gemm_fp16 default_shape must be [B, M, N, K]")
    BATCH, M, N, K = [int(x) for x in ds]
    rng = np.random.default_rng(0xBADC0DE)
    A = rng.integers(-5, 6, size=(BATCH, M, K), dtype=np.int16).astype(np.float16)
    Bm = rng.integers(-5, 6, size=(BATCH, N, K), dtype=np.int16).astype(np.float16)
    C = np.empty((BATCH, M, N), dtype=np.float16)
    grid = (
        (N + int(manifest["block_n"]) - 1) // int(manifest["block_n"]),
        (M + int(manifest["block_m"]) - 1) // int(manifest["block_m"]),
        BATCH,
    )
    block = (int(manifest["threads_per_block"]), 1, 1)
    stride_a = M * K
    stride_b = N * K
    stride_c = M * N
    flop = 2.0 * BATCH * M * N * K
    bytes_xfer = 2.0 * BATCH * (M * K + N * K + M * N)

    def make_args(rt: Runtime):
        A_dev = rt.alloc(nbytes(A))
        B_dev = rt.alloc(nbytes(Bm))
        C_dev = rt.alloc(nbytes(C))
        rt.memcpy_h2d(A_dev, as_u8_buffer(A), nbytes(A))
        rt.memcpy_h2d(B_dev, as_u8_buffer(Bm), nbytes(Bm))
        rt.memset(C_dev, 0, nbytes(C))
        return struct.pack(
            "<QQQiiiiii",
            A_dev,
            B_dev,
            C_dev,
            M,
            N,
            K,
            stride_a,
            stride_b,
            stride_c,
        ), (A_dev, B_dev, C_dev)

    def check(rt: Runtime, ptrs):
        if not verify:
            return 0.0, 0, C.size
        rt.memcpy_d2h(as_u8_buffer(C), ptrs[2], nbytes(C))
        ref = np.empty_like(C)
        for bi in range(BATCH):
            ref[bi] = (A[bi].astype(np.float32) @ Bm[bi].astype(np.float32).T).astype(
                np.float16
            )
        ref_f32 = ref.astype(np.float32)
        tol = 1e-2
        err = np.abs(C.astype(np.float32) - ref_f32)
        bad = err > tol + tol * np.abs(ref_f32)
        return float(err.max()), int(np.count_nonzero(bad)), C.size

    return make_args, grid, block, flop, bytes_xfer, check
