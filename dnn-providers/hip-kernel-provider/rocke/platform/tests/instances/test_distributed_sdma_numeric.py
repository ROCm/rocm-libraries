# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""On-GPU numeric parity tests for ``rocke.instances.common.distributed_sdma``.

Torch-free (numpy-only reference) and provider-bitcode-free: compiles and
launches standalone ``DistGemmSpec`` (plain BF16/FP16/FP32/FP64),
``OrderedFoldSpec`` (exact left-fold reduction order), and
``OrderedFoldSpec`` with ``FoldEpilogueSpec(kind="pointwise")`` directly on
the local AMD GPU via :class:`rocke.runtime.hip_module.Runtime`.

Auto-skips when no supported CDNA GPU (``gfx942`` / ``gfx950``) is present.
"""

from __future__ import annotations

import ctypes
import struct
import unittest

import numpy as np
from rocke import compile_kernel
from rocke.helpers.fuse import BiasAdd, ResidualAdd, SiLU
from rocke.instances import (
    FoldEpilogueSpec,
    OrderedFoldSpec,
    build_dist_gemm,
    build_ordered_fold,
    make_window_layout,
    select_gemm_allreduce_spec,
)
from rocke.instances.common.distributed_sdma import SUPPORTED_SDMA_ARCHES
from rocke.runtime.hip_module import Runtime, get_device_arch


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> BF16 (stored as uint16)."""
    u32 = np.asarray(x, dtype=np.float32).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(
        np.float32
    )


def _pack_order(seq: tuple[int, ...]) -> int:
    word = 0
    for pos, sender in enumerate(seq):
        word |= (sender & 0x7) << (3 * pos)
    return word


def _detect_supported_arch() -> str | None:
    arch = get_device_arch(0)
    if not arch:
        return None
    base = arch.split(":", 1)[0].lower()
    return base if base in SUPPORTED_SDMA_ARCHES else None


class TestDistributedSdmaNumeric(unittest.TestCase):
    arch: str | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.arch = _detect_supported_arch()
        if cls.arch is None:
            raise unittest.SkipTest(
                f"requires local GPU in {sorted(SUPPORTED_SDMA_ARCHES)}"
            )

    def _run_kernel(
        self,
        kernel,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[tuple[str, bytes | int | float]],
        out_arg_idx: int,
    ) -> bytes:
        """Launch ``kernel`` with mixed pointer (``'P'``) and scalar args in ABI order."""
        assert self.arch is not None
        art = compile_kernel(kernel, arch=self.arch)
        rt = Runtime()
        mod = rt.load_module(art.hsaco)
        ptrs: dict[int, tuple[int, int]] = {}
        try:
            fmt_parts: list[str] = ["<"]
            vals: list[int | float] = []
            for idx, (kind, val) in enumerate(args):
                if kind == "P":
                    assert isinstance(val, (bytes, bytearray))
                    ptr = rt.alloc(len(val))
                    ptrs[idx] = (ptr, len(val))
                    host = (ctypes.c_uint8 * len(val)).from_buffer_copy(val)
                    rt.memcpy_h2d(ptr, host, len(val))
                    fmt_parts.append("Q")
                    vals.append(ptr)
                else:
                    fmt_parts.append(kind)
                    vals.append(val)
            packed = struct.pack("".join(fmt_parts), *vals)
            rt.launch(mod.get_function(art.kernel_name), grid, block, packed)
            rt.sync()
            out_ptr, out_len = ptrs[out_arg_idx]
            out_host = (ctypes.c_uint8 * out_len)()
            rt.memcpy_d2h(out_host, out_ptr, out_len)
            return bytes(out_host)
        finally:
            for ptr, _ in ptrs.values():
                rt.free(ptr)
            mod.unload()

    def test_dist_gemm_plain_bf16_fp16_fp32_fp64_numeric(self) -> None:
        """Plain DistGemmSpec matches NumPy A @ B.T across BF16, FP16, FP32, FP64."""
        assert self.arch is not None
        rng = np.random.default_rng(7)
        cases = [
            ("bf16", 256, 256, 128, 2e-2),
            ("fp16", 256, 256, 128, 1e-2),
            ("fp32", 256, 256, 128, 1e-4),
            ("fp64", 256, 256, 128, 1e-10),
        ]
        for dtype, m, n, k, atol in cases:
            with self.subTest(dtype=dtype):
                spec = select_gemm_allreduce_spec(
                    m, n, k, ranks=4, dtype=dtype, arch=self.arch
                )
                kern = build_dist_gemm(spec.gemm_plain, arch=self.arch)
                a_f = rng.uniform(-0.5, 0.5, size=(m, k)).astype(
                    np.float64 if dtype == "fp64" else np.float32
                )
                b_f = rng.uniform(-0.5, 0.5, size=(n, k)).astype(
                    np.float64 if dtype == "fp64" else np.float32
                )
                if dtype == "bf16":
                    a_u16 = _f32_to_bf16_u16(a_f)
                    b_u16 = _f32_to_bf16_u16(b_f)
                    ref = _bf16_u16_to_f32(a_u16) @ _bf16_u16_to_f32(b_u16).T
                    a_bytes, b_bytes = a_u16.tobytes(), b_u16.tobytes()
                    c_bytes = bytes(m * n * 2)
                elif dtype == "fp16":
                    a_h = a_f.astype(np.float16)
                    b_h = b_f.astype(np.float16)
                    ref = a_h.astype(np.float32) @ b_h.astype(np.float32).T
                    a_bytes, b_bytes = a_h.tobytes(), b_h.tobytes()
                    c_bytes = bytes(m * n * 2)
                elif dtype == "fp32":
                    ref = a_f @ b_f.T
                    a_bytes, b_bytes = a_f.tobytes(), b_f.tobytes()
                    c_bytes = bytes(m * n * 4)
                else:
                    ref = a_f @ b_f.T
                    a_bytes, b_bytes = a_f.tobytes(), b_f.tobytes()
                    c_bytes = bytes(m * n * 8)

                raw_out = self._run_kernel(
                    kern,
                    spec.gemm_plain.grid,
                    (spec.gemm_plain.gemm.block_size, 1, 1),
                    [
                        ("P", a_bytes),
                        ("P", b_bytes),
                        ("P", c_bytes),
                        ("i", m),
                        ("i", n),
                        ("i", k),
                    ],
                    out_arg_idx=2,
                )
                if dtype == "bf16":
                    got = _bf16_u16_to_f32(
                        np.frombuffer(raw_out, dtype=np.uint16).reshape(m, n)
                    )
                elif dtype == "fp16":
                    got = (
                        np.frombuffer(raw_out, dtype=np.float16)
                        .reshape(m, n)
                        .astype(np.float32)
                    )
                elif dtype == "fp32":
                    got = np.frombuffer(raw_out, dtype=np.float32).reshape(m, n)
                else:
                    got = np.frombuffer(raw_out, dtype=np.float64).reshape(m, n)

                max_err = float(np.max(np.abs(got - ref)))
                self.assertLessEqual(max_err, atol, f"{dtype}: max_err={max_err}")

    def test_ordered_fold_exact_order_bf16_numeric(self) -> None:
        """OrderedFoldSpec preserves exact left-fold BF16 rounding order (0 ULP)."""
        assert self.arch is not None
        ranks = 4
        shard_elems = 4096
        layout = make_window_layout(ranks * shard_elems * 2, ranks=ranks)
        spec = OrderedFoldSpec(
            shard_elems=shard_elems,
            name="test_ordered_fold_bf16",
            ranks=ranks,
            dtype="bf16",
            input_off=layout.input_off,
            recv_off=layout.recv_off,
            block_size=256,
            unroll=1,
            vec=8,
            wait_chunks=0,
        )
        kern = build_ordered_fold(spec, arch=self.arch)

        rng = np.random.default_rng(123)
        owner = 1
        order_seq = (3, 1, 0, 2)  # non-trivial order to verify exact left-fold
        shards_u16 = [
            _f32_to_bf16_u16(
                rng.uniform(-4.0, 4.0, size=shard_elems).astype(np.float32)
            )
            for _ in range(ranks)
        ]
        # Inject cancellation values where reduction order changes the BF16 bit pattern
        shards_u16[3][0] = _f32_to_bf16_u16(np.array([128.0], dtype=np.float32))[0]
        shards_u16[1][0] = _f32_to_bf16_u16(np.array([0.25], dtype=np.float32))[0]
        shards_u16[0][0] = _f32_to_bf16_u16(np.array([-128.0], dtype=np.float32))[0]
        shards_u16[2][0] = _f32_to_bf16_u16(np.array([0.5], dtype=np.float32))[0]

        win = bytearray(layout.window_bytes)
        for r in range(ranks):
            base = layout.input_off if r == owner else layout.recv_off
            off = base + r * shard_elems * 2
            win[off : off + shard_elems * 2] = shards_u16[r].tobytes()

        orders_buf = np.array([_pack_order(order_seq)], dtype=np.int64).tobytes()
        raw_out = self._run_kernel(
            kern,
            spec.grid,
            (spec.block_size, 1, 1),
            [
                ("P", bytes(win)),
                ("P", orders_buf),
                ("P", bytes(shard_elems * 2)),
                ("i", owner),
                ("i", 30),
            ],
            out_arg_idx=2,
        )
        got_u16 = np.frombuffer(raw_out, dtype=np.uint16)

        acc = shards_u16[order_seq[0]]
        for r in order_seq[1:]:
            acc = _f32_to_bf16_u16(
                _bf16_u16_to_f32(acc) + _bf16_u16_to_f32(shards_u16[r])
            )
        np.testing.assert_array_equal(got_u16, acc)

    def test_ordered_fold_pointwise_epilogue_numeric(self) -> None:
        """OrderedFoldSpec with fused BiasAdd -> SiLU -> ResidualAdd matches NumPy."""
        assert self.arch is not None
        ranks = 4
        rows, cols = 8, 1024
        shard_elems = rows * cols
        layout = make_window_layout(ranks * shard_elems * 2, ranks=ranks)
        rng = np.random.default_rng(456)
        owner = 2
        order_seq = (0, 2, 1, 3)

        shards_u16 = [
            _f32_to_bf16_u16(
                rng.uniform(-1.0, 1.0, size=shard_elems).astype(np.float32)
            )
            for _ in range(ranks)
        ]
        win = bytearray(layout.window_bytes)
        for r in range(ranks):
            base = layout.input_off if r == owner else layout.recv_off
            off = base + r * shard_elems * 2
            win[off : off + shard_elems * 2] = shards_u16[r].tobytes()

        orders_buf = np.array([_pack_order(order_seq)], dtype=np.int64).tobytes()
        bias_u16 = _f32_to_bf16_u16(
            rng.uniform(-0.5, 0.5, size=cols).astype(np.float32)
        )
        res_u16 = _f32_to_bf16_u16(
            rng.uniform(-1.0, 1.0, size=shard_elems).astype(np.float32)
        )

        pw_spec = OrderedFoldSpec(
            shard_elems=shard_elems,
            name="test_fold_pw",
            ranks=ranks,
            dtype="bf16",
            input_off=layout.input_off,
            recv_off=layout.recv_off,
            block_size=256,
            unroll=1,
            vec=8,
            wait_chunks=0,
            epilogue=FoldEpilogueSpec(
                kind="pointwise",
                row_width=cols,
                ops=(
                    BiasAdd(param_name="bias", dtype="bf16"),
                    SiLU(dtype="bf16"),
                    ResidualAdd(param_name="res", dtype="bf16"),
                ),
            ),
        )
        pw_kern = build_ordered_fold(pw_spec, arch=self.arch)
        raw_pw = self._run_kernel(
            pw_kern,
            pw_spec.grid,
            (pw_spec.block_size, 1, 1),
            [
                ("P", bytes(win)),
                ("P", orders_buf),
                ("P", bytes(shard_elems * 2)),
                ("i", owner),
                ("i", 30),
                ("P", bias_u16.tobytes()),
                ("P", res_u16.tobytes()),
            ],
            out_arg_idx=2,
        )
        got_pw = _bf16_u16_to_f32(
            np.frombuffer(raw_pw, dtype=np.uint16).reshape(rows, cols)
        )

        acc_u16 = shards_u16[order_seq[0]]
        for r in order_seq[1:]:
            acc_u16 = _f32_to_bf16_u16(
                _bf16_u16_to_f32(acc_u16) + _bf16_u16_to_f32(shards_u16[r])
            )
        folded_f32 = _bf16_u16_to_f32(acc_u16).reshape(rows, cols)
        x_pw = folded_f32 + _bf16_u16_to_f32(bias_u16)[None, :]
        ref_pw = x_pw / (1.0 + np.exp(-x_pw)) + _bf16_u16_to_f32(res_u16).reshape(
            rows, cols
        )
        max_err = float(np.max(np.abs(got_pw - ref_pw)))
        self.assertLessEqual(max_err, 3e-2, f"pointwise fold max_err={max_err}")

    def test_monotonic_global_store_and_int8_fp8_plain_gemms_on_gpu(self) -> None:
        """Verify monotonic write-through global_store and int8/fp8 plain GEMMs live on GPU."""
        from rocke.core.ir import F32, IRBuilder, PtrType

        # 1. Monotonic write-through store kernel
        n_elems = 64
        b = IRBuilder("test_monotonic_store", capture_loc=False)
        b.kernel.attrs["workgroup_size"] = n_elems
        inp = b.param("inp", PtrType(F32, "global"), readonly=True)
        out = b.param("out", PtrType(F32, "global"))
        tid = b.thread_id_x()
        v = b.global_load(inp, tid, F32, align=4)
        b.global_store(out, tid, v, align=4, ordering="monotonic")
        b.ret()
        x = np.arange(n_elems, dtype=np.float32) * 0.5 - 3.0
        raw_out = self._run_kernel(
            b.kernel,
            (1, 1, 1),
            (n_elems, 1, 1),
            [("P", x.tobytes()), ("P", bytes(n_elems * 4))],
            out_arg_idx=1,
        )
        np.testing.assert_array_equal(np.frombuffer(raw_out, dtype=np.float32), x)

        # 2. int8 -> int32 DistGemmSpec plain GEMM
        spec_i8 = select_gemm_allreduce_spec(
            256, 256, 128, ranks=8, dtype="int8", arch=self.arch
        )
        kern_i8 = build_dist_gemm(spec_i8.gemm_plain, arch=self.arch)
        rng = np.random.default_rng(7)
        a_i8 = rng.integers(-4, 5, size=(256, 128), dtype=np.int8)
        b_i8 = rng.integers(-4, 5, size=(256, 128), dtype=np.int8)
        raw_i8 = self._run_kernel(
            kern_i8,
            spec_i8.gemm_plain.grid,
            (spec_i8.gemm_plain.gemm.block_size, 1, 1),
            [
                ("P", a_i8.tobytes()),
                ("P", b_i8.tobytes()),
                ("P", bytes(256 * 256 * 4)),
                ("i", 256),
                ("i", 256),
                ("i", 128),
            ],
            out_arg_idx=2,
        )
        got_i32 = np.frombuffer(raw_i8, dtype=np.int32).reshape(256, 256)
        ref_i32 = a_i8.astype(np.int32) @ b_i8.astype(np.int32).T
        np.testing.assert_array_equal(got_i32, ref_i32)

        # 3. fp8 -> fp32 BlockScaleGemmSpec plain GEMM (exact power-of-2 value 0x38 = 1.0 in FNUZ / 0x38 in E4M3)
        spec_fp8 = select_gemm_allreduce_spec(
            128, 128, 128, ranks=8, dtype="fp8", arch=self.arch
        )
        kern_fp8 = build_dist_gemm(spec_fp8.gemm_plain, arch=self.arch)
        a_u8 = np.full((128, 128), 0x38, dtype=np.uint8)
        b_u8 = np.full((128, 128), 0x38, dtype=np.uint8)
        a_sc = np.full((128, 1), 2.0, dtype=np.float32)
        b_sc = np.full((128, 1), 0.5, dtype=np.float32)
        raw_fp8 = self._run_kernel(
            kern_fp8,
            spec_fp8.gemm_plain.grid,
            (spec_fp8.gemm_plain.gemm.block_size, 1, 1),
            [
                ("P", a_u8.tobytes()),
                ("P", b_u8.tobytes()),
                ("P", a_sc.tobytes()),
                ("P", b_sc.tobytes()),
                ("P", bytes(128 * 128 * 4)),
                ("i", 128),
                ("i", 128),
                ("i", 128),
            ],
            out_arg_idx=4,
        )
        got_f32 = np.frombuffer(raw_fp8, dtype=np.float32).reshape(128, 128)
        self.assertTrue(np.all(np.isfinite(got_f32)) and float(got_f32.min()) > 0.0)


if __name__ == "__main__":
    unittest.main()
