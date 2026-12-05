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
import pytest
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
from rocke.runtime.hip_module import Runtime, get_device_arch, get_device_count

pytestmark = pytest.mark.gpu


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
            from rocke.tests.lanes import skip_needing_arch

            skip_needing_arch(
                SUPPORTED_SDMA_ARCHES,
                reason=f"requires local GPU in {sorted(SUPPORTED_SDMA_ARCHES)}",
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

        # 3. fp8 -> fp32 BlockScaleGemmSpec plain GEMM with varying non-reciprocal scales
        #    (0x38 = 0.5 in gfx942 e4m3fnuz, 1.0 in gfx950 e4m3fn).
        spec_fp8 = select_gemm_allreduce_spec(
            128, 128, 128, ranks=8, dtype="fp8", arch=self.arch
        )
        kern_fp8 = build_dist_gemm(spec_fp8.gemm_plain, arch=self.arch)
        a_u8 = np.full((128, 128), 0x38, dtype=np.uint8)
        b_u8 = np.full((128, 128), 0x38, dtype=np.uint8)
        a_sc = (1.5 + 0.25 * (np.arange(128, dtype=np.float32) % 4)).reshape(128, 1)
        b_sc = (0.75 + 0.5 * (np.arange(128, dtype=np.float32) % 3)).reshape(128, 1)
        raw_fp8 = self._run_kernel(
            kern_fp8,
            spec_fp8.gemm_plain.grid,
            (spec_fp8.gemm_plain.block_size, 1, 1),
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
        fp8_val = 0.5 if self.arch == "gfx942" else 1.0
        ref_f32 = (128.0 * fp8_val * fp8_val) * (a_sc @ b_sc.T)
        np.testing.assert_allclose(got_f32, ref_f32, rtol=0.0, atol=1e-4)

    def test_flag_wait_ge_and_monotonic_store_gpu_numeric(self) -> None:
        """global_flag_wait_ge exits immediately when flag > expect (C++ & Python backends)."""
        import os

        from rocke.core.ir import I32, IRBuilder, PtrType
        from rocke.core.native_engine import native_lowering_available

        wb = IRBuilder("wait_ge_and_store", capture_loc=False)
        f_p = wb.param("flag", PtrType(I32, "global"))
        out_p = wb.param("out", PtrType(I32, "global"))
        exp_p = wb.param("expect", I32)
        wb.global_flag_wait_ge(f_p, wb.const_i32(0), exp_p)
        wb.global_store(
            out_p, wb.const_i32(0), wb.const_i32(42), align=4, ordering="monotonic"
        )
        wb.ret()

        backends = ["python"]
        if native_lowering_available():
            backends.append("cpp")

        prev_b = os.environ.get("ROCKE_BACKEND")
        prev_s = os.environ.get("ROCKE_CPP_STRICT")
        try:
            os.environ["ROCKE_CPP_STRICT"] = "1"
            for bk in backends:
                os.environ["ROCKE_BACKEND"] = bk
                raw = self._run_kernel(
                    wb.kernel,
                    (1, 1, 1),
                    (1, 1, 1),
                    [
                        ("P", struct.pack("<i", 8)),
                        ("P", struct.pack("<i", -1)),
                        ("i", 7),
                    ],
                    out_arg_idx=1,
                )
                self.assertEqual(struct.unpack("<i", raw)[0], 42, f"backend={bk}")
        finally:
            if prev_b is None:
                os.environ.pop("ROCKE_BACKEND", None)
            else:
                os.environ["ROCKE_BACKEND"] = prev_b
            if prev_s is None:
                os.environ.pop("ROCKE_CPP_STRICT", None)
            else:
                os.environ["ROCKE_CPP_STRICT"] = prev_s

    def test_global_flag_wait_ge_and_ordered_store_hipcc_gpu(self) -> None:
        """Emitted HIP lowering for wait_ge + ordered store compiles via hipcc and runs on GPU."""
        import shutil
        import subprocess
        import tempfile

        from rocke.core.ir import I32, IRBuilder, PtrType
        from rocke.core.lower_hip import lower_kernel_to_hip
        from rocke.tests.compiler_tools import require_hipcc

        require_hipcc()
        hipcc = shutil.which("hipcc")
        assert hipcc is not None
        assert self.arch is not None

        wb = IRBuilder("wait_ge_and_store", capture_loc=False)
        f_p = wb.param("flag", PtrType(I32, "global"))
        out_p = wb.param("out", PtrType(I32, "global"))
        exp_p = wb.param("expect", I32)
        wb.global_flag_wait_ge(f_p, wb.const_i32(0), exp_p)
        wb.global_store(
            out_p, wb.const_i32(0), wb.const_i32(42), align=4, ordering="monotonic"
        )
        wb.ret()

        hip_src = lower_kernel_to_hip(wb.kernel, arch=self.arch)
        with tempfile.TemporaryDirectory() as td:
            src_f = f"{td}/wait_ge.hip"
            hsaco_f = f"{td}/wait_ge.hsaco"
            with open(src_f, "w") as fh:
                fh.write(hip_src)
            subprocess.run(
                [
                    hipcc,
                    "--genco",
                    f"--offload-arch={self.arch}",
                    src_f,
                    "-o",
                    hsaco_f,
                ],
                check=True,
                timeout=60,
            )
            with open(hsaco_f, "rb") as fh:
                hsaco = fh.read()
        rt = Runtime()
        mod = rt.load_module(hsaco)
        d_flag = rt.alloc(4)
        d_out = rt.alloc(4)
        try:
            rt.memcpy_h2d(d_flag, (ctypes.c_int32 * 1)(8), 4)
            rt.memcpy_h2d(d_out, (ctypes.c_int32 * 1)(-1), 4)
            packed = struct.pack("<QQi", d_flag, d_out, 7)
            rt.launch(
                mod.get_function("wait_ge_and_store"), (1, 1, 1), (1, 1, 1), packed
            )
            rt.sync()
            res = (ctypes.c_int32 * 1)()
            rt.memcpy_d2h(res, d_out, 4)
            self.assertEqual(res[0], 42)
        finally:
            rt.free(d_flag)
            rt.free(d_out)
            mod.unload()

    def test_direct_dist_gemm_sentinel_filled_outputs_numeric(self) -> None:
        """Direct DistGemmSpec(512, 64, 128, fused=False) writes every element of sentinel-filled C."""
        from rocke.instances import DistGemmSpec

        assert self.arch is not None
        rng = np.random.default_rng(19)
        m, n, k = 512, 64, 128

        # 1. FP32 direct constructor
        spec_f32 = DistGemmSpec(m, n, k, dtype="fp32", fused=False)
        kern_f32 = build_dist_gemm(spec_f32, arch=self.arch)
        a_f32 = rng.uniform(-0.5, 0.5, size=(m, k)).astype(np.float32)
        b_f32 = rng.uniform(-0.5, 0.5, size=(n, k)).astype(np.float32)
        sentinel_f32 = np.full((m, n), -9999.0, dtype=np.float32)
        raw_f32 = self._run_kernel(
            kern_f32,
            spec_f32.grid,
            (spec_f32.block_size, 1, 1),
            [
                ("P", a_f32.tobytes()),
                ("P", b_f32.tobytes()),
                ("P", sentinel_f32.tobytes()),
                ("i", m),
                ("i", n),
                ("i", k),
            ],
            out_arg_idx=2,
        )
        got_f32 = np.frombuffer(raw_f32, dtype=np.float32).reshape(m, n)
        ref_f32 = a_f32 @ b_f32.T
        np.testing.assert_allclose(got_f32, ref_f32, atol=1e-4, rtol=1e-4)

        # 2. INT8 direct constructor
        spec_i8 = DistGemmSpec(m, n, k, dtype="int8", fused=False)
        kern_i8 = build_dist_gemm(spec_i8, arch=self.arch)
        a_i8 = rng.integers(-4, 5, size=(m, k), dtype=np.int8)
        b_i8 = rng.integers(-4, 5, size=(n, k), dtype=np.int8)
        sentinel_i32 = np.full((m, n), 0x5A5A5A5A, dtype=np.int32)
        raw_i8 = self._run_kernel(
            kern_i8,
            spec_i8.grid,
            (spec_i8.block_size, 1, 1),
            [
                ("P", a_i8.tobytes()),
                ("P", b_i8.tobytes()),
                ("P", sentinel_i32.tobytes()),
                ("i", m),
                ("i", n),
                ("i", k),
            ],
            out_arg_idx=2,
        )
        got_i32 = np.frombuffer(raw_i8, dtype=np.int32).reshape(m, n)
        ref_i32 = a_i8.astype(np.int32) @ b_i8.astype(np.int32).T
        np.testing.assert_array_equal(got_i32, ref_i32)

        # 3. FP8 direct constructor with varying non-reciprocal scales
        spec_fp8 = DistGemmSpec(m, n, k, dtype="fp8", fused=False)
        kern_fp8 = build_dist_gemm(spec_fp8, arch=self.arch)
        a_u8 = np.full((m, k), 0x38, dtype=np.uint8)
        b_u8 = np.full((n, k), 0x38, dtype=np.uint8)
        a_sc = (1.25 + 0.5 * (np.arange(m, dtype=np.float32) % 4)).reshape(m, 1)
        b_sc = (0.75 + 0.25 * (np.arange(n, dtype=np.float32) % 3)).reshape(n, 1)
        sentinel_fp8 = np.full((m, n), -9999.0, dtype=np.float32)
        raw_fp8 = self._run_kernel(
            kern_fp8,
            spec_fp8.grid,
            (spec_fp8.block_size, 1, 1),
            [
                ("P", a_u8.tobytes()),
                ("P", b_u8.tobytes()),
                ("P", a_sc.tobytes()),
                ("P", b_sc.tobytes()),
                ("P", sentinel_fp8.tobytes()),
                ("i", m),
                ("i", n),
                ("i", k),
            ],
            out_arg_idx=4,
        )
        got_fp8 = np.frombuffer(raw_fp8, dtype=np.float32).reshape(m, n)
        fp8_val = 0.5 if self.arch == "gfx942" else 1.0
        ref_fp8 = (float(k) * fp8_val * fp8_val) * (a_sc @ b_sc.T)
        np.testing.assert_allclose(got_fp8, ref_fp8, rtol=0.0, atol=1e-4)

    def test_per_lane_ordered_fold_and_row_norm_cancellation_and_nan_numeric(
        self,
    ) -> None:
        """vec=8 fold and row-norm builders honor per-element orders (group_shift=0) & NaN priority."""
        assert self.arch is not None
        ranks = 4
        owner = 1
        row_width = 1024
        m_shard = 2
        shard = m_shard * row_width
        layout = make_window_layout(2 * ranks * shard, ranks=ranks)

        # Contributors [256, 1, -256, 0]:
        #   order (0,1,2,3): ((256 + 1) + -256) + 0 = (256 + -256) + 0 = 0x0000
        #   order (0,2,1,3): ((256 + -256) + 1) + 0 = (0 + 1) + 0      = 0x3f80
        vals = [256.0, 1.0, -256.0, 0.0]
        win_u16 = np.zeros(layout.window_bytes // 2, dtype=np.uint16)
        for snd, v in enumerate(vals):
            off = (layout.input_off if snd == owner else layout.recv_off) // 2
            base = off + snd * shard
            win_u16[base : base + shard] = _f32_to_bf16_u16(
                np.full(shard, v, dtype=np.float32)
            )

        # Inject two distinct NaN payloads on the last 8 elements to test NaN priority mask.
        # qNaN1 = 0x7FC1 on rank 0, qNaN2 = 0x7FC2 on rank 2; mask bit 0 selects incoming qNaN vs keeping prior.
        nan_off = shard - 8
        for snd, word in ((0, 0x7FC1), (1, 0x3F80), (2, 0x7FC2), (3, 0x0000)):
            off = (layout.input_off if snd == owner else layout.recv_off) // 2
            win_u16[off + snd * shard + nan_off : off + snd * shard + shard] = (
                np.uint16(word)
            )

        order_a = _pack_order((0, 1, 2, 3))
        order_b = _pack_order((0, 2, 1, 3))
        orders = np.empty(shard, dtype=np.uint64)
        orders[0::2] = order_a
        orders[1::2] = order_b
        # For the NaN tail: alternate keeping prior qNaN (mask=0) vs taking incoming qNaN at j=1 (bit 0 = 1).
        orders[nan_off::2] = order_b | (0 << 24)  # (0,2,1,3) keep prior 0x7FC1
        orders[nan_off + 1 :: 2] = order_b | (1 << 24)  # (0,2,1,3) take incoming 0x7FC2

        # 1. Compare scalar (vec=1) and 8-lane (vec=8) OrderedFold with group_shift=0.
        spec_s = OrderedFoldSpec(
            shard_elems=shard,
            name="fold_scalar_per_lane",
            ranks=ranks,
            dtype="bf16",
            input_off=layout.input_off,
            recv_off=layout.recv_off,
            block_size=256,
            unroll=1,
            vec=1,
        )
        spec_v = OrderedFoldSpec(
            shard_elems=shard,
            name="fold_vec8_per_lane",
            ranks=ranks,
            dtype="bf16",
            input_off=layout.input_off,
            recv_off=layout.recv_off,
            block_size=256,
            unroll=1,
            vec=8,
        )
        raw_s = self._run_kernel(
            build_ordered_fold(spec_s, arch=self.arch),
            spec_s.grid,
            (spec_s.block_size, 1, 1),
            [
                ("P", win_u16.tobytes()),
                ("P", orders.tobytes()),
                ("P", bytes(shard * 2)),
                ("i", owner),
                ("i", 0),  # group_shift=0
            ],
            out_arg_idx=2,
        )
        raw_v = self._run_kernel(
            build_ordered_fold(spec_v, arch=self.arch),
            spec_v.grid,
            (spec_v.block_size, 1, 1),
            [
                ("P", win_u16.tobytes()),
                ("P", orders.tobytes()),
                ("P", bytes(shard * 2)),
                ("i", owner),
                ("i", 0),  # group_shift=0
            ],
            out_arg_idx=2,
        )
        got_s = np.frombuffer(raw_s, dtype=np.uint16)
        got_v = np.frombuffer(raw_v, dtype=np.uint16)
        np.testing.assert_array_equal(got_v, got_s)
        expected_head = np.array([0x0000, 0x3F80] * 4, dtype=np.uint16)
        np.testing.assert_array_equal(got_v[:8], expected_head)
        expected_nan = np.array([0x7FC1, 0x7FC2] * 4, dtype=np.uint16)
        np.testing.assert_array_equal(got_v[nan_off:], expected_nan)

        # 2. Both row-norm builders honor per-element orders with group_shift=0 on cancellation inputs
        #    (row 0 has cancellation [0, 1, 0, 1, ...]; row 1 has all-0 order (0,1,2,3) -> distinct RMS).
        win_fin = np.zeros(layout.window_bytes // 2, dtype=np.uint16)
        for snd, v in enumerate(vals):
            off = (layout.input_off if snd == owner else layout.recv_off) // 2
            base = off + snd * shard
            win_fin[base : base + shard] = _f32_to_bf16_u16(
                np.full(shard, v, dtype=np.float32)
            )
        orders_fin = np.empty(shard, dtype=np.uint64)
        orders_fin[:row_width:2] = order_a  # 0.0
        orders_fin[1:row_width:2] = order_b  # 1.0
        orders_fin[row_width:] = order_a  # all 0.0 on row 1
        res_u16 = np.zeros(shard, dtype=np.uint16)
        gam_u16 = _f32_to_bf16_u16(np.ones(row_width, dtype=np.float32))
        beta_u16 = np.zeros(row_width, dtype=np.uint16)

        # Reference reduced tensor: row 0 = [0, 1, 0, 1, ...], row 1 = [0, 0, ...]
        ref_reduced = np.zeros((m_shard, row_width), dtype=np.float32)
        ref_reduced[0, 1::2] = 1.0

        # 2a. residual_rmsnorm
        spec_rrms = OrderedFoldSpec(
            shard_elems=shard,
            name="fold_res_rmsnorm_per_lane",
            ranks=ranks,
            dtype="bf16",
            input_off=layout.input_off,
            recv_off=layout.recv_off,
            block_size=256,
            unroll=1,
            vec=4,
            wait_chunks=0,
            epilogue=FoldEpilogueSpec(
                kind="residual_rmsnorm", row_width=row_width, eps=1e-6
            ),
        )
        raw_rrms = self._run_kernel(
            build_ordered_fold(spec_rrms, arch=self.arch),
            spec_rrms.grid,
            (spec_rrms.block_size, 1, 1),
            [
                ("P", win_fin.tobytes()),
                ("P", orders_fin.tobytes()),
                ("P", res_u16.tobytes()),
                ("P", gam_u16.tobytes()),
                ("P", bytes(shard * 2)),
                ("i", owner),
                ("i", 0),
            ],
            out_arg_idx=4,
        )
        got_rrms = _bf16_u16_to_f32(
            np.frombuffer(raw_rrms, dtype=np.uint16).reshape(m_shard, row_width)
        )
        # Row 0: mean(x^2)=0.5, inv_rms=sqrt(2)~1.4142 -> odd cols ~1.414, even cols 0.0; Row 1: all 0.0
        ref_rrms = ref_reduced / np.sqrt(
            np.mean(ref_reduced * ref_reduced, axis=1, keepdims=True) + 1e-6
        )
        np.testing.assert_allclose(got_rrms, ref_rrms, atol=2e-2, rtol=2e-2)
        self.assertTrue(np.all(got_rrms[1] == 0.0))

        # 2b. layernorm via _build_ordered_fold_row_norm
        spec_ln = OrderedFoldSpec(
            shard_elems=shard,
            name="fold_layernorm_per_lane",
            ranks=ranks,
            dtype="bf16",
            input_off=layout.input_off,
            recv_off=layout.recv_off,
            block_size=256,
            unroll=1,
            vec=4,
            wait_chunks=0,
            epilogue=FoldEpilogueSpec(kind="layernorm", row_width=row_width, eps=1e-5),
        )
        raw_ln = self._run_kernel(
            build_ordered_fold(spec_ln, arch=self.arch),
            spec_ln.grid,
            (spec_ln.block_size, 1, 1),
            [
                ("P", win_fin.tobytes()),
                ("P", orders_fin.tobytes()),
                ("P", gam_u16.tobytes()),
                ("P", beta_u16.tobytes()),
                ("P", bytes(shard * 2)),
                ("i", owner),
                ("i", 0),
            ],
            out_arg_idx=4,
        )
        got_ln = _bf16_u16_to_f32(
            np.frombuffer(raw_ln, dtype=np.uint16).reshape(m_shard, row_width)
        )
        mean = np.mean(ref_reduced, axis=1, keepdims=True)
        var = np.mean((ref_reduced - mean) ** 2, axis=1, keepdims=True)
        ref_ln = (ref_reduced - mean) / np.sqrt(var + 1e-5)
        np.testing.assert_allclose(got_ln, ref_ln, atol=2e-2, rtol=2e-2)

    def test_ordered_fold_dtype_changing_cast_epilogue_numeric(self) -> None:
        """FP32 fold with terminal BF16 Cast writes exact BF16 words with 2-byte indexing."""
        from rocke.core.ir import BF16, F32
        from rocke.helpers.fuse import Cast

        assert self.arch is not None
        ranks = 4
        owner = 0
        shard = 1024
        layout = make_window_layout(4 * ranks * shard, ranks=ranks)
        rng = np.random.default_rng(29)

        win_f32 = np.zeros(layout.window_bytes // 4, dtype=np.float32)
        shards = [
            rng.uniform(-2.0, 2.0, size=shard).astype(np.float32) for _ in range(ranks)
        ]
        for snd, arr in enumerate(shards):
            off = (layout.input_off if snd == owner else layout.recv_off) // 4
            win_f32[off + snd * shard : off + (snd + 1) * shard] = arr

        order = _pack_order((3, 1, 0, 2))
        orders = np.full(1, order, dtype=np.uint64)

        # 1. FP32 -> BF16 terminal Cast with nonzero BiasAdd
        bias_f32 = rng.uniform(-1.0, 1.0, size=256).astype(np.float32)
        spec_cast = OrderedFoldSpec(
            shard_elems=shard,
            name="fold_fp32_bias_cast_bf16",
            ranks=ranks,
            dtype="fp32",
            input_off=layout.input_off,
            recv_off=layout.recv_off,
            block_size=256,
            unroll=1,
            vec=1,
            epilogue=FoldEpilogueSpec(
                kind="pointwise",
                row_width=256,
                ops=(BiasAdd("bias", dtype="fp32"), Cast(F32, BF16)),
            ),
        )
        kern_cast = build_ordered_fold(spec_cast, arch=self.arch)
        sentinel_bf16 = np.full(shard, 0xDEAD, dtype=np.uint16)
        raw_cast = self._run_kernel(
            kern_cast,
            spec_cast.grid,
            (spec_cast.block_size, 1, 1),
            [
                ("P", win_f32.tobytes()),
                ("P", orders.tobytes()),
                ("P", sentinel_bf16.tobytes()),
                ("i", owner),
                ("i", 10),
                ("P", bias_f32.tobytes()),
            ],
            out_arg_idx=2,
        )
        got_bf16 = np.frombuffer(raw_cast, dtype=np.uint16)
        ref_f32 = shards[3].copy()
        for snd in (1, 0, 2):
            ref_f32 = ref_f32 + shards[snd]
        ref_f32 = ref_f32 + np.tile(bias_f32, shard // 256)
        ref_bf16 = _f32_to_bf16_u16(ref_f32)
        np.testing.assert_array_equal(got_bf16, ref_bf16)

    def test_flag_wait_u64_boundary_wrap_gpu_numeric(self) -> None:
        """Two-WG active producer/consumer verifies global_flag_wait_u64 across 32-bit boundaries."""
        import os

        from rocke.core.ir import I64, IRBuilder, PtrType

        # WG 0 (consumer) starts with flag strictly below expect and waits on
        # global_flag_wait_u64; WG 1 (producer) delays, checks consumer has not
        # written out[0] yet, writes payload, and releases the full 64-bit threshold.
        wb = IRBuilder("wait_u64_active_producer", capture_loc=False)
        wb.kernel.attrs["workgroup_size"] = 64
        f_p = wb.param("flag", PtrType(I64, "global"))
        pay_p = wb.param("payload", PtrType(I64, "global"))
        out_p = wb.param("out", PtrType(I64, "global"))
        exp_p = wb.param("expect", I64)
        c32, c64 = wb.const_i32, wb.const_i64
        is_lane0 = wb.cmp_eq(wb.thread_id_x(), c32(0))
        with wb.scf_if(is_lane0):
            br = wb.scf_if_else(wb.cmp_eq(wb.block_id_x(), c32(0)))
            with br as (cons, prod):
                with cons:
                    wb.global_flag_wait_u64(f_p, c32(0), exp_p, scope="system")
                    got_pay = wb.global_load_i64(pay_p, c32(0), align=8)
                    got_flag = wb.global_load_i64(f_p, c32(0), align=8)
                    wb.global_store(
                        out_p,
                        c32(0),
                        wb.add_nuw(got_pay, got_flag),
                        align=8,
                        ordering="release",
                    )
                with prod:
                    with wb.scf_for_iter(
                        c32(0), c32(4096), c32(1), [("spin", c64(0))], iv_name="d"
                    ) as (_iv, args):
                        wb.scf_yield(wb.add_nuw(args[0], c64(1)))
                    before = wb.global_load_i64(out_p, c32(0), align=8)
                    wb.global_store(
                        out_p, c32(1), before, align=8, ordering="monotonic"
                    )
                    wb.global_store(
                        pay_p,
                        c32(0),
                        c64(0x123456789ABC),
                        align=8,
                        ordering="monotonic",
                    )
                    wb.global_store(f_p, c32(0), exp_p, align=8, ordering="release")
        wb.ret()

        from rocke.core.native_engine import native_lowering_available

        backends = ["python"]
        if native_lowering_available():
            backends.append("cpp")

        prev_b = os.environ.get("ROCKE_BACKEND")
        prev_s = os.environ.get("ROCKE_CPP_STRICT")
        try:
            os.environ["ROCKE_CPP_STRICT"] = "1"
            for bk in backends:
                os.environ["ROCKE_BACKEND"] = bk
                for start_val, expect_val in (
                    (0x7FFFFFFF, 0x80000000),
                    (0xFFFFFFFF, 0x100000000),
                ):
                    raw = self._run_kernel(
                        wb.kernel,
                        (2, 1, 1),
                        (64, 1, 1),
                        [
                            ("P", struct.pack("<Q", start_val)),
                            ("P", struct.pack("<Q", 0)),
                            ("P", struct.pack("<QQ", 0, 99)),
                            ("Q", expect_val),
                        ],
                        out_arg_idx=2,
                    )
                    got_sum, observed_before = struct.unpack("<QQ", raw)
                    self.assertEqual(
                        observed_before,
                        0,
                        f"consumer exited prematurely while flag={hex(start_val)} < {hex(expect_val)} ({bk})",
                    )
                    self.assertEqual(
                        got_sum,
                        0x123456789ABC + expect_val,
                        f"backend={bk}, start={hex(start_val)}, expect={hex(expect_val)}",
                    )
        finally:
            if prev_b is None:
                os.environ.pop("ROCKE_BACKEND", None)
            else:
                os.environ["ROCKE_BACKEND"] = prev_b
            if prev_s is None:
                os.environ.pop("ROCKE_CPP_STRICT", None)
            else:
                os.environ["ROCKE_CPP_STRICT"] = prev_s

    def test_dispatcher_execution_and_provider_unavailable_fallback_gpu(self) -> None:
        """Dispatcher-selected candidate executes on GPU and falls back cleanly when SDMA is absent."""
        from rocke.dispatch.families.distributed import (
            NATIVE_REGISTERED,
            DistributedRequest,
            compile_portfolio,
            default_gemm_allreduce_bindings,
            dispatch_distributed,
            gemm_allreduce_graph,
        )
        from rocke.helpers.distributed import Machine, Reduction

        assert self.arch is not None
        req = DistributedRequest(
            m=128, n=128, k=128, ranks=4, dtype="bf16", arch=self.arch
        )
        disp = dispatch_distributed(req)
        self.assertIsNotNone(disp)
        mod = disp.build()
        plain_k = mod.companions["plain_gemm"]
        rng = np.random.default_rng(77)
        a_f32 = rng.standard_normal((128, 128)).astype(np.float32) * 0.25
        b_f32 = rng.standard_normal((128, 128)).astype(np.float32) * 0.25
        a_u16 = _f32_to_bf16_u16(a_f32)
        b_u16 = _f32_to_bf16_u16(b_f32)
        raw = self._run_kernel(
            plain_k,
            disp.spec.gemm_plain.grid,
            (disp.spec.gemm_plain.block_size, 1, 1),
            [
                ("P", a_u16.tobytes()),
                ("P", b_u16.tobytes()),
                ("P", bytes(128 * 128 * 2)),
                ("i", 128),
                ("i", 128),
                ("i", 128),
            ],
            out_arg_idx=2,
        )
        got = _bf16_u16_to_f32(np.frombuffer(raw, dtype=np.uint16).reshape(128, 128))
        ref = _bf16_u16_to_f32(a_u16) @ _bf16_u16_to_f32(b_u16).T
        np.testing.assert_allclose(got, ref, rtol=1e-2, atol=2e-2)

        # Also execute the dispatcher-selected ordered fold (standalone
        # wait_chunks=0 form, no external provider bitcode required) across 2
        # consecutive generations on reused device buffers.
        from dataclasses import replace

        fold_spec = replace(disp.spec.fold, wait_chunks=0)
        fold_k = build_ordered_fold(fold_spec, arch=self.arch)
        ranks = fold_spec.ranks
        shard_elems = fold_spec.shard_elems
        art_fold = compile_kernel(fold_k, arch=self.arch)
        rt = Runtime()
        fmod = rt.load_module(art_fold.hsaco)
        d_win = rt.alloc(disp.spec.layout.window_bytes)
        d_orders = rt.alloc(ranks * 8)
        d_out = rt.alloc(shard_elems * 2)
        try:
            order = tuple(range(ranks))
            ord_arr = (ctypes.c_uint64 * ranks)(
                *(_pack_order(order) for _ in range(ranks))
            )
            rt.memcpy_h2d(d_orders, ord_arr, ranks * 8)
            for gen in (1, 2):
                shards = [
                    _f32_to_bf16_u16(
                        rng.standard_normal(shard_elems).astype(np.float32) * 0.25
                        + 0.05 * gen
                    )
                    for _ in range(ranks)
                ]
                for r in range(ranks):
                    base = (
                        disp.spec.layout.input_off
                        if r == 0
                        else disp.spec.layout.recv_off
                    )
                    off = base + r * disp.spec.layout.slice_bytes
                    raw_s = shards[r].tobytes()
                    rt.memcpy_h2d(
                        d_win + off,
                        (ctypes.c_ubyte * len(raw_s)).from_buffer_copy(raw_s),
                        len(raw_s),
                    )
                packed = struct.pack("<QQQii", d_win, d_orders, d_out, 0, 30)
                rt.launch(
                    fmod.get_function(fold_k.name),
                    fold_spec.grid,
                    (fold_spec.block_size, 1, 1),
                    packed,
                )
                rt.sync()
                out_u16 = (ctypes.c_uint16 * shard_elems)()
                rt.memcpy_d2h(out_u16, d_out, shard_elems * 2)
                got_u16 = np.ctypeslib.as_array(out_u16)
                acc = shards[order[0]]
                for r in order[1:]:
                    acc = _f32_to_bf16_u16(
                        _bf16_u16_to_f32(acc) + _bf16_u16_to_f32(shards[r])
                    )
                np.testing.assert_array_equal(got_u16, acc)
        finally:
            rt.free(d_win)
            rt.free(d_orders)
            rt.free(d_out)
            fmod.unload()

        # Provider-unavailable route falls back cleanly to bound native callable.
        nodes = (0,) * 4
        rule = Reduction({(0,): (((0, 1), 2), 3)}, {(0,): 0}, True, frozenset(range(4)))
        g = gemm_allreduce_graph((2048, 1024, 512), dtype="bf16")
        sz, bd = default_gemm_allreduce_bindings((2048, 1024, 512), nodes, rule)
        invoked: list[str] = []
        port = compile_portfolio(
            g,
            sz,
            {},
            Machine(nodes),
            bindings=bd,
            providers={"sdma_available": False, "uncached_window": False},
            factories={NATIVE_REGISTERED: lambda: (invoked.append("rccl"), "ok")[1]},
            arch=self.arch,
        )
        self.assertEqual(port.chosen_backend, NATIVE_REGISTERED)
        self.assertIsNotNone(port.fallback_reason)
        self.assertEqual(port(), "ok")
        self.assertEqual(invoked, ["rccl"])

    def test_dispatcher_fused_collective_multi_gpu_repeated_generations(self) -> None:
        """Dispatcher-selected fused collective executes across repeated generations on multi-GPU."""
        import glob
        import multiprocessing as mp
        import os
        import queue
        import time

        from rocke.dispatch.families.distributed import (
            DistributedRequest,
            dispatch_distributed,
        )
        from rocke.tests.lanes import (
            BUILD_VARIANT,
            import_or_skip_until,
            skip_needing_gpus,
            skip_until,
        )

        n_gpus = get_device_count()
        if n_gpus < 2:
            skip_needing_gpus(
                2, f"multi-GPU fused collective test needs >= 2 GPUs, found {n_gpus}"
            )
        cco = import_or_skip_until("mori.cco", BUILD_VARIANT)
        bc_path = os.environ.get("ROCKE_MORI_CCO_BITCODE", "")
        if not bc_path:
            matches = sorted(
                glob.glob(
                    os.path.expanduser("~/.mori/jit/*/sdma/libmori_cco_device.bc")
                )
                + glob.glob(
                    os.path.expanduser("~/.mori/jit/*/*/sdma/libmori_cco_device.bc")
                )
            )
            bc_path = matches[-1] if matches else ""
        if not bc_path or not os.path.isfile(bc_path):
            skip_until(
                BUILD_VARIANT,
                reason="libmori_cco_device.bc provider bitcode is not available",
            )

        assert self.arch is not None
        ranks = 2 if n_gpus < 4 else (4 if n_gpus < 8 else 8)
        m, n, k = 1024, 1024, 512
        disp = dispatch_distributed(
            DistributedRequest(
                m=m,
                n=n,
                k=k,
                ranks=ranks,
                dtype="bf16",
                arch=self.arch,
            )
        )
        self.assertIsNotNone(disp)
        mod = disp.build()
        spec = disp.spec
        with open(bc_path, "rb") as fh:
            bc_blobs = [fh.read()]
        fused_hsaco = compile_kernel(
            mod.primary, arch=self.arch, device_bitcode=bc_blobs
        ).hsaco
        fold_hsaco = compile_kernel(
            mod.companions["fold"], arch=self.arch, device_bitcode=bc_blobs
        ).hsaco
        gather_hsaco = compile_kernel(
            mod.companions["gather"], arch=self.arch, device_bitcode=bc_blobs
        ).hsaco

        gens = 3
        uid = bytes(cco.Communicator.get_unique_id())
        ctx = mp.get_context("spawn")
        err_q: mp.Queue = ctx.Queue()
        procs = [
            ctx.Process(
                target=_mori_dispatcher_rank_worker,
                args=(
                    r,
                    ranks,
                    gens,
                    uid,
                    spec,
                    mod.primary.name,
                    mod.companions["fold"].name,
                    mod.companions["gather"].name,
                    fused_hsaco,
                    fold_hsaco,
                    gather_hsaco,
                    err_q,
                ),
            )
            for r in range(ranks)
        ]
        import sys
        from pathlib import Path

        pkg_depth = __name__.count(".")
        import_root = Path(__file__).resolve().parent
        for _ in range(pkg_depth):
            import_root = import_root.parent
        import_root_str = str(import_root)
        added_path = import_root_str not in sys.path
        if added_path:
            sys.path.insert(0, import_root_str)
        errors = []

        def _drain_errors() -> None:
            while True:
                try:
                    errors.append(err_q.get_nowait())
                except queue.Empty:
                    break

        try:
            for proc in procs:
                proc.start()
            deadline = time.monotonic() + 120.0
            while any(proc.is_alive() for proc in procs):
                _drain_errors()
                if (
                    any(proc.exitcode not in (None, 0) for proc in procs)
                    or time.monotonic() >= deadline
                ):
                    break
                time.sleep(0.1)
            for proc in procs:
                _drain_errors()
                rem = max(0.0, deadline - time.monotonic())
                proc.join(timeout=min(rem, 1.0))
        finally:
            if added_path and import_root_str in sys.path:
                sys.path.remove(import_root_str)
            for proc in procs:
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=5)
                    if proc.is_alive():
                        proc.kill()
                        proc.join(timeout=5)
            _drain_errors()
        for proc in procs:
            self.assertEqual(proc.exitcode, 0, f"worker failed: {errors}")
        self.assertEqual(errors, [])


def _mori_dispatcher_rank_worker(
    rank: int,
    ranks: int,
    gens: int,
    uid: bytes,
    spec,
    fused_name: str,
    fold_name: str,
    gather_name: str,
    fused_hsaco: bytes,
    fold_hsaco: bytes,
    gather_hsaco: bytes,
    err_q,
) -> None:
    """Spawned rank worker for ``test_dispatcher_fused_collective_multi_gpu_repeated_generations``."""
    from mori import cco  # type: ignore[import-not-found]
    from rocke.runtime import hip_module

    try:
        rc = hip_module._hipSetDevice(rank)
        if rc != 0:
            raise RuntimeError(f"hipSetDevice({rank}) failed with code {rc}")
        rt = hip_module.Runtime()
        comm_spec = spec.gemm_fused.comm
        assert comm_spec is not None
        m, n, k = spec.gemm_fused.m, spec.gemm_fused.n, spec.gemm_fused.k
        rng = np.random.default_rng(2026)
        a_bytes_per_gen: list[bytes] = []
        b_bytes_per_gen: list[bytes] = []
        refs: list[np.ndarray] = []
        for _ in range(gens):
            a_all = [
                _f32_to_bf16_u16(rng.standard_normal((m, k)).astype(np.float32) * 0.125)
                for _ in range(ranks)
            ]
            b_all = [
                _f32_to_bf16_u16(rng.standard_normal((n, k)).astype(np.float32) * 0.125)
                for _ in range(ranks)
            ]
            a_bytes_per_gen.append(a_all[rank].tobytes())
            b_bytes_per_gen.append(b_all[rank].tobytes())
            acc_u16 = None
            for r_idx in range(ranks):
                part_u16 = _f32_to_bf16_u16(
                    _bf16_u16_to_f32(a_all[r_idx]) @ _bf16_u16_to_f32(b_all[r_idx]).T
                )
                if acc_u16 is None:
                    acc_u16 = part_u16
                else:
                    acc_u16 = _f32_to_bf16_u16(
                        _bf16_u16_to_f32(acc_u16) + _bf16_u16_to_f32(part_u16)
                    )
            assert acc_u16 is not None
            refs.append(_bf16_u16_to_f32(acc_u16))

        counts_bytes = (
            ranks * (comm_spec.chunks_per_owner + 2) * comm_spec.counter_stride * 4
        )
        with cco.Communicator.init(ranks, rank, cco.UniqueId.from_bytes(uid)) as comm:
            mem = comm.alloc_mem(spec.layout.window_bytes)
            win = comm.register_window(mem.ptr, mem.size)
            req = cco.CCODevCommRequirements()
            req.gda_connection_type = cco.GDA_CONNECTION_NONE
            req.gda_signal_count = 0
            req.gda_counter_count = 0
            req.sdma_queue_count = max(2, comm_spec.chunks_per_owner)
            dc = comm.create_dev_comm(req)
            d_a = rt.alloc(m * k * 2)
            d_b = rt.alloc(n * k * 2)
            d_counts = rt.alloc(counts_bytes)
            d_orders = rt.alloc(ranks * 8)
            d_sig_cursor = rt.alloc(32)
            rt.memset(mem.ptr, 0, spec.layout.window_bytes)
            rt.memset(d_counts, 0, counts_bytes)
            rt.memset(d_sig_cursor, 0, 32)
            order = tuple(range(ranks))
            ord_arr = (ctypes.c_uint64 * ranks)(
                *(_pack_order(order) for _ in range(ranks))
            )
            rt.memcpy_h2d(d_orders, ord_arr, ranks * 8)
            f_mod = rt.load_module(fused_hsaco)
            r_mod = rt.load_module(fold_hsaco)
            g_mod = rt.load_module(gather_hsaco)
            f_fn = f_mod.get_function(fused_name)
            r_fn = r_mod.get_function(fold_name)
            g_fn = g_mod.get_function(gather_name)
            rt.sync()
            comm.barrier()
            outputs: list[np.ndarray] = []
            for gen_idx in range(gens):
                rt.memcpy_h2d(
                    d_a,
                    (ctypes.c_ubyte * len(a_bytes_per_gen[gen_idx])).from_buffer_copy(
                        a_bytes_per_gen[gen_idx]
                    ),
                    len(a_bytes_per_gen[gen_idx]),
                )
                rt.memcpy_h2d(
                    d_b,
                    (ctypes.c_ubyte * len(b_bytes_per_gen[gen_idx])).from_buffer_copy(
                        b_bytes_per_gen[gen_idx]
                    ),
                    len(b_bytes_per_gen[gen_idx]),
                )
                # 1. Fused GEMM + in-kernel SDMA puts + remote signals
                fused_args = struct.pack(
                    "<QQQiii4xQQQii",
                    d_a,
                    d_b,
                    mem.ptr + spec.layout.input_off,
                    m,
                    n,
                    k,
                    dc.ptr,
                    win.handle,
                    d_counts,
                    rank,
                    1,
                )
                rt.launch(
                    f_fn,
                    spec.gemm_fused.grid,
                    (spec.gemm_fused.block_size, 1, 1),
                    fused_args,
                )
                # 2. Ordered fold waiting on in-kernel SDMA remote signals
                out_shard = (
                    mem.ptr
                    + spec.layout.output_off
                    + rank * spec.layout.output_slice_bytes
                )
                if spec.fold.wait_chunks > 0:
                    fold_args = struct.pack(
                        "<QQQiiQQ",
                        mem.ptr,
                        d_orders,
                        out_shard,
                        rank,
                        30,
                        dc.ptr,
                        d_sig_cursor,
                    )
                else:
                    fold_args = struct.pack(
                        "<QQQii",
                        mem.ptr,
                        d_orders,
                        out_shard,
                        rank,
                        30,
                    )
                rt.launch(
                    r_fn,
                    spec.fold.grid,
                    (spec.fold.block_size, 1, 1),
                    fold_args,
                )
                # 3. Gather broadcast of reduced shards across all peers
                if spec.fold.wait_chunks > 0:
                    gather_args = struct.pack(
                        "<QQi4xQ",
                        dc.ptr,
                        win.handle,
                        rank,
                        d_sig_cursor,
                    )
                else:
                    gather_args = struct.pack(
                        "<QQi",
                        dc.ptr,
                        win.handle,
                        rank,
                    )
                rt.launch(
                    g_fn,
                    (1, 1, 1),
                    (64, 1, 1),
                    gather_args,
                )
                rt.sync()
                out_u16 = (ctypes.c_uint16 * (m * n))()
                rt.memcpy_d2h(out_u16, mem.ptr + spec.layout.output_off, m * n * 2)
                outputs.append(
                    _bf16_u16_to_f32(
                        np.ctypeslib.as_array(out_u16).reshape(m, n)
                    ).copy()
                )
                comm.barrier()
            f_mod.unload()
            r_mod.unload()
            g_mod.unload()
            rt.free(d_a)
            rt.free(d_b)
            rt.free(d_counts)
            rt.free(d_orders)
            rt.free(d_sig_cursor)
        for gen_idx in range(gens):
            np.testing.assert_allclose(
                outputs[gen_idx],
                refs[gen_idx],
                rtol=2e-2,
                atol=2e-2,
                err_msg=f"rank={rank} gen={gen_idx + 1} mismatch",
            )
    except Exception as exc:
        err_q.put(f"rank {rank}: {exc!r}")
        raise


if __name__ == "__main__":
    unittest.main()
