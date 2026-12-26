# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU-only unit tests for gfx950 fp8 3D decode verification kernarg packing.

Verifies that ``fp8_decode_3d_verify`` packs the trailing i32
``RUNTIME_KERNARG_FIELDS`` (136 B for the segment kernel with
``num_query_heads``, ``num_kv_heads``, ``sliding_window`` at offset 124;
44 B for the reduce kernel with ``num_query_heads`` at offset 40) and poisons
workspace/output buffers with NaN bytes before launch.

No GPU needed:

    python3 -m pytest rocke/library/tests/test_fp8_decode_3d_verify.py
"""

from __future__ import annotations

from pathlib import Path
import struct
import unittest

import builders.gfx950.attention.decode.fp8_decode_3d_verify as verify_mod
import kernels.common.attention_unified as au


def _signature_nbytes(signature: list[dict]) -> int:
    total = 0
    for arg in signature:
        ty = arg["type"]
        if ty.startswith("ptr<") or ty in ("i64", "u64", "f64"):
            total += 8
        elif ty in ("i32", "u32", "f32"):
            total += 4
        else:
            raise AssertionError(f"unexpected kernarg type {ty!r}")
    return total


class TestFp8Decode3DVerifyKernargs(unittest.TestCase):
    def test_pack_3d_kernargs_lengths_and_trailing_fields(self):
        Spec3D, ReduceSpec, _, _, _ = au._tiled_3d_impl("gfx950")
        for sliding_window in (0, 128):
            with self.subTest(sliding_window=sliding_window):
                problem = au.UnifiedAttentionProblem(
                    total_q=1,
                    num_seqs=1,
                    num_query_heads=64,
                    num_kv_heads=8,
                    head_size=64,
                    block_size=16,
                    max_seqlen_q=1,
                    max_seqlen_k=2048,
                    dtype="bf16",
                    q_dtype="bf16",
                    sliding_window=sliding_window,
                    use_sinks=False,
                    use_fp8=True,
                    num_cus=256,
                    num_kv_blocks=132,
                )
                seg_packed, red_packed = verify_mod._pack_3d_kernargs(
                    seg_spec_cls=Spec3D,
                    red_spec_cls=ReduceSpec,
                    problem=problem,
                    od=0x1000,
                    segm_out_d=0x2000,
                    segm_max_d=0x3000,
                    segm_exp_d=0x4000,
                    qd=0x5000,
                    kd=0x6000,
                    vd=0x7000,
                    sink_d=0x8000,
                    bt_d=0x9000,
                    sl_d=0xA000,
                    alibi_d=0xB000,
                    qq_d=0xC000,
                    cuq_d=0xD000,
                    scale=0.125,
                    k_scale=1.0,
                    v_scale=1.0,
                    num_seqs=1,
                    block_table_stride=128,
                )

                self.assertEqual(len(seg_packed), 136)
                self.assertEqual(len(red_packed), 44)
                self.assertEqual(
                    struct.unpack_from("<iii", seg_packed, 124),
                    (64, 8, sliding_window),
                )
                self.assertEqual(struct.unpack_from("<i", red_packed, 40), (64,))

                seg_sig, red_sig = au.tiled_3d_signatures(
                    "gfx950", "bf16", kv_dtype="fp8e4m3"
                )
                self.assertEqual(len(seg_packed), _signature_nbytes(seg_sig))
                self.assertEqual(len(red_packed), _signature_nbytes(red_sig))

    def test_verify_and_sweep_poison_buffers_with_nan_bytes(self):
        library_root = Path(__file__).resolve().parents[1]
        for rel in (
            "builders/gfx950/attention/decode/fp8_decode_3d_verify.py",
            "benchmarks/gfx950/attention/decode/fp8_decode_nseg_sweep.py",
        ):
            src = (library_root / rel).read_text(encoding="utf-8")
            with self.subTest(file=rel):
                self.assertIn("rt.memset(od, 0xFF", src)
                self.assertIn("rt.memset(segm_out_d, 0xFF", src)
                self.assertIn("rt.memset(segm_max_d, 0xFF", src)
                self.assertIn("rt.memset(segm_exp_d, 0xFF", src)


if __name__ == "__main__":
    unittest.main()
