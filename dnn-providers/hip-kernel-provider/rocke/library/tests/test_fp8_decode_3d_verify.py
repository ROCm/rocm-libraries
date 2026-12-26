# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU-only unit tests for gfx950 fp8 3D decode verification harness.

Verifies:
- ``_pack_3d_kernargs`` packs segment (136 B) and reduce (44 B) kernargs from
  ``au.tiled_3d_signatures`` with trailing ``RUNTIME_KERNARG_FIELDS`` at
  offsets 124 and 40.
- ``_check_numeric_output`` rejects all-zero outputs (even when ``max|ref| <= tol``),
  NaN, and Inf, while accepting accurate non-zero outputs.
- ``_poison_3d_buffers`` fills the output and split-KV fp32 workspace buffers
  with ``0xFF`` (NaN) bytes via the runtime interface.
- ``fp8_decode_nseg_sweep`` shares the same packing, poisoning, and output-check
  helpers so both scripts stay in lockstep with the kernel ABI.

No GPU needed:

    python3 -m pytest rocke/library/tests/test_fp8_decode_3d_verify.py
"""

from __future__ import annotations

import struct
import unittest

import numpy as np

import benchmarks.gfx950.attention.decode.fp8_decode_nseg_sweep as sweep_mod
import builders.gfx950.attention.decode.fp8_decode_3d_verify as verify_mod
import kernels.common.attention_unified as au
from rocke.runtime.packing import kernarg_slots


def _signature_nbytes(signature: list[dict]) -> int:
    slots = kernarg_slots(signature)
    return 0 if not slots else slots[-1].offset + slots[-1].size


class _StubRuntime:
    """Records memset calls for behavioral poisoning verification."""

    def __init__(self) -> None:
        self.memsets: list[tuple[int, int, int]] = []

    def memset(self, ptr: int, value: int, nbytes: int) -> None:
        self.memsets.append((ptr, value, nbytes))


class TestFp8Decode3DVerify(unittest.TestCase):
    def test_pack_3d_kernargs_lengths_and_trailing_fields(self):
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
                    arch="gfx950",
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

    def test_check_numeric_output_rejects_all_zero_nan_and_inf(self):
        # Cohort references have max|ref| ~ 1.1e-2..2.4e-2, below tol=5e-2.
        ref = np.full((1, 64, 64), 0.015, dtype=np.float32)
        tol = 5e-2

        zeros = np.zeros_like(ref)
        ok, max_abs, has_nan = verify_mod._check_numeric_output(zeros, ref, tol)
        self.assertFalse(ok)
        self.assertFalse(has_nan)
        self.assertLessEqual(max_abs, tol)

        nans = np.full_like(ref, np.nan)
        ok, _, has_nan = verify_mod._check_numeric_output(nans, ref, tol)
        self.assertFalse(ok)
        self.assertTrue(has_nan)

        infs = np.full_like(ref, np.inf)
        ok, _, has_nan = verify_mod._check_numeric_output(infs, ref, tol)
        self.assertFalse(ok)
        self.assertFalse(has_nan)

        good = ref + np.float32(1e-4)
        ok, max_abs, has_nan = verify_mod._check_numeric_output(good, ref, tol)
        self.assertTrue(ok)
        self.assertFalse(has_nan)
        self.assertLessEqual(max_abs, tol)

    def test_poison_3d_buffers_fills_output_and_workspace_with_nan_bytes(self):
        rt = _StubRuntime()
        verify_mod._poison_3d_buffers(
            rt,
            od=0x1000,
            out_nbytes=8192,
            segm_out_d=0x2000,
            segm_max_d=0x3000,
            segm_exp_d=0x4000,
            segm_out_n=262144,
            segm_ml_n=4096,
        )
        self.assertEqual(
            rt.memsets,
            [
                (0x1000, 0xFF, 8192),
                (0x2000, 0xFF, 4 * 262144),
                (0x3000, 0xFF, 4 * 4096),
                (0x4000, 0xFF, 4 * 4096),
            ],
        )
        # Confirm 0xFF bytes decode as NaN in fp32 (and bf16 exponent=0xFF, mantissa!=0).
        self.assertTrue(np.isnan(np.frombuffer(b"\xff" * 4, dtype=np.float32)[0]))

    def test_nseg_sweep_shares_verify_helpers(self):
        self.assertIs(sweep_mod._pack_3d_kernargs, verify_mod._pack_3d_kernargs)
        self.assertIs(sweep_mod._poison_3d_buffers, verify_mod._poison_3d_buffers)
        self.assertIs(sweep_mod._check_numeric_output, verify_mod._check_numeric_output)


if __name__ == "__main__":
    unittest.main()
