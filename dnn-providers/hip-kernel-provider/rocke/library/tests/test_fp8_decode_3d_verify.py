# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU-only unit tests for gfx950 fp8 3D decode verification harness.

Verifies:
- ``_pack_3d_kernargs`` packs segment (136 B) and reduce (44 B) kernargs from
  ``au.tiled_3d_signatures`` with trailing ``RUNTIME_KERNARG_FIELDS`` at
  offsets 124 and 40.
- ``_check_numeric_output`` uses a reference-scaled relative error gate
  (``max|out - ref| / max|ref| <= rtol``) that rejects permuted heads, broken
  KV-head mappings, scaled outputs, partially/fully zeroed outputs, NaN, and
  Inf at cohort reference magnitudes (``max|ref| ~ 1.3e-2..2.7e-2``), while
  accepting outputs with realistic FP8/BF16 quantization noise (~1-2% relative
  error).
- ``_poison_3d_buffers`` fills the output and split-KV fp32 workspace buffers
  with ``0xFF`` (NaN) bytes via the runtime interface.
- ``fp8_decode_nseg_sweep`` shares the same packing, poisoning, relative
  tolerance default, and output-check helpers so both scripts stay in lockstep
  with the kernel ABI and numeric gate.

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


def _make_cohort_scale_ref_and_broken_kv() -> tuple[np.ndarray, np.ndarray]:
    """Build a cohort-scale GQA reference (max|ref| == 1.8e-2) and a broken
    KV-head mapping output where all query heads read kv-head 0."""
    kv_len = 64
    num_blocks = kv_len // verify_mod._BS
    rng = np.random.default_rng(0x9500)
    q_f32 = (rng.standard_normal((1, verify_mod._NQH, verify_mod._HD)) * 0.3).astype(
        np.float32
    )
    kc_f32 = (
        rng.standard_normal(
            (num_blocks, verify_mod._BS, verify_mod._NKVH, verify_mod._HD)
        )
        * 0.3
    ).astype(np.float32)
    vc_f32 = (
        rng.standard_normal(
            (num_blocks, verify_mod._BS, verify_mod._NKVH, verify_mod._HD)
        )
        * 0.3
    ).astype(np.float32)
    block_tables = np.arange(num_blocks, dtype=np.int32).reshape(1, num_blocks)
    scale = float(verify_mod._HD**-0.5)

    raw_ref = verify_mod._ref_decode(
        q_f32,
        kc_f32,
        vc_f32,
        block_tables=block_tables,
        seq_lens=[kv_len],
        scale=scale,
        sinks_f32=None,
    )
    # Scale V linearly so max|ref| sits in the cohort band (1.3e-2..2.7e-2).
    target_max = np.float32(0.018)
    v_scale = target_max / np.float32(np.max(np.abs(raw_ref)))
    ref = (raw_ref * v_scale).astype(np.float32)
    vc_scaled = (vc_f32 * v_scale).astype(np.float32)

    # Simulate a mis-bound num_kv_heads kernarg where every query head reads kv-head 0.
    kc_kv0 = np.repeat(kc_f32[:, :, :1, :], verify_mod._NKVH, axis=2)
    vc_kv0 = np.repeat(vc_scaled[:, :, :1, :], verify_mod._NKVH, axis=2)
    broken_kv = verify_mod._ref_decode(
        q_f32,
        kc_kv0,
        vc_kv0,
        block_tables=block_tables,
        seq_lens=[kv_len],
        scale=scale,
        sinks_f32=None,
    )
    return ref, broken_kv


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

    def test_check_numeric_output_cohort_scale_negative_and_positive_cases(self):
        # Cohort references reach max|ref| ~ 1.3e-2..2.7e-2, well below the old
        # absolute 5e-2 gate. Every corrupted output below stays under 5e-2 abs
        # error yet must fail under the reference-scaled rtol gate.
        ref, broken_kv = _make_cohort_scale_ref_and_broken_kv()
        max_ref = float(np.max(np.abs(ref)))
        self.assertGreaterEqual(max_ref, 1.3e-2)
        self.assertLessEqual(max_ref, 2.7e-2)

        # (a) Permuted heads (rolling across the head axis).
        permuted = np.roll(ref, 8, axis=1)
        ok, max_abs, rel_err, has_nan = verify_mod._check_numeric_output(permuted, ref)
        self.assertFalse(ok)
        self.assertFalse(has_nan)
        self.assertLess(max_abs, 5e-2)
        self.assertGreater(rel_err, verify_mod._DEFAULT_RTOL)

        # (b) Broken KV-head mapping (all query heads reading kv-head 0).
        ok, max_abs, rel_err, has_nan = verify_mod._check_numeric_output(broken_kv, ref)
        self.assertFalse(ok)
        self.assertFalse(has_nan)
        self.assertLess(max_abs, 5e-2)
        self.assertGreater(rel_err, verify_mod._DEFAULT_RTOL)

        # (c) Scaled output (ref * 0.1).
        scaled = ref * np.float32(0.1)
        ok, max_abs, rel_err, has_nan = verify_mod._check_numeric_output(scaled, ref)
        self.assertFalse(ok)
        self.assertFalse(has_nan)
        self.assertLess(max_abs, 5e-2)
        self.assertAlmostEqual(rel_err, 0.9, places=5)

        # (d) Partially zeroed output (half the heads zeroed).
        half_zero = ref.copy()
        half_zero[:, verify_mod._NQH // 2 :, :] = 0.0
        ok, max_abs, rel_err, has_nan = verify_mod._check_numeric_output(half_zero, ref)
        self.assertFalse(ok)
        self.assertFalse(has_nan)
        self.assertLess(max_abs, 5e-2)
        self.assertGreater(rel_err, verify_mod._DEFAULT_RTOL)

        # (e) All-zero, NaN, Inf outputs, and non-finite reference.
        zeros = np.zeros_like(ref)
        ok, max_abs, rel_err, has_nan = verify_mod._check_numeric_output(zeros, ref)
        self.assertFalse(ok)
        self.assertFalse(has_nan)
        self.assertAlmostEqual(rel_err, 1.0, places=5)
        # All-zero output must still be rejected even if caller relaxes rtol >= 1.
        ok_relaxed, _, _, _ = verify_mod._check_numeric_output(zeros, ref, rtol=2.0)
        self.assertFalse(ok_relaxed)

        nans = np.full_like(ref, np.nan)
        ok, _, _, has_nan = verify_mod._check_numeric_output(nans, ref)
        self.assertFalse(ok)
        self.assertTrue(has_nan)

        infs = np.full_like(ref, np.inf)
        ok, _, _, has_nan = verify_mod._check_numeric_output(infs, ref)
        self.assertFalse(ok)
        self.assertFalse(has_nan)

        nan_ref = ref.copy()
        nan_ref[0, 0, 0] = np.nan
        ok, _, _, has_nan = verify_mod._check_numeric_output(ref, nan_ref)
        self.assertFalse(ok)
        self.assertFalse(has_nan)

        inf_ref = ref.copy()
        inf_ref[0, 0, 0] = np.inf
        ok, _, _, has_nan = verify_mod._check_numeric_output(ref, inf_ref)
        self.assertFalse(ok)
        self.assertFalse(has_nan)

        # Zero-reference edge case: exact zero passes, non-zero fails.
        zero_ref = np.zeros_like(ref)
        ok, max_abs, rel_err, has_nan = verify_mod._check_numeric_output(
            zero_ref, zero_ref
        )
        self.assertTrue(ok)
        self.assertEqual(max_abs, 0.0)
        self.assertEqual(rel_err, 0.0)
        self.assertFalse(has_nan)

        ok, max_abs, rel_err, has_nan = verify_mod._check_numeric_output(ref, zero_ref)
        self.assertFalse(ok)
        self.assertGreater(max_abs, 0.0)
        self.assertEqual(rel_err, float("inf"))
        self.assertFalse(has_nan)

        # Positive case: realistic FP8/BF16 quantization noise (~1.5% relative error).
        noise_rng = np.random.default_rng(0x1234)
        noise = (
            noise_rng.uniform(-1.0, 1.0, size=ref.shape) * (0.015 * max_ref)
        ).astype(np.float32)
        good = ref + noise
        ok, max_abs, rel_err, has_nan = verify_mod._check_numeric_output(good, ref)
        self.assertTrue(ok)
        self.assertFalse(has_nan)
        self.assertLessEqual(rel_err, 0.02)
        self.assertLessEqual(rel_err, verify_mod._DEFAULT_RTOL)
        # Configurable rtol parameter controls the gate.
        ok_tight, _, _, _ = verify_mod._check_numeric_output(good, ref, rtol=0.005)
        self.assertFalse(ok_tight)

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
        self.assertEqual(sweep_mod._RTOL, verify_mod._DEFAULT_RTOL)
        self.assertFalse(hasattr(sweep_mod, "_TOL"))


if __name__ == "__main__":
    unittest.main()
