<!--
Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier: MIT
-->

# fp32 implicit-GEMM forward: the K-packed MFMA phase — gfx950 case study

Measured numbers are deliberately absent — see `platform/AGENTS.md` §Compliance.

Companion to the dgrad study
[`../conv_dgrad/dgrad_fp32_k_pack_case_study.md`](../conv_dgrad/dgrad_fp32_k_pack_case_study.md),
whose change this ports. Scope: fp32 data with fp32 compute on the native fp32
MFMA atoms (`16x16x4`, `32x32x2`) of the forward implicit-GEMM kernel. TF32
compute is untouched (see [Not taken](#not-taken)).

## Symptom

On the dense 3x3 and pointwise fp32 forward layers where the reference library
led, every cached rocke kernel the sweep ranked near the top was a `16x16x4`
configuration, and they sat within a few percent of each other across tile,
warp and pipeline choices -- the plateau the dgrad study describes.

## Root cause: one `ds_read_b32` per atom on a bank-degenerate row stride

Both forward operands sit M-outer in LDS (`X` rows of the output-pixel axis, `W`
rows of the output-channel axis), contiguous along the reduction, so the store
side is already one wide write per global vector. The read side is not: an fp32
atom takes one element per lane, lane `l` of `16x16x4` reading row `l % 16`, K
column `l / 16`, and the plain MFMA phase issued one `ds_read_b32` per operand
per atom. On the default row pad of 8 (`tile_k + 8` dwords) a 32-lane phase of
that read lands four rows on one bank.

Evidence, `rocprofv3` on the best cached kernels of the top-loss 3x3 and 1x1
layers: `SQ_LDS_BANK_CONFLICT / SQ_LDS_IDX_ACTIVE` around two thirds.

## The change

The dgrad K-packed phase, now a shared helper
(`_f32_k_pack_applies` / `_f32_k_pack_degree` in `_conv_implicit_gemm_common.py`,
`rocke_conv_f32_k_pack_applies` / `rocke_conv_f32_k_pack_degree` in the C++
engine). Where the atom count of a K tile is a multiple of `k_pack` (4, else 2)
and the row stride keeps the packed read aligned, one packed step reads `k_pack`
consecutive K columns per lane with one `ds_read_b{128,64}` and issues the
`k_pack` atoms, atom `j` on element `j` of A and B alike. Only the order of the
fp32 summation changes.

It is a pure function of the configuration (gfx950, wave64, fp32 storage and
compute, outside the wavelet pipeline, no `a_operand_override`), so no knob and
no identity field change: the cached forward fp32 kernels keep their names and
rebuild with the packed phase. On the default pad of 8 the `ds_read_b128` phase
grouping is conflict-free for `16x16x4`; the conflict counter fell to near zero
and LDS-active cycles several-fold on the same kernels, and every one of the
top-loss layers measured ran faster with no layer slower among a sample of
layers rocke already led.

## Not taken

| Lever | Outcome |
| --- | --- |
| Row pad 4 for `32x32x2` (conflict-free by the bank model, where pad 8 is 2-way) | No faster than pad 8 with the packed reads; not cached |
| Row pad 4 for TF32 `32x32x16` (removes its 2-way fragment-read conflict) | Not faster: TF32 forward is bound by the BF16x3 operand split in VALU, not by LDS |

## Correctness

* `TestConvFwdFp32KPack` (`tests/test_conv_fwd_correctness.py`, gfx950): both
  atoms, `k_pack` 4 and 2, the mem / compv3 / compv4 / unroll_k / async K loops,
  both epilogues, a 3x3 layer whose K is not a tile multiple and a pointwise one,
  against an fp64 reference. The existing fp32 sweep of
  `TestConvFwdFp32Tf32Correctness` runs the packed phase too.
* `TestConvFwdFp32KPack` (`tests/test_conv_fwd_tf32.py`, CPU): the packing
  degree, that the packed kernel reads 4-wide and issues every atom, and that
  gfx942 keeps the one-element reads.
* Byte identity: parity configs 86-91 of `tests/parity/conv_implicit_gemm_emit.{py,c}`
  (both atoms, `k_pack` 4 and 2, async loads, unroll_k, and a gfx942 config that
  is not packed), blessed in the library golden.
* Every timed kernel passed the sweep's `--verify`.

## Replay

From `library/` with `PYTHONPATH=$(pwd)/../platform/python:$(pwd)`:

```bash
# The cached grid on a case file (fp32), verified.
python3 -m benchmarks.common.benchmark_implicit_gemm_conv --compile-all \
    --directions fwd --dtype fp32 --cache-dir <cache> --jobs 0
python3 -m benchmarks.common.benchmark_implicit_gemm_conv --run-from-cache <cache> \
    --arch gfx950 --dtype fp32 --miopen-file <cases.txt> --fast-rank --verify --timing staged

# Counters for one cached kernel.
rocprofv3 --pmc SQ_LDS_BANK_CONFLICT SQ_LDS_IDX_ACTIVE SQ_INSTS_LDS -d prof -o run -- \
    python3 -m benchmarks.common.benchmark_implicit_gemm_conv --run-from-cache <cache> \
    --arch gfx950 --dtype fp32 --miopen-file one_case.txt --kernels-file one_kernel.txt

# Tests and byte identity.
python3 -m pytest tests/test_conv_fwd_tf32.py -k Fp32KPack
python3 -m pytest tests/test_conv_fwd_correctness.py -k Fp32
cd ../platform && python3 tools/check_byte_identity.py --only conv_implicit_gemm
```
