<!--
Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier: MIT
-->

# fp32 implicit-GEMM dgrad: the K-packed MFMA phase — gfx950 case study

Measured numbers are deliberately absent — see `platform/AGENTS.md` §Compliance.

Companion to [`stride1_igemm_dgrad_case_study.md`](stride1_igemm_dgrad_case_study.md)
(the tap-outer K loop this runs in) and
[`dgrad_lds_layout_case_study.md`](dgrad_lds_layout_case_study.md) (the B tile
layout, which is M-outer for fp32). This study covers only fp32 data with fp32
compute on the native fp32 MFMA atoms (`16x16x4`, `32x32x2`); TF32 compute reads
its fragments differently and is untouched.

## Symptom

On dense 3x3 stride-1 fp32 dgrad with wide channels the AOT sweep showed a
plateau: tens of tile / warp / pipeline configurations within a few percent of
each other, all clearly behind the reference library, and every `32x32x2`
configuration far behind the `16x16x4` ones. A plateau across tile shapes points
at a cost every configuration shares, not at the tile choice.

## Root cause: one `ds_read_b32` per atom, on a bank-degenerate row stride

An fp32 atom takes one element per lane: lane `l` of `16x16x4` reads row
`l % 16`, K column `l / 16`; lane `l` of `32x32x2` reads row `l % 32`, K column
`l / 32`. The plain MFMA phase therefore issues one `ds_read_b32` per operand
per atom. With the M-outer tile's flat row pad of 8 the row stride is
`tile_k + 8` dwords, and for a `ds_read_b32` (32-lane phase, 128-byte address
class on gfx950) that stride puts several rows of one phase in the same bank:
4-way on `16x16x4` and 8-way on `32x32x2` for the usual `tile_k` of 16 or 32.

Evidence, `rocprofv3` on the best cached kernel of a large dense problem:
`SQ_LDS_BANK_CONFLICT / SQ_LDS_IDX_ACTIVE` around two thirds, while
`SQ_VALU_MFMA_BUSY_CYCLES` against the wave cycles left a third of the MFMA
issue slots empty. Sweeping `lds_k_pad` alone (JIT, one configuration) moved the
`32x32x2` kernel by a large factor and the `16x16x4` one measurably, and a pad of
0 was several times slower on both — the reads, not the stores, were the cost.

## The change

**K-packed fragment reads** (`_dgrad_f32_k_pack`, builder and C++ mirror). When
the atom count of a K tile is a multiple of `k_pack` (4, else 2), one packed
step reads `k_pack` consecutive K columns per lane with one
`ds_read_b{128,64}` — lane group `k_blk` takes columns
`k_blk * k_pack .. k_blk * k_pack + k_pack - 1` — and issues the `k_pack`
atoms, atom `j` on element `j`. A and B use the same mapping, so every K column
still meets its partner exactly once; only the order of the fp32 summation
changes. LDS read instructions per atom drop by `k_pack`, and the wide reads
fall under the 256-byte address class of `ds_read_b128`.

It is a pure function of the configuration — no knob, no name tag: gfx950,
wave64, fp32 storage and compute, M-outer, outside the wavelet pipeline, and a
row stride that keeps every packed read aligned to its width (an explicit odd
`lds_k_pad` degrades to `k_pack` 2 or 1).

**Row pad** (`DgradConvSpec.default_lds_k_pad`, selection policy like
`default_lds_k_outer`). For the packed phase the cache builds `lds_k_pad = 4`
(name tag `_kp4`, recorded in the identity). For the `ds_read_b128` phase
grouping, `tile_k + 4` is conflict-free on `32x32x2` and costs `16x16x4` at most
one extra pass; `tile_k + 8` is conflict-free on `16x16x4` but 2-way on
`32x32x2`. Swept over the cached grid on the target cases, the pad of 4 was the
faster policy in aggregate on both atoms, so it is the one cached. The field
default stays `None` (a pad of 8), so no existing name or golden moves.

## Kept / reverted

| Lever | Outcome |
| --- | --- |
| Pad 4 with the plain one-element reads | Kept only as part of the packed phase; alone it is a partial win (2-way instead of 4-/8-way) |
| K-packed reads, `k_pack` 4 | Kept: the large step |
| `k_pack` 2 (`ds_read_b64`) where 4 divides | Slower than 4 on the swept geometries; 2 is only the fallback for 2-atom tiles |
| Pad 8 with the packed reads | Better on some `16x16x4` tiles, worse on `32x32x2`; lost to pad 4 over the cached grid |
| Pads 1 / 2 | Break the 16-byte row alignment of the `ds_write_b128` tile stores; slower |

Only gfx950 was measured; `_F32_K_PACK_ARCHES` keeps other MFMA targets on the
one-element reads.

## Correctness

* `TestConvDgradF32KPack` (`tests/test_conv_dgrad_correctness.py`, gfx950):
  both atoms, `k_pack` 4 and 2, the tap-outer and tilde loops, a K that is not
  a tile multiple and split-K, dX poisoned, against an fp32 torch reference.
  A mutation that shifts B's element by one fails it.
* `TestF32KPack` (`tests/test_conv_dgrad_spec_policy.py`, CPU): the pad policy,
  the packing degree, that the packed kernel reads 4-wide and issues every
  atom, and that the AOT fp32 jobs carry the pad and round-trip through
  `job_for_identity`.
* Byte identity: parity configs 77-80 of
  `tests/parity/conv_implicit_gemm_dgrad_emit.{py,c}` (`k_pack` 4 on both atoms,
  `k_pack` 2, and a gfx942 fp32 config that is not packed).

## Replay

From `library/` with `PYTHONPATH=$(pwd)/../platform/python:$(pwd)`:

```bash
# One configuration, built the way the cache builds it (pad and packing).
python3 benchmarks/gfx950/conv_dgrad/run_one_dgrad.py --dtype fp32 \
    --miopen-cmd "./MIOpenDriver conv -n 16 -c 256 -H 100 -W 100 -k 256 -y 3 -x 3 \
        -p 1 -q 1 -u 1 -v 1 -l 1 -j 1 -g 1 -F 2 -in_layout=NHWC" \
    --tile-m 128 --tile-n 64 --tile-k 16 --warp-m 2 --warp-n 2 \
    --warp-tile-mn 32 --pipeline compv4

# Counters for the same launch.
rocprofv3 --pmc SQ_LDS_BANK_CONFLICT SQ_LDS_IDX_ACTIVE SQ_INSTS_LDS -d prof -o run -- \
    python3 benchmarks/gfx950/conv_dgrad/run_one_dgrad.py <same arguments> --iters 20

# The cached grid on a case file (fp32), verified.
python3 -m benchmarks.common.benchmark_implicit_gemm_conv --compile-all \
    --directions dgrad --dtype fp32 --cache-dir <cache> --jobs 0
python3 -m benchmarks.common.benchmark_implicit_gemm_conv --run-from-cache <cache> \
    --miopen-file <cases.txt> --fast-rank --verify

# Tests and byte identity.
python3 -m pytest tests/test_conv_dgrad_spec_policy.py -k F32KPack
python3 -m pytest tests/test_conv_dgrad_correctness.py -k F32KPack
cd ../platform && python3 tools/check_byte_identity.py --only conv_implicit_gemm_dgrad
```

## Still open

* The same one-element fragment read exists in the fp32 wgrad implicit-GEMM
  compute phase on its M-outer tiles. The forward phase now shares the packed
  read (see
  [`../conv_fwd/fwd_fp32_k_pack_case_study.md`](../conv_fwd/fwd_fp32_k_pack_case_study.md)).
* gfx942 fp32 dgrad keeps the plain reads until it is measured.
