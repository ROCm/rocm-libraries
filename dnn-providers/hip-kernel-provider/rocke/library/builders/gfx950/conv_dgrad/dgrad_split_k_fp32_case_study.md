<!--
Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier: MIT
-->

# fp32 / TF32 split-K implicit-GEMM dgrad: the atomic epilogue and the slice loads — gfx950 case study

Measured numbers are deliberately absent — see `platform/AGENTS.md` §Compliance.

Companion to [`dgrad_fp32_k_pack_case_study.md`](dgrad_fp32_k_pack_case_study.md)
and [`dgrad_tf32_case_study.md`](dgrad_tf32_case_study.md), which cover the
MFMA phase of the same kernels. This study covers the split-K (atomic dX)
copies the AOT cache builds for fp32-storage data (fp32 and TF32 compute).

## Symptom

On the latency-bound dense dgrad layers (3x3 and 1x1, wide channels, a
batch of one or two and a few image rows) the cached split-K kernels were the
fastest rocke candidates and still trailed the reference library, whose
kernel for these layers is also a global split with an atomic epilogue behind
a zeroing pass. A deeper split made the rocke kernel slower even as each
slice's K loop shrank, which pointed at a per-CTA cost rather than at the
loop.

## The instrument

- `rocprofv3 --kernel-trace` over `--run-from-cache` with `--kernels-file`
  naming one cached kernel, for the kernel / dX clear / launch gap split.
- `benchmarks/gfx950/conv_dgrad/run_one_dgrad.py` under `rocprofv3
  --kernel-trace` for one JIT configuration, with A/B builds that removed one
  phase at a time (K loop empty, atomics replaced by plain stores; timing
  only, numerically wrong).
- The ISA of the kernel (`llvm-objdump`).

## Finding 1: the atomic epilogue was most of the kernel

With the K loop removed the kernel kept most of its time; with the atomics
replaced by plain stores it lost most of it. The cshuffle epilogue stages
the tile in LDS and gives each lane a run of `vector_size_c` consecutive dX
elements of one row; the cache built these kernels at width 2 (the packed
pair of the 16-bit kernels). An fp32 atomic is one dword whatever the width,
so a wave's atomic instruction touched every second dword of twice as many
cache lines, and the L2 atomic unit serves a line once per instruction that
touches it. At width 1 a wave's 64 atomics land on 64 consecutive dwords:
the atomic phase fell by a large factor, and width 4 was worse still than 2.
Scope (`syncscope("agent")` instead of the default system scope) made no
difference.

## Finding 2: the split kernels loaded dY one element per lane

The builder used a scalar dY load whenever `split_k > 1`, on the grounds that
a K slice might start mid-vector. `gemm_k_padded` is rounded to
`tile_k * split_k`, so every slice starts on a `tile_k` multiple, and with
`kpg % vector_size_a == 0` a vector never leaves its filter tap or the end of
K. The fp32-storage split kernels now load dY at the unsplit width
(`_dgrad_split_k_vector_a`, C++ `rocke_dgrad_split_k_vector_a`); the 16-bit
split kernels are unchanged.

## Finding 3: the uniform-decode loop and the tile cover

The split copies ran the plain K loop (a per-element decode of the GEMM-K
index); the uniform-decode loop of their unsplit twins serves a K slice as
well and was faster on every split configuration tried. With the atomic
phase cheap, the old cover (small `mem` tiles, chosen when the atomics
dominated) was no longer the right one: a sweep of every `mem` / `compv3` /
`compv4` geometry up to 64 x 128 at degrees 4..32 over the fp32 and TF32
dgrad layers that split picked `compv3` / `compv4` tiles and degrees 4 and 8
on most layers, including mid-sized layers the split had not served before.
`CACHE_DGRAD_SPLIT_K_GEOMETRIES_F32` is a greedy cover of that sweep.

## Not taken

- **Single-launch split-K without the dX clear.** Two forms were built and
  verified: the first slice to finish stores its partial tile plainly and
  releases a per-tile flag that the other slices acquire before their
  atomics, and slice 0 zeroing its dX tile at the start of the kernel behind
  the same flag; a self-resetting arrival counter left the flags zero for the
  next launch. Both were slower than the clear plus the atomic kernel: the
  agent-scope release (L2 writeback) and the flag round trips sit on every
  tile's critical path, and the arrival counter adds a returning atomic to
  every CTA.
- **Agent-scope fp32 atomics.** No measurable change.

## Correctness

- `test_fp32_split_k_loads_dy_wide` and `test_fp32_storage_split_k_variants`
  (`tests/test_conv_dgrad_spec_policy.py`, CPU): the split kernel's dY loads
  match the unsplit kernel's, the 16-bit split kernels keep the scalar load,
  and the AOT cover carries dX width 1 and the uniform-decode loop.
- `tests/test_conv_dgrad_correctness.py` (gfx950): the fp32 and TF32
  split-K kernels against the torch reference.
- The sweep's `--verify` on every cached kernel of the measured layers.
- Byte identity: the TF32 split-K parity configs (83, 89) exercise the wide
  dY load in both engines.

## Replay

From `library/` with `PYTHONPATH=$(pwd)/../platform/python:$(pwd)`:

```bash
CMD="./MIOpenDriver conv -n 2 -c 256 -H 13 -W 13 -k 256 -y 3 -x 3 -p 1 -q 1 \
    -u 1 -v 1 -l 1 -j 1 -g 1 -F 2 -in_layout=NHWC"
# One split configuration (the uniform-decode loop, as the cache builds it).
rocprofv3 --kernel-trace -d prof -o run -- \
    python3 benchmarks/gfx950/conv_dgrad/run_one_dgrad.py --dtype fp32 --miopen-cmd "$CMD" \
    --tile-m 32 --tile-n 32 --tile-k 64 --warp-m 2 --warp-n 2 --warp-tile-mn 16 \
    --pipeline mem --epilogue cshuffle --split-k 8 --tap-outer off --verify
# The cached split cover on a case file, verified.
python3 -m benchmarks.common.benchmark_implicit_gemm_conv --compile-all \
    --directions dgrad --dtype fp32 --cache-dir <cache> --jobs 0
python3 -m benchmarks.common.benchmark_implicit_gemm_conv --run-from-cache <cache> \
    --miopen-file <cases.txt> --fast-rank --verify
```

`run_one_dgrad.py` builds the cshuffle store at the problem's default
width; the AOT cache builds the split kernels at width 1.
