<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier:  MIT
-->

# WIP: gfx11 `sdpa_rdna` forward performance

Work in progress. This file goes away before the work merges. It records what this branch changes in the
RDNA FlyDSL SDPA forward kernel (`kernels_src/kernels/attention_rdna/flash_attn_func_rdna.py`), how to
build it, and what has been measured.

> **State of this branch.** The proven changes (WIP modifications B-L in the kernel header) are unconditional.
> The ones still under A/B are behind `FA_*` environment switches, read when the kernel is built and off by
> default. The checked-in objects (DVC content) were **not** regenerated. The build's FlyDSL `--check`
> therefore reports an `inputs_sha256` mismatch for `sdpa_rdna` and `sdpa_rdna_decode`, which share this
> kernel file, until they are regenerated (REGEN.md §3).
>
> Before merging:
> - settle the remaining switches;
> - regenerate gfx11-generic and gfx12-generic under the pinned FlyDSL 0.3.4;
> - run the GPU suites;
> - refit the UHD heuristics.

## Kernel changes now unconditional (WIP modifications B-L)

| Change | What it does | Source of the idea |
|---|---|---|
| B. Grid order | Non-causal objects take it from K's strides at run time. BHSD: Q tiles fastest inside a GQA group. BSHD: groups of max(4, kv_group) heads. This keeps one head's K/V resident in cache at long sequence lengths. Causal keeps heads fastest. | AOTriton |
| C. V^T in LDS | V transposed in LDS (`[d][kv]`, padded), so each PV operand is two 16-byte reads instead of 16 two-byte reads. Also on the generic (runtime head_dim) tier. | AITER, rocKE |
| D. K prefetch | Carry the next K tile in registers across the iteration, as V already is. Off for head-dim pairs (they spill) and bias objects. | AITER (num_stages 2) |
| E. Full-tile fast path | Skip per-score masks on tiles every lane sees whole, through a wave-uniform branch. | rocKE, CK |
| F. Row-max tree | `maxnumf` in a tree (v_max3), not a serial NaN-propagating `maximumf` chain. NaN still reaches O through P. | — |
| G. Packed P exchange | Exchange packed 16-bit P dwords with the xor-16 peer, not 8 floats: half the permlanes and conversions, bit-identical. | — |
| H. Skip rescale | Skip the O rescale when no lane's max moved, through a wave-uniform ballot branch. Bit-identical. | — |
| I. Lazy rescale | Keep the stale max unless some lane grows by more than 2^8 (P stays <= 256). +0.9 % geomean on gfx1151. | rocKE, CK, FA3 |
| J. Fast bf16 rounding | P rounded to nearest even by integer add (`u + 0x7fff + ((u >> 16) & 1)`) plus `v_perm`. Bit-identical for finite values; a quiet NaN stays NaN. +1 % with K. | rocKE |
| K. LDS-only barriers | Loop barriers fence the workgroup (LDS) address space only. A plain `gpu.barrier` lowered to `s_waitcnt vmcnt(0) lgkmcnt(0); s_barrier; buffer_gl0_inv` in WGP mode, draining the K/V prefetch at every barrier. +0.9 % on gfx1151 (expected to matter more on gfx1100). | CK, rocKE |
| L. 16-byte K rows | K LDS rows padded by 8, so operand reads are `ds_load_b128` instead of `ds_load_2addr_b64` pairs. +0.4 %. | rocKE, CK |

## Still under A/B (`FA_*` switches, off by default)

| Switch | What it does | Source of the idea | Status |
|---|---|---|---|
| `FA_VT_PAIR` | Load two adjacent key rows per thread, so the V^T store packs key pairs into dwords: 8 dword stores instead of 16 two-byte stores. | rocKE, CK | neutral non-causal, -5 % causal (VGPRs 200 -> 252) on gfx1151; pending gfx1100 |
| `FA_ONE_BARRIER` | Double-buffered K/V LDS, one barrier per key tile. Non-causal only, and only where two tiles fit in 64 KB. | rocKE | +/-0 on top of K on gfx1151 (+5 % d64 / medium causal, worse on small); pending gfx1100 |
| `FA_NO_PREFETCH_V` | Drop V's cross-iteration prefetch, to free VGPRs for 64-key tiles. | — | d128 bm128 x bn64 is 4 % slower than bn32 on gfx1151 |

Dropped after measurement:
- the fixed Q-fast and head-group grid orders, replaced by B;
- `v_perm` P packing with per-lane selectors: fewer instructions, but it costs 10-50 VGPRs and spills at d128.

## Instance table (`generators/_instances.py`)

- **d128 non-causal plain/sink/dropout:** 64 rows → 128 rows (6 objects renamed).
- **New d64 non-causal plain tiles:** 128x64 and 64x64, bf16 and f16 (+4 objects). Total 312 → 316.

## Building candidates

Use the pinned toolchain (REGEN.md §1). Set the switches in the generator's environment, for example:

```bash
FA_ONE_BARRIER=1 \
  $PY -m generators.gen_sdpa_rdna --arch gfx11-generic --out-dir "$REGEN_OUT"
```

- **FlyDSL 0.3.4 (pinned):** compiles all 316 objects. One spills 1 VGPR (`bf16_d256_causal0_bm64_bn32_pair1_dropout1`). The 0.3.4 toolchain reproduces the shipped objects byte for byte from the develop kernel.
- **FlyDSL 0.5.5 vs 0.3.4:** same speed on this set (0.3.4 / 0.5.5 = 1.004 geomean over 70 points).

## Measured so far (gfx1151 Strix Halo, Windows)

Each number is the geomean of (best of PyTorch SDPA and AITER Triton FA) / hipDNN, over 36 model attention shapes × 2 layouts. The shapes come from FLUX.1/2, Qwen-Image, Z-Image, Wan 2.1/2.2, Qwen2.5-VL, Qwen3, SDXL and Whisper.

| | Geomean | Wins |
|---|---|---|
| Shipped | 0.877 | 8 / 70 |
| Modifications B-H plus the 4 d64 tiles | 1.10 | 63 / 70 |
| Modifications B-L (vs B-H: +2.3 %) | 1.16 | 65 / 70 |

- **GPU suites** (standard, comprehensive and IntegrationGpuFlydslSdpa*) pass on the 316-object build with modifications B-H, including the NaN cases. I-L are not yet run through the suites.
- **End to end:** hipDNN dnn-benchmark `--autotune` on 74 captured model graphs is 1.70x geomean vs PyTorch, with rocKE enabled. FlyDSL is fastest on large d128 diffusion shapes; rocKE on d64, short-Skv cross-attention and decode.
- **Static per-iteration instruction count:**

  | Kernel | d128 128x32 | f16 d64 64x32 |
  |---|---|---|
  | B-I | 599 | 419 |
  | B-L | 534 | 410 |

- **Elsewhere:**
  - **gfx1100 (Linux):** CK flash-attention leads us by 16-21 % on large d128 bf16; we lead at d64.
  - **gfx1201:** we are at 1.03x vs CK.
